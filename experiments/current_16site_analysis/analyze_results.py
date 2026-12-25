from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/'inputs/results/results_catboost_rf'
WORKSPACE = Path(__file__).resolve().parents[2]
OUT = WORKSPACE / 'outputs/20261120/catboost_rf_analysis'
OUT.mkdir(parents=True, exist_ok=True)
PACKAGE = WORKSPACE / 'outputs/20261119/pm10_catboost_rf_offline_py312'
ORDER = ['tabpfn', 'xgboost', 'catboost', 'rf']
KEYS = ['mode', 'phase', 'model', 'training_percent', 'top_k']
TASKKEY = KEYS + ['site', 'source']
METRICS = ['test_R2', 'test_RMSE', 'test_MAE', 'test_nMAE',
           'delta_R2', 'delta_RMSE', 'delta_MAE', 'delta_nMAE']
SOURCE_NAMES = {'Crustal': 'Crustal dust', 'Industrial': 'Industrial emissions',
                'Secondary nitrate': 'Nitrate-rich particles',
                'Secondary sulfate': 'Sulfate-rich particles', 'Sea-salt': 'Sea salt'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csvread(path):
    return pd.read_csv(path, float_precision='round_trip')


def save(name, frame):
    frame.to_csv(OUT / (name + '.csv'), index=False, encoding='utf-8-sig', float_format='%.17g')


def assert_frames(left, right, keys, values, name):
    a, b = left.set_index(keys).sort_index(), right.set_index(keys).sort_index()
    assert a.index.equals(b.index), ('Index mismatch', name)
    np.testing.assert_allclose(a[values].to_numpy(float), b[values].to_numpy(float),
                               rtol=1e-11, atol=1e-12, equal_nan=True, err_msg=name)


progress, audit = read(ROOT / 'progress.json'), read(ROOT / 'independent_verification.json')
protocol = read(ROOT / 'protocol.json')
cfg, tasks = protocol['identity']['config'], protocol['identity']['tasks']
assert len(tasks) == 86 and len({t['site'] for t in tasks}) == 16
assert len(csvread(PACKAGE/'data/chemistry_and_pmf_labels.csv')) == 2102
assert progress['status'] == 'complete' and audit['full_protocol_complete']
assert audit['checked'] == audit['expected'] == 17200 and not audit['errors']
for rel, expected in protocol['identity']['package_files'].items():
    if rel.startswith('data/') or rel in ['models.py', 'common.py', 'execution.py', 'tuning.py', 'summarize.py']:
        assert hashlib.sha256((PACKAGE / rel).read_bytes()).hexdigest() == expected, rel

raw = csvread(ROOT / 'summary/raw_all_records.csv')
task = csvread(ROOT / 'comparison_four_models/task_repeat_means.csv')
site = csvread(ROOT / 'comparison_four_models/site_macro.csv')
overall = csvread(ROOT / 'comparison_four_models/overall_site_bootstrap.csv')
source = csvread(ROOT / 'comparison_four_models/source_site_bootstrap.csv')
pairs = csvread(ROOT / 'comparison_four_models/paired_model_differences.csv')
assert raw.shape[0] == 17372 and task.shape[0] == 3784
assert not task.duplicated(TASKKEY).any()
assert raw.groupby(['site', 'source']).normalization_denominator.nunique().eq(1).all()
assert raw.groupby(['site', 'source']).n_test.nunique().eq(1).all()
new_task = raw.groupby(TASKKEY, as_index=False)[METRICS].mean()
assert_frames(new_task, task[task.model.isin(['catboost', 'rf'])], TASKKEY, METRICS, 'new task means')
archived = csvread(PACKAGE / 'reference_results/tabpfn_xgboost_primary.csv.gz')
old_task = archived.groupby(TASKKEY, as_index=False)[METRICS].mean()
assert_frames(old_task, task[task.model.isin(['tabpfn', 'xgboost'])], TASKKEY, METRICS, 'archived model means')
site_recomputed = task.groupby(KEYS + ['site'], as_index=False)[METRICS].mean()
assert_frames(site_recomputed, site, KEYS + ['site'], METRICS, 'site macro')
overall_recomputed = site.groupby(KEYS, as_index=False)[METRICS].mean().rename(columns={c: c+'_mean' for c in METRICS})
assert_frames(overall_recomputed, overall, KEYS, [c+'_mean' for c in METRICS], 'overall means')
source_recomputed = task.groupby(KEYS+['source'], as_index=False)[METRICS].mean().rename(columns={c: c+'_mean' for c in METRICS})
assert_frames(source_recomputed, source, KEYS+['source'], [c+'_mean' for c in METRICS], 'source means')

draw_cache = {}


def ci(values):
    values = np.asarray(values, float)
    n = len(values)
    if n not in draw_cache:
        draw_cache[n] = np.random.default_rng(cfg['analysis_seed']).integers(0, n, (cfg['bootstrap_repeats'], n))
    return np.nanpercentile(np.nanmean(values[draw_cache[n]], axis=1), [2.5, 97.5])


# Recompute every stored nMAE interval using the same sorted monitoring-site resamples.
for key, group in site.groupby(KEYS):
    target = overall.set_index(KEYS).loc[key]
    for metric in ['test_nMAE', 'delta_nMAE']:
        bounds = ci(group.sort_values('site')[metric])
        np.testing.assert_allclose(bounds, target[[metric+'_CI_low', metric+'_CI_high']].to_numpy(float), rtol=1e-11, atol=1e-12)
for key, group in task.groupby(KEYS+['source']):
    target = source.set_index(KEYS+['source']).loc[key]
    bounds = ci(group.sort_values('site').test_nMAE)
    np.testing.assert_allclose(bounds, target[['test_nMAE_CI_low', 'test_nMAE_CI_high']].to_numpy(float), rtol=1e-11, atol=1e-12)

print('Integrity: complete 16-site/86-task cohort; new/archived aggregation and bootstrap intervals independently matched.', flush=True)

baseline = overall[overall.phase.eq('baseline')].set_index('model').loc[ORDER].reset_index()
save('baseline_overall', baseline)
budget = overall[overall.phase.eq('budget')]
mask = pd.concat([baseline.assign(phase='mask', top_k=0), overall[overall.phase.eq('mask')]], ignore_index=True)
save('historical_label_efficiency', budget)
save('chemical_masking_overall', mask)

baseline_task = task[task.phase.eq('baseline')]
win_rows = []
for phase in ['baseline', 'budget', 'mask']:
    for (pct, k), group in task[task.phase.eq(phase)].groupby(['training_percent', 'top_k']):
        wide = group.pivot(index=['site', 'source'], columns='model', values='test_nMAE')
        for other in ORDER[1:]:
            diff = wide.tabpfn-wide[other]
            win_rows.append({'phase': phase, 'training_percent': pct, 'top_k': k, 'compared_model': other,
                             'n_tasks': len(diff), 'tabpfn_lower_nMAE_tasks': int((diff < 0).sum())})
save('tabpfn_task_comparisons', pd.DataFrame(win_rows))

thresholds, cross_site_rows = [], []
for competitor in ORDER[1:]:
    ref = task[(task.phase.eq('budget')) & task.model.eq(competitor) & task.training_percent.eq(100)]
    for pct in [10, 30, 50, 70, 100]:
        candidate = task[task.phase.eq('budget') & task.model.eq('tabpfn') & task.training_percent.eq(pct)]
        z = candidate.merge(ref, on=['site', 'source'], suffixes=('_candidate', '_reference'))
        values = (z.test_nMAE_candidate-z.test_nMAE_reference).groupby(z.site).mean().sort_index()
        low, high = ci(values)
        cross_site_rows.append({'candidate_training_percent': pct, 'full_history_reference_model': competitor,
                               'n_sites': len(values), 'difference_nMAE': values.mean(), 'CI_low': low, 'CI_high': high,
                               'sites_with_lower_nMAE': int((values < 0).sum()),
                               'tasks_with_lower_nMAE': int((z.test_nMAE_candidate < z.test_nMAE_reference).sum())})
    for src in sorted(task.source.unique()):
        g = source[source.phase.eq('budget') & source.source.eq(src)]
        bound = float(g[g.model.eq(competitor) & g.training_percent.eq(100)].test_nMAE_mean.iloc[0])
        candidates = g[g.model.eq('tabpfn')].sort_values('training_percent')
        qualifies = candidates[candidates.test_nMAE_mean < bound]
        first = qualifies.iloc[0]
        thresholds.append({'source': src, 'n_sites': int(first.n_sites), 'reference_model': competitor,
                           'reference_full_nMAE': bound, 'lowest_tested_tabpfn_fraction': int(first.training_percent),
                           'tabpfn_nMAE_at_fraction': first.test_nMAE_mean})
save('label_benchmark_source_thresholds', pd.DataFrame(thresholds))
save('label_benchmark_paired_site_differences', pd.DataFrame(cross_site_rows))

# Coverage comes from actual test inputs, not the nominal top-k label.
coverage_rows = []
for t in tasks:
    for k in range(1, 6):
        path = ROOT/'experiment_3_chemical_mask/runs'/t['site']/t['slug']/'catboost/seed42'/f'top{k}/condition_inputs.json'
        inputs = read(path)
        other = read(ROOT/'experiment_3_chemical_mask/runs'/t['site']/t['slug']/'rf/seed42'/f'top{k}/condition_inputs.json')
        fields = ['train_ids', 'test_ids', 'features', 'requested_species', 'available_species', 'unavailable_species',
                  'new_nan_cells', 'new_nan_cells_this_step', 'actually_perturbed']
        assert all(inputs.get(field) == other.get(field) for field in fields), ('Different model masks', t['task_id'], k)
        coverage_rows.append({'site': t['site'], 'source': t['target'], 'top_k': k,
                              'new_species': cfg['ranking'][t['target']][k-1],
                              'requested_species': '|'.join(inputs['requested_species']),
                              'available_species': '|'.join(inputs['available_species']),
                              'n_available_species': len(inputs['available_species']),
                              'new_nan_cells_this_step': inputs['new_nan_cells_this_step'],
                              'cumulative_mask_changes_inputs': inputs['actually_perturbed'],
                              'test_n': len(inputs['test_ids'])})
coverage = pd.DataFrame(coverage_rows)
save('masking_coverage_by_task', coverage)
coverage_summary = coverage.groupby(['source', 'top_k'], as_index=False).agg(
    n_sites=('site', 'size'), sites_affected_cumulatively=('cumulative_mask_changes_inputs', 'sum'),
    sites_affected_this_step=('new_nan_cells_this_step', lambda x: (x > 0).sum()),
    mean_number_species_masked=('n_available_species', 'mean'), min_species_masked=('n_available_species', 'min'),
    max_species_masked=('n_available_species', 'max'), new_species=('new_species', 'first'))
save('masking_coverage_by_source', coverage_summary)

source_mask = pd.concat([source[source.phase.eq('baseline')].assign(phase='mask', top_k=0),
                         source[source.phase.eq('mask')]], ignore_index=True)
source_mask = source_mask.sort_values(['model', 'source', 'top_k'])
source_mask['incremental_nMAE'] = source_mask.groupby(['model', 'source']).test_nMAE_mean.diff().fillna(0)
source_mask['relative_increase_over_full'] = source_mask.delta_nMAE_mean/source_mask.groupby(['model','source']).test_nMAE_mean.transform('first')
save('source_masking_performance_and_increments', source_mask)

source_pair_rows = []
for (phase, pct, k, src), group in task.groupby(['phase', 'training_percent', 'top_k', 'source']):
    wide = group.pivot(index='site', columns='model', values=['test_nMAE', 'delta_nMAE']).sort_index()
    for other in ORDER[1:]:
        row = {'phase': phase, 'training_percent': pct, 'top_k': k, 'source': src,
               'reference_model': other, 'n_sites': len(wide)}
        for metric in ['test_nMAE', 'delta_nMAE']:
            differences = wide[metric]['tabpfn']-wide[metric][other]
            low, high = ci(differences)
            row.update({metric+'_difference': differences.mean(), metric+'_CI_low': low, metric+'_CI_high': high})
        source_pair_rows.append(row)
save('source_paired_tabpfn_differences', pd.DataFrame(source_pair_rows))

negative_r2 = task.groupby(KEYS, as_index=False).agg(n_tasks=('test_R2','size'),
    n_tasks_negative_R2=('test_R2',lambda x: (x < 0).sum()))
save('negative_R2_task_counts', negative_r2)
label_counts = raw[raw.phase.eq('budget') & raw.model.eq('catboost')].groupby('training_percent').n_train.agg(['min','median','max']).reset_index()
save('training_sample_counts', label_counts)

brief = {
    'verification_status': 'ANALYZED: aggregation and saved-prediction verification; no model retraining',
    'server_complete': True, 'server_audited_records': 17200,
    'sites': 16, 'tasks': 86, 'observations': 2102,
    'local_recomputed': ['task repeat means', 'site macro means', 'overall and source means',
                         'all overall nMAE and delta nMAE bootstrap intervals', 'all source nMAE intervals',
                         'old reference join', 'new-model identical chemical-mask coverage'],
    'source_counts': source[source.phase.eq('baseline') & source.model.eq('tabpfn')].set_index('source').n_sites.to_dict(),
    'baseline_nMAE': baseline.set_index('model').test_nMAE_mean.to_dict(),
    'baseline_R2': baseline.set_index('model').test_R2_mean.to_dict(),
    'mask5_nMAE': mask[mask.top_k.eq(5)].set_index('model').test_nMAE_mean.to_dict(),
    'mask5_delta_nMAE': mask[mask.top_k.eq(5)].set_index('model').delta_nMAE_mean.to_dict(),
    'physical_units': 'Not independently verified; no raw-scale concentration interpretation.',
    'interpretive_limits': ['Retrospective full-record PMF reference; not independent future truth.',
        'Fixed fitted models; whole-column test-only NaNs; no reduced-panel retraining.',
        'Lowest tested fraction beating a comparator is not an application-acceptable minimum.',
        'Pointwise exploratory bootstrap intervals; no simultaneous multiple-comparison guarantee.',
        'Source comparisons use available sites; four industrial sites require coverage qualification.',
        'Absolute error and increase from own baseline are distinct.'],
    'fallacy_scan_11': {
        'Simpson': 'Site and source summaries both compared; source-specific rankings may differ.',
        'Ecological': 'No inference to individual observation accuracy from mean nMAE.',
        'Berkson': 'Limited to 16 previously PMF-characterized sites; no broader population inference.',
        'Collider': 'No causal covariate adjustment performed.',
        'Base_rate': 'Not a diagnostic classification setting.',
        'Regression_to_mean': 'No selection of extreme sites to claim intervention benefit.',
        'Survivorship': 'All 86 expected tasks and saved records retained.',
        'Look_elsewhere': 'All four models/conditions retained; source comparisons exploratory.',
        'Forking_paths': 'No selection of new tolerances to declare an acceptable application threshold.',
        'Causal': 'Numerical masking sensitivity is not a causal attribution of emissions.',
        'Reverse_causality': 'No environmental causal-direction claim.'}}
(OUT/'analysis_integrity.json').write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding='utf-8')

for name, frame in [('SOURCE THRESHOLDS',pd.DataFrame(thresholds)),
                    ('TAB30 VS FULL',pd.DataFrame(cross_site_rows).query('candidate_training_percent==30')),
                    ('MASK5 DELTA',source_mask.query('top_k==5').pivot(index='source',columns='model',values='delta_nMAE_mean').reset_index()),
                    ('COVERAGE',coverage_summary),('SAMPLE COUNTS',label_counts),
                    ('BASELINE TASK WINS',pd.DataFrame(win_rows).query("phase=='baseline'"))]:
    print('\n'+name, flush=True)
    print(frame.round(6).to_string(index=False), flush=True)
print('\nOverall pairwise nMAE changes vs RF:')
print(pairs[pairs.model_left.eq('tabpfn') & pairs.model_right.eq('rf')][['phase','training_percent','top_k','delta_nMAE_difference_mean','delta_nMAE_difference_CI_low','delta_nMAE_difference_CI_high']].round(6).to_string(index=False))
print('\nOUTPUT',OUT,flush=True)
