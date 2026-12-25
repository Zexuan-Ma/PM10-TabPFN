"""Recompute saved predictive errors without loading or retraining model binaries."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parents[2]/'inputs/results/results_catboost_rf'
OUT = WORKSPACE / 'outputs/20261120/catboost_rf_analysis'
PACKAGE = WORKSPACE / 'outputs/20261119/pm10_catboost_rf_offline_py312'
protocol = json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
tasks = {t['task_id']: t for t in protocol['identity']['tasks']}
data = pd.read_csv(PACKAGE/'data/chemistry_and_pmf_labels.csv', float_precision='round_trip').set_index('Data Row Index')
raw = pd.read_csv(ROOT/'summary/raw_all_records.csv', float_precision='round_trip')
physical = raw[~raw.shared_reference].to_dict('records')
assert len(physical) == 17200
assignments = json.loads((PACKAGE/'data/sampling_assignments.json').read_text())
lookup = {(r['task_id'], r['nominal_train_percent'], r['sampling_seed']): r['train_ids'] for r in assignments}
denominators = {tid: float(np.std(data.loc[t['train_ids'], t['target']], ddof=0)) for tid, t in tasks.items()}
for t in tasks.values():
    train_days = pd.to_datetime(data.loc[t['train_ids'], 'Date'], format='mixed')
    test_days = pd.to_datetime(data.loc[t['test_ids'], 'Date'], format='mixed')
    assert train_days.max() < test_days.min()


def metrics(y, predicted, denominator):
    diff = y-predicted
    sst = np.square(y-y.mean()).sum()
    return {'R2': float(1-np.square(diff).sum()/sst) if len(y)>1 and sst>0 else np.nan,
            'RMSE': float(np.sqrt(np.square(diff).mean())), 'MAE': float(np.abs(diff).mean()),
            'nMAE': float(np.abs(diff).mean()/denominator)}


def verify(row):
    t = tasks[row['task_id']]
    folder = ROOT/row['record_directory']
    assignment = json.loads((folder/'condition_inputs.json').read_text(encoding='utf-8'))
    expected_train = lookup[(t['task_id'], row['training_percent'], int(row['sampling_seed']))] if row['phase']=='budget' else t['train_ids']
    assert assignment['train_ids'] == expected_train
    assert assignment['test_ids'] == t['test_ids']
    np.testing.assert_allclose(row['normalization_denominator'], denominators[t['task_id']], rtol=1e-12)
    preds = pd.read_csv(folder/'predictions.csv.gz', float_precision='round_trip')
    test = preds[preds.Split.eq('test')]
    assert test['Data Row Index'].tolist() == t['test_ids']
    observed = data.loc[t['test_ids'], t['target']].to_numpy(float)
    np.testing.assert_array_equal(observed, test.Observed.to_numpy(float))
    assert np.isfinite(test.Predicted).all()
    values = metrics(observed, test.Predicted.to_numpy(float), denominators[t['task_id']])
    for name, value in values.items():
        np.testing.assert_allclose(value, row['test_'+name], rtol=1e-10, atol=1e-11, equal_nan=True)
    if row['phase'] != 'mask':
        train = preds[preds.Split.eq('train')]
        assert train['Data Row Index'].tolist() == expected_train
        y = data.loc[expected_train, t['target']].to_numpy(float)
        np.testing.assert_array_equal(y, train.Observed.to_numpy(float))
        values = metrics(y, train.Predicted.to_numpy(float), denominators[t['task_id']])
        for name, value in values.items():
            np.testing.assert_allclose(value, row['train_'+name], rtol=1e-10, atol=1e-11, equal_nan=True)
    seal = json.loads((folder/'done.json').read_text(encoding='utf-8'))
    assert seal['fingerprint'] == protocol['fingerprint']
    checked, omitted = 0, 0
    for rel, expected in seal['files'].items():
        file = folder/rel
        if not file.exists() and file.suffix in ('.joblib', '.npz'):
            omitted += 1
            continue
        assert file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == expected, str(file)
        checked += 1
    return {'model': row['model'], 'phase': row['phase'], 'test_predictions': len(test),
            'negative_predictions': int(test.Predicted.lt(0).sum()),
            'retained_files_hash_checked': checked, 'intentionally_unpacked_binary_files': omitted}


started, results, failures = time.monotonic(), [], []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    futures = {pool.submit(verify, row): row['record_directory'] for row in physical}
    for future in concurrent.futures.as_completed(futures):
        try:
            results.append(future.result())
        except Exception as error:
            failures.append({'record': futures[future], 'error': repr(error)})
        if (len(results)+len(failures)) % 2000 == 0:
            print(f'Checked {len(results)+len(failures)}/17200; errors={len(failures)}', flush=True)

frame = pd.DataFrame(results)
summary = frame.groupby(['phase','model'], as_index=False).sum(numeric_only=True)
summary.to_csv(OUT/'saved_prediction_verification_counts.csv', index=False, encoding='utf-8-sig')
report = {'verification': 'saved predictions and retained file hashes; no model refitting',
          'expected_physical_records': 17200, 'checked_records': len(results), 'failures': failures,
          'elapsed_seconds': round(time.monotonic()-started,2),
          'all_test_IDs_match_fixed_future_sets': not failures,
          'all_training_IDs_match_archived_subsets': not failures,
          'all_saved_errors_independently_recomputed': not failures,
          'all_retained_sealed_files_match_hashes': not failures,
          'excluded_binaries': 'Model .joblib and masked-input .npz intentionally excluded by transfer archive; not revalidated here.'}
(OUT/'saved_prediction_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
assert not failures
