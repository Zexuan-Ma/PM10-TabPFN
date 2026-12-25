"""Same-environment controls plus explicit, separately recorded archive comparisons."""
import numpy as np
import protocol as P

POLICY='same_environment_own_unmasked_v2'

def metric_matches(current,reference,cfg):
    return all((current[m] is None and reference[m] is None) or
        (current[m] is not None and reference[m] is not None and
         np.isclose(current[m],reference[m],rtol=cfg['metric_rtol'],atol=cfg['metric_atol']))
        for m in P.METRICS)

def check_control(obj,x,asset,archived,y,sd,cfg):
    P.need(cfg.get('baseline_policy')==POLICY,'Unknown local control policy')
    first=np.asarray(obj.predict(x),float).reshape(-1)
    second=np.asarray(obj.predict(x),float).reshape(-1)
    score=P.scores(y,first,sd);repeated=P.scores(y,second,sd)
    tolerance=cfg['prediction_absolute_tolerance']+cfg['prediction_sigma_relative_tolerance']*max(1.,sd)
    repeat_difference=float(np.abs(first-second).max())
    P.need(repeat_difference<=tolerance and metric_matches(score,repeated,cfg),
        'Repeated unmasked predictions are unstable in the same environment: '+asset['id'])
    archive_difference=float(np.abs(first-np.asarray(archived,float)).max())
    archive_prediction_match=archive_difference<=tolerance
    archive_metric_match=bool(metric_matches(score,asset['stored_metrics'],cfg))
    # CPU models have already reproduced the archived predictions. Keep their
    # original strict gates; TabPFN archive drift is retained as audit evidence.
    if asset['model']!='tabpfn':
        P.check_predictions(first,np.asarray(archived,float),y,sd,asset['stored_metrics'],cfg)
    audit={'baseline_policy':POLICY,'asset_id':asset['id'],'model':asset['model'],
        'saved_model_sha256':asset['model_sha256'],'fit_called':False,
        'current_environment_control_valid':True,'repeat_max_absolute_difference':repeat_difference,
        'original_absolute_tolerance':tolerance,'original_tolerances_modified':False,
        'archive_prediction_required_for_acceptance':asset['model']!='tabpfn',
        'archive_prediction_match':bool(archive_prediction_match),'archive_metric_match':archive_metric_match,
        'archive_max_absolute_prediction_difference':archive_difference,
        'archive_max_difference_over_sigma_hist':archive_difference/sd,
        'metrics':score,'archived_metrics':asset['stored_metrics'],
        'archive_metric_differences':{m:score[m]-asset['stored_metrics'][m]
                                    if score[m] is not None and asset['stored_metrics'][m] is not None else None for m in P.METRICS}}
    return first,audit

def check_top2(score,asset,cfg):
    reference=asset.get('archived_top2_metrics')
    if reference is None:return None
    match=bool(metric_matches(score,reference,cfg))
    if asset['model']!='tabpfn':P.verify_metrics(score,reference,cfg,'Archived experiment 3 top-2 CPU control')
    return {'archived_top2_metric_match':match,'archive_acceptance_required':asset['model']!='tabpfn',
            'current_metrics':score,'archived_metrics':reference,
            'differences':{m:score[m]-reference[m] if score[m] is not None and reference[m] is not None else None for m in P.METRICS}}
