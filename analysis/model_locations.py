from pathlib import Path

LEGACY_FULL=(Path(__file__).resolve().parents[1]/'inputs/results/results_experiments13_10seed')
LEGACY_BUDGET=(Path(__file__).resolve().parents[1]/'inputs/results/results')
SWISS=(Path(__file__).resolve().parents[1]/'inputs/results/results_swiss_two_models_v2')
R3=(Path(__file__).resolve().parents[1]/'inputs/results/results_remaining3_two_models')
NEW=(Path(__file__).resolve().parents[1]/'inputs/results/results_catboost_rf')

def location(row):
    if row['model'] in ['catboost','rf']:
        original=NEW/row['record_directory']
        returned=NEW.parent/row['record_directory']
        # The supplementary model downloads were extracted beside results_catboost_rf.
        path=original if (original/'model.joblib').is_file() else returned if (returned/'model.joblib').is_file() else original
        return path,'native_bundle'
    if row['origin_batch']=='original_remaining3_archive':return R3/row['record_directory'],'native_bundle'
    parts=str(row['archive_directory']).replace('\\','/').split('/')
    batch=parts[1];rel=Path(*parts[2:])
    roots={'legacy_10seed_3090':LEGACY_FULL,'legacy_budget_3090':LEGACY_BUDGET,'swiss_4090':SWISS}
    return roots[batch]/rel,'legacy' if batch.startswith('legacy') else 'native_bundle'

MODULES={
 'secondary_inorganic_ions':['NO3-','SO42-','NH4+'],
 'sea_salt_ions':['Na+','Cl-','Mg2+'],
 'carbon_OC_EC':['OC','EC'],
 'core_elements':['V','Ni','Al','Ti','Fe','Cr','Zn','Sn'],
 'carbon_OC_EC_plus_LGA':['OC','EC','LGA'],
 'all_water_soluble_ions':['Ca2+','K+','Mg2+','SO42-','NO3-','NH4+','Na+','Cl-']}
