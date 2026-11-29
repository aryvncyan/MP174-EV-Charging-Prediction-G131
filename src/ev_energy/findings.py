import pandas as pd, yaml
from pathlib import Path
from .data_quality import inspect_data
from .modeling import ROOT

def main():
    d=ROOT/'data/raw'; train=pd.read_csv(d/'train.csv'); later=pd.read_csv(d/'later.csv'); hold=pd.read_csv(d/'holdout_features.csv')
    issues=inspect_data(train,later,hold)
    out={'group_id':'G131','problem_id':'MP174','data_issues':issues,'tracking':{'experiment_name':'MP174-EV-Energy','best_run_id':None,'registered_model_name':'MP174-EV-Energy-Model','champion_version':None},'monitoring':{'psi':{k:None for k in ['battery_start_pct','session_minutes','charger_kw','temp_c','vehicle_age_yr','queue_before']},'most_drifted_feature':None,'mae_by_group':{'Mall':None,'Highway':None,'Residential':None},'worst_served_group':None,'mae_v1_on_check':None,'mae_v2_on_check':None,'decision':None}}
    metrics=ROOT/'reports/v1_metrics.json'
    if metrics.exists():
        import json; m=json.loads(metrics.read_text()); out['tracking']['best_run_id']=m.get('best_run_id')
    mon=ROOT/'reports/monitoring_metrics.json'
    if mon.exists():
        import json; m=json.loads(mon.read_text()); out['monitoring'].update(m)
    (ROOT/'findings.yaml').write_text(yaml.safe_dump(out,sort_keys=False))
    print(yaml.safe_dump(out,sort_keys=False))
if __name__=='__main__': main()
