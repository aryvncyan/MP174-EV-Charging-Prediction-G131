from __future__ import annotations
import hashlib, json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from .data_quality import clean_data, FEATURES, NUMERIC_FEATURES
from .config import ROOT, load_params

MODEL_DIR=ROOT/'models'

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def build_pipeline(kind='random_forest', n_estimators=300, max_depth=12, random_state=42):
    num=Pipeline([('imputer',SimpleImputer(strategy='median'))])
    cat=Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))])
    prep=ColumnTransformer([('num',num,NUMERIC_FEATURES),('cat',cat,['vehicle','station_type'])])
    est=(ExtraTreesRegressor(n_estimators=n_estimators,max_depth=max_depth,random_state=random_state,n_jobs=-1) if kind=='extra_trees' else RandomForestRegressor(n_estimators=n_estimators,max_depth=max_depth,random_state=random_state,n_jobs=-1))
    return Pipeline([('prep',prep),('model',est)])

def train_v1(data_path=None, tracking=True):
    params=load_params(); data_path=Path(data_path or ROOT/'data/raw/train.csv')
    raw=pd.read_csv(data_path); clean=clean_data(raw)
    X=clean[FEATURES]; y=clean['energy_kwh']
    Xtr,Xv,ytr,yv=train_test_split(X,y,test_size=params['test_size'],random_state=params['random_state'])
    digest=sha256_file(data_path)
    best=None; runs=[]
    for cfg in params['model_candidates']:
        model=build_pipeline(cfg['name'],cfg['n_estimators'],cfg['max_depth'],params['random_state'])
        model.fit(Xtr,ytr); pred=model.predict(Xv); mae=float(mean_absolute_error(yv,pred))
        runs.append({'config':cfg,'mae':mae,'model':model})
        if best is None or mae<best['mae']: best=runs[-1]
    final=build_pipeline(**{k:v for k,v in best['config'].items() if k in ['kind','n_estimators','max_depth']},random_state=params['random_state']) if False else best['model']
    # Fit selected configuration on all cleaned training rows.
    final.fit(X,y)
    MODEL_DIR.mkdir(exist_ok=True); joblib.dump(final,MODEL_DIR/'model_v1.joblib'); joblib.dump(final,MODEL_DIR/'model.joblib')
    metrics={'mae_validation':best['mae'],'data_sha256':digest,'selected_config':best['config'],'n_rows_clean':len(clean)}
    (ROOT/'reports'/'v1_metrics.json').write_text(json.dumps(metrics,indent=2))
    if tracking:
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
            mlflow.set_tracking_uri(f"sqlite:///{ROOT/'mlflow.db'}")
            mlflow.set_experiment('MP174-EV-Energy')
            for item in runs:
                with mlflow.start_run(run_name=f"v1_{item['config']['name']}_{item['config']['n_estimators']}") as run:
                    mlflow.log_param('data_sha256',digest); mlflow.log_params(item['config']); mlflow.log_metric('mae_validation',item['mae'])
                    mlflow.sklearn.log_model(item['model'],name='model',registered_model_name='MP174-EV-Energy-Model' if item is best else None)
                    if item is best: metrics['best_run_id']=run.info.run_id
            client=MlflowClient(); client.set_registered_model_alias('MP174-EV-Energy-Model','champion','1')
            (ROOT/'reports'/'v1_metrics.json').write_text(json.dumps(metrics,indent=2))
        except Exception as e:
            metrics['mlflow_error']=str(e)
            (ROOT/'reports'/'v1_metrics.json').write_text(json.dumps(metrics,indent=2))
    return final,metrics

def psi_score(reference, current, bins=10):
    ref=np.asarray(pd.Series(reference).dropna(),dtype=float); cur=np.asarray(pd.Series(current).dropna(),dtype=float)
    edges=np.unique(np.quantile(ref,np.linspace(0,1,bins+1)))
    if len(edges)<3: edges=np.linspace(ref.min()-1e-9,ref.max()+1e-9,bins+1)
    edges[0]-=1e-9; edges[-1]+=1e-9
    a=np.histogram(ref,bins=edges)[0]/max(len(ref),1); b=np.histogram(cur,bins=edges)[0]/max(len(cur),1)
    a=np.clip(a,1e-6,None); b=np.clip(b,1e-6,None)
    return float(np.sum((b-a)*np.log(b/a)))

def run_monitoring():
    params=load_params(); raw=pd.read_csv(ROOT/'data/raw/train.csv'); later=pd.read_csv(ROOT/'data/raw/later.csv'); hold=pd.read_csv(ROOT/'data/raw/holdout_features.csv')
    train=clean_data(raw); later_clean=clean_data(later)
    model=joblib.load(MODEL_DIR/'model_v1.joblib')
    psi={c:psi_score(train[c],later_clean[c],params['psi_bins']) for c in NUMERIC_FEATURES}
    pred=model.predict(later_clean[FEATURES]); later_clean['prediction']=pred
    by_group={str(k):float(mean_absolute_error(g['energy_kwh'],g['prediction'])) for k,g in later_clean.groupby('station_type')}
    ordered=later_clean.sort_values('date').reset_index(drop=True); split=int(len(ordered)*0.70); first=ordered.iloc[:split]; check=ordered.iloc[split:]
    v1check=float(mean_absolute_error(check.energy_kwh,model.predict(check[FEATURES])))
    combined=pd.concat([train,first],ignore_index=True)
    v2=build_pipeline('extra_trees',300,12,params['random_state']); v2.fit(combined[FEATURES],combined.energy_kwh)
    v2check=float(mean_absolute_error(check.energy_kwh,v2.predict(check[FEATURES])))
    promote=v2check <= v1check*(1-params['promotion_threshold'])
    champion=v2 if promote else model
    joblib.dump(v2,MODEL_DIR/'model_v2.joblib')
    if promote: joblib.dump(v2,MODEL_DIR/'model.joblib')
    hp=champion.predict(hold[FEATURES]); pd.DataFrame({'record_id':hold.record_id,'prediction':hp}).to_csv(ROOT/'predictions/holdout_predictions.csv',index=False)
    report={'psi':psi,'most_drifted_feature':max(psi,key=psi.get),'mae_by_group':by_group,'worst_served_group':max(by_group,key=by_group.get),'mae_v1_on_check':v1check,'mae_v2_on_check':v2check,'decision':'promote' if promote else 'keep'}
    (ROOT/'reports'/'monitoring_metrics.json').write_text(json.dumps(report,indent=2))
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(f"sqlite:///{ROOT/'mlflow.db'}"); mlflow.set_experiment('MP174-EV-Energy')
        with mlflow.start_run(run_name='v2_retraining') as run:
            mlflow.log_param('data_sha256',sha256_file(ROOT/'data/raw/train.csv')); mlflow.log_metric('mae_v2_check',v2check); mlflow.log_metric('mae_v1_check',v1check)
            mlflow.sklearn.log_model(v2,name='model',registered_model_name='MP174-EV-Energy-Model')
        client=MlflowClient(); versions=client.search_model_versions("name='MP174-EV-Energy-Model'")
        v=max(int(x.version) for x in versions)
        client.set_registered_model_alias('MP174-EV-Energy-Model','champion',str(v if promote else 1))
    except Exception as e: report['mlflow_error']=str(e)
    (ROOT/'reports'/'monitoring_metrics.json').write_text(json.dumps(report,indent=2))
    return report
