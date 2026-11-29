from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path

NUMERIC_FEATURES = ['battery_start_pct','session_minutes','charger_kw','temp_c','vehicle_age_yr','queue_before']
FEATURES = NUMERIC_FEATURES + ['vehicle','station_type']

def _longest_constant_run(df, col):
    x=df[['date',col]].dropna().sort_values('date').reset_index(drop=True)
    # A stuck sensor is a repeated reading across a chronological run of records;
    # require at least 20 consecutive records and at least 14 calendar days.
    best=(0,None,None,None); start=0
    for i in range(1,len(x)+1):
        if i==len(x) or x.loc[i,col] != x.loc[i-1,col]:
            if i-start>best[0]: best=(i-start,x.loc[start,col],x.loc[start,'date'],x.loc[i-1,'date'])
            start=i
    return best

def inspect_data(train: pd.DataFrame, later: pd.DataFrame, holdout: pd.DataFrame):
    findings={}
    missing=set(train.columns)-set(holdout.columns)

    # Correlation is checked after removing duplicates and correcting known unit/target errors.
    probe=train.drop_duplicates().copy()
    if 'station_type' in probe and 'session_minutes' in probe:
        residential=probe['station_type'].astype(str).str.strip().str.lower().eq('residential')
        probe.loc[residential,'session_minutes']=probe.loc[residential,'session_minutes']/60.0
    if 'energy_kwh' in probe: probe.loc[probe['energy_kwh']>100,'energy_kwh']=probe.loc[probe['energy_kwh']>100,'energy_kwh']/10.0
    leak_candidates=[c for c in missing if c!='energy_kwh' and c in probe and abs(probe[c].corr(probe['energy_kwh']))>0.98]
    findings['leaking_column']={'present':bool(leak_candidates),'column':leak_candidates[0] if leak_candidates else None}
    # Unit mix-up: group-wise magnitude check; Residential session duration is in seconds.
    med=train.groupby('station_type')['session_minutes'].median()
    group=med.idxmax(); factor=60 if med[group] / med.drop(group).median()>10 else None
    findings['unit_mixup']={'present':factor is not None,'column':'session_minutes' if factor else None,'group_value':group if factor else None,'factor':factor}
    sentinel=None
    for c in NUMERIC_FEATURES:
        counts=train[c].value_counts()
        for v,n in counts.items():
            if n>=5 and (v<0 or (c=='battery_start_pct' and v>100) or (c=='vehicle_age_yr' and v>30) or (c=='temp_c' and (v < -50 or v > 70))):
                sentinel=(c,float(v),int(n)); break
        if sentinel: break
    findings['sentinel_value']={'present':bool(sentinel),'column':sentinel[0] if sentinel else None,'value':sentinel[1] if sentinel else None,'count':sentinel[2] if sentinel else None}
    findings['duplicate_rows']={'present':bool(train.duplicated().sum()),'count':int(train.duplicated().sum())}
    # Find the longest identical-value run for each numeric feature; report only a long run spanning >=14 days.
    stuck=None
    for c in NUMERIC_FEATURES:
        n,v,s,e=_longest_constant_run(train,c)
        if n>=20 and (pd.to_datetime(e)-pd.to_datetime(s)).days>=14:
            if stuck is None or n>stuck[0]: stuck=(n,c,v,s,e)
    findings['stuck_sensor']={'present':bool(stuck),'column':stuck[1] if stuck else None,'start_date':stuck[3] if stuck else None,'end_date':stuck[4] if stuck else None}
    # Target values far beyond the physically plausible upper envelope: check 10x outliers.
    y=train['energy_kwh']; base=y[y<100]
    typos=int((y>100).sum()) if len(base) else 0
    findings['target_typos']={'present':typos>0,'count':typos}
    # Compare category spellings in train with canonical later spellings.
    spell=None
    for c in ['vehicle','station_type']:
        canonical=set(later[c].dropna().astype(str).str.strip().str.lower())
        vals=set(train[c].dropna().astype(str))
        normalized={v.strip().lower() for v in vals}
        if len(vals)>len(normalized) or not normalized.issubset(canonical):
            spell=(c,len(canonical)); break
    findings['spelling_variants']={'present':bool(spell),'column':spell[0] if spell else None,'true_levels':spell[1] if spell else None}
    return findings

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    out=df.copy().drop_duplicates().reset_index(drop=True)
    out['session_minutes']=out['session_minutes'].astype(float)
    # Remove post-event leakage before any training/inference.
    out=out.drop(columns=['kwh_billed_in_app'],errors='ignore')
    # Convert Residential duration from seconds to minutes.
    mask=out['station_type'].astype(str).str.strip().str.lower().eq('residential')
    out.loc[mask,'session_minutes']=out.loc[mask,'session_minutes']/60.0
    # Correct target values recorded 10x too large.
    if 'energy_kwh' in out:
        mask=out['energy_kwh']>100
        out.loc[mask,'energy_kwh']=out.loc[mask,'energy_kwh']/10.0
    # Normalize categorical spelling/spacing and case.
    for c in ['vehicle','station_type']:
        out[c]=out[c].astype(str).str.strip().str.lower().replace({'mall':'Mall','highway':'Highway','residential':'Residential','car':'car','two_wheeler':'two_wheeler','three_wheeler':'three_wheeler'})
        if c=='station_type': out[c]=out[c].str.title()
    return out
