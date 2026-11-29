from pathlib import Path
import json, logging, sys
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.ev_energy.modeling import build_pipeline
MODEL_PATH=ROOT/'models'/'model.joblib'

class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({'level':record.levelname,'message':record.getMessage()})
logger=logging.getLogger('mp174'); logger.setLevel(logging.INFO)
handler=logging.StreamHandler(); handler.setFormatter(JsonFormatter())
if not logger.handlers: logger.addHandler(handler)

app=Fastapi=FastAPI(title='MP174 EV Charging Energy API',version='1.0.0')
class PredictionRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    battery_start_pct: float
    session_minutes: float
    charger_kw: float=Field(...,ge=1.5)
    temp_c: float
    vehicle_age_yr: float=Field(...,le=15)
    queue_before: int
    vehicle: str
    station_type: str

@app.get('/health')
def health(): return {'status':'ok'}

@app.post('/predict')
def predict(payload: PredictionRequest):
    row=payload.model_dump()
    model=joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    if model is None:
        raise RuntimeError('Model artifact is missing. Train the model before starting the API.')
    import pandas as pd
    prediction=float(model.predict(pd.DataFrame([row]))[0])
    logger.info(json.dumps({'event':'prediction_created','prediction':round(prediction,4)}))
    return {'prediction':prediction}
