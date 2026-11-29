from fastapi.testclient import TestClient
from app.main import app
client=TestClient(app)
def test_health(): assert client.get('/health').json()=={'status':'ok'}
def test_rejects_low_charger_power():
    payload={'battery_start_pct':30,'session_minutes':60,'charger_kw':1.0,'temp_c':25,'vehicle_age_yr':3,'queue_before':1,'vehicle':'car','station_type':'Mall'}
    assert client.post('/predict',json=payload).status_code==422
def test_rejects_old_vehicle():
    payload={'battery_start_pct':30,'session_minutes':60,'charger_kw':10,'temp_c':25,'vehicle_age_yr':16,'queue_before':1,'vehicle':'car','station_type':'Mall'}
    assert client.post('/predict',json=payload).status_code==422
