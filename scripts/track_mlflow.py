"""Create the required MLflow runs and register v1/v2.

Run after run_pipeline.py has produced model_v1.joblib and model_v2.joblib.
Requires MLflow 3.15.0 (see requirements.txt).
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

TRACKING_DB = ROOT / "mlflow.db"
TRAIN_CSV = ROOT / "data/raw/train.csv"
MODEL_NAME = "MP174-EV-Energy-Model"
EXPERIMENT = "MP174-EV-Energy"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def log_model(model, artifact_name: str, register: bool = False):
    # MLflow 3 uses `name`; cloudpickle is specified per the course handbook.
    return mlflow.sklearn.log_model(
        sk_model=model,
        name=artifact_name,
        registered_model_name=MODEL_NAME if register else None,
        serialization_format="cloudpickle",
    )


def main() -> None:
    if not TRAIN_CSV.exists():
        raise SystemExit(f"Missing original dataset: {TRAIN_CSV}")
    for name in ("model_v1.joblib", "model_v2.joblib"):
        if not (ROOT / "models" / name).exists():
            raise SystemExit(f"Missing models/{name}; run python run_pipeline.py first")

    mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB}")
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    digest = sha256(TRAIN_CSV)
    v1_metrics = json.loads((ROOT / "reports/v1_metrics.json").read_text())
    monitor = json.loads((ROOT / "reports/monitoring_metrics.json").read_text())

    # Three genuine candidate-evaluation runs on the same deterministic split.
    # The best candidate is registered as model version 1.
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error
    from src.ev_energy.data_quality import clean_data, FEATURES
    from src.ev_energy.modeling import build_pipeline
    from src.ev_energy.config import load_params

    params = load_params()
    clean = clean_data(pd.read_csv(TRAIN_CSV))
    X, y = clean[FEATURES], clean["energy_kwh"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=params["test_size"], random_state=params["random_state"]
    )
    candidate_specs = params["model_candidates"]
    best_model = None
    best_mae = float("inf")
    run_ids = []
    for i, cfg in enumerate(candidate_specs, start=1):
        model = build_pipeline(
            kind=cfg["name"],
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            random_state=params["random_state"],
        )
        model.fit(X_train, y_train)
        mae = float(mean_absolute_error(y_val, model.predict(X_val)))
        with mlflow.start_run(run_name=f"v1_candidate_{i}") as run:
            mlflow.log_param("data_sha256", digest)
            mlflow.log_params(cfg)
            mlflow.log_metric("mae_validation", mae)
            run_ids.append(run.info.run_id)
        if mae < best_mae:
            best_mae, best_model = mae, model

    with mlflow.start_run(run_name="v1_best_model") as run:
        mlflow.log_param("data_sha256", digest)
        mlflow.log_param("selected_candidate", "best_of_three")
        mlflow.log_metric("mae_validation", best_mae)
        log_model(best_model, "model", register=True)
        v1_run_id = run.info.run_id
    run_ids.append(v1_run_id)

    # Wait for model registration to finish, then register retrained v2.
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    if not versions:
        raise RuntimeError("v1 registration did not create a model version")
    v1_version = min(int(v.version) for v in versions)
    if v1_version != 1:
        raise RuntimeError(f"Expected v1 to be model version 1, found {v1_version}")

    v2_model = joblib.load(ROOT / "models/model_v2.joblib")
    with mlflow.start_run(run_name="v2_retraining") as run:
        mlflow.log_param("data_sha256", digest)
        mlflow.log_param("training_data", "cleaned train + first 70 percent of later")
        mlflow.log_metric("mae_v1_check", float(monitor["mae_v1_on_check"]))
        mlflow.log_metric("mae_v2_check", float(monitor["mae_v2_on_check"]))
        mlflow.log_metric("mae_improvement_fraction", float(1 - monitor["mae_v2_on_check"] / monitor["mae_v1_on_check"]))
        log_model(v2_model, "model", register=True)
        v2_run_id = run.info.run_id

    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    v2_versions = sorted(int(v.version) for v in versions)
    if len(v2_versions) < 2:
        raise RuntimeError(f"Expected at least two model versions; found {v2_versions}")
    v2_version = max(v2_versions)
    champion_version = v2_version if monitor["decision"] == "promote" else v1_version
    client.set_registered_model_alias(MODEL_NAME, "champion", str(champion_version))

    result = {
        "experiment_name": EXPERIMENT,
        "registered_model_name": MODEL_NAME,
        "data_sha256": digest,
        "candidate_run_ids": run_ids,
        "v1_run_id": v1_run_id,
        "v1_mae_validation": best_mae,
        "v2_run_id": v2_run_id,
        "v1_version": v1_version,
        "v2_version": v2_version,
        "champion_version": champion_version,
        "decision": monitor["decision"],
    }
    (ROOT / "reports/mlflow_tracking.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
