MP174 – EV Charging Session Energy Prediction

Course: SCSE3040 – MLOps Mini Project
Group: G131 | Batch: 15
Location: Jaipur, Rajasthan

1. Project Overview

This project focuses on predicting the energy consumed (in kWh) during electric vehicle charging sessions in Jaipur.

We developed a machine learning pipeline to process charging-session data, train prediction models, deploy an API, and monitor model performance.

The target variable is energy_kwh, and model performance is evaluated using Mean Absolute Error (MAE).

2. Project Objectives

* Clean and validate EV charging-session data.
* Identify and handle data-quality issues.
* Train machine learning models to predict energy consumption.
* Compare model performance using MAE.
* Deploy the prediction model using FastAPI and Docker.
* Manage deployment using Kubernetes.
* Track experiments and monitor model drift using MLflow.

3. Project Stages

Stage	Description
Stage 1	Data quality checks, data cleaning and DVC metadata
Stage 2	Model training, model comparison and model artifacts
Stage 3	FastAPI prediction service, Docker and Kubernetes deployment
Stage 4	MLflow experiment tracking, model monitoring and holdout predictions

4. Technology Stack

* Programming: Python
* Machine Learning: Scikit-learn
* API: FastAPI
* Containerization: Docker
* Orchestration: Kubernetes
* Experiment Tracking: MLflow
* Testing: Pytest
* Version Control: Git and GitHub
* Data Versioning: DVC

5. Repository Structure

MP174-EV-Charging-Prediction-G131/
│
├── app/                 # FastAPI application
├── data/                # Dataset and data metadata
├── k8s/                 # Kubernetes configuration
├── models/              # Trained model artifacts
├── predictions/         # Holdout predictions
├── reports/             # Model and monitoring reports
├── scripts/             # Project scripts
├── src/                 # Source code
├── tests/               # Automated tests
├── Dockerfile           # Docker configuration
├── requirements.txt     # Python dependencies
├── params.yaml          # Model parameters
├── findings.yaml        # Data quality findings
└── mlflow.db            # MLflow tracking database

6. API Endpoints

Endpoint	Purpose
GET /health	Checks API health
POST /predict	Predicts EV charging energy consumption

The API validates incoming input and returns HTTP 422 for invalid values.

7. Model Monitoring

The project includes:

* Model performance tracking using MAE.
* Data drift monitoring using Population Stability Index (PSI).
* Comparison of model versions.
* MLflow experiment tracking.
* Holdout predictions for evaluation.

8. Running the Project

Install dependencies:

pip install -r requirements.txt

Run the API:

uvicorn app.main:app --host 0.0.0.0 --port 8000

Build the Docker image:

docker build -t mp174-api:1.0 .

Run the Docker container:

docker run -p 8000:8000 mp174-api:1.0

Run tests:

pytest -v

9. Team Members and Contributions

Team Member	GitHub Username	Contribution
Divyansh Tyagi	divyy01	Stage 1 – Data quality, data cleaning and DVC metadata
Samaira Yadav	samaiira	Stage 2 – Model training, model comparison and model artifacts
Aryan Amit Gupta	aryvncyan	Stage 3 – FastAPI development, Docker and Kubernetes deployment
Garvit	stage4-garvit	Stage 4 – MLflow tracking, model monitoring and holdout predictions

Each team member contributed to their assigned stage, and all stages were integrated into the common project repository.
10. Conclusion

This project demonstrates an end-to-end MLOps workflow for EV charging energy prediction, covering data preparation, model development, deployment, testing and monitoring.
