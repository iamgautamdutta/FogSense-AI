# FogSense AI — Complete AWS Serverless Architecture

## End-to-End Workflow

```mermaid
flowchart TD
    OM[Open-Meteo Weather API\nObserved + Hourly Forecast] --> FE[Streamlit Frontend\n9 Pages · Dark/Light Mode]
    OM --> EB[Amazon EventBridge\nSchedule: rate 30 min]

    FE -->|HTTPS JSON| APIGW[Amazon API Gateway\nHTTP API v2]
    APIGW --> LAMBDA[AWS Lambda\naws/lambda_function.py]

    EB --> SENTINEL[FogSense Sentinel Lambda\naws/sentinel_lambda.py]

    LAMBDA -->|Load Model & Data| S3[(Amazon S3\nfog_model.joblib · Datasets)]
    SENTINEL -->|Load Model| S3
    LAMBDA -->|Optional Remote ML| SM[Amazon SageMaker]
    LAMBDA -->|10-Tool Grounded Q&A| BR[Amazon Bedrock\nEnglish & Hindi Copilot]
    LAMBDA -->|Put / Query| DDB[(Amazon DynamoDB\nPredictions · Alerts · Weather)]
    SENTINEL -->|Dedup + Store| DDB
    LAMBDA -->|Alert Trigger| SNS[Amazon SNS\nEmail Notifications]
    SENTINEL -->|Proactive Rising-Risk Alert| SNS
    LAMBDA --> CW[Amazon CloudWatch\nLogs · Metrics · Alarms]
    SENTINEL --> CW
```

## Core Differentiators
1. **Fair 6-Model ML Benchmarking (`ml/benchmark.py`):** Compares Logistic Regression, Random Forest, XGBoost, Gradient Boosting, Decision Tree, and SVM (RBF) on identical stratified + chronological temporal splits with strict anti-leakage checks.
2. **Safety-First Automatic Model Selection:** Selects the winning model using weighted HIGH/SEVERE recall, Macro F1, dangerous fog FNR, 5-fold CV Macro F1, and log loss — **never accuracy alone**.
3. **SHAP Explainability (`ml/explain.py`):** Uses `shap.TreeExplainer` for compatible tree models and median-perturbation sensitivity fallback for non-tree models (e.g., SVM RBF).
4. **Multi-Horizon Fog Forecasting (`services/forecast_service.py`):** Predicts `Current`, `+1h`, `+3h`, `+6h`, and `+12h` risk from Open-Meteo hourly forecast weather inputs.
5. **FogSense Sentinel (`services/sentinel_service.py`, `aws/sentinel_lambda.py`):** EventBridge-scheduled proactive monitoring detecting worsening fog trajectories before dangerous visibility develops.
6. **10-Tool AI Copilot (`services/copilot_tools.py`, `services/assistant_service.py`):** Dispatches real weather, ML, forecast, comparison, route, historical, alert, explanation, and benchmark tools grounded strictly in outputs (English & हिंदी).
7. **Data & Drift Monitoring (`services/monitoring_service.py`):** Freshness tracking, missingness metrics, and training-baseline mean-shift checks with honest ground-truth caveats.
