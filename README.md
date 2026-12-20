<div align="center">

<img src="assets/fogsense_logo_clean.png" width="96" alt="FogSense AI Logo" />

# FogSense AI
### AI-Powered Winter Road Intelligence & Early Warning System
*Smarter Predictions. Safer Winter Journeys.*

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B?logo=streamlit&logoColor=white)
![ML](https://img.shields.io/badge/ML-6--Model%20Benchmark-F7931E?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/XAI-SHAP%20%2B%20Fallback-0EA5E9)
![AWS](https://img.shields.io/badge/Cloud-AWS%20Serverless-232F3E?logo=amazonaws&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-39%20passing-22C55E)
[![Live Showcase](https://img.shields.io/badge/Live%20Site-GitHub%20Pages-0EA5E9?logo=githubpages&logoColor=white)](https://iamgautamdutta.github.io/FogSense-AI/)

> **Live GitHub Pages Showcase:** [https://iamgautamdutta.github.io/FogSense-AI/](https://iamgautamdutta.github.io/FogSense-AI/) *(live Open-Meteo browser weather, interactive preview, Dark/Light Mode, honest ML metrics & bilingual safety guide; run `streamlit run app.py` for the full Python Random Forest & AWS backend).*

<br/>

<img src="assets/hero_fog_highway_web.jpg" width="100%" alt="FogSense AI North India Winter Expressway Banner" />

</div>

---

Built for the **AWS Winter Hackathon**, **FogSense AI** tackles dense winter fog along North India's Indo-Gangetic transport corridors (**Delhi, Agra, Chandigarh, Amritsar, Jaipur, Lucknow, Kanpur, Varanasi, Ludhiana, Hisar**) using an anti-leakage Machine Learning pipeline, live weather monitoring, a **24-hour Smart Route Planner**, bilingual **English & हिंदी** safety coaching, and genuine AWS serverless integrations.

## ✨ Key Features

| Feature | Description |
|---|---|
| **Overview Dashboard** | Live Open-Meteo feed, risk gauge, class probabilities, KPI cards, corridor watch, and driving guide |
| **Smart Route Planner (24h)** | Dual-city hourly fog risk heatmap (`L/M/H/S`), best 3-hour departure window, fog-adjusted travel buffer & downloadable `.md` safety brief |
| **AI Fog Prediction & What-If Simulator** | Random Forest inference (zero visibility leakage), one-click winter presets, local factor explanations & live Humidity/Wind sensitivity curve |
| **Live Weather Monitoring** | Open-Meteo API (no API key required) + optional OpenWeatherMap fallback + honest `DEMO MODE` sample fallback |
| **Interactive Risk Map** | Offline-safe North India `Scattergeo` map toggling **Model-Predicted Fog Risk** vs. **Observed Visibility Band** |
| **AI Safety Assistant (English & हिंदी)** | Amazon Bedrock Converse API copilot (with grounded Demo Mode fallback) — never guarantees a road is safe without official advisories |
| **Alert Centre** | Configurable visibility thresholds, cooldown-based **duplicate suppression**, and Amazon SNS email subscriptions |
| **Historical Analytics & Model Eval** | DynamoDB history trends, CSV export, confusion matrix, feature importances & honest dataset card |
| **Dark / Light Mode Toggle** | Persistent **Midnight Fog (Dark)** ↔ **Arctic Daylight (Light)** theme synced across all 9 pages & Plotly charts |

---

## 🏗️ Visual Preview

| Safe Winter Driving Guide | Smart Highway Sensor Vision |
|---|---|
| <img src="assets/winter_driving_guide_web.jpg" width="100%" alt="Safe Winter Driving" /> | <img src="assets/smart_highway_sensors_web.jpg" width="100%" alt="Smart Expressway Fog Sensors" /> |

| Morning Route Planning | AWS Telemetry Architecture |
|---|---|
| <img src="assets/commuter_safety_hero_web.jpg" width="100%" alt="Commuter Checking Fog Forecast" /> | <img src="assets/cloud_architecture_banner_web.jpg" width="100%" alt="AWS Cloud Architecture Vision" /> |

---

## ☁️ AWS Cloud Architecture

```text
USER
  |
  v
FRONTEND (Streamlit — deployed on AWS App Runner / ECS Fargate / EC2)
  |
  v
AMAZON API GATEWAY (HTTP API v2)
  |
  v
AWS LAMBDA (aws/lambda_function.py)
  |---> Amazon S3           (datasets & trained fog_model.joblib)
  |---> Amazon SageMaker    (optional remote ML endpoint)
  |---> Amazon Bedrock      (English / हिंदी AI safety copilot via Converse API)
  |---> Amazon DynamoDB     (prediction history, alerts, weather logs)
  |---> Amazon SNS          (deduplicated email safety notifications)
  |
  v
AMAZON CLOUDWATCH (structured JSON logs, custom metrics & error alarms)
```

See [docs/architecture.md](docs/architecture.md) for the Mermaid diagram and security design, and [docs/deployment.md](docs/deployment.md) for full AWS deployment steps (`infrastructure/template.yaml`, `infrastructure/Dockerfile`, `deploy.ps1`, `deploy.sh`).

---

## 🧠 Machine Learning Benchmarking & Auto-Selection (Zero Leakage)
Run `python -m ml.benchmark` to clean/deduplicate via [ml/data_pipeline.py](ml/data_pipeline.py) and fairly compare **6 candidate models** on identical stratified splits, 5-fold CV, and chronological temporal validation (measured visibility strictly excluded via `assert_no_leakage`):

| Rank | Model | Safety Score | Macro F1 | Accuracy | HIGH/SEVERE Recall | Dangerous FNR | 5-Fold CV F1 | Temporal F1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Logistic Regression** *(Selected)* | **0.7712** | **0.7404** | 0.8160 | **0.7726** | 0.0574 | **0.7177** | **0.7276** |
| 2 | SVM (RBF) | 0.7602 | 0.7136 | 0.7943 | 0.7641 | 0.0617 | 0.7011 | 0.7156 |
| 3 | Random Forest | 0.7580 | 0.7116 | **0.8177** | 0.7576 | 0.0473 | 0.7033 | 0.7048 |
| 4 | Gradient Boosting | 0.7399 | 0.6772 | 0.8056 | 0.7303 | **0.0445** | 0.6856 | 0.6708 |
| 5 | XGBoost | 0.7288 | 0.6698 | 0.8021 | 0.7021 | 0.0459 | 0.6809 | 0.6706 |
| 6 | Decision Tree | 0.6732 | 0.6907 | 0.7769 | 0.7288 | 0.0775 | 0.6493 | 0.6892 |

*Dataset version `winter-20261220-5759r-ae68cc2b` (`6,000` raw → `5,759` clean rows after removing **241 duplicate `(timestamp, city)` collisions**). Bundled data is `synthetic_physics_based` — metrics are NOT field-validated real-world accuracy. Optional `--use-smote` applies pure-NumPy minority interpolation strictly inside training folds.*

### Separate Visibility Regression Experiment (`ml/visibility_regression.py`)
Trains a separate `RandomForestRegressor` on `log1p(visibility_m)` without leakage and strictly tags outputs `is_measured_visibility = false` (`model_estimated_visibility_m`):
- Random split: `log R² = 0.9184`, `RMSE = 1240.7 m`, `MAE = 525.9 m`, `Median AE = 82.7 m`
- Chronological split: `RMSE = 1167.8 m`, `MAE = 474.8 m` *(synthetic data only)*

## 🔬 Experimental RL Departure Optimizer (`ml/rl_departure.py`)
Tabular **Q-Learning** optimizes departure timing (`Depart now`, `Wait 1h`, `Wait 2h`, `Wait 3h`) — supervised ML still handles fog classification. Trained on 4,000 simulated episodes and evaluated on 800 held-out simulated episodes (**never** tested on real travelers):

| Strategy | Avg Fog Exposure | Avg Wait (h) | High-Risk Dep. Rate | Severe Dep. Rate | Mean Reward |
|---|---:|---:|---:|---:|---:|
| Immediate Departure | 13.13 | 0.00 | 50.1% | 30.3% | -13.13 |
| **FogSense RL (Q-Learning, Experimental)** | **10.30** | **1.10** | **40.8%** | **18.6%** | **-12.11** |
| Lowest Risk (Wait Cap ≤3h) *(oracle lookahead)* | 9.17 | 1.14 | 37.5% | 15.5% | -11.05 |
| Lowest Risk (No Wait Limit, ≤6h) *(oracle lookahead)* | 6.46 | 2.23 | 24.9% | 3.6% | -10.14 |

## 🛡️ FogSense Sentinel, AI Copilot & Consent-Gated Alerts
- **FogSense Sentinel (`aws/sentinel_lambda.py`, `services/sentinel_service.py`):** EventBridge-scheduled Lambda (`rate(30 minutes)` in `infrastructure/template.yaml`) scanning monitored cities for active `HIGH`/`SEVERE` fog and rising forecast risk, with DynamoDB deduplication, SNS retries (`max_retries=2`), and explicit delivery status tracking.
- **10-Tool AI Copilot (`services/copilot_tools.py`):** Canonical tools `get_current_weather`, `predict_fog`, `get_hourly_forecast` (up to **+24h**), `compare_city_risks`, `analyze_route`, `get_historical_data` (+ `get_historical_weather` alias), `get_active_alerts`, `explain_prediction`, `get_model_performance`, and `get_recommended_departure_window` — grounded replies in English & हिंदी.
- **Emergency Contact Consent Gate (`services/alert_service.py`, `pages/10_Settings.py`):** Notifications to emergency contacts are **strictly blocked** unless explicit user consent is checked and timestamped.
- **Statistical Drift & Retraining Gate (`services/monitoring_service.py`):** Computes mean z-shift, **PSI**, and two-sample **KS statistic**; `check_retraining_eligibility()` blocks retraining on synthetic, demo, forecast, or unverified rows.

## 📊 Implementation Status Matrix

| Component | Status | Notes |
|---|---|---|
| Dataset Quality Pipeline & Versioning | **Fully Implemented** | Extended 19-column schema, dedup/outlier/geo/TZ checks, 4 separate streams |
| 6-Model ML Benchmarking & Auto-Selection | **Fully Implemented** | Anti-leakage verified; metrics are synthetic-data only |
| Multi-Horizon Forecasting (+24h) | **Fully Implemented** | `[0, 1, 3, 6, 12, 24]`h + observation error tracking helpers |
| Bilingual SHAP / Factor Explanations | **Fully Implemented** | `TreeExplainer` for tree models; perturbation fallback for `Logistic Regression` + pure Hindi narratives |
| Route Planner & Road-Segment Estimates | **Partially Implemented** | 5 named corridors + linear fallback; intermediate segments are interpolated city-level weather (not road sensors) |
| FogSense RL Departure Optimizer | **Experimental** | Tabular Q-Learning evaluated on simulated episodes only |
| AI Copilot (Tool-Calling) | **Demo-Only / Code-Complete** | Bedrock Converse API ready; runs grounded local fallback without AWS creds |
| FogSense Sentinel & SNS Alerts | **Demo-Only / Code-Complete** | EventBridge + Lambda + DynamoDB + SNS templates ready; unverified against live AWS locally |
| Drift Monitoring & Retraining Gate | **Fully Implemented** | PSI, KS-stat, mean z-shift, strict verified-only retraining gate |
| Live AWS Cloud Deployment | **Planned / Unverified Locally** | Requires user AWS credentials (`infrastructure/deploy.ps1` / `template.yaml`) |

---

## 🚀 Quick Start (Local)

```bash
# 1. Clone the repository
git clone https://github.com/iamgautamdutta/FogSense-AI.git
cd FogSense-AI

# 2. Create virtual environment & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 3. Copy environment template (never commit .env!)
cp .env.example .env

# 4. Run the Streamlit app
streamlit run app.py
```

### Run Automated Tests
```bash
pytest -v
```

### Deploy Serverless AWS Backend
```powershell
.\infrastructure\deploy.ps1 -StackName fogsense-ai -Region ap-south-1 -EnvironmentName prod -AlertEmail you@example.com
```

---

## 📁 Project Structure
```text
FogSense-AI/
├── app.py                     # Entry point, grouped st.navigation() & Overview dashboard
├── config.py                  # Settings, city metadata, risk thresholds
├── requirements.txt
├── .env.example
├── pages/                     # 10 feature pages (Overview + Route Planner, RL Optimizer, Fog Prediction, Live Weather, Risk Map, AI Assistant, Analytics, Alerts, Settings, About)
├── ml/                        # data_pipeline, dataset_builder, preprocessing, benchmark, train_model, explain, predict, visibility_regression, rl_departure
├── services/                  # weather, forecast (+24h), route_service (segments), history, alert (consent/retries), assistant (EN/HI), copilot_tools, monitoring (PSI/KS), sentinel, api_client
├── aws/                       # session, s3, dynamodb, bedrock, sns, sagemaker, cloudwatch, lambda_function, sentinel_lambda
├── ui/                        # theme (Dark/Light dual CSS), components, charts, assets
├── assets/                    # Optimized bespoke visual artwork
├── data/                      # sample_weather.csv, dataset_quality_report.json & data_card.md
├── models/                    # fog_model.joblib, metrics.json, model_benchmark.json, visibility_regression_report.json, rl_departure_report.json
├── infrastructure/            # SAM template.yaml, Dockerfile, IAM policy, SageMaker trainer, deploy scripts
├── docs/                      # architecture.md & deployment.md
└── tests/                     # 39 pytest unit, integration & smoke tests
```

---

## ⚠️ Safety Disclaimer
FogSense AI is a decision-support and hackathon demonstration platform. It does not guarantee that any road is safe for travel. Always verify official **IMD weather warnings** and local **traffic/expressway advisories** before departing.
