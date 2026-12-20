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
![Tests](https://img.shields.io/badge/pytest-25%20passing-22C55E)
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
Run `python -m ml.benchmark` to fairly compare **6 candidate models** on identical stratified splits, 5-fold CV, and chronological temporal validation (measured visibility strictly excluded via `assert_no_leakage`):

| Rank | Model | Safety Score | Macro F1 | Accuracy | HIGH/SEVERE Recall | Dangerous FNR | 5-Fold CV F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | **SVM (RBF)** *(Selected)* | **0.7558** | 0.7136 | 0.7925 | **0.7568** | 0.0618 | 0.7074 |
| 2 | Logistic Regression | 0.7535 | **0.7194** | **0.7983** | 0.7489 | 0.0618 | **0.7212** |
| 3 | Random Forest | 0.7468 | 0.6857 | 0.7967 | 0.7413 | 0.0522 | 0.7176 |
| 4 | XGBoost | 0.7354 | 0.6710 | **0.7983** | 0.7337 | **0.0426** | 0.6883 |
| 5 | Gradient Boosting | 0.7297 | 0.6662 | 0.7950 | 0.7183 | 0.0481 | 0.7024 |
| 6 | Decision Tree | 0.6709 | 0.6747 | 0.7625 | 0.7169 | 0.0687 | 0.6726 |

*Selection prioritizes safety-critical recall & Macro F1 over raw accuracy. Bundled dataset (`data/sample_weather.csv`, 6,000 rows) is physics-informed synthetic data — metrics are NOT field-validated real-world accuracy.*

## 🛡️ FogSense Sentinel & 10-Tool AI Copilot
- **FogSense Sentinel (`aws/sentinel_lambda.py`, `services/sentinel_service.py`):** EventBridge-scheduled Lambda (`rate(30 minutes)` in `infrastructure/template.yaml`) scanning monitored cities for both active `HIGH`/`SEVERE` fog and **rising 6-hour risk transitions**, with DynamoDB deduplication and Amazon SNS confirmation.
- **10-Tool AI Copilot (`services/copilot_tools.py`):** Executes `get_current_weather`, `predict_fog`, `get_hourly_forecast`, `compare_city_risks`, `analyze_route`, `get_historical_data`, `get_active_alerts`, `explain_prediction`, `get_model_performance`, and `get_recommended_departure_window` — displaying executed tool badges on every reply (English & हिंदी).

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
├── pages/                     # 8 feature pages (Route Planner, Fog Prediction, Live Weather, Risk Map, AI Assistant, Analytics, Alerts, About)
├── ml/                        # dataset_builder, preprocessing, train_model, evaluate, predict
├── services/                  # weather, route_service, history, alert (dedup), assistant (EN/HI), api_client
├── aws/                       # session, s3, dynamodb, bedrock, sns, sagemaker, cloudwatch, lambda_function
├── ui/                        # theme (Dark/Light dual CSS), components, charts, assets
├── assets/                    # Optimized bespoke visual artwork
├── data/                      # sample_weather.csv & data_card.md
├── models/                    # fog_model.joblib & metrics.json
├── infrastructure/            # SAM template.yaml, Dockerfile, IAM policy, SageMaker trainer, deploy scripts
├── docs/                      # architecture.md & deployment.md
└── tests/                     # 19 pytest unit & smoke tests
```

---

## ⚠️ Safety Disclaimer
FogSense AI is a decision-support and hackathon demonstration platform. It does not guarantee that any road is safe for travel. Always verify official **IMD weather warnings** and local **traffic/expressway advisories** before departing.
