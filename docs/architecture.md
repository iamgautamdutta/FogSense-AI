# FogSense AI — AWS Cloud Architecture

## High-Level Architecture Diagram

```mermaid
flowchart TD
    U[Commuter / Transport Authority / Judge] --> FE[Streamlit Frontend\nApp Runner / ECS Fargate / EC2]
    FE -->|HTTPS JSON| APIGW[Amazon API Gateway\nHTTP API v2]
    APIGW --> LAMBDA[AWS Lambda\naws/lambda_function.py]

    LAMBDA -->|Read/Fetch Model & Data| S3[(Amazon S3\nModels & Datasets)]
    LAMBDA -->|Optional Remote Inference| SM[Amazon SageMaker\nReal-Time Endpoint]
    LAMBDA -->|Converse API| BR[Amazon Bedrock\nAI Safety Assistant]
    LAMBDA -->|Put / Query| DDB[(Amazon DynamoDB\nPredictions · Alerts · Weather)]
    LAMBDA -->|HIGH / CRITICAL Alert| SNS[Amazon SNS\nEmail Notifications]
    LAMBDA -->|Structured Logs & Metrics| CW[Amazon CloudWatch\nLogs · Metrics · Alarms]

    FE -.->|Live Weather Feed| OM[Open-Meteo API\nNo API Key Required]
    CW -.->|Error Alarm| SNS
```

## Layer Separation
1. **Presentation Layer (`app.py`, `pages/`, `ui/`):** Dark-navy glassmorphism Streamlit interface providing dashboards, interactive maps, prediction controls, chat UI, and alerts.
2. **Service Layer (`services/`):** Weather fetching (with honest live vs demo labeling), alert deduplication, DynamoDB/local history abstraction, Bedrock/rule assistant routing, and optional API Gateway client.
3. **ML Pipeline (`ml/`):** Anti-leakage meteorological feature engineering, Random Forest training, stratified cross-validation, held-out evaluation, Joblib persistence, and local perturbation-based explanations.
4. **AWS Integration Layer (`aws/`):** Pure `boto3` wrappers for S3, DynamoDB, Bedrock, SNS, SageMaker, CloudWatch, and Lambda — zero hardcoded secrets.
5. **Infrastructure as Code (`infrastructure/`):** AWS SAM template (`template.yaml`), least-privilege IAM policy, App Runner/ECS `Dockerfile`, SageMaker Script Mode trainer, and deployment scripts.

## Key Engineering Decisions
- **Zero Target Leakage:** Measured visibility (`visibility_m`) is excluded from all ML features because fog severity labels are defined from visibility thresholds. Observed visibility is shown side-by-side and used independently for safety alerts.
- **Honest Demo Mode:** When AWS credentials or outbound weather APIs are unavailable, the UI clearly labels `DEMO MODE` / `Sample Data` rather than disguising simulated outputs as live AWS/weather results.
- **Alert Deduplication:** Alerts fingerprint `(city, severity, risk_level)` against a configurable cooldown window (default 60 min) to eliminate repeated spam notifications.
- **Least-Privilege Security:** No credentials are ever stored in source code. Deployed compute uses IAM roles scoped specifically to the FogSense S3 bucket, DynamoDB tables, SNS topic, and Bedrock foundation model invocation.
- **Hosting Strategy:** Streamlit requires a stateful Python WebSocket server, so it is deployed via Docker on **AWS App Runner**, **ECS Fargate**, or **EC2** — never as a static S3 website.
