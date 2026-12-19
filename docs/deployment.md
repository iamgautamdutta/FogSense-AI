# FogSense AI — AWS Deployment Guide

> **Important:** Streamlit requires a persistent Python server (WebSockets). Do **not** deploy Streamlit as a static S3 website. Host it on **AWS App Runner**, **ECS Fargate**, or **EC2** using `infrastructure/Dockerfile`.

## Prerequisites
- AWS Account with IAM permissions to deploy CloudFormation/SAM stacks
- [AWS CLI v2](https://aws.amazon.com/cli/) configured (`aws configure`)
- [AWS SAM CLI](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html)
- Docker Desktop (for building the Streamlit container)
- Python 3.11+

## Step 1: Train the Local ML Model
```bash
python -m ml.train_model
```
This creates `models/fog_model.joblib`, `models/metrics.json`, and `data/sample_weather.csv`.

## Step 2: Deploy Serverless AWS Backend (S3, DynamoDB, SNS, Lambda, API Gateway, CloudWatch)

### Windows PowerShell
```powershell
.\infrastructure\deploy.ps1 -StackName fogsense-ai -Region ap-south-1 -EnvironmentName prod -AlertEmail you@example.com
```

### Linux / macOS
```bash
chmod +x infrastructure/deploy.sh
./infrastructure/deploy.sh fogsense-ai ap-south-1 prod you@example.com
```

If you provided `AlertEmail`, open your inbox and click **Confirm subscription** to activate Amazon SNS email alerts.

## Step 3: Enable Amazon Bedrock Model Access
1. Open the AWS Console → **Amazon Bedrock** → **Model access** (in `ap-south-1` or `us-east-1`).
2. Request access to your chosen model (default: `anthropic.claude-3-5-sonnet-20240620-v2:0`, or switch `BEDROCK_MODEL_ID` to an enabled Amazon Nova/Claude model).
3. Ensure the Lambda/compute IAM role includes `bedrock:InvokeModel`.

## Step 4: Deploy the Streamlit Frontend on AWS

### Option A: AWS App Runner (Fastest & Simplest)
1. Push container image to Amazon ECR:
   ```bash
   aws ecr create-repository --repository-name fogsense-ui --region ap-south-1
   docker build -f infrastructure/Dockerfile -t fogsense-ui .
   aws ecr get-login-password --region ap-south-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com
   docker tag fogsense-ui:latest <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/fogsense-ui:latest
   docker push <ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/fogsense-ui:latest
   ```
2. In **AWS App Runner**, create a service from that ECR image:
   - Port: `8501`
   - CPU/Memory: `1 vCPU / 2 GB`
   - Attach an Instance Role using `infrastructure/iam_policy.json` (scoped to your bucket/account).
   - Set environment variables from the SAM stack outputs:
     - `FOGSENSE_MODE=aws`
     - `AWS_REGION=ap-south-1`
     - `FOGSENSE_API_GATEWAY_URL=<ApiGatewayUrl>`
     - `S3_BUCKET_NAME=<ArtifactsBucketName>`
     - `DYNAMODB_PREDICTIONS_TABLE=<PredictionsTableName>`
     - `DYNAMODB_ALERTS_TABLE=<AlertsTableName>`
     - `SNS_TOPIC_ARN=<SnsTopicArn>`
     - `BEDROCK_MODEL_ID=<your-enabled-model-id>`

### Option B: EC2 (Budget Hackathon Instance)
Launch an Amazon Linux 2023 `t3.small` instance with an IAM Instance Profile (`infrastructure/iam_policy.json`), allow inbound port `8501` (or put behind ALB/HTTPS), clone the repo, copy `.env.example` to `.env`, and run:
```bash
docker build -f infrastructure/Dockerfile -t fogsense-ui .
docker run -d -p 8501:8501 --env-file .env --name fogsense fogsense-ui
```

## Step 5 (Optional): Train & Host on Amazon SageMaker
Use `infrastructure/sagemaker_train.py` with the SageMaker Python SDK `SKLearn` estimator, deploy a real-time endpoint, and set `SAGEMAKER_ENDPOINT_NAME`. The app automatically routes inference to SageMaker and falls back to the local Joblib model on error.

## Security Checklist
- Never commit `.env` or hardcode AWS keys.
- Use IAM Roles for App Runner/ECS/EC2/Lambda.
- Keep S3 public access blocked (`template.yaml` enforces this).
- Rotate any temporary keys used during local testing.
