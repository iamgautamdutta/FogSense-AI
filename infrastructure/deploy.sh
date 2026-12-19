#!/usr/bin/env bash
set -euo pipefail

STACK_NAME="${1:-fogsense-ai}"
REGION="${2:-ap-south-1}"
ENV_NAME="${3:-prod}"
ALERT_EMAIL="${4:-}"

echo "1/3 Building SAM backend..."
sam build --template-file infrastructure/template.yaml

echo "2/3 Deploying stack ${STACK_NAME} to ${REGION}..."
PARAMS="EnvironmentName=${ENV_NAME}"
if [[ -n "${ALERT_EMAIL}" ]]; then
  PARAMS="${PARAMS} AlertEmail=${ALERT_EMAIL}"
fi

sam deploy \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --capabilities CAPABILITY_IAM \
  --resolve-s3 \
  --no-confirm-changeset \
  --parameter-overrides ${PARAMS}

echo "3/3 Uploading model & dataset to S3..."
BUCKET=$(aws cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs[?OutputKey=='ArtifactsBucketName'].OutputValue" \
  --output text)

aws s3 cp models/fog_model.joblib "s3://${BUCKET}/models/fog_model.joblib" --region "${REGION}"
aws s3 cp data/sample_weather.csv "s3://${BUCKET}/data/sample_weather.csv" --region "${REGION}"

echo "Done! Stack outputs:"
aws cloudformation describe-stacks \
  --stack-name "${STACK_NAME}" \
  --region "${REGION}" \
  --query "Stacks[0].Outputs" \
  --output table
