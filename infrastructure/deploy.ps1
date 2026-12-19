# FogSense AI — AWS SAM Deployment Helper (Windows PowerShell)
param(
    [string]$StackName = "fogsense-ai",
    [string]$Region = "ap-south-1",
    [string]$EnvironmentName = "prod",
    [string]$AlertEmail = ""
)

$ErrorActionPreference = "Stop"

Write-Host "1/3 Building SAM backend package..." -ForegroundColor Cyan
sam build --template-file infrastructure/template.yaml

Write-Host "2/3 Deploying CloudFormation stack '$StackName' to '$Region'..." -ForegroundColor Cyan
$params = "EnvironmentName=$EnvironmentName"
if ($AlertEmail -ne "") {
    $params = "$params AlertEmail=$AlertEmail"
}
sam deploy `
    --stack-name $StackName `
    --region $Region `
    --capabilities CAPABILITY_IAM `
    --resolve-s3 `
    --no-confirm-changeset `
    --parameter-overrides $params

Write-Host "3/3 Uploading trained ML model and dataset to S3..." -ForegroundColor Cyan
$bucket = aws cloudformation describe-stacks `
    --stack-name $StackName `
    --region $Region `
    --query "Stacks[0].Outputs[?OutputKey=='ArtifactsBucketName'].OutputValue" `
    --output text

aws s3 cp models/fog_model.joblib "s3://$bucket/models/fog_model.joblib" --region $Region
aws s3 cp data/sample_weather.csv "s3://$bucket/data/sample_weather.csv" --region $Region

Write-Host "Deployment complete! Copy stack outputs into .env or App Runner env vars." -ForegroundColor Green
aws cloudformation describe-stacks `
    --stack-name $StackName `
    --region $Region `
    --query "Stacks[0].Outputs" `
    --output table
