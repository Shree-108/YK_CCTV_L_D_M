<#
.SYNOPSIS
  Start the database-free litter analysis service (backend/service/app.py). No database, no frontend.

.DESCRIPTION
  Needs: Python 3.10+, `pip install -r requirements-service.txt`, the model at models\litter_yolo\v3_store_cctv\best.pt
  (or LDM_MODEL_PATH), and AWS credentials from the standard chain (environment / .env, AWS profile or IAM role).
  Optional environment: LDM_S3_BUCKET (default yk-litter-detection-data), AWS_REGION (default ap-south-1),
  LDM_S3_PREFIX (root folder in the bucket, default empty), LDM_STORE_CONFIG, LDM_MAX_UPLOAD_MB.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File deploy\start-service.ps1 -Port 8100
#>
param([int]$Port = 8100, [string]$BindHost = '127.0.0.1', [string]$Python = '')
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not $Python) {
  $venv = Join-Path $Root '.venv\Scripts\python.exe'
  $Python = if (Test-Path $venv) { $venv } else { (Get-Command python).Source }
}
$env:PYTHONUNBUFFERED = '1'
& $Python -m uvicorn backend.service.app:app --host $BindHost --port $Port
