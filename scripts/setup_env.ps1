# Setup TensorFlow Object Detection API on Windows (run from repo root).
param(
    [string]$ModelsDir = "",
    [switch]$SkipClone
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $ModelsDir) {
    $ModelsDir = Join-Path (Split-Path -Parent $RepoRoot) "tensorflow_models"
}

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating venv..."
    python -m venv (Join-Path $RepoRoot ".venv")
}

& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt")

if (-not $SkipClone -and -not (Test-Path (Join-Path $ModelsDir "research\object_detection"))) {
    Write-Host "Cloning tensorflow/models to $ModelsDir ..."
    git clone --depth 1 https://github.com/tensorflow/models.git $ModelsDir
}

$Research = Join-Path $ModelsDir "research"
$ProtosDir = Join-Path $Research "object_detection\protos"
$ProtocBin = Join-Path $RepoRoot "tools\protoc\bin\protoc.exe"
if (-not (Test-Path $ProtocBin)) {
    $ProtocZip = Join-Path $RepoRoot "tools\protoc.zip"
    New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "tools\protoc") | Out-Null
    Invoke-WebRequest -Uri "https://github.com/protocolbuffers/protobuf/releases/download/v3.20.3/protoc-3.20.3-win64.zip" -OutFile $ProtocZip -UseBasicParsing
    Expand-Archive -Path $ProtocZip -DestinationPath (Join-Path $RepoRoot "tools\protoc") -Force
}
Push-Location $Research
& $ProtocBin object_detection/protos/*.proto --python_out=.
Pop-Location

& $VenvPython -m pip install -e (Join-Path $Research "slim") -q
& $VenvPython -m pip install "git+https://github.com/philferriere/cocoapi.git#subdirectory=PythonAPI" --no-build-isolation -q
Set-Location $RepoRoot
& $VenvPython -m scripts.patch_tf_slim

Push-Location $Research
Copy-Item (Join-Path $Research "object_detection\packages\tf2\setup.py") . -Force
& $VenvPython -m pip install . --no-build-isolation -q 2>$null
Pop-Location

$Stub = Join-Path $RepoRoot "scripts\official_stub"
$env:TF_MODELS_DIR = $ModelsDir
$env:PYTHONPATH = "$Stub;$Research;$Research\slim"
Write-Host "TF_MODELS_DIR=$ModelsDir"
Write-Host "PYTHONPATH=$env:PYTHONPATH"
Write-Host "Run: .\.venv\Scripts\python.exe -c `"import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))`""
