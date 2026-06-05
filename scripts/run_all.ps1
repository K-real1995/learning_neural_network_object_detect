# Full pipeline for both parts (from repo root, after setup_env.ps1).
param(
    [int]$Part1Steps = 2000,
    [int]$Part2Steps = 3000,
    [int]$BatchSize = 4
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ModelsDir = if ($env:TF_MODELS_DIR) { $env:TF_MODELS_DIR } else { Join-Path (Split-Path -Parent $RepoRoot) "tensorflow_models" }
$Stub = Join-Path $RepoRoot "scripts\official_stub"
$env:TF_MODELS_DIR = $ModelsDir
$env:PYTHONPATH = "$Stub;$ModelsDir\research;$ModelsDir\research\slim"
Set-Location $RepoRoot

.\scripts\prepare_part.ps1 -Part 1 -NumSteps $Part1Steps -BatchSize $BatchSize
python -m scripts.train --part-dir single_object --num-steps $Part1Steps
python -m scripts.run_inference --part-dir single_object --max-images 5

.\scripts\prepare_part.ps1 -Part 2 -NumSteps $Part2Steps -BatchSize $BatchSize
python -m scripts.train --part-dir multi_object --num-steps $Part2Steps
python -m scripts.run_inference --part-dir multi_object --label-map cube_label_map.pbtxt --max-images 5

Write-Host "Done. See single_object/outputs and multi_object/outputs"
