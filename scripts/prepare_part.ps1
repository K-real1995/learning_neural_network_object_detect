# Full data + config prep for one part (synthetic demo or after manual annot.csv).
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("1", "2")]
    [string]$Part,
    [int]$ImageCount = 0,
    [int]$NumSteps = 8000,
    [int]$BatchSize = 8,
    [switch]$SkipSynthetic,
    [switch]$SkipPretrained
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$PartName = if ($Part -eq "1") { "single_object" } else { "multi_object" }
$PartDir = Join-Path $RepoRoot $PartName

if (-not $SkipSynthetic) {
    $args = @("-m", "scripts.synthetic_data", "--part", $Part, "--root", $PartDir)
    if ($ImageCount -gt 0) { $args += @("--count", $ImageCount) }
    & $Python @args
}

$labelMap = if ($Part -eq "2") { "cube_label_map.pbtxt" } else { "label_map.pbtxt" }
$numClasses = if ($Part -eq "2") { 2 } else { 1 }

& $Python -m scripts.bootstrap_base_config
& $Python -m scripts.write_pipeline_config --part-dir $PartDir --num-classes $numClasses --label-map $labelMap --num-steps $NumSteps --batch-size $BatchSize
& $Python -m scripts.validate_annot --part-dir $PartDir --label-map $labelMap
& $Python -m scripts.create_tfrecords --part-dir $PartDir --label-map $labelMap

if (-not $SkipPretrained) {
    & $Python -m scripts.download_pretrained --part-dir $PartDir
}

Write-Host "Prepared $PartDir"
