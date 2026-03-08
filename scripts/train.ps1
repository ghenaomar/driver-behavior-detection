$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $projectRoot
$env:PYTHONPATH = "src"
python -m driver_behavior.train --paths-config configs/paths.yaml --train-config configs/train.yaml
