param(
    [Parameter(Mandatory = $true)]
    [string]$ImagePath
)

$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $projectRoot
$env:PYTHONPATH = "src"
python -m driver_behavior.predict --image-path $ImagePath --paths-config configs/paths.yaml --train-config configs/train.yaml
