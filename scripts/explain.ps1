param(
    [Parameter(Mandatory = $true)]
    [string]$ImagePath,
    [string]$OutputPath = "reports/figures/gradcam.png"
)

$projectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $projectRoot
$env:PYTHONPATH = "src"
python -m driver_behavior.explain_cli --image-path $ImagePath --output-path $OutputPath --paths-config configs/paths.yaml --train-config configs/train.yaml

