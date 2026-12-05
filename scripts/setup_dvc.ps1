$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
function Run-Native {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed ($LASTEXITCODE)" }
}
$Python = if ($env:PYTHON) { $env:PYTHON } else { 'python' }
Run-Native $Python @('scripts/03_check_leakage_and_stats.py','--audit-only')
Run-Native $Python @('scripts/preflight_dvc.py')
if (-not (Test-Path .git)) { Run-Native 'git' @('init','-b','main') }
if (-not (Test-Path .dvc/config)) {
    if (Test-Path .dvc/README.md) { Remove-Item .dvc/README.md }
    if (Test-Path .dvc) {
        if (@(Get-ChildItem .dvc -Force).Count -ne 0) { throw 'Unexpected pre-existing .dvc directory' }
        Remove-Item .dvc
    }
    Run-Native 'dvc' @('init')
}
foreach ($Name in @('train_seed','val','test','pool','gt_labels','metadata')) {
    Run-Native 'dvc' @('add',"dataset/$Name")
}
Run-Native 'dvc' @('status')
Write-Host 'Local cache and independent DVC pointers ready. Commit code/pointers, not dataset contents.'
