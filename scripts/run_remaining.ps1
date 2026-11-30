# Runs the long experiments in sequence, independent of any editor session.
# Re-running is safe: counts resume from per-cell-line checkpoints.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PHASEQC_TORCH_THREADS = "1"
$py = ".venv\Scripts\python.exe"
"started $(Get-Date -Format s)" | Out-File run_remaining.log -Encoding utf8
& $py -W ignore -m phaseqc counts --sources A172 A549 L929 --every 3 --workers 15 --out results/counts *> results_counts.log
"counts exit $LASTEXITCODE $(Get-Date -Format s)" | Out-File run_remaining.log -Append -Encoding utf8
& $py -W ignore -m phaseqc usability-eval --out results/usability *> results_usability.log
"usability exit $LASTEXITCODE $(Get-Date -Format s)" | Out-File run_remaining.log -Append -Encoding utf8
& $py -W ignore -m phaseqc calibrate --workers 15 *> results_calibrate.log
"calibrate exit $LASTEXITCODE $(Get-Date -Format s)" | Out-File run_remaining.log -Append -Encoding utf8
