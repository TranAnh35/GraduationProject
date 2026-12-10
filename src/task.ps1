# Canonical local task runner. Replaces the Python-path / env-var / ';' rules
# that used to live in AGENTS.md prose. Use: .\task.ps1 [-Suite all|verify|unit|audit]
param(
    [ValidateSet('all', 'verify', 'unit', 'audit')]
    [string]$Suite = 'all',
    [string]$Python = 'C:\Users\tranl\miniconda3\envs\ndt\python.exe'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'

if (-not (Test-Path $Python)) {
    throw "Python not found: $Python"
}

$code = 0
if ($Suite -in @('all', 'verify')) {
    & $Python .\run_pipeline.py verify
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}
if ($Suite -in @('all', 'unit')) {
    & $Python -m unittest discover -s ..\tests -p 'test_*.py'
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}
if ($Suite -eq 'audit') {
    & $Python ..\audit\lint_doc_links.py --repo-root ..
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
    & $Python ..\audit\lint_doc_budget.py
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}
exit $code
