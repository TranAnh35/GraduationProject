# Canonical local task runner. Replaces the Python-path / env-var / ';' rules
# that used to live in AGENTS.md prose.
#   .\task.ps1                  -> fast: static gates + the 4 CPU-only test files (~5 s)
#   .\task.ps1 -Suite all       -> verify + every unit test + static gates
#   .\task.ps1 -Suite audit     -> static gates only
param(
    [ValidateSet('fast', 'all', 'verify', 'unit', 'audit')]
    [string]$Suite = 'fast',
    [string]$Python = 'C:\Users\tranl\miniconda3\envs\ndt\python.exe'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'

if (-not (Test-Path $Python)) {
    throw "Python not found: $Python"
}

$code = 0

# 1. Static gates: docs, links, doc budget, import layers, ruff (F821/F811).
if ($Suite -in @('fast', 'all', 'audit')) {
    & $Python ..\audit\lint_doc_links.py --repo-root ..
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
    & $Python ..\audit\lint_doc_budget.py
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
    & $Python ..\audit\lint_import_boundaries.py --root ..
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
    & $Python -m ruff check --no-cache . ..\tests ..\audit ..\knowledge
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}

# 2. Pipeline verify (structural, no data).
if ($Suite -in @('fast', 'all', 'verify')) {
    & $Python .\run_pipeline.py verify
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}

# 3. Fast test subset: no TDMS, no torch training, no GPU.
if ($Suite -eq 'fast') {
    foreach ($pattern in @(
        'test_context_audit.py',
        'test_import_boundaries.py',
        'test_proof_contracts.py',
        'test_metric_differential.py'
    )) {
        & $Python -m unittest discover -s ..\tests -p $pattern
        if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
    }
}

# 4. Full unit suite.
if ($Suite -in @('all', 'unit')) {
    & $Python -m unittest discover -s ..\tests -p 'test_*.py'
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}

exit $code
