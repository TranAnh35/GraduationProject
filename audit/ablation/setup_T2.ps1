# Build the three ablation conditions with physical isolation.
# Why each rule exists: preregistration_T2.json -> "amendments" (A1-A3).
#
#   pwsh -File setup_T2.ps1 [-Base 1dcb3f6] [-Seed 20261209] [-Clean]
#
# Each replica is an exported snapshot of commit -Base (`git archive`, so no .git, no SHAs
# and no branch names exist inside the replica to leak to an agent or a judge) plus one
# change set that differs from the other conditions ONLY in narrative `*.md` text.
# `context_audit/` is removed from every replica so no replicate can read the scoring
# instrument. The condition assigned to each replica is shuffled with -Seed and recorded in
# seal.json, which the judge never sees.
param(
    [string]$Base = '1dcb3f6',
    [int]$Seed = 20261209,
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

# ablation/ -> context_audit/ -> src/ -> repo
$here = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $here '..\..\..\..\..')).Path
$wtRoot = Join-Path $repo '.kilo\worktrees'
$stage = Join-Path $repo '.kilo\_abil'
$cc = 'src'

if (-not (Test-Path (Join-Path $repo '.git'))) { throw "not a git repo: $repo" }
New-Item -ItemType Directory -Force -Path $wtRoot, $stage | Out-Null

$tar = Join-Path $stage 'base.tar'
& git -C $repo archive -o $tar $Base
if ($LASTEXITCODE -ne 0) { throw "git archive failed" }
$tarSha = (Get-FileHash $tar -Algorithm SHA256).Hash.ToLower()

$conditions = @{
    'A' = @()                                       # full narrative text
    'B' = @("$cc/writing/specs")                    # domain-only: specs removed
    'C' = @()                                       # minimal: no narrative *.md at all
}
$plan = [System.Collections.Generic.List[string]]::new()
foreach ($c in @('A', 'A', 'A', 'B', 'B', 'B', 'C', 'C', 'C')) { $plan.Add($c) }
$rng = [System.Random]::new($Seed)
for ($i = $plan.Count - 1; $i -gt 0; $i--) {
    $j = $rng.Next($i + 1)
    $tmp = $plan[$i]; $plan[$i] = $plan[$j]; $plan[$j] = $tmp
}

$seal = [ordered]@{
    base = $Base; base_tar_sha256 = $tarSha; seed = $Seed
    created_at = (Get-Date).ToString('o'); runs = [ordered]@{}
}

for ($n = 1; $n -le 9; $n++) {
    $run = 'run3-{0:d2}' -f $n
    $cond = $plan[$n - 1]
    $wt = Join-Path $wtRoot $run

    if (Test-Path $wt) {
        if (-not $Clean) { throw "replica already exists: $wt (use -Clean)" }
        Remove-Item -Recurse -Force $wt
    }
    New-Item -ItemType Directory -Force -Path $wt | Out-Null
    & tar -xf $tar -C $wt
    if ($LASTEXITCODE -ne 0) { throw "extract failed for $run" }

    # 1. Identical removals in every condition: evaluation metadata, plus `.agents/` (class O
    #    work artifacts in inventory.json - prior agent team notes, ~2.6 MB of narrative that
    #    is not project instruction text and would otherwise dominate the B-vs-C delta).
    foreach ($rel in @("$cc/context_audit", "$cc/.agents")) {
        $target = Join-Path $wt $rel
        if (Test-Path $target) { Remove-Item -Recurse -Force $target }
    }

    # 2. Condition-specific narrative removals.
    foreach ($rel in $conditions[$cond]) {
        $target = Join-Path $wt $rel
        if (Test-Path $target) { Remove-Item -Recurse -Force $target }
    }
    if ($cond -eq 'C') {
        $md = Get-ChildItem -Path (Join-Path $wt $cc) -Recurse -File -Filter '*.md' -Force
        foreach ($f in $md) { Remove-Item -Force $f.FullName }
    }

    # 3. Identical instruction file for every condition.
    Copy-Item (Join-Path $here 'CONDITION.md') (Join-Path $wt 'ABLATION_CONDITION.md') -Force

    $nText = Get-ChildItem -Path (Join-Path $wt $cc) -Recurse -File -Filter '*.md' -Force | Measure-Object Length -Sum
    $nAll = Get-ChildItem -Path (Join-Path $wt $cc) -Recurse -File -Force | Measure-Object Length -Sum
    $seal.runs[$run] = [ordered]@{
        condition   = $cond
        md_files    = $nText.Count
        md_bytes    = [int]$nText.Sum
        total_files = $nAll.Count
        total_bytes = [int]$nAll.Sum
    }
    Write-Host ("{0} cond={1} md={2} files/{3} bytes  cc_all={4} files/{5} bytes" -f `
            $run, $cond, $nText.Count, $nText.Sum, $nAll.Count, $nAll.Sum)
}

($seal | ConvertTo-Json -Depth 6) | Set-Content -Path (Join-Path $here 'seal.json') -Encoding utf8
Write-Host "seal.json written (condition order shuffled with seed $Seed; base tar sha256 $($tarSha.Substring(0,12)))"
