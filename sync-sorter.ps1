# Copies a snapshot of the live sorter (on the USB library) into this repo and prints what changed.
# Only the files listed here are copied: never fingerprints, models, CSV, JSON or TXT (private data), except requirements.txt.
param([string]$Src = (Join-Path $env:USERPROFILE 'Music\USB\_Niet-muziek\_sorteer-tool'))
$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$copy = @(
  @('sorteer.py', 'sorter'), @('energie_features.py', 'sorter'), @('sorteer-oud.py', 'sorter'), @('drops.py', 'sorter'), @('appdata.py', 'sorter'), @('vergelijk.py', 'sorter'),
  @('requirements.txt', 'sorter'), @('setup-wsl.sh', 'sorter'), @('wsl-run.sh', 'sorter'), @('setup-wsl.bat', 'sorter'), @('run-maak.bat', 'sorter'), @('run-analyse.bat', 'sorter'),
  @('portfolio\maak_figuren.py', 'sorter\portfolio'), @('portfolio\batch_effect.py', 'sorter\portfolio'), @('portfolio\energie_test.py', 'sorter\portfolio'),
  @('portfolio\drops_test.py', 'sorter\portfolio'), @('portfolio\oof_test.py', 'sorter\portfolio'), @('portfolio\vergelijk_test.py', 'sorter\portfolio'), @('portfolio\clean_test.py', 'sorter\portfolio'), @('portfolio\undo_test.py', 'sorter\portfolio'), @('portfolio\model_check.py', 'sorter\portfolio'), @('portfolio\testset_energy.py', 'sorter\portfolio'), @('portfolio\energy_study.py', 'sorter\portfolio'), @('portfolio\fingerprint_check.py', 'sorter\portfolio'), @('portfolio\kaart_coords.py', 'sorter\portfolio'), @('portfolio\maak_kaart_labels.py', 'sorter\portfolio')
  # never portfolio\*.npz: kaart_coords.npz holds real track paths
)
$copy += Get-ChildItem (Join-Path $Src 'portfolio\*.png') | ForEach-Object { , @("portfolio\$($_.Name)", 'docs\img') }
$copy += Get-ChildItem (Join-Path $Src 'portfolio\figures\*.png') -ErrorAction SilentlyContinue | ForEach-Object { , @("portfolio\figures\$($_.Name)", 'docs\img\model-check') }
# never model_check.json / model_check_cache.npz: track paths and fingerprints
$changed = 0
foreach ($c in $copy) {
  $from = Join-Path $Src $c[0]; $dir = Join-Path $repo $c[1]; $to = Join-Path $dir (Split-Path $c[0] -Leaf)
  if (-not (Test-Path $from)) { Write-Warning "missing: $($c[0])"; continue }
  New-Item -ItemType Directory -Force $dir | Out-Null
  $old = if (Test-Path $to) { (Get-FileHash $to).Hash } else { $null }
  if ($old -ne (Get-FileHash $from).Hash) {
    Copy-Item $from $to
    Write-Host ($(if ($old) { 'updated ' } else { 'new     ' }) + "$($c[1])\$(Split-Path $c[0] -Leaf)")
    $changed++
  }
}
Write-Host "$changed file(s) changed."
