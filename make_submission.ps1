# Run from the project folder (C:\dlc_a1):  powershell -ExecutionPolicy Bypass -File .\make_submission.ps1
$ErrorActionPreference = "Stop"
$name = "DLC_A1_Alikhan"

# 1) fill hardware facts into README.md (only replaces the @@...@@ markers; safe to run twice)
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
$osi = Get-CimInstance Win32_OperatingSystem
$os  = "$($osi.Caption.Trim()) (build $($osi.BuildNumber))"
$readme = Get-Content README.md -Raw -Encoding UTF8
$readme = $readme.Replace("@@CPU@@", $cpu).Replace("@@RAM@@", "$ram GB").Replace("@@OS@@", $os)
Set-Content README.md $readme -Encoding UTF8
Write-Host "README: CPU=$cpu | RAM=$ram GB | OS=$os"

# 2) export the git history
git log --oneline | Out-File git_log.txt -Encoding utf8

# 3) stage what goes into the archive (no data, no .venv, no .git)
$items = @("DLC_A1_pipeline.ipynb","README.md","requirements.txt","requirements-lock.txt","git_log.txt",
           "src","tests","report","outputs\tables","outputs\figures","outputs\split_manifest.npz")
$missing = $items | Where-Object { -not (Test-Path $_) }
if ($missing) { Write-Host "WARNING, not found (skipped): $($missing -join ', ')" -ForegroundColor Yellow }
$items = $items | Where-Object { Test-Path $_ }
$stage = Join-Path $env:TEMP "dlc_stage"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Path (Join-Path $stage $name) | Out-Null
foreach ($i in $items) {
    $dest = Join-Path (Join-Path $stage $name) $i
    New-Item -ItemType Directory -Path (Split-Path $dest -Parent) -Force | Out-Null
    Copy-Item $i $dest -Recurse -Force
}

# 4) make the zip
$zip = "$name.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path (Join-Path $stage $name) "*") -DestinationPath $zip
$mb = [math]::Round((Get-Item $zip).Length / 1MB, 1)
Write-Host "Created $zip ($mb MB)" -ForegroundColor Green
if (-not (Get-ChildItem report -Filter *.pdf -ErrorAction SilentlyContinue)) {
    Write-Host "NOTE: no PDF found in report\ . Save the report PDF there and run this script again." -ForegroundColor Yellow
}
