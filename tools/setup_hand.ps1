# Prepare the Windows-only MediaPipe + CAD simulation environment.
# Installs inside this repository; no PATH, registry or system Python changes.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$Root = Split-Path -Parent $PSScriptRoot
$ToolDir = Join-Path $PSScriptRoot '.tools'
$Pixi = Join-Path $ToolDir 'pixi.exe'
$Model = Join-Path $Root 'hand_landmarker.task'
$Manifest = Join-Path $Root 'simulation\hand\pixi.toml'

function Get-VerifiedFile {
    param([string]$Url, [string]$Destination, [string]$Sha256)
    if (Test-Path -LiteralPath $Destination) {
        if ((Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -ne $Sha256) {
            throw "Checksum mismatch; existing file was not replaced: $Destination"
        }
        return
    }
    $Temporary = [System.IO.Path]::GetTempFileName()
    try {
        & curl.exe --fail --location --output $Temporary $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
        if ((Get-FileHash -LiteralPath $Temporary -Algorithm SHA256).Hash -ne $Sha256) {
            throw "Downloaded file checksum mismatch: $Url"
        }
        Move-Item -LiteralPath $Temporary -Destination $Destination
    } finally {
        if (Test-Path -LiteralPath $Temporary) { Remove-Item -LiteralPath $Temporary }
    }
}

New-Item -ItemType Directory -Path $ToolDir -Force | Out-Null
if (-not (Test-Path -LiteralPath $Pixi)) {
    $Zip = Join-Path $ToolDir 'pixi.zip'
    Get-VerifiedFile `
        'https://github.com/prefix-dev/pixi/releases/download/v0.84.2/pixi-x86_64-pc-windows-msvc.zip' `
        $Zip 'aa4f02efac31566176d639007e65a36740aa7b56c22673c44ecfd2611e7a6b2c'
    Expand-Archive -LiteralPath $Zip -DestinationPath $ToolDir -Force
    Remove-Item -LiteralPath $Zip
}
Get-VerifiedFile `
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' `
    $Model 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'

& $Pixi install --locked --manifest-path $Manifest
if ($LASTEXITCODE -ne 0) { throw 'Hand simulation dependency installation failed.' }
Write-Host 'Ready. From the repository root:'
Write-Host '.\tools\.tools\pixi.exe run --manifest-path simulation/hand/pixi.toml track'
Write-Host '.\tools\.tools\pixi.exe run --manifest-path simulation/hand/pixi.toml teleop'
