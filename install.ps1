# Zero-Toolchain One-Line Installer for bitnet-tryte (Windows x86_64 & ARM64)
# Usage: irm https://raw.githubusercontent.com/Blobicue/bitnet-tryte/main/install.ps1 | iex
$ErrorActionPreference = "Stop"

$arch = if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq [System.Runtime.InteropServices.Architecture]::Arm64) {
    "aarch64"
} else {
    "x86_64"
}

Write-Host "=== bitnet-tryte Windows Installer ($arch) ===" -ForegroundColor Cyan
$rel = Invoke-RestMethod -Uri "https://api.github.com/repos/Blobicue/bitnet-tryte/releases/latest" -Headers @{ "User-Agent" = "bitnet-tryte-installer" }
$tag = $rel.tag_name
$assetName = "bitnet-tryte-$tag-windows-$arch.zip"
$asset = $rel.assets | Where-Object { $_.name -eq $assetName } | Select-Object -First 1
if (-not $asset) {
    throw "Release asset '$assetName' not found in $tag."
}

$installDir = Join-Path $env:LOCALAPPDATA "bitnet-tryte\bin"
New-Item -ItemType Directory -Force -Path $installDir | Out-Null
$tmpZip = Join-Path $env:TEMP $assetName
Write-Host "Downloading $assetName ($tag)..." -ForegroundColor Gray
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $tmpZip -UseBasicParsing

$tmpExtract = Join-Path $env:TEMP ("bitnet-tryte-extract-" + [Guid]::NewGuid().ToString("N"))
Expand-Archive -Path $tmpZip -DestinationPath $tmpExtract -Force
$exe = Get-ChildItem -Path $tmpExtract -Filter "bitnet-tryte.exe" -Recurse | Select-Object -First 1
if (-not $exe) { throw "bitnet-tryte.exe not found inside archive" }
Copy-Item $exe.FullName (Join-Path $installDir "bitnet-tryte.exe") -Force
Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue
Remove-Item $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -notlike "*$installDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$userPath;$installDir", "User")
    $env:Path = "$env:Path;$installDir"
    Write-Host "Added $installDir to user PATH." -ForegroundColor Green
}

Write-Host "`nInstalled bitnet-tryte $tag -> $installDir\bitnet-tryte.exe`n" -ForegroundColor Green
& (Join-Path $installDir "bitnet-tryte.exe") doctor
