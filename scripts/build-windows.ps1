param(
    [Parameter(Mandatory=$true)][ValidateSet('x64','arm64')][string]$Architecture,
    [Parameter(Mandatory=$true)][string]$ModelDir,
    [Parameter(Mandatory=$true)][string]$OrtDir,
    [Parameter(Mandatory=$true)][string]$FfmpegDir,
    [switch]$CpuOnly
)
$ErrorActionPreference = 'Stop'
$target = if ($Architecture -eq 'arm64') { 'aarch64-pc-windows-msvc' } else { 'x86_64-pc-windows-msvc' }
# NSIS for both targets; MSI is optional on a verified x64 toolchain.
Push-Location (Join-Path $PSScriptRoot '..')
try {
    & (Join-Path $PSScriptRoot 'stage-assets.ps1') -Architecture $Architecture -ModelDir $ModelDir -OrtDir $OrtDir -FfmpegDir $FfmpegDir -CpuOnly:$CpuOnly
    & rustup target add $target
    if ($LASTEXITCODE -ne 0) { throw 'Rust target setup failed' }
    & npm.cmd ci
    if ($LASTEXITCODE -ne 0) { throw 'npm ci failed' }
    & cargo test --locked --target $target --no-default-features --manifest-path src-tauri/Cargo.toml
    if ($LASTEXITCODE -ne 0) { throw 'Rust tests failed' }
    & cargo tauri build --target $target --bundles nsis
    if ($LASTEXITCODE -ne 0) { throw 'Tauri installer build failed' }
    $dir = Join-Path 'src-tauri/target' "$target/release/bundle/nsis"
    $list = @(Get-ChildItem -LiteralPath $dir -Filter '*.exe' -File)
    if (!$list) { throw 'Installer not found' }
    foreach ($file in $list) {
        $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        Set-Content -Encoding ascii -LiteralPath ($file.FullName+'.sha256') -Value "$hash  $($file.Name)"
        Write-Host $file.FullName
    }
} finally { Pop-Location }
