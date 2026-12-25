param(
    [Parameter(Mandatory=$true)][ValidateSet("x64","arm64")][string]$Architecture,
    [Parameter(Mandatory=$true)][string]$ModelDir,
    [Parameter(Mandatory=$true)][string]$OrtDir,
    [Parameter(Mandatory=$true)][string]$FfmpegDir,
    [switch]$CpuOnly
)
$ErrorActionPreference = 'Stop'
$dest = Join-Path $PSScriptRoot '../src-tauri/resources'
$machine = if ($Architecture -eq 'arm64') { 0xaa64 } else { 0x8664 }
function Assert-PeMachine([string]$File) {
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($File))
    try {
        if ($reader.ReadUInt16() -ne 0x5a4d) { throw "Not a PE file: $File" }
        $reader.BaseStream.Position = 0x3c
        $reader.BaseStream.Position = $reader.ReadUInt32()
        if ($reader.ReadUInt32() -ne 0x4550 -or $reader.ReadUInt16() -ne $machine) {
            throw "Wrong Windows architecture: $File ($Architecture required)"
        }
    } finally { $reader.Dispose() }
}
$assets = @{}
foreach ($line in Get-Content (Join-Path $PSScriptRoot 'models.sha256')) {
    if ($line -notmatch '^([a-f0-9]{64})  ([A-Za-z0-9_.-]+\.onnx)$') { throw "Invalid model manifest" }
    $hash = $Matches[1]
    $name = $Matches[2]
    $file = Join-Path $ModelDir $name
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $hash) {
        throw "Model SHA-256 mismatch: $file"
    }
    $assets["models/$name"] = $file
}
# Optional FaceFusionMac parity models. They are staged when supplied, but are
# not required for the core face-swap build.
foreach ($name in @('gfpgan_1.4.onnx','RealESRGANx2.onnx','MODNet.onnx','RMBG14.onnx','DeOldify.onnx','Wav2Lip.onnx')) {
    $file = Join-Path $ModelDir $name
    if (Test-Path -LiteralPath $file -PathType Leaf) { $assets["models/$name"] = $file }
}
$lp = Join-Path $ModelDir 'LivePortrait'
if (Test-Path -LiteralPath $lp -PathType Container) {
    foreach ($file in Get-ChildItem -LiteralPath $lp -Filter '*.onnx' -File) {
        $assets["models/LivePortrait/$($file.Name)"] = $file.FullName
    }
}
$dlls = @('onnxruntime.dll')
if (!$CpuOnly) { $dlls += 'DirectML.dll' }
foreach ($optional in @('onnxruntime_providers_shared.dll','dxcompiler.dll','dxil.dll','vcruntime140.dll','vcruntime140_1.dll','msvcp140.dll')) {
    if (Test-Path -LiteralPath (Join-Path $OrtDir $optional) -PathType Leaf) { $dlls += $optional }
}
foreach ($dll in $dlls) {
    $file = Join-Path $OrtDir $dll
    Assert-PeMachine $file
    $assets["bin/$dll"] = $file
}
# Provide self-contained executables (with libx264 and libx265 enabled). Shared FFmpeg builds
# are intentionally unsupported here, since they need additional codec DLLs.
foreach ($tool in @('ffmpeg.exe','ffprobe.exe')) {
    $file = Join-Path $FfmpegDir $tool
    Assert-PeMachine $file
    $assets["bin/$tool"] = $file
}
foreach ($tool in @('ffmpeg.exe','ffprobe.exe')) {
    $result = & (Join-Path $FfmpegDir $tool) -version
    if ($LASTEXITCODE -ne 0 -or !$result) { throw "$tool cannot start" }
}
$enc = (& (Join-Path $FfmpegDir 'ffmpeg.exe') -hide_banner -encoders | Out-String)
if ($LASTEXITCODE -ne 0 -or $enc -notmatch '\blibx264\b') { throw 'FFmpeg must support libx264 for CPU fallback.' }
if ($enc -notmatch '\blibx265\b') { throw 'FFmpeg must support libx265 for HEVC output.' }

# Never overwrite an existing runtime for the other CPU architecture.
$bin = Join-Path $dest 'bin'
foreach ($existing in Get-ChildItem -LiteralPath $bin -File | Where-Object { $_.Extension -in @('.dll','.exe') }) {
    Assert-PeMachine $existing.FullName
}
if ($CpuOnly -and (Test-Path -LiteralPath (Join-Path $bin 'DirectML.dll'))) {
    throw 'Use a clean repository working copy when switching from DirectML to CPU-only.'
}
foreach ($key in $assets.Keys) {
    $target = Join-Path $dest $key
    [IO.Directory]::CreateDirectory((Split-Path -Parent $target)) | Out-Null
    Copy-Item -LiteralPath $assets[$key] -Destination $target
}
$licenseDir = Join-Path $dest 'licenses'
[IO.Directory]::CreateDirectory($licenseDir) | Out-Null
foreach ($pkg in @(@{ Dir=$OrtDir; Prefix='onnxruntime' }, @{ Dir=$FfmpegDir; Prefix='ffmpeg' })) {
    foreach ($doc in Get-ChildItem -LiteralPath $pkg.Dir -File | Where-Object { $_.Name -match '^(COPYING|LICENSE|ThirdPartyNotices|NOTICE)' }) {
        Copy-Item -LiteralPath $doc.FullName -Destination (Join-Path $licenseDir ($pkg.Prefix+'-'+$doc.Name))
    }
}
Write-Host "Validated and staged resources for $Architecture. Use matching Rust target."
