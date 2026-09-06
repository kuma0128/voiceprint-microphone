param([string]$LlvmMingwDirectory)

# Dot-source this file before cargo commands. With no toolchain argument it
# leaves the selected Rust/C++ toolchain alone (e.g. a VS developer shell).
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$env:ORT_DYLIB_PATH = Join-Path $repo 'runtime\onnxruntime.dll'
$env:MELLONELLA_ECAPA_ONNX = Join-Path $repo 'models\ecapa\ecapa_tdnn.onnx'
$env:MELLONELLA_VAD_ONNX = Join-Path $repo 'models\vad\model.onnx'
$env:MELLONELLA_DFN3_ONNX = Join-Path $repo 'models\dfn3\dfn3.onnx'
$env:MELLONELLA_OVERLAP_SEG_ONNX = Join-Path $repo 'models\overlap\model.onnx'
$env:MELLONELLA_TSE_PROD_48K_ONNX = Join-Path $repo 'models\tse\tse_prod_48k.onnx'
$env:MELLONELLA_SPK_TARGET_WAV = Join-Path $repo 'artifacts\voice-filter\inputs\target.wav'
$env:MELLONELLA_SPK_IMPOSTOR_WAV = Join-Path $repo 'artifacts\voice-filter\inputs\impostor.wav'
if ($LlvmMingwDirectory) {
    $compiler = Join-Path $LlvmMingwDirectory 'bin\x86_64-w64-mingw32-gcc.exe'
    if (-not (Test-Path -LiteralPath $compiler)) { throw "Missing compiler: $compiler" }
    $env:RUSTUP_TOOLCHAIN = 'stable-x86_64-pc-windows-gnu'
    $env:Path = "$LlvmMingwDirectory\bin;$env:USERPROFILE\.cargo\bin;" + $env:Path
    $rustSysroot = & rustc --print sysroot
    if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve Rust sysroot' }
    $env:CARGO_ENCODED_RUSTFLAGS = @('-L', "native=$LlvmMingwDirectory\x86_64-w64-mingw32\lib",
        '-L', "native=$rustSysroot\lib\rustlib\x86_64-pc-windows-gnu\lib\self-contained") -join [char]31
}
