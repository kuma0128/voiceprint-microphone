param(
    [string]$Python = 'python',
    [string]$LlvmMingwDirectory,
    [switch]$Regenerate
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$fixtures = Join-Path $repo 'artifacts\voice-filter\inputs'
$results = Join-Path $repo 'artifacts\voice-filter\latest'
if ($Regenerate -or -not (Test-Path -LiteralPath (Join-Path $fixtures 'impostor.wav'))) {
    & (Join-Path $PSScriptRoot 'New-MaleVoiceFixtures.ps1') -OutputDirectory $fixtures
}
. (Join-Path $PSScriptRoot 'Set-VoiceFilterEnvironment.ps1') -LlvmMingwDirectory $LlvmMingwDirectory
foreach ($path in @($env:ORT_DYLIB_PATH, $env:MELLONELLA_ECAPA_ONNX, $env:MELLONELLA_VAD_ONNX,
    $env:MELLONELLA_DFN3_ONNX, $env:MELLONELLA_OVERLAP_SEG_ONNX,
    $env:MELLONELLA_TSE_PROD_48K_ONNX, "$env:MELLONELLA_TSE_PROD_48K_ONNX.data")) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing model/runtime: $path" }
}

Push-Location (Join-Path $repo 'source\rust')
try {
    & cargo run --locked --release -p mellonella-cli --example voice_filter_probe -- $repo $fixtures $results continuity async
    if ($LASTEXITCODE -ne 0) { throw 'Speech probe failed' }
    & $Python (Join-Path $PSScriptRoot 'Measure-VoiceFilter.py') $results --check --expect-overlap continuous
    if ($LASTEXITCODE -ne 0) { throw 'Speech quality checks failed' }
    $env:MELLONELLA_OVERLAP_TEST_SOLO_WAV = Join-Path $fixtures 'target_heldout.wav'
    $env:MELLONELLA_OVERLAP_TEST_MIX_WAV = Join-Path $results 'detector_mix.wav'
    & cargo test --locked --release -p mellonella-core -p mellonella-audio-io -p mellonella-gui --lib --bins -- --test-threads=1
    if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
    & cargo test --locked --release -p mellonella-core --test same_sex_impostor_rejection --test adaptive_chain_smoke --test streaming_chain_silence_regression -- --nocapture --test-threads=1
    if ($LASTEXITCODE -ne 0) { throw 'Model-backed regression tests failed' }
} finally {
    Pop-Location
}
Write-Output "Audio and measurements: $results"
