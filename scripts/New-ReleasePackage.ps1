param(
    [string]$Ref = 'HEAD',
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\artifacts\voice-filter\releases')
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$null = New-Item -ItemType Directory -Force -Path $OutputDirectory
$outputPath = (Resolve-Path -LiteralPath $OutputDirectory).Path
$zipPath = Join-Path $outputPath 'VoiceprintMic-windows-x64.zip'
if (Test-Path -LiteralPath $zipPath) { throw "Package already exists: $zipPath" }

Push-Location $repo
try {
    $commit = & git rev-parse --verify "$Ref^{commit}"
    if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve release commit' }
    # Only committed distribution files; no local profiles, recordings or builds.
    & git archive --format=zip --prefix=VoiceprintMic/ "--output=$zipPath" $commit `
        VoiceprintMic.exe Start-VoiceprintMic.cmd README_JA.md THIRD_PARTY_MODELS.md `
        VOICE_FILTER_TEST_REPORT.md CHECKSUMS.sha256 models runtime licenses
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create release archive' }
} finally {
    Pop-Location
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
try {
    $manifest = $zip.GetEntry('VoiceprintMic/CHECKSUMS.sha256')
    if (-not $manifest) { throw 'Archive has no checksum manifest' }
    $reader = [System.IO.StreamReader]::new($manifest.Open())
    try { $lines = $reader.ReadToEnd() -split '\r?\n' } finally { $reader.Dispose() }
    foreach ($line in $lines) {
        if (-not $line.Trim()) { continue }
        if ($line -notmatch '^([a-fA-F0-9]{64}) \*(.+)$') { throw "Invalid checksum entry: $line" }
        $expected = $Matches[1]
        $name = $Matches[2]
        $entry = $zip.GetEntry("VoiceprintMic/$name")
        if (-not $entry) { throw "Missing packaged file: $name" }
        $stream = $entry.Open()
        $sha = [System.Security.Cryptography.SHA256]::Create()
        try {
            $actual = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '').ToLowerInvariant()
            if ($actual -ne $expected) { throw "Packaged checksum mismatch: $name" }
        } finally {
            $sha.Dispose()
            $stream.Dispose()
        }
    }
} finally {
    $zip.Dispose()
}
$digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $zipPath).Hash.ToLowerInvariant()
$checksumPath = Join-Path $outputPath 'VoiceprintMic-windows-x64.zip.sha256'
[System.IO.File]::WriteAllText($checksumPath, "$digest *VoiceprintMic-windows-x64.zip`n", [System.Text.UTF8Encoding]::new($false))
Write-Output "Commit: $commit"
Write-Output "ZIP: $zipPath"
Write-Output "SHA256: $digest"
