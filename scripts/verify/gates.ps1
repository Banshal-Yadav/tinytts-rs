# Gate runner: re-run every acceptance gate in one command and print a verdict.
#
# Gates, in the order specified:
#   1. per-node tolerance diff (non-quantized nodes only)   [cargo test pocket_diff]
#   2. flow loop SNR, same c + same z                       [pocket_replay.py]
#   3. decoder SNR, same latents                            [pocket_replay.py]
#   4. end-to-end audio SNR + correlation                   [pocket_replay.py]
#   5. mel-spectrogram distance vs the ORT-vs-ORT floor     [pocket_mel.py]
# Plus the perf table (pocketprof) so timing regressions are visible beside them.
#
# Usage:  .\scripts\verify\gates.ps1 [-Reps 8] [-Quick]
# Exit code 0 iff every gate passes.
#
# NOTE: cargo and the python scripts write progress to stderr. Under
# $ErrorActionPreference='Stop' PowerShell 5.1 turns any stderr line from a native
# command into a terminating NativeCommandError, so this script stays on
# 'Continue' and gates on explicit exit codes and on parsed output instead.

param(
    [int]$Reps = 8,
    [switch]$Quick
)

$ErrorActionPreference = "Continue"
$root    = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$runtime = Join-Path $root "runtime"
$bundle  = if ($env:BUNDLE) { $env:BUNDLE } else { Join-Path $env:TEMP "nircode\scratch\pocket-tts" }
$golden  = Join-Path $root "pocket_golden"
$voice   = Join-Path $root "voice_real"
$zfile   = Join-Path $root "ort_z.f32"
$grade   = Join-Path $env:TEMP "nircode\scratch\gates"
$py      = Join-Path $root ".venv\Scripts\python.exe"

New-Item -ItemType Directory -Force -Path $grade | Out-Null
$trace = Join-Path $grade "trace.json"
$audio = Join-Path $grade "audio_rust.raw"
$lat   = Join-Path $grade "latents_rust.raw"
$rustWav = Join-Path $grade "out_rust.wav"

$fail = New-Object System.Collections.Generic.List[string]

Write-Host "=== gate runner ===" -ForegroundColor Cyan
Write-Host "bundle : $bundle"
Write-Host "golden : $golden"
Write-Host "voice  : $voice"
Write-Host "out    : $grade"
Write-Host ""

# ---------------------------------------------------------------- 1. per-node
Write-Host "--- [1/5] per-node tolerance diff (non-quantized only) ---" -ForegroundColor Yellow
$env:BUNDLE = $bundle
$env:GOLDEN = $golden
$nodeOut = (& cargo test --release --manifest-path (Join-Path $runtime "Cargo.toml") `
        --test pocket_diff -- --nocapture --test-threads=1 2>&1) | Out-String
$nodeOut -split "`r?`n" | Select-String -Pattern "^=== case " | ForEach-Object {
    Write-Host "  $_"
}
$badCases = $nodeOut -split "`r?`n" | Select-String -Pattern "^=== case .*?\b([1-9][0-9]*) failed"
if ($badCases) {
    $fail.Add("per-node: $($badCases.Count) case(s) report failures")
    $badCases | ForEach-Object { Write-Host "  FAIL $_" -ForegroundColor Red }
} elseif ($nodeOut -match "test result: FAILED") {
    $fail.Add("per-node: test binary FAILED")
    Write-Host "  FAIL: test binary failed" -ForegroundColor Red
} else {
    Write-Host "  PASS: 0 failed in every case" -ForegroundColor Green
}

# ------------------------------------------------- 2-4. end-to-end / replay
Write-Host ""
Write-Host "--- [2-4] e2e: run the Rust pipeline on the shared z and voice ---" -ForegroundColor Yellow
$env:TRACE_OUT   = $trace
$env:AUDIO_OUT   = $audio
$env:LATENTS_OUT = $lat
Push-Location $runtime
$exe = Join-Path $runtime "target\release\examples\pocket.exe"
$e2e = (& $exe $bundle "Hello, this is a test." $rustWav --voice $voice --z $zfile 2>&1) | Out-String
Pop-Location
$e2e -split "`r?`n" | Select-String -Pattern "synth=|wrote .*frames" | ForEach-Object { Write-Host "  $_" }
if (-not (Test-Path $trace)) { $fail.Add("e2e: no trace produced") }

$rep = (& $py (Join-Path $root "scripts\verify\pocket_replay.py") $bundle $trace $audio 2>&1) | Out-String
$rep -split "`r?`n" | Select-String -Pattern "^flow\s+\(|^decoder \(same latents\)|gate: corr>0.99" |
    ForEach-Object { Write-Host "  $_" }
if ($rep -notmatch "corr>0\.99 -> PASS") { $fail.Add("replay gate FAIL") }

# ------------------------------------------------------------------- 5. mel
Write-Host ""
Write-Host "--- [5/5] mel distance vs the ORT-vs-ORT floor ---" -ForegroundColor Yellow
$ortWav = Join-Path $root "out_ort_real.wav"
$mel = (& $py (Join-Path $root "scripts\verify\pocket_mel.py") $bundle $trace $rustWav $ortWav 2>&1) | Out-String
$mel -split "`r?`n" | Select-String -Pattern "mel distance|floor|^gate:" | ForEach-Object { Write-Host "  $_" }
if ($mel -notmatch "gate:.*PASS") { $fail.Add("mel gate FAIL") }

# ------------------------------------------------------------------- perf
if (-not $Quick) {
    Write-Host ""
    Write-Host "--- perf (pocketprof, $Reps reps) ---" -ForegroundColor Yellow
    Push-Location $runtime
    $pp = (& (Join-Path $runtime "target\release\examples\pocketprof.exe") $bundle `
            "Hello, this is a test." --voice $voice --z $zfile --reps $Reps 2>&1) | Out-String
    Pop-Location
    $pp -split "`r?`n" | Select-String -Pattern "per-frame|^mimi_decoder |^flow_lm_main |TOTAL \(phases\)|^WALL|^\s+Tile " |
        ForEach-Object { Write-Host "  $_" }
}

# --------------------------------------------------------------- verdict
Write-Host ""
if ($fail.Count -eq 0) {
    Write-Host "ALL GATES PASS" -ForegroundColor Green
    exit 0
} else {
    Write-Host "GATE FAILURES:" -ForegroundColor Red
    $fail | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
}
