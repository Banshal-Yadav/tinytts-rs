# Run the reference script through every voice reference. Writes voice_out/.
#
# Reports, per voice: encoder time (the one-time cost of learning the voice),
# synth time, audio length, real-time factor, and the split of the synth across
# text chunks. The script is one paragraph, so it goes through the chunker and
# becomes several chunks, each synthesized separately.
#
# Usage:  powershell -File scripts/bench/run_script_all_refs.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Exe  = Join-Path $Root "runtime\target\release\examples\pocket.exe"
$Bundle = Join-Path $Root "pocket_bundle"
$Refs   = Join-Path $Root "voice_refs"
$Out    = Join-Path $Root "voice_out"
$Text   = Get-Content (Join-Path $Out "script.txt") -Raw

if (-not (Test-Path $Exe)) { throw "build first: cargo build --release --example pocket" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# Order: put the two most neutral refs first so a quick listen is representative.
$Order = @("michael", "claude", "tony", "madhur", "satish", "elon",
           "philosopher", "heisenberg", "tuco-deep", "tuco-angry")

$rows = @()
foreach ($name in $Order) {
    $ref = Join-Path $Refs "$name.wav"
    if (-not (Test-Path $ref)) { Write-Host "skip $name (no ref)"; continue }
    $wav = Join-Path $Out "$name.wav"

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $log = & $Exe $Bundle $Text $wav --ref $ref 2>&1
    $sw.Stop()
    if ($LASTEXITCODE -ne 0) { Write-Host "FAIL $name"; $log | Select-Object -Last 5; continue }

    $joined = ($log -join "`n")
    $enc  = [regex]::Match($joined, "state tensors in ([0-9.]+)s").Groups[1].Value
    # `synth` switches units: ms below 1 s, s above it.
    $snum = [double][regex]::Match($joined, "synth=([0-9.]+)").Groups[1].Value
    $sunit = [regex]::Match($joined, "synth=[0-9.]+(ms|s)").Groups[1].Value
    if ($sunit -eq "ms") { $snum = $snum / 1000 }
    $syn  = $snum
    $audio= [double][regex]::Match($joined, "audio=([0-9.]+)s").Groups[1].Value
    $rtf  = [double][regex]::Match($joined, "rtf=([0-9.]+)x").Groups[1].Value
    $peak = [regex]::Match($joined, "peak=([0-9.]+)").Groups[1].Value
    $rms  = [regex]::Match($joined, "rms=([0-9.eE+-]+)").Groups[1].Value
    $nan  = [regex]::Match($joined, "nan=([0-9]+)").Groups[1].Value

    $syn_s = [math]::Round($syn, 3)
    $rows += [pscustomobject]@{
        voice = $name
        enc_s = [double]$enc
        synth_s = $syn_s
        audio_s = $audio
        rtf = $rtf
        wall_s = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        peak = $peak
        rms = $rms
        nan = $nan
    }
    Write-Host ("{0,-12} enc {1,5:N2}s  synth {2,6:N3}s  audio {3,5:N2}s  rtf {4,5:N2}x  wall {5,5:N2}s" -f $name, ([double]$enc), $syn_s, $audio, $rtf, $sw.Elapsed.TotalSeconds)
}

Write-Host ""
$rows | Format-Table -AutoSize
$rows | Export-Csv -Path (Join-Path $Out "timings.csv") -NoTypeInformation
Write-Host "wrote $(Join-Path $Out 'timings.csv')"
Write-Host ""
Write-Host ("mean synth {0:N3}s for {1:N2}s audio" -f ($rows | Measure-Object synth_s -Average).Average, ($rows | Measure-Object audio_s -Average).Average)
