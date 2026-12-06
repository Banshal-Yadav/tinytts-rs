# Rebuild voice_refs/ (gitignored) from the third-party clips named below.
#
# The clips are other people's audio, so they are not committed. This script
# records where each one came from and how it was prepared, so the directory is
# reproducible instead of being opaque local state.
#
# Preparation: mono, 24 kHz (the Pocket-TTS model rate, so the Rust path does not
# resample), 16-bit PCM (what `read_wav` accepts), loudness-normalized to
# -20 LUFS / -2 dBTP. Normalization is what keeps encoder input comparable across
# clips recorded at wildly different levels.
#
# Requirements: ffmpeg on PATH.
#
# Usage:  powershell -File scripts/verify/fetch_voice_refs.ps1

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Out  = Join-Path $Root "voice_refs"

# The LuxTTS-voice-clone reference set on this machine. `tony` is RDJ (Tony
# Stark); `satish` is the whisper.cpp sample clip.
$Lux   = "C:\Users\bansa\OneDrive\Desktop\tts-stt models\llms\LuxTTS-voice-clone\LuxTTS\reference"
$Whisp = "C:\Users\bansa\OneDrive\Desktop\tts-stt models\llms\whisper-cpp\whisper-cublas-12.4.0-bin-x64\samples"

$Map = @(
    @{ Out = "michael.wav";     Src = "$Lux\Michael_Scot.mp3" },
    @{ Out = "tony.wav";        Src = "$Lux\RDJ.mp3" },
    @{ Out = "elon.wav";        Src = "$Lux\Elon-Musk_work_like_hell.mp3" },
    @{ Out = "heisenberg.wav";  Src = "$Lux\Heisenberg.mp3" },
    @{ Out = "madhur.wav";      Src = "$Lux\Madhur.mp3" },
    @{ Out = "philosopher.wav"; Src = "$Lux\philosopher-deep.mp3" },
    @{ Out = "tuco-angry.wav";  Src = "$Lux\Tuco_Angry.mp3" },
    @{ Out = "tuco-deep.wav";   Src = "$Lux\Tuco_Deep-voice.mp3" },
    @{ Out = "claude.wav";      Src = "$Lux\claude.wav" },
    @{ Out = "satish.wav";      Src = "$Whisp\Satish.wav" }
)

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    throw "ffmpeg not found on PATH"
}

New-Item -ItemType Directory -Force -Path $Out | Out-Null

$missing = 0
foreach ($m in $Map) {
    $dst = Join-Path $Out $m.Out
    if (-not (Test-Path $m.Src)) {
        Write-Host "MISSING  $($m.Src)"
        $missing++
        continue
    }
    # Output name must end .wav or ffmpeg picks the muxer from the extension.
    ffmpeg -v error -y -i $m.Src -ac 1 -ar 24000 -c:a pcm_s16le `
        -af "loudnorm=I=-20:TP=-2:LRA=11" $dst
    if ($LASTEXITCODE -ne 0) { throw "ffmpeg failed for $($m.Src)" }
    $d = (ffprobe -v error -show_entries format=duration -of csv=p=0 $dst)
    Write-Host ("ok  {0,-18} {1,7:N2}s  {2} bytes" -f $m.Out, [double]$d, (Get-Item $dst).Length)
}

if ($missing -gt 0) {
    Write-Host ""
    Write-Host "$missing source clip(s) not found. Edit the `$Lux / `$Whisp paths at the top of this script."
    exit 1
}

# A 5 s cut of claude. Measured: clip LENGTH barely matters past 3 s, but encode
# cost is linear in it, so 5 s halves the encode (5.3 s -> 2.2 s) and all three
# chunks of a test paragraph still stop through the model's own EOS. claude is
# also the only one of the ten clips that terminates at all (ref_audit.py).
$src = Join-Path $Out "claude.wav"
$dst = Join-Path $Out "claude_5s.wav"
ffmpeg -v error -y -i $src -t 5 -ac 1 -ar 24000 -c:a pcm_s16le $dst
Write-Host ("ok  {0,-18} {1,7:N2}s  (5 s cut of claude)" -f "claude_5s.wav", `
    [double](ffprobe -v error -show_entries format=duration -of csv=p=0 $dst))

Write-Host ""
Write-Host "wrote $($Map.Count + 1) clips to $Out"
