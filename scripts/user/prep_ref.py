"""Convert a reference voice sample to a mono WAV the Rust cloner can read.

The runtime reads 16-bit PCM WAV only (`pocket::read_wav`), and the encoder takes
mono at the model rate. Resampling is left to the Rust side (`resample_sinc`), so
this only downmixes and re-writes, keeping the source rate.

Usage: python scripts/user/prep_ref.py <in> <out.wav>
"""
import sys

import numpy as np
import soundfile as sf

if len(sys.argv) != 3:
    sys.exit(__doc__)

src, dst = sys.argv[1], sys.argv[2]
audio, rate = sf.read(src, dtype="float32", always_2d=True)
mono = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
sf.write(dst, mono, rate, subtype="PCM_16")
print(f"{src} -> {dst}: {mono.shape[0]} samples @ {rate} Hz ({mono.shape[0]/rate:.2f}s)")
print(f"  peak {np.abs(mono).max():.4f}  rms {np.sqrt((mono**2).mean()):.4f}")