# Held-out evaluation set (frozen)

Frozen on 2026-08-07 (Day 1 of G2P v1), branch `g2p-v1`. **Do not edit these
files afterwards.** All gate numbers are measured only on this set.

| File | SHA-256 | Size |
|---|---|---|
| `heldout.json` | `34a718d023be1e6e2e3c812085208cc35b3a52b27f3542b9697430c5bb0209e1` | 24,863 bytes |
| `heldout_ref.json` | `6a62321990fc00ec3e2a3a61964a02e6b83bd7871d6cfa5990464771000784fc` | 161,048 bytes |

The hashes above are of the bytes **as checked out**, i.e. LF line endings.
`.gitattributes` sets `* text=auto eol=lf`, so a Windows checkout with CRLF will
not match them. The originally frozen CRLF copies were 25,884 and 178,057 bytes
(1,021 and 17,009 newlines more respectively); the content is unchanged, only
the line endings were normalized. Hash the LF form, not a local CRLF copy.

## Contents

204 English sentences, none of which appear in the spike's 520-sentence
development set (`g2p-spike/sentences.json` / `ref.json`). Overlap was
verified programmatically: case-insensitive, whitespace-normalized exact
match against every text in both spike files — 0 matches.

| Source | Count |
|---|---|
| prose (common narration-style) | 74 |
| news-style | 40 |
| numbers (amounts, times, dates, years, counts) | 40 |
| dialogue (quoted speech) | 30 |
| mixed (numbers + dates + currency in prose) | 20 |

## Generation command

Reference phonemes were produced with upstream misaki via the repo's normal
code path (same as the spike's `get_ref.py`):

```
.venv\Scripts\python.exe scripts\get_heldout_ref.py
# internally: paradee.tts.Paradee(version="1.1", quantized=True,
#             model_path="paradee_int8.onnx").phonemize(text)
# ids = [0] + [vocab[c] for c in phonemes if c in vocab][:MAX_PHONEMES] + [0]
```

The set itself was written by `scripts/make_heldout.py`, which also performs
the overlap check and refuses to write on any overlap or duplicate.
