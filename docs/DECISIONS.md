# Engineering decisions

A record of changes that were measured, and of claims that were measured and
turned out to be wrong. Each entry is hypothesis, measurement, outcome. The
purpose is that the reasoning is checkable: every number here comes from a
harness committed under `scripts/` or `runtime/examples/`.

The full working record is `NOTES.md`. This file is the subset that a reviewer
would ask about.

---

## 1. `Tile` was not a bandwidth problem

The hot node is
`/transformer/layers.0/self_attn/Tile`, running 16 times per frame. An earlier
revision of `NOTES.md` claimed the output was `[1,1,129,127,64]`, i.e. 4.2 MB per
call, 1.5 GB of memcpy per synthesis.

That number was derived from the text-conditioner sequence length and never
measured. `tinytts --shapes` prints the real node, and the NCHW converter in
`src/kernels/conv.rs` was confirmed against it:

```
Tile /transformer/layers.0/self_attn/Tile
  in : 1x1x1x127x64 [8128] ; 5 [5]
  out: 1x1x3x127x64 [24384]     = 97,536 B
```

97.5 KB, not 4.2 MB. The traffic is 1.56 MB per frame, about 1000x below memory
bandwidth, so the cost had to be the implementation. It was: the kernel decoded
the flat output index with one integer division per element and zero-filled a
buffer it then overwrote.

Measured in isolation at the real shape (`examples/tilebench.rs`, min of 200):
naive 0.4396 ms, rewritten 0.0045 ms, 97.7x. In graph:

| | before | after |
|---|---:|---:|
| `Tile` | 336.67 ms | 6.80 ms |
| `flow_lm_main` | 728 ms | 216 ms |

Pinned by `tests/shape_tile.rs`, which includes `[1,2,3,4] x [2,1,5,1]` and
`[5,1,6] x [1,7,1]`, the two repeat patterns the first version got wrong.

Lesson: the wrong number looked plausible, which is why it survived a review.

## 2. The decoder `ConvTranspose` nodes are not depthwise

The earlier diagnosis was that these were depthwise convolutions (`group=128`)
and needed a depthwise kernel. Reading the attributes showed otherwise:

```
/decoder/model.8/convtr  in 1x48x5760 ; w 48x24x8  ; group=1  stride=4
/decoder/model.5/convtr  in 1x96x1152 ; w 96x48x10 ; group=1  stride=5
/decoder/model.2/convtr  in 1x192x192 ; w 192x96x12; group=1  stride=6
```

`group=1`, with `Cout = Cin/2`. They fell through to the scalar loop because the
GEMM dispatch required `w.dims[1] == 1`. The fix applies the kernel per tap, one
`[Lin,Cin] x [Cin,Cout]` SGEMM each.

| stage | naive | per-tap GEMM | speedup |
|---|---:|---:|---:|
| model.8 | 223.099 ms | 3.214 ms | 69.4x |
| model.5 | 227.488 ms | 1.955 ms | 116.3x |
| model.2 | 174.218 ms | 1.349 ms | 129.2x |

These are the isolated figures quoted in `NOTES.md` section 5; both paths are
still in the tree and `tests/conv.rs` gates the per-tap GEMM against the scalar
oracle at the same shapes.

In graph, `mimi_decoder` attributed time went 3364 ms to 723 ms.

A per-tap GEMM sums in a different order, so this is not bit-identical:
`err/peak` is 4.3e-7, 4.3e-7 and 1.1e-6. Note the metric. Comparing per-element
*relative* error made these look like failures, with `max_rel` up to 0.32,
because a ConvTranspose output crosses zero when overlap-add cancels taps, and
`|a-b|/|b|` explodes there while `max_abs` stays at 4e-7. `tests/conv.rs` asserts
error normalized by the signal peak, which is scale invariant.

## 3. The `Transpose` microbenchmark measured a kernel the loop never called

A new blocked transpose microbenchmarked **6.4x** faster than the old path. An
interleaved A/B run of the real binary showed **0.99x**: no change at all.

The microbenchmark used the shapes it had been written with. The hot in-graph
`Transpose` is `[1,N,1,64]` with permutation `[0,2,1,3]`. One axis has extent 1,
so the permutation is a row-wise copy and the tiled kernel never applies.

The real fix was two things: detect the layout-identity case and alias the buffer
instead of copying it, and keep the AVX2 tile for the shapes that do need a
transpose. In graph on `flow_lm_main`: `Transpose` 83.9 ms to 8.3 ms, the graph
187.3 ms to 134.8 ms.

This one is worth reading twice. The benchmark was correct about the kernel and
wrong about the workload, and only an end-to-end interleaved A/B caught it.

## 4. Every speed claim runs interleaved or it does not count

Absolute milliseconds on this laptop drift more than 20% between sessions. On one
occasion an unmodified binary measured 7.4 s and 11.2 s for the same encoder
workload in two sessions, a 1.5x swing with no code change.

The rule that came out of it: **speed claims come from an interleaved A/B in one
session, never from comparing milliseconds across sessions.** `ab_bench.py` runs
the two revisions alternately (A,B,A,B) and reports only the p50/p95 ratio.
Memory numbers stay fresh-process, one process per measurement.

This rule has already caught its own author. The encoder elementwise work was
reported as **1.96x** from two sessions. The interleaved figure is **1.37x**. The
1.37x is the one in the README.

## 5. The in-process slowdown is CPU clock, not the runtime

Symptom: the first synthesis in a process takes about 1.0 s, later ones up to
1.5 s. Two candidates were testable, allocator growth and recurrent state not
being reset.

Allocator growth: rejected. RSS sits flat at 128 MB from run 1 onward while wall
time rises 1.32x. If the allocator were the cause, RSS would climb with the time.
The single jump from 37.8 to 127.6 MB is first-touch model load, once.
State not reset: rejected. All six synths produce bit-identical audio, same hash
`f0210cc67993c26a`. A leaked KV cache would diverge immediately; the int8 decoder
is chaotic, a 1e-5 latent perturbation collapses SNR to 16.9 dB.

Actual cause: a calibration loop of pure integer work, touching no model memory
and allocating nothing, slows by 1.45x at the same moment the model does. The
control (`examples/driftctl.rs`, 40 samples with no model work) stays flat at
ratio 1.00x. A fixed 1.45x slowdown that appears seconds into sustained load and
applies to unrelated code is clock behaviour.

Consequence, and it is not an excuse: the drift is a multiplier, so relative
comparisons within a run stay valid and absolute times do not travel. That is the
reason rule 4 exists.

## 6. Retrying a failing chunk makes the output worse, so it was removed

Nine of ten reference clips render a chunk 1.67x to 2.43x the length the text
warrants, and one renders it 2.80x. The obvious fix is to detect that and retry.

It was implemented and measured. It fired correctly and made things worse: the
retry also failed, and the cost was 2 to 3x.

| clip | before | with retry |
|---|---:|---:|
| satish | 8.6 s | 27.3 s |
| tony | 7.3 s | 19.4 s |
| heisenberg | 7.1 s | 12.5 s |

Every one of the 205-frame chunks was identical to the first attempt. Reverted.

A cheaper variant was tried next: predict the failure before synthesizing, from a
single probe frame. It does not predict. The `claude` probe reads **-2.53** and
that clip succeeds 0/3 times failing. `satish` probes at **+0.66** and fails 3/3.
Reverted, with the numbers recorded so nobody rebuilds it.

What shipped instead is a diagnostic: `scripts/verify/ref_audit.py` reports the
audio-length to expected-length ratio per clip, where 1.0 is usable. `claude`
measures 1.03 and is the one clip that works. The failure reproduces in ONNX
Runtime, so it is the model's behaviour, not the runtime's.

## 7. The pitch-preserving stretch had an edge bug worth recording

`scripts/verify/speed.py --mode phase` is a phase vocoder: STFT phase advance with
identity phase locking (Laroche and Dolson 1999). The first version clamped the
window-sum denominator at 1e-9. A Hann window tapers to about zero over the first
and last hop, so that clamp produced a step at the very start of the file.

Measured: the opening samples of a 0.90x stretch read a peak of **0.831** on a
clip whose input peaks at **0.341**. Fixed by zero-padding the analysis input by
`n_fft` on each side and trimming after. Peak now matches the input: 0.341 at
0.95, 0.411 at 0.90.

Verified against a synthetic 200 Hz tone round-tripping at 0.8, 1.0526, 1.1111 and
1.25 with exact lengths, and against the real clip: pitch moves +0.08 semitones
against -0.81 for the resample.

## 8. Two gates were added because a correct kernel was not a correct program

`MatMulInteger` was implemented as the obvious multiply-accumulate and disagreed
with ONNX Runtime on about 188 nodes. ORT's u8 x i8 path is `VPMADDUBSW`, which
saturates each pair-wise sum to int16 **before** accumulating into int32, with
zero-point corrections applied after the multiply. `kernels/mmint.rs` implements
that, and `tests/mmint.rs` keeps the scalar loop as the oracle.

`DynamicQuantizeLinear` was off by one on exact ties: Rust's `round()` is
half-away-from-zero, ORT's is half-to-even. Added `round_half_even`.

Both were found by the per-node differential test, not by reading code. The test
feeds our kernel ORT's real input tensors for one node at a time, which isolates
kernel bugs from error propagation. 2430 of 2431 nodes pass at 1e-4; the one
failure is `RandomNormalLike`, which is expected to differ.

## 9. Bit-exactness is explicitly not a goal

ONNX Runtime is not bit-stable across thread counts: identical input at 1 thread
is bit-identical, at 4 threads it measures 119.46 dB SNR, which is audible-scale
nonsense for a "reproducible" run. The int8 decoder is chaotic: perturbing one
latent element by 1e-5 moves the decoded audio to 16.89 dB SNR, and 1e-2 to
1.1517 dB mel distance.

So the gates are floors relative to ORT's own instability, not exactness claims.
The decoder gate clears 16.89 dB, which is the property that matters.

The same reasoning bounds what the gates can prove. Every gate in this repository
answers "does our arithmetic match ONNX Runtime". None of them can answer "does
it sound good". When the cloned audio was described as robotic, the useful test
was a control: ORT's own output for the same input was judged
"similar to ours, a bit more stable, not too good", and nudging ORT's voice state
by 1e-7 moves ORT's output as far from itself (corr 0.778) as ours sits from it
(corr 0.742). The ceiling is the model. Measuring naturalness needs a perceptual
metric or a listener, and correlation is not a substitute.

## 10. Rejected changes, kept on the record

| change | why it was rejected |
|---|---|
| LSTM input-projection precompute | failed with an index out of bounds in `elem.rs`; the patch was reverted unsaved, so the root cause is not recoverable. The failure record is in `agent-notes/` (not published). Rule added: save the patch before reverting an experiment. |
| Chunk the `/head` over time | correct length, wrong waveform (corr 0.83, 0.50, -0.01). The vocoder has length-dependent ops, so a chunked head is not the same function. |
| Batch the LSTM gates | failed the 3% bar once the input projection was batched; the remaining win did not justify the complexity. |
| `HashMap` dispatch rewrite | measured first. Dispatch is 14.5 ms of a 498 ms synthesis, 2.9%. Cost is kernel-bound, so this optimizes the wrong thing. |
| EOS retry and pre-flight probe | see entry 6. |

## 11. The stop frame moves; it does not go missing

The README and `NOTES.md` long said that on nine of ten reference clips the model
"never emits the end-of-speech frame" and the chunk "runs to its full budget".
The ratio in that sentence is right and the mechanism is wrong, which is the worse
combination because it survives a casual check.

`scripts/verify/eos_margin.py` reports the peak logit per clip, and it fires on
nine of the ten:

| clip | stop frame | audio | ratio |
|---|---:|---:|---:|
| claude | 28 | 2.48 s | 1.03 |
| claude_5s | 26 | 2.32 s | 0.97 |
| tuco-deep | 47 | 4.00 s | 1.67 |
| elon, heisenberg, michael, tony, tuco-angry | 52 | 4.40 s | 1.83 |
| madhur | 63 | 5.28 s | 2.20 |
| philosopher | 70 | 5.84 s | 2.43 (crosses by +0.66) |
| satish | never | 6.72 s | 2.80 |

Nine of ten clips cross the threshold; the raw debug line for `elon` reads
`logit=+11.5336 threshold=-1.0000 eos_step=Some(52)`, while `philosopher` clears it
by only `+0.656` and is the clip whose verdict moves between runs. What the clip
changes is when the stop lands, and a late stop overshoots exactly as a missing
one does. Only `satish` is the case the old text described, and `eos_margin.py`
had been reporting that correctly all along as `ran to budget 1 (9%)`; the range
1.67x to 2.43x was read off `ref_audit.py`, which reports a length ratio and not a
reason, without checking which branch produced it.

The correction matters beyond bookkeeping. The old wording explains a missing
signal, which invites a threshold change or a reseed. The real behaviour is a
well-formed signal at the wrong time, which no threshold can fix, and that is
consistent with the removed retry in entry 6 and with the pre-flight probe that
predicted the failure backwards. The failure still reproduces under ONNX Runtime,
so it is the model's, not the runtime's.
