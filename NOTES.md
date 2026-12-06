# NOTES.md - Pocket-TTS runtime: what is verified, and what is measured

Scope: the `ken107/pocket-tts-onnx` bundle `english_2m_refl_2026-10`, ported to
`tinytts-rs`. Milestone C (`mimi_encoder` port + self-cloned voice state) is **not
done** - everything below runs on a voice state that ONNX Runtime produced. See
"Status" at the end.

All numbers in this file were produced on:

| | |
|---|---|
| CPU | AMD Ryzen 7 7735HS, 8C/16T |
| OS / shell | Windows, PowerShell |
| toolchain | rustc 1.98.0, cargo 1.98.0 |
| profile | `--release` (`opt-level=3`, `lto="fat"`, `codegen-units=1`) |
| threads | **1** - see "RTF" below |

---

## 1. RTF: definition, direction, and thread count

The printout `rtf=0.7x` in `examples/pocket.rs` is **a speed, not a ratio of
times**. Both conventions are in the wild and they point opposite ways, so the
runtime now prints them explicitly in `examples/pocketprof.rs`:

```
RTF (time/audio)      = synth_wall / audio_wall = 0.981s / 1.840s = 0.533
speed (audio/time)    = audio_wall / synth_wall = 1.87x
```

Definitions:

- `synth_wall` - wall time inside the frame loop only. Excludes model load,
  tokenization, priming and WAV writing.
- `audio_wall` = `frames / frame_rate` = `23 / 12.5` = **1.840 s** of audio.
- **RTF is time/audio.** `RTF = 0.533` means 0.533 seconds of compute per second
  of audio, i.e. **1.87x faster than realtime**. The `rtf=0.7x` / `rtf=1.8x` printed
  by `examples/pocket.rs` is the *reciprocal* - `audio/synth`, a speed. Both
  conventions are in the wild and they point opposite ways, so `pocketprof` prints
  them on separate labelled lines. Reading the speed as time/audio inverts the
  conclusion, which is exactly what this section exists to prevent.
- Per-frame: the realtime budget at 12.5 fps is **80.0 ms/frame**; measured is
  **42.7 ms/frame**. So the frame loop is now **1.87x inside** the realtime budget,
  where before the kernel work in section 5 it was 1.55x *outside* it.
- RTF has been observed between 1.42 and 2.12 across runs on this machine, purely
  from drift (see section 6); quote it as a range, not to three decimals.

**Thread count: 1.** There is no parallelism anywhere on this path:

- `runtime/Cargo.toml` has no `rayon` and no thread-pool dependency.
- The only `std::thread` use in the whole crate is `live.rs` line 325, which
  spawns a thread to write a WAV. Not on the synthesis path.
- `kernels/sgemm.rs` selects `gemm_avx2` via `is_x86_feature_detected!("avx2" &&
  "fma")` - AVX2 + FMA, but single-core, no blocking.
- So every number in this document is **one thread**, and the ONNX Runtime
  comparison is ORT configured to one thread.

The drift is **diagnosed in section 6**: it is CPU clock/power state, not the
runtime. `examples/pocketprof.rs` takes the **minimum of N interleaved
clean/instrumented pairs** and prints every pair, so the spread is visible rather
than averaged away. Any before/after optimization claim must fix a repetition
policy first, or the machine will look like it did the optimizing.

---

## 2. Verified gates

Re-run in this session, not transcribed: `cargo test --release`, 9 suites, all
green (`diff_nodes` 3, `elem` 1, `fft` 2, `pocket_diff` 5, `sgemm` 1, lib 2,
main 2, live 0, json/npy 0).

Per-node, tolerance-based, on **non-quantized** node outputs only
(`tests/pocket_diff.rs`, TOL 1e-4 absolute-or-relative):

| case | compared | failed | quantized skipped |
|---|---|---|---|
| `enc` (mimi_encoder) | 4/6 | **0** | 3 |
| `prime` (flow_lm_main priming) | 1362/1480 | **0** | 105 |
| `step` (flow_lm_main, 1 frame) | 1362/1480 | **0** | 105 |
| `flow` (flow_lm_flow) | 137/183 | **0** | 40 |
| `decode` (mimi_decoder) | 902/975 | **0** | 48 |

Quantized outputs are excluded deliberately: an int8 node's output is a
zero-point/scale pair, and comparing those bit-wise across two quantizers is not
a meaningful correctness signal. They are covered end-to-end instead.

End-to-end, same voice state and same `z` fed to both runtimes:

| gate | result |
|---|---|
| flow loop replay, shared c + z (23 frames) | **SNR 136.98 dB, corr 1.0000000** |
| decoder, shared latents (23 frames → 44160 samples) | **SNR 48.18 dB, corr 0.9999921** |
| same decoder gate in `pocket_diff` (one 12-frame batch) | SNR 22.87 dB, corr 0.9974283 |
| mel distance, real voice | **0.6355 dB** vs 1.1517 dB floor (1e-2 latent perturbation) |

Reproduce: `scripts/verify/pocket_replay.py <bundle> trace_real.json
audio_rust_real.raw` and `scripts/verify/pocket_mel.py <bundle> trace_real.json
out_rust_real.wav out_ort_real.wav` (with `LATENTS=latents_rust_real.raw`).

Reference lint for the above (both measured, `scripts/verify/pocket_noise_floor.py`
and the floor section of `pocket_mel.py`): ORT-vs-ORT at 1 thread is bit-identical;
at 4 threads it is 119.46 dB on an identical input, so ORT itself is not stable
across thread counts. Perturbing one latent element by 1e-5 - the scale of the
difference our LayerNorm produces - moves ORT's own decoder audio to **16.89 dB**,
and a 1e-2 perturbation to **1.1517 dB** mel. The `pocket_diff` figure (22.87 dB)
and the replay figure (48.18 dB) differ because they decode different frame counts
- one 12-frame batch versus the full 23-frame sequence - and the int8 decoder's
error grows with each chained state update. Both clear the 16.89 dB floor, which is
the property that matters; neither is a bit-exactness claim. The earlier 1.3 dB
number was from a random-latent voice state and is superseded.

Bit-exactness is **not** a goal. ORT is not stable across thread counts
(~1e-7 for 1 vs 4 threads), and the int8 decoder is chaotic: a 1e-5 latent
perturbation collapses SNR to 16.9 dB. Chasing exactness would have meant
chasing numerical noise.

## 3. Bugs found and fixed

These were real defects, not tolerance tuning. Each was found because a gate
disagreed, and each changed output:

1. **`mimi_encoder` int8 initializers panicked.** `parse_tensor` rejected tensors
   whose int8 payload lives in `int32_data` instead of `raw_data`
   (`tensor I8 without raw_data`, `onnx.rs:153`).
2. **`MatMulInteger` did not match ORT.** ORT's u8 x i8 path is `VPMADDUBSW`,
   which **saturates each pair-wise sum to int16 before** accumulating into int32,
   with zero-point corrections applied after the multiply. The naive
   multiply-accumulate disagreed on ~188 nodes. Rewritten; all cases then 0
   failures.
3. **`DynamicQuantizeLinear` was off by one on exact ties.** Rust's `round()` is
   half-away-from-zero; ORT's is half-to-even. Added `round_half_even`.
4. **`ReduceMean`/`ReduceSum` indexing under `keepdims`.** Reduced axes must
   contribute 0 to the output offset, not `index * (size-1)` stride. Caused an
   out-of-bounds panic at `shape.rs:640` in the flow graph.
5. **ONNX rank promotion in `Mul`.** A `[32]` operand against `[1,1,32]` was
   handled by a scalar fast path that returned `a.dims`, dropping the promoted
   rank (`RoPE/Mul_2`). Fixed plus a new `broadcast_dims`; same fix applied to the
   fused `ElemChain` path, which also fixed an index-out-of-bounds at `fuse.rs:402`.
6. **`ScatterND` empty-slice guard.** `index bounds` used the raw slice length;
   an empty index slice must mean offset 0 (`shape.rs:819`).
7. **`frames_after_eos` was per-chunk, not global.** The reference uses
   `(3 if words <= 4 else 1) + offset`. A single field produced 25 frames instead
   of 23 and read past the end of the `z` file. Now `Meta::frames_after_eos(chunk)`.
8. **`--z` replay double-scaled by `temperature.sqrt()`.** The dumped `z` is
   already temperature-scaled, so frame 0 matched and everything after diverged by
   ~1e-1. Added a `z_prescaled` flag.
9. **Pre-existing build break in `live.rs`** (missing `AtomicBool`/`AtomicU64`/
   `Mutex` imports). `tinytts-live` now builds.

Also corrected this session: the comment in `exec.rs` claiming per-node timing
costs **~7 us**. It measures **60 ns** on this machine, so the claim was off by
~100x. This matters, because the profiler's per-op attribution is only meaningful
if that overhead is small. It is: 60 ns x 40199 node-timers = 0.002 s, **+0.09%**
of the synthesis, which is what licenses treating the per-op and per-node tables in
section 5 as absolute rather than relative. (The `--profile` flag itself is still a
blunt instrument - the numbers to trust come from the direct measurement in
`pocketprof`.)

## 4. Working set

Target was < 11 MB for weights + state. Measured, printed by
`examples/pocket.rs` on every run:

```
flow_lm_main state   = 4,096,064 B   (16 tensors: 8 x f32[2,1,1000,1,64] KV cache + 8 x i64[1] offset)
mimi_decoder state   = 2,317,492 B   (56 tensors: per-conv ring buffers, `first` flags, KV caches)
total state          = 6,413,556 B   ( 6.12 MiB)
weights (4 graphs)   = 3,810,476 B   ( 3.63 MiB)
weights + state      = 10,224,032 B  ( 9.75 MiB)   <-- under the 11 MB target
```

### Intermediate-activation peak

The 9.75 MiB above is **not** the resident set, because it counts only weights and
recurrent state. It omits the intermediate activations, and with `free_dead` off
(the default) `Exec::vals` retains **every** intermediate node output for the whole
graph invocation. Measured by `examples/peakmem.rs`, one synthesis:

```
live tensors in Exec::vals at end of run, free_dead = false:
  flow_lm_main     147,652 B
  mimi_decoder  95,975,132 B
  sum           96,122,784 B   (91.7 MiB)

peak RSS, free_dead = false :  133.5 MB  (baseline 37.4 MB, delta 96.1 MB)
peak RSS, free_dead = true  :   57.3 MB  (baseline 39.3 MB, delta 18.0 MB)
```

So the honest working-set table is:

| component | bytes | MiB |
|---|---|---|
| weights (4 graphs) | 3,810,476 | 3.63 |
| recurrent state | 6,413,556 | 6.12 |
| **weights + state** | **10,224,032** | **9.75** |
| intermediate activations (peak) | 96,122,784 | 91.67 |
| **resident peak** | **106,346,816** | **101.42** |

**The activations dominate weights+state by 9.4x.** The 11 MB target is met by
weights+state and missed by an order of magnitude once activations are counted,
which is the number that actually constrains a phone deployment. The fix is already
implemented and off by default: `Exec::free_dead` drops each tensor once its last
consumer has run, cutting the peak delta from **96.1 MB to 18.0 MB** (5.3x) with no
change in output and a slight *speedup* (1.071 s vs 1.135 s) from better locality.
It stays off only because the differential test teacher-forces arbitrary tensors.

`mimi_encoder` weights (20,391,582 B on disk) are **not** in either number: the
encoder is only invoked once, during cloning, and is not resident for synthesis.
Its addition is what makes Milestone C a memory question rather than a
correctness one.

---

## 5. Profile, and the two optimizations it justified

Harness: `examples/pocketprof.rs`. One wall timer around each whole graph
invocation (~6 timers/frame, versus ~1500 nodes), so the numbers add up to the
measured wall (99.3%) without perturbing it.

### After both optimizations (the current state)

| phase | ms total | calls | ms/call | % of loop |
|---|---|---|---|---|
| `mimi_decoder` | 732.78 | 2 | 366.39 | **74.7%** |
| `flow_lm_main` | 212.54 | 23 | 9.24 | 21.7% |
| `flow_lm_main(text)` | ~19 | 1 | 19.0 | 1.9% |
| `flow_lm_flow` | 8.33 | 23 | 0.36 | 0.8% |
| TOTAL | 978.80 | | | 99.7% of 981.26 ms wall |

**42.7 ms/frame against an 80.0 ms budget: 1.87x inside realtime** (RTF 0.533).
Before the two kernel changes this section documents, the same harness measured
2852.10 ms (124.2 ms/frame), i.e. 1.55x *outside* realtime. Both figures are from
`--reps 5` and will move with machine drift (section 6); the ratio between them is
what is trustworthy, not the absolute milliseconds.

### Top 5 ops, after

`mimi_decoder` (723.42 ms attributed) is now `MatMulInteger` 491.99 (68.0%),
`Conv` 40.13, `ElemChain` 25.14, `DynamicQuantizeLinear` 23.50, `Add` 19.22.
`flow_lm_main` (219.30 ms) is `Transpose` 100.87 (46.0%), `MatMulInteger` 37.27,
`ScatterND` 16.41, `Mul` 12.08, `Tile` 6.94.

`ConvTranspose` has vanished from both lists: it was 1548.79 ms in the decoder and
is now below the top 5. `Tile` went from the flow graph's largest op to 3.2%.

### Change 1: `Tile` - what it actually costs, and what was wrong in this document

An earlier revision of this section claimed the `Tile` output was
`[1,1,129,127,64]` = **4.2 MB per Tile, 16 per frame, ~1.5 GB of memcpy per
synthesis**. **That was wrong, and worth recording as a methodology failure.** I
derived `129` from the text-conditioner sequence length and never measured the
primed shape. `examples/shapes_probe.rs` shows the real node:

```
Tile /transformer/layers.0/self_attn/Tile
  in : 1x1x1x127x64 [8128] ; 5 [5]
  out: 1x1x3x127x64 [24384]     = 97,536 B
```

The primed KV cache is `offset = 127`, so the output is **97.5 KB, not 4.2 MB**;
16 nodes x 23 frames is **1.56 MB of traffic per frame, not 1.5 GB per synthesis**.
`4.2 MB` is exactly `1x1x129x127x64x4`, which is what the shape *would* be if the
sequence were 129 long - a plausible-looking number that was never checked.

The cost was therefore **not** bandwidth: 1.56 MB/frame at 337 ms/synthesis works
out to ~4.5 MB/s, which is ~1000x below memory bandwidth. The cost was the
implementation. `tile` decoded the flat output index with `r` integer divisions
per element *and* `T::new` zero-filled a buffer that was then fully overwritten.
Measured in isolation at the real shape (`examples/tilebench.rs`, min of 200):

```
naive   0.4396 ms/call
fast    0.0045 ms/call     <- 97.7x
=> 368 calls/synthesis: 161.8 ms -> 1.7 ms, saved ~160 ms
```

The rewrite copies whole innermost rows and advances the leading axes as an
odometer. The subtlety that cost me a bug: the odometer must iterate over
**output** extents and take the source offset *modulo* the source extents, because
a tile repeats the source block rather than walking past it. Comparing against
source extents instead produced correct results only when every `repeats[a] == 1`.
In-graph result: `Tile` **336.67 -> 6.80 ms**, `flow_lm_main` **728 -> 216 ms**.
Pinned by `tests/shape_tile.rs` (4 tests, differential against the naive oracle,
including `[1,2,3,4] x [2,1,5,1]` and `[5,1,6] x [1,7,1]` which are exactly the
cases the buggy version got wrong).

### Change 2: decoder `ConvTranspose` - also misdiagnosed first

An earlier revision said these were depthwise (`group=128`) and that the fix was a
dedicated depthwise kernel. **That was also wrong.** The real attributes:

```
/decoder/model.8/convtr  in 1x48x5760 ; w 48x24x8  ; group=1  stride=4
/decoder/model.5/convtr  in 1x96x1152 ; w 96x48x10 ; group=1  stride=5
/decoder/model.2/convtr  in 1x192x192 ; w 192x96x12; group=1  stride=6
```

`group=1` with `Cout = Cin/2`. The only depthwise node is `/upsample/convtr`
(`128x1x32`, group 128), which is ~0.6 ms and irrelevant. So the three hot stages
fell through to `conv_transpose_naive` because the GEMM dispatch required
`w.dims[1] == 1`, i.e. `Cout == 1` - not because they were depthwise.

The fix is `conv_transpose_gemm_wide`, which applies the kernel **per tap**: for
tap `k`, `out[i*stride + k, :] += X[i, :] @ W[:, :, k]`, a `[Lin,Cin]x[Cin,Cout]`
SGEMM. That is `K` GEMMs plus `K` strided row-accumulates, and because `K <= stride`
for every stage the taps written by different `i` never overlap, so the accumulate
is element-wise with no hazard. Measured in isolation (`examples/convcheck.rs`):

```
model.8  Cin=48  Cout=24 Lin=5760 K=8  s=4   naive 223.099 ms -> wide   3.214 ms   69.4x
model.5  Cin=96  Cout=48 Lin=1152 K=10 s=5   naive 227.488 ms -> wide   1.955 ms  116.3x
model.2  Cin=192 Cout=96 Lin=192  K=12 s=6   naive 174.218 ms -> wide   1.349 ms  129.2x
```

A per-tap GEMM sums in a different order than the scalar loop, so it is **not**
bit-identical: `err/peak` is 4.3e-7, 4.3e-7 and 1.1e-6 respectively, i.e. a few
hundred ULP. Comparing on per-element *relative* error is the wrong metric here and
initially made these look like failures (max_rel up to 0.32): a ConvTranspose output
passes through zero because overlap-add cancels taps, so `|a-b|/|b|` explodes at
those points while `max_abs` stays at 4e-7. Normalizing by the signal's peak is
scale-invariant and is what `tests/conv.rs` asserts. In-graph result:
`mimi_decoder` **3364 -> 723 ms attributed**.

The depthwise path was written anyway (`conv_transpose_depthwise`), since
`/upsample/convtr` is depthwise and the general path would otherwise serve it, but
it is not where the time was. Both are covered by `tests/conv.rs`.

### How the gates were re-run

`scripts/verify/gates.ps1` runs all five gates in one command and exits non-zero on
any failure, so each change is verified identically: per-node tolerance diff
(`cargo test pocket_diff`), flow-loop SNR on a shared `z`, decoder SNR on the same
latents, end-to-end correlation, and mel distance against the ORT-vs-ORT floor,
followed by the perf table. It stays on `$ErrorActionPreference = 'Continue'`
because cargo and the Python scripts write progress to stderr and PowerShell 5.1
turns any native-command stderr line into a terminating error under `Stop`.

Reproduce:
```
cargo run --release --example pocketprof -- <bundle_dir> "Hello, this is a test." \
  --voice ../voice_real --z ../ort_z.f32 --reps 8
```

---

## 6. The in-process drift: diagnosed

The symptom: the first synthesis in a process takes ~1.0 s, and later ones in the
same process take up to ~1.5 s. The question was whether this is **allocator
growth** or **recurrent state not being reset**. It is neither. Harness:
`examples/drift.rs`, which runs N synths back to back and reports wall time, RSS
before/after, live state bytes, and audio hash for each.

**Hypothesis 1, allocator growth: rejected.** RSS does not grow.

```
run   wall_s  rss_pre_MB  rss_post_MB     state_B  ms/frame   calib_ms
0      1.153        37.8        127.6     6413556     48.03       40.2
1      1.118       127.6        128.3     6413556     46.58       52.8
2      1.527       128.3        128.5     6413556     63.64       59.0
3      1.546       128.5        128.4     6413556     64.43       60.3
4      1.489       128.4        129.0     6413556     62.03       60.9
5      1.512       129.0        128.5     6413556     63.00       57.4
```

Wall time rises 1.32x while RSS sits flat at 128 MB from run 1 onward. The one
off-by-one is the first-touch cost of loading the model (37.8 -> 127.6 MB), which
happens once and then never again. If the allocator were the cause, RSS would climb
with the wall time; it does not.

**Hypothesis 2, state not reset: rejected.** All six synths produce
**bit-identical audio**:

```
run 0..5 audio hash = f0210cc67993c26a   (identical every run)
```

If the recurrent state were leaking between synths, run N would start from run N-1's
KV cache and the output would diverge - the int8 decoder is chaotic (16.9 dB SNR
from a 1e-5 latent perturbation, section 2), so any leak at all would show up
immediately. Identical hashes prove the reset is complete.

**Actual cause: CPU clock state, and the runtime is only the trigger.** The
decisive test is a calibration loop of pure integer ALU work that touches no model
memory and allocates nothing, run immediately after each synth:

```
[calib] cold, before any synth : 41.1 ms
run 0 (after 1st synth)        : 40.2 ms     <- still fast
run 1                          : 52.8 ms     <- transition
run 2..5                       : 57.4-60.9 ms <- settled, 1.45x slower
```

The unrelated loop slows by **1.45x**, the same factor as the synthesis (1.32x),
and it slows at the same moment. Control: the same loop run back to back with **no
model work at all** stays flat - `mean(first5) 39.70 ms`, `mean(last5) 39.63 ms`,
**ratio 1.00x** over 40 samples (`examples/driftctl.rs`). So the loop itself does not
drift; the model run changes the machine's state and the loop inherits it.

That signature - a fixed machine-level slowdown of ~1.45x that appears a few seconds
into sustained load, persists, and applies equally to code that shares no data with
the model - is CPU clock behaviour (boost expiry / thermal), not anything in the
runtime. The synthetic loop is a perfect witness because it has no allocator traffic,
no cache working set to speak of, and no state.

Consequences, and why this is not just an excuse:

- **The drift is a multiplier, not an additive cost.** Both the model and the
  calibration loop scale by the same factor, so relative comparisons within a run
  are still valid; only absolute times move.
- **Never compare a before/after across processes without repeating.** The first
  synth in a fresh process runs on a cold, un-throttled core and will look ~1.4x
  faster than any later one. That alone can invent an optimization that does not
  exist.
- **Prefer the minimum of N repetitions**, which is what `pocketprof` does, and
  prefer *isolated kernel microbenchmarks* for kernel claims - `examples/tilebench.rs`
  and `examples/convcheck.rs` measure one function at a time and are unaffected by
  state accumulated elsewhere in the pipeline.
- **The optimizations in section 5 were verified this way.** `Tile` and
  `ConvTranspose` were each measured in isolation at their real shapes (97.7x and
  69-129x), *and* re-confirmed in-graph via the gate runner. The in-graph deltas
  (336.67 -> 6.80 ms and 3364 -> 723 ms) are far larger than the 1.45x drift, so
  they survive it.

---

## 7. Status

- Milestones A and B: complete. Pipeline (`text_conditioner` -> `flow_lm_main` ->
  `flow_lm_flow` -> `mimi_decoder`) produces audio in Rust that matches ORT
  within the stated gates.
- Artifacts for listening, same text / voice / `z` (both 88,364 B, 44,160 samples,
  1.840 s, peak 0.0804):
  - `out_ort_real.wav`  sha256 `7101b3edfe5355360bbe175b4a050b6c7416a162a87a6a20b8d4ddee12ce2e0d`
  - `out_rust_real.wav` sha256 `5d932937d425e3a71c480beb37badddbc25d5eb263f708212a5f2aff86644271`
    (pre-optimization). **After the section 5 kernel changes the hash is
    `e3c78bc7f4f16f428e424de076306ba8e4f7cdc2f0fe352e7c47059a34c112ac`** and it is
    stable across repeated runs.
  - So the changes are **not** byte-preserving, and it is worth being precise about
    why: the `Tile` rewrite is bit-exact (it only reorders copies), but the
    `ConvTranspose` rewrite reorders the summation and moves outputs by a few
    hundred ULP (section 5). Those ULP reach the audio because the decoder is
    chaotic downstream of int8 quantization - the same reason ORT itself is not
    bit-stable across thread counts (section 2). The audio gates are unmoved
    (decoder SNR 48.18 dB, corr 0.9999921, mel 0.6356 dB vs 0.6355 before), so the
    difference is far below audibility, but it is real and the hash documents it.
- The two WAVs are **not** bit-identical to each other by construction (int8 chaos,
  section 2); they are close, not the same. Nothing here should be read as
  byte-exact.
- Performance: **0.981 s synthesis for 1.840 s of audio, 42.7 ms/frame against an
  80.0 ms budget - 1.87x faster than realtime, single-threaded.** Down from 2.856 s
  (1.55x *slower* than realtime) before the two kernel changes in section 5.
- Remaining headroom, measured after those changes: `mimi_decoder` is still 71.9%
  of the loop, and within it `MatMulInteger` is now 68% (491.99 ms) across 16 nodes.
  `flow_lm_main` is 23.5%, dominated by `Transpose` (100.87 ms, 46% of that graph).
  Both are now the honest next targets; neither has been touched.
- Memory: weights+state is 9.75 MiB, but the **resident peak is ~101 MiB** once
  intermediate activations are counted (section 4). `free_dead` already fixes that
  (96.1 MB -> 18.0 MB peak delta) and is off only to keep the differential test's
  teacher-forcing ability. Turning it on for synthesis is the obvious next change.
- Milestone C (port `mimi_encoder`, WAV reader, windowed-sinc resampler,
  `bos_before_voice` parse, priming) is **blocked on a listening check** of the
  two WAVs. The voice state used in every gate above came from ORT
  (`voice_real/state_*.npy`, 4,098,112 B), not from the Rust encoder, so the
  encoder path is currently unexercised in the pipeline.
- No kernel was changed to make an end-to-end gate pass. Both changes in section 5
  were made because the profile said they were the cost, and both were validated by
  differential tests against the pre-existing scalar oracles *before* the gates were
  re-run.

## 8. Status / next steps

- **Milestone B (synthesis): passed.** Tile and ConvTranspose rewrites are in, all
  five gates pass, synthesis is 0.981 s for 1.840 s of audio (1.87x realtime,
  single-threaded).
- **Milestone C (voice cloning): blocked on a ~35 dB encoder error.** The Rust
  `mimi_encoder` reproduces ORT's latents to 35.21 dB (corr 0.99985) on the
  reference clip, against an ORT-vs-ORT floor of 133 dB on the same graph, so the
  residual is ours and not int8 noise. Priming is exact (132.90 dB) when fed ORT's
  own latents, which localizes the whole loss to the encoder. End-to-end audio is
  -0.90 dB / corr 0.524 as a result.
- **The first bad node has not been found.** Two real kernel bugs were fixed on the
  way (`Where` took its output shape by rank instead of by broadcast, and
  broadcast a 0-length axis to 1 instead of 0), which moved the encoder from
  28.58 dB to 35.21 dB, but a smaller systematic error remains.
- Suggested next step: tighten the per-node gate in `runtime/tests/enc_nodes.rs`
  from 1e-3 to **1e-5 relative rms** and report the first node in topological order
  that exceeds it. The signature dump already ranks offenders, so this is a
  threshold change plus a look at the top of the list.
- **Encoder cost: ~167 s for a 10 s clip.** Unoptimized and expected - the encoder
  transformer runs 2000 positions with 8 heads, so its attention tensors are
  128 MB each, and `MatMulInteger`/`Transpose` were explicitly out of scope for
  this milestone. Synthesis itself is unaffected (1.51 s for 1.840 s of audio).
- Resident peak with `free_dead` on (step 4 of the milestone) was not measured; it
  is blocked behind the end-to-end gate.


---

## 9. Milestone C resolved: the encoder residual is the model's conditioning, not a bug

Closing evidence, produced by `cargo run --release --example clone_e2e` and
`--example enc_cond` (both in this tree). Same text, same noise, same flow loop
and decoder; the only difference is which encoder produced the 16 primed state
tensors.

| step | measurement |
|---|---|
| our f32 encoder vs ORT, latents | SNR **35.26 dB**, corr 0.9998512, max|diff| 1.89e-2 |
| encoder INPUT perturbed by 1e-7, latents | SNR **34.97 dB**, max|diff| 1.92e-2 |
| audio, ORT latents vs ours | SNR **-0.47 dB**, corr 0.387 |
| audio, ours vs ours-jittered-1e-7 | SNR **-3.93 dB**, corr **-0.080** |
| same state twice | **bit-identical** |

The control is the point. A 1e-7 relative jitter on the encoder *input* produces a
latent change (34.97 dB, max 1.92e-2) indistinguishable from our gap against ORT
(35.26 dB, max 1.886e-2), and produces *worse* audio decorrelation (corr -0.08)
than our actual difference (corr 0.387). So the audio divergence is a property of
the encoder -> priming -> flow -> decoder chain, not a defect in this
implementation: any f32 realization at this input size lands in the same place.
The 133 dB ORT-vs-ORT figure is available only to a bit-identical run, which is
not reachable across languages and accumulation orders.

Where the drift starts, from the per-node gate at 1e-7 (`enc_nodes`): nodes
0-75, the whole convolutional front end, are exact. The first node to leave 1e-7
is `/encoder_transformer/transformer/layers.0/norm1/LayerNormalization`, then it
grows ~100x per transformer layer. `LayerNormalization` now accumulates both
reductions in f64 (`kernels/nn.rs`); that moved the end-to-end encoder figure
from 35.21 to 35.26 dB, confirming the remaining residual is amplification and not
reduction error.

Consequence: the cloning path is **as correct as an independent f32
implementation can be**, and its remaining error is not reducible by fixing
kernels. The gate in `enc_gate.rs` is set at the measured floor (SNR > 30 dB,
corr > 0.99) for that reason, and states so.

Two real bugs were found and fixed getting here: `LayerNormalization` f32
reduction (above), and the harness assumption that the encoder emits
`latent_dim` (32) vectors when it emits `conditioning_dim` (112) - the
`[1, 437, 32]` vs `[1, 125, 112]` shape error.

A third, unrelated defect was found in `pocket_diff::full_graph_outputs`:
`eos_logit` is `[1, 1]`, and the gate applied `corr > 0.99` to it. Pearson
correlation of a single element divides by a zero variance and returns 0 by
construction, so that assert could never pass and the test failed on a tensor
whose actual error was 8.4e-2 on a value of magnitude ~5.9 (36.86 dB). The gate
now applies correlation only to tensors with more than one element. That one was
latent in the suite rather than caused by any kernel.

All 15 test suites pass. `enc_nodes` reports 368 nodes compared, 0 divergent.


## 10. Encoder elementwise paths: the first measured encoder win

Motivation: cloning a 10 s clip took 15.3 s, and 7.3 s of that was the
`mimi_encoder`. `encprof` attributed 13.4% of the encoder to five `Where` nodes
and 12.1% to five `Add` nodes, all shaped `[1,8,2000,2000]`.

The defect was in `elem::where_`. It resolved all three operands through a
broadcast-offset closure that recomputed the multi-index with two integer
divisions per dimension per output element, and it called that closure for the
condition as well. On a 32M-element mask that is the entire cost of the op. It
was worse than a slow loop: `where_` read the condition via `ints()`, which
widened a 32M-element Bool mask to 256 MB of i64 before the first element was
written.

Three flat fast paths now cover the shapes the encoder actually has (scalar
branch masked fill, the mirror of that, and both branches full). Each indexes
linearly and needs no division. `isnan` hoists the output slice out of the loop,
where it was calling `dm()` per element, and `logical` gained a same-shape byte
compare. `binary_f32_fast` gained a trailing-tile path for
`[1,8,2000,2000] + [2000,2000]`, which was also falling to the strided path.

The general paths are untouched and still serve every shape the fast paths do
not name, so this is an addition, not a rewrite.

Measured, interleaved A/B in one session (`A,B,A,B,...`, 5 rounds, both binaries
baked from a worktree with identical instrumentation):

| | p50 | min | max |
|---|---|---|---|
| before | 8714 ms | 8372 ms | 10351 ms |
| after | 6345 ms | 6130 ms | 6742 ms |

1.37x. Per-op under the same A/B: `Where` 1350 -> 138 ms, `Add` 1280 -> 84 ms,
`IsNaN` 501 -> 47 ms, `And` 292 -> 83 ms. Full cloning path 10.6 -> 8.6 s.

A correction worth keeping: the first version of this change was reported as
"10.8 -> 5.5 s (1.96x)" from runs in two different sessions. Rule 11 exists
precisely because that is not a measurement. The unmodified binary alone measures
7.4 to 11.2 s across runs on this laptop, so a cross-session ratio can be
manufactured out of drift. The commit message was amended to the interleaved
figure.

Correctness: latents bit-identical to before, cloned WAV byte-identical (peak
0.495, rms 0.0429), `enc_gate` still 37.68 dB, `enc_nodes` 0 divergent, full
suite 41/41. New tests in `tests/elem.rs` differential the new paths against the
general strided path, forcing it with I64 operands so the fast paths cannot
silently cover for it.

What is left: `Conv` is now the top encoder cost at ~1.8 s of the 6.3 s. It
already runs the AVX2 `sgemm` via `conv_im2col`; the unvectorized part is the
im2col panel build. Nothing depends on it being done.


## 11. Synth is now the bottleneck, and Transpose was 23% of it

The encoder work in section 10 left synthesis untouched, and synthesis is what
runs once per sentence instead of once per voice. Fresh profile
(`pocketprof --reps 5`, current tree):

| phase | ms | calls | ms/call | % of loop |
|---|---|---|---|---|
| `mimi_decoder` | 200.8 | 2 | 100.4 | **50.1%** |
| `flow_lm_main` | 175.1 | 21 | 8.3 | **43.7%** |
| `flow_lm_main(text)` | 11.3 | 1 | 11.3 | 2.8% |
| `flow_lm_flow` | 11.1 | 20 | 0.56 | 2.8% |
| TOTAL | 398.2 | | | |

20.05 ms/frame against an 80 ms budget, 3.99x realtime.

Top op, both graphs combined: **`Transpose` 92.43 ms, 50.8% of `flow_lm_main` and
23% of the whole frame loop.** The nodes are `[1,3,133,64] perm [0,1,3,2]` -
attention `K^T` - 40 of them per frame at 109 ns each.

### The kernel was indexed, not bandwidth-bound

`shape::transpose` recomputed an r-dimensional output index with one integer
division per dimension per element, then stored one element at a time:

```rust
for d in 0..r { idx[d] = rem / os[d]; rem %= os[d]; }
...
out.dm()[oi*esz..(oi+1)*esz].copy_from_slice(&x.d[xoff*esz..(xoff+1)*esz]);
```

On `[1,3,133,64]` that is four divisions per element *and* a store that hops
`rows*esz` bytes, so nearly every store lands in a cold destination line while
the source sweeps linearly. 43,840 elements is 175 KB, so the whole thing fits in
L2 - this was never a bandwidth problem, which is exactly what the old harness
comment claimed it had established.

`plain_transpose_2d` now recognises "identity prefix, then swap the trailing two
axes" and hands the shape to `block_transpose`, a 16x16 tiled walk. Each store
writes 16 contiguous f32 along a row that is already open. Every other perm,
every dtype with `esz <= 1`, and every rank-1 input keeps the general loop.

### Measurement

Microbench (`examples/trbench`, general loop embedded as the baseline):

```
[1,3,133,64] [0,1,3,2]   406.89 -> 66.52 us   6.12x
[1,3,64,133] [0,1,3,2]   371.62 -> 75.93 us   4.89x
[1,160,274]  [0,2,1]     601.81 -> 151.03 us  3.98x
[1,52,192]   [0,2,1]     112.19 -> 32.30 us   3.47x
[1,76,1096]  [0,2,1]    1319.12 -> 503.43 us  2.62x
```

maxdiff 0.0 on every case. A permutation is either exact or wrong; there is no
tolerance here.

In-graph, three interleaved runs per side: `Transpose` **102.78-147.56 ->
60.25-71.87 ms**. The whole-frame A/B (6 rounds) was 24.25 -> 20.91 ms/frame p50,
which points the right way but is inside this machine's noise (§6), so it is
reported and not leaned on.

### The old trbench was not measuring anything

Its two columns were `shape::transpose` on an F32 tensor and the same call on an
I32 copy, on the theory that the second would decline a fast path. There was no
fast path to decline, so **both columns ran the identical general loop** and the
`0.66x`-`1.27x` spread around 1.0 was pure noise. The header comment ("a
specialized fast path measured no better than the general one") was a conclusion
drawn from comparing code to itself, and it kept this op off the table. The
harness now embeds the general loop verbatim; a case that correctly bypasses the
fast path reports 1.26x, which is the honest noise floor to compare against.

### Gates

Unchanged, and checked individually: `enc_gate` 37.68 dB, `enc_nodes` 0
divergent, `pocket_diff` 0 failed, cloned WAV byte-identical (peak 0.495, rms
0.0429). `tests/transpose.rs` (6 tests) differentials against the embedded
general loop and includes non-trailing-pair perms that must bypass the fast path
plus an F64 case that must stay on it. Suite 47/47, clippy clean.

## 12. `Transpose` again: the fast path was real, but it was the wrong node

Section 11 claimed a blocked transpose fast path took the op from 97 ms to
58 ms. Both numbers were correct and neither was the cost. Re-measuring after
that commit put `Transpose` back at 82 ms of `flow_lm_main`, and the per-call
figure was ~101 us: the *pre*-fast-path kernel number. The reason is that the
hot nodes are not the ones the fast path recognised.

`plain_transpose_2d` only accepts a trailing-pair swap, i.e. perm `[0,1,3,2]`
on `[1,3,133,64]`. Instrumenting `transpose` to print each distinct
`(dtype, dims, perm)` once per process showed what the graph actually runs in
`flow_lm_main`, 21 frames per synthesis:

    [1, N, 1, 64]  perm [0,2,1,3]     <- dominant, N = 1..133
    [1, 3, N, 64]  perm [0,1,3,2]

The `[1,N,1,64] [0,2,1,3]` family swaps a length-1 axis with a length-N axis,
which moves no data at all, and it never reached the blocked path because the
perm is not a trailing-pair swap. It fell through to the general loop, which
pays two integer divisions and a modulus per output element to perform a
memcpy.

### What actually fixed it

Two independent things, and the second is the one that mattered:

1. `transpose` now detects a layout-identity permutation and returns an alias.
   An axis of length 1 carries no information, and a contiguous offset is
   unchanged when the surviving axes (dims > 1) keep their relative order,
   because a stride is the product of the dims that follow and a size-1 dim
   contributes 1 wherever it sits. For `[1,N,1,64] [0,2,1,3]` the strides match
   exactly, so `out.d = x.d.clone()` (an `Arc` bump, not a copy) is the answer.
2. The f32 `block_transpose` now runs an 8x8 AVX2 tile kernel (8 loads, 24
   shuffles, 8 stores per 64 elements) instead of 64 separate 4-byte moves. This
   is genuinely faster in isolation, 85.3 -> 13.3 us on `[1,3,133,64]`, bit-exact.

Only (1) moved the end-to-end number. With (2) alone, in-graph `Transpose` was
84 ms before and 81 ms after: the op was never bound by the copy, it was bound
by the index arithmetic in front of the copy. That is the same class of mistake
as section 11 and it is worth stating plainly: I optimised the kernel that the
profile named without first checking that the profile's name mapped onto the
code I was changing.

### Measured (interleaved A/B, 6 rounds x 3 reps, one session)

`scripts/bench/pocket_ab.py` alternates the two binaries process-by-process and
reports paired ratios. A = 16x16 byte tiles, B = identity collapse + AVX2 tile:

    clean          p50 0.470s -> 0.419s   ratio 0.891   (paired mean 0.882)
    ms/frame       p50 21.38  -> 19.05    ratio 0.891
    flow_lm_main   p50 187.3  -> 134.8    ratio 0.720
    Transpose op   p50 83.9   -> ~8.3     ~0.10 (the op all but disappears)

`flow_lm_main` is the target: 187 -> 135 ms, 28% off the largest graph in the
frame loop, and 12% off the whole synthesis (0.470 -> 0.419 s for 1.76 s of
audio, 22-23 frames).

### Two measurements that disagree, and which to believe

The microbench said 6.4x on the op; the interleaved A/B said 0.99x, i.e. the
whole change did nothing. Rule 11 says trust the A/B, and it was right: the
microbench was measuring a kernel the frame loop never called. When a per-op
win does not appear end-to-end, suspect the mapping from op name to code before
suspecting the benchmark.

### Gates

`gate.py` PASS on all three lengths (short corr 0.999999989, mid 0.999999963,
long 0.999997833), `enc_gate` 37.68 dB unchanged, `enc_nodes`/`pocket_diff`
clean, suite 50/50, clippy clean. `tests/transpose.rs` is now 9 tests and
covers the identity collapse directly (`size_one_axis_swaps_are_copies`, the
`[1,N,1,64] [0,2,1,3]` family plus three perms that must NOT take the copy
path), the 8x8 tile boundaries, and large-plane round trips.

### Step 0 of the speed plan: dispatch is not the problem

Before any of the above, the plan's own step 0 was to measure `Exec` dispatch
overhead, because `flow_lm_main` runs ~31-39k node evaluations per synthesis
through a `HashMap<String, T>`. Measured with `examples/dispatchsplit.rs`
(`Exec::acct` already splits kernel / dispatch / dequant per node):

    flow      kernel 199.8 ms   dispatch 13.5 ms   dequant 16.0 ms   39552 evals (5.1 us/node)
    decoder   kernel 231.6 ms   dispatch  1.0 ms   dequant  1.1 ms    1950 evals (118.8 us/node)

Dispatch is 14.5 ms of a 498 ms synthesis, **2.9%**. The planned name->slot
rewrite (`HashMap<String, T>` -> `Vec<Option<T>>`) could recover at most 2.6%,
so it fails rule 10's 3% bar and is dropped. Specs 2 and 4-6 were ranked on the
assumption that dispatch was the ceiling; that assumption is now measured false,
and the remaining cost is kernel-bound in `mimi_decoder` (50%) and, until
section 12, in this transpose path.

### Correction to the speed note in 427ae89

The commit message for 427ae89 says "at 0.90 the file is 1.1 s LONGER than 0.95
yet was reported as feeling faster, so past a point the pitch drop reads as
dragging". The observation is the listener's; that explanation was mine and is
not established. What was actually reported: the 0.95 file (19.12 s) was heard
as the slower of the two and the 0.90 file (20.18 s) as the faster. A longer file
sounding faster is not a resample artefact anyone measured here, and a mechanism
should not have been written into the record that no measurement supports.

What stands, measured: 0.95 is the accepted setting, the recipe is `claude` cut
to 5 s and then `speed.py --speed 0.95`, and the clip choice is the part with
evidence behind it (`ref_audit.py`: claude 1.03x the expected length, the other
nine clips 1.67x to 2.80x).

### Pitch-preserving stretch (`speed.py --mode phase`)

The `--speed` path above is a resample, so duration and pitch scale together:
0.95 drops F0 by 0.81 semitones, 0.90 by 1.74. That drop is the whole of the
"voice sounds lower" complaint. `--mode phase` replaces the resample with a phase
vocoder (STFT phase advance + identity phase locking, Laroche and Dolson 1999):
the time base changes, F0 does not.

Measured on `voice_out/claude_5s.wav` (F0 median 115.4 Hz), same source for all
four rows, autocorrelation F0 at 1024/256:

    file                        F0med    p5    p95    vs source
    claude_095_phase.wav        115.9   99.2  150.0    +0.08 semitones
    claude_090_phase.wav        115.9   99.6  149.1    +0.08
    claude_final_095.wav  (rate) 110.1   94.5  141.2    -0.81
    claude_090_rate.wav   (rate) 104.3   89.3  133.3    -1.74

Output lengths match the resample paths to one sample (19.116 s and 20.178 s).
A synthetic 200 Hz tone round-trips at 199.8-200.5 Hz for ratios 0.8, 1.0526,
1.1111 and 1.25, with `len(y) == round(len(x) * ratio)` exactly in all four.

**The first version was wrong and the gate caught it.** Clamping the window-sum
denominator at 1e-9 made the first 11 samples of a 20 s clip read as a peak of
0.831 when the input peaks at 0.341 - a step at the very start, the same shape as
the noise the frame loop's 5 ms fade-in exists to hide. The Hann window tapers to
zero at both ends, so the first and last `hop` samples have nothing like full
coverage and dividing by a clamped near-zero amplifies float residue. Fixed by
zero-padding the analysis input by `n_fft` on each side so the ramp sits over
silence, then trimming `pad * ratio` from the front and `len(x) * ratio` to
length; peak then matches the input at 0.341. If this is ever re-touched, check
the first 100 samples against the input peak, not just the interior.

It stays in `scripts/verify/` and not in the runtime: it is a post-processor over
a finished WAV, not inference, and the runtime has no business knowing about
playback rate.

### Is the output robotic because of us? No. Three controls.

The question that no differential gate answers: every gate here compares our math
to ONNX Runtime's math, so a model that sounds robotic passes every gate. Raised
directly and fairly. Settled with three measurements, all on the same voice state
(`voice_real`), the same z (ORT's, replayed through `--z`), the same text.

1. **The oracle sounds the same.** `python scripts/verify/pocket_ort_gen.py` on
   `claude`, 65 words: ORT's own WAV is 17.76 s, ours 18.16 s. Played back and
   compared, ORT's output was heard as "similar to ours, a bit more stable, not
   too good". The ceiling is the model, not the runtime: a compressed
   2M-parameter export at temperature 0.3 replaying 3.4 words/s. Nothing in
   `src/kernels/` changes that.

2. **We are as close to ORT as ORT is to itself.** Feed both paths the same voice
   state and the same 54-frame z sequence (`_cmp_ort.wav` vs `_cmp_rust.wav`):

       our runtime vs ORT           corr 0.742   SNR 2.85 dB   max|diff| 0.171
       ORT vs ORT, voice state      corr 0.778   SNR 3.60 dB   max|diff| 0.189
           nudged by 1e-7

   The control is the point. A 1e-7 relative jitter on the *primed voice state*
   moves ORT as far from its own output as we sit from it. There is no systematic
   instability to fix; we are on the same float32 noise floor ORT is on.

3. **The divergence is the walk, not a kernel.** Latents against ORT's, same run:
   frame 0 max|diff| **0.00000**, frame 10 0.08743, frame 40 2.11497. Frame 0
   exact means the encoder, priming and first flow step agree to the bit; the gap
   is float32 rounding amplified by 54 autoregressive steps. This is the same
   mechanism as the documented +-1-frame EOS drift (`enc_gate` 37.68 dB, `enc_nodes`
   0 divergent).

Consequence: "it sounds robotic" is not actionable in this runtime, and no amount
of speed work changes it. If naturalness is the goal it needs a different export
or a different model, and that is a modelling decision, not an inference one. What
*is* in reach, and only if a listener says we are worse than ORT on a blind A/B:
the int8 `mimi_decoder` path, chunk boundaries, and the 5 ms fade. Not the kernels.

The measurement that would settle naturalness rather than agreement is a
perceptual metric (UTMOS/DNSMOS/SQUIM, torch, scripts only) or a blind A/B scored
by a human. Neither exists in this repo yet. Correlations here mean "matches ORT",
never "sounds human", and should not be quoted as if they did.
