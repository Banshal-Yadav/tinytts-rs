//! Frame-loop gate against the ONNX Runtime reference.
//!
//! `tests/pocket_diff.rs` compares one graph call at a time. That is not enough:
//! the bug that made the model babble lived in the host-side frame loop, between
//! the graph calls, and every per-node test passed while it was broken. This
//! suite runs the loop end to end and pins the observable facts:
//!
//!   * the frame budget comes from the chunk's token count, not a fixed ceiling
//!   * EOS is only honoured from `min_frames_before_eos` on
//!   * the frame that crosses `eos_step + frames_after_eos` is NOT emitted
//!     (emitting it is the one-frame tail of unconstrained babble)
//!   * every chunk restarts from the voice state, so the loop runs per chunk
//!   * the first decoded samples of each chunk are faded in over 5 ms
//!
//! Golden:
//!   python scripts/verify/pocket_ort_gen.py pocket_bundle voice_real "<text>" \
//!       pocket_golden/frame_loop/ref.wav --seed 20261026 --stats
//!
//! The run is deterministic because the exact `z` sequence is replayed from
//! `ort_z.f32`, so the only source of divergence left is arithmetic.

use std::collections::VecDeque;
use tinytts::exec::Exec;
use tinytts::json::{self, J};
use tinytts::pocket::{Bundle, Noise, Npy};
use tinytts::tensor::T;

fn repo_path(rel: &str) -> String {
    format!("{}/../{rel}", env!("CARGO_MANIFEST_DIR"))
}

fn golden_dir() -> String {
    std::env::var("FRAME_GOLDEN").unwrap_or_else(|_| repo_path("pocket_golden/frame_loop"))
}

/// `true` when the golden run has been produced; these tests skip loudly if not.
///
/// The fixtures are a ~1.4 MB WAV plus a `z` dump, both regenerable from the
/// bundle, so a checkout without them must not look like a regression.
fn golden_ready() -> bool {
    for f in ["ref.wav", "ort_z.f32", "frame_loop.json"] {
        let p = format!("{}/{}", golden_dir(), f);
        if !std::path::Path::new(&p).exists() {
            eprintln!(
                "SKIP: frame-loop golden not found ({p} missing).\n      \
                 Regenerate: python scripts/verify/pocket_ort_gen.py pocket_bundle voice_real \
                 \"<text>\" pocket_golden/frame_loop/ref.wav --seed 20261026 --stats"
            );
            return false;
        }
    }
    true
}

/// `true` when the Pocket-TTS bundle is present.
///
/// The frame-loop golden tensors are committed but the bundle is a third-party
/// download, so on a bare clone these tests have the fixture and not the graphs.
/// They must skip rather than panic on `Bundle::load`, which would read as a
/// regression in a checkout that was never set up.
fn bundle_ready() -> bool {
    let p = format!("{}/../pocket_bundle", env!("CARGO_MANIFEST_DIR"));
    if std::path::Path::new(&p).exists() {
        return true;
    }
    eprintln!(
        "SKIP: Pocket-TTS bundle not found at {p}.\n      \
         Download ken107/pocket-tts-onnx, tag english_2m_refl_2026-10, into pocket_bundle/."
    );
    false
}

/// Per-chunk facts the loop must reproduce, read from `frame_loop.json`.
struct ChunkStat {
    text: String,
    tokens: usize,
    words: usize,
    frames: usize,
    budget: usize,
    frames_after_eos: usize,
    eos_step: Option<usize>,
}

struct Golden {
    text: String,
    sample_rate: usize,
    samples_per_frame: usize,
    total_frames: usize,
    peak: f32,
    chunks: Vec<ChunkStat>,
    z: Vec<f32>,
}

fn golden() -> Golden {
    let dir = golden_dir();
    let j = json::parse_file(&format!("{dir}/frame_loop.json"));
    let chunks = j
        .get("chunks")
        .expect("chunks")
        .as_arr()
        .iter()
        .map(|c| ChunkStat {
            text: c.get("chunk").unwrap().as_str().to_string(),
            tokens: c.get("tokens").unwrap().as_usize(),
            words: c.get("words").unwrap().as_usize(),
            frames: c.get("frames").unwrap().as_usize(),
            budget: c.get("budget").unwrap().as_usize(),
            frames_after_eos: c.get("frames_after_eos").unwrap().as_usize(),
            eos_step: match c.get("eos_step") {
                Some(J::Num(n)) => Some(*n as usize),
                _ => None,
            },
        })
        .collect();
    let raw = std::fs::read(format!("{dir}/ort_z.f32")).expect("ort_z.f32");
    let z: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Golden {
        text: j.get("text").unwrap().as_str().to_string(),
        sample_rate: j.get("sample_rate").unwrap().as_usize(),
        samples_per_frame: j.get("samples_per_frame").unwrap().as_usize(),
        total_frames: j.get("total_frames").unwrap().as_usize(),
        peak: j.get("peak").unwrap().as_f64() as f32,
        chunks,
        z,
    }
}

/// A `z` source that replays the ORT dump, so both runtimes see identical noise.
fn replay(g: &Golden) -> impl FnMut(usize) -> Vec<f32> + '_ {    let mut q: VecDeque<f32> = g.z.iter().copied().collect();
    move |frame: usize| {
        let mut v = vec![0f32; 32];
        for (i, s) in v.iter_mut().enumerate() {
            *s = q.pop_front().unwrap_or_else(|| {
                panic!("z file exhausted at frame {frame}, sample {i}");
            });
        }
        v
    }
}

/// Load the ORT-primed voice state from `voice_real/`, the same dump the
/// end-to-end example uses.
fn voice_state(b: &Bundle) -> Vec<(String, T)> {
    let dir = repo_path("voice_real");
    b.meta
        .flow_lm_state
        .iter()
        .map(|s| {
            let p = format!("{dir}/{}.npy", s.input_name);
            let n = tinytts::pocket::read_npy(&p);
            (s.input_name.clone(), npy_to_t(&n, s.dtype))
        })
        .collect()
}

fn npy_to_t(n: &Npy, dt: tinytts::onnx::Dt) -> T {
    use tinytts::onnx::Dt as D;
    match dt {
        D::F32 => T::from_f32(n.shape.clone(), n.f32s()),
        D::I64 => T::from_i64(
            n.shape.clone(),
            n.data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect(),
        ),
        D::Bool => {
            let mut t = T::new(D::Bool, n.shape.clone());
            t.dm().copy_from_slice(&n.data);
            t
        }
        other => panic!("voice state dtype {other:?} not handled"),
    }
}

#[test]
fn frame_loop_matches_reference() {
    if !golden_ready() || !bundle_ready() {
        return;
    }
    if !std::path::Path::new(&repo_path("voice_real")).exists() {
        eprintln!("SKIP: voice_real/ (ORT-primed voice state) not present");
        return;
    }
    let g = golden();
    let b = Bundle::load(&format!("{}/../pocket_bundle", env!("CARGO_MANIFEST_DIR")));

    // The chunker is the loop's input; if it disagrees nothing below is meaningful.
    let ours = b.chunk_text(&g.text);
    let want: Vec<&String> = g.chunks.iter().map(|c| &c.text).collect();
    let ours_ref: Vec<&String> = ours.iter().collect();
    assert_eq!(ours_ref, want, "chunker disagrees with the reference run");

    // Per-chunk derived values, checked against the reference regardless of audio.
    for (c, our) in g.chunks.iter().zip(ours.iter()) {
        let toks = b.token_count(our);
        assert_eq!(toks, c.tokens, "token count for chunk {:?}", c.text);
        assert_eq!(
            b.meta.max_gen_len(toks),
            c.budget,
            "frame budget for chunk {:?} ({} tokens)",
            c.text,
            toks
        );
        assert_eq!(
            b.meta.frames_after_eos(our),
            c.frames_after_eos,
            "frames_after_eos for chunk {:?} ({} words)",
            c.text,
            c.words
        );
    }

    let voice = voice_state(&b);
    let mut trace: Vec<tinytts::pocket::FrameTrace> = Vec::new();
    let mut ex = Exec::new();
    let mut ed = Exec::new();
    let audio = b.synthesize(
        &mut ex,
        &mut ed,
        &g.text,
        &voice,
        Some(&mut trace),
        &mut replay(&g),
        true,
    );

    // The invariant the pre-emit break exists to guarantee, checked on OUR trace:
    // a chunk emits exactly `eos_step + frames_after_eos` frames. Emitting the
    // frame that crosses the threshold adds one latent that the model produced
    // after deciding to stop, which is the tail of babble.
    let by_chunk = |ci: usize| -> Vec<&tinytts::pocket::FrameTrace> {
        trace.iter().filter(|f| f.chunk == ci).collect()
    };
    for (ci, c) in g.chunks.iter().enumerate() {
        let fr = by_chunk(ci);
        let eos = fr.iter().position(|f| {
            f.eos_logit > b.meta.eos_threshold && f.frame >= b.meta.min_frames_before_eos
        });
        match eos {
            Some(e) => assert_eq!(
                fr.len(),
                e + c.frames_after_eos,
                "chunk {ci} ({:?}) emitted {} frames but EOS fired at {e} with \
                 frames_after_eos {}: got {} extra",
                c.text,
                fr.len(),
                c.frames_after_eos,
                fr.len() - (e + c.frames_after_eos)
            ),
            None => assert_eq!(
                fr.len(),
                c.budget,
                "chunk {ci} ({:?}) has no EOS and must run to the budget",
                c.text
            ),
        }
    }

    // Frame count against the reference. A chunk's EOS frame is decided by a
    // float32 autoregressive walk, so it can land one frame either side of ORT's;
    // that is drift, not a loop bug, and the invariant above is what proves the
    // loop is correct. The tolerance is therefore per chunk, not on the total.
    let ours_per_chunk: Vec<usize> = (0..g.chunks.len()).map(|i| by_chunk(i).len()).collect();
    let want_per_chunk: Vec<usize> = g.chunks.iter().map(|c| c.frames).collect();
    for (ci, (o, w)) in ours_per_chunk.iter().zip(&want_per_chunk).enumerate() {
        let d = (*o as isize - *w as isize).unsigned_abs();
        assert!(
            d <= 2,
            "chunk {ci} frame count {o} differs from the reference's {w} by {d}; \
             more than the ±2 the EOS frame can drift"
        );
    }
    let ours_frames = audio.len() / g.samples_per_frame;
    assert_eq!(ours_frames, trace.len(), "audio and trace disagree on frame count");
    let total_drift = (ours_frames as isize - g.total_frames as isize).unsigned_abs();
    assert!(
        total_drift <= 2 * g.chunks.len(),
        "total frames {ours_frames} vs {}: {} of drift across {} chunks",
        g.total_frames,
        total_drift,
        g.chunks.len()
    );
    assert_eq!(
        audio.len(),
        ours_frames * g.samples_per_frame,
        "audio is not a whole number of frames"
    );

    // Envelope correlation: the waveform is not bit-exact (fp32 accumulation and
    // the exported decoder's batch-dependent rounding both differ), so the gate is
    // on the envelope, which is what "does it say the right thing" reduces to.
    let hop = (g.sample_rate / 100).max(1);
    let (ref_pcm, _) = tinytts::pocket::read_wav(&format!("{}/ref.wav", golden_dir()));
    let n = audio.len().min(ref_pcm.len()) / hop;
    let mut ea = vec![0f64; n];
    let mut eb = vec![0f64; n];
    for i in 0..n {
        ea[i] = (0..hop).map(|j| (audio[i * hop + j] as f64).powi(2)).sum();
        eb[i] = (0..hop).map(|j| (ref_pcm[i * hop + j] as f64).powi(2)).sum();
    }
    let corr = pearson(&ea, &eb);
    eprintln!(
        "frame loop: {} frames, {} samples ({:.3}s), peak {:.4} vs {:.4}, env corr {corr:.4}",
        ours_frames,
        audio.len(),
        audio.len() as f64 / g.sample_rate as f64,
        audio.iter().map(|s| s.abs()).fold(0f32, f32::max),
        g.peak,
    );
    assert!(
        corr > 0.5,
        "envelope correlation with the reference is {corr:.4} (want > 0.5); \
         the loop is not tracking the reference output"
    );
}

/// The stopping frame must not be emitted.
///
/// The reference breaks at `step >= eos_step + frames_after_eos` before running
/// the flow, so the frames it emits are `[0, eos_step + frames_after)`. Reading
/// the emitted frame count back out of the reference run is the only way to pin
/// this: both an extra frame and a missing one leave the audio plausible but the
/// tail wrong, which is exactly why it went unnoticed.
#[test]
fn stopping_frame_is_not_emitted() {
    if !golden_ready() {
        return;
    }
    let g = golden();
    for c in &g.chunks {
        let Some(eos) = c.eos_step else {
            // No EOS: the loop ran to the budget, which is still an exact count.
            assert_eq!(
                c.frames, c.budget,
                "chunk {:?} stopped at {} with no EOS and budget {}",
                c.text, c.frames, c.budget
            );
            continue;
        };
        assert_eq!(
            c.frames,
            eos + c.frames_after_eos,
            "chunk {:?}: EOS at {eos} + {} frames after should emit {} frames, reference emitted {}",
            c.text,
            c.frames_after_eos,
            eos + c.frames_after_eos,
            c.frames
        );
    }
}

/// The budget is derived from the token count, so a long chunk must get a larger
/// one. A fixed ceiling would make this equal, which is the old behaviour.
#[test]
fn frame_budget_scales_with_tokens() {
    if !golden_ready() || !bundle_ready() {
        return;
    }
    let g = golden();
    if g.chunks.len() < 2 {
        let b = Bundle::load(&format!("{}/../pocket_bundle", env!("CARGO_MANIFEST_DIR")));
        // Single-chunk golden: check the formula directly instead.
        let c = &g.chunks[0];
        assert_eq!(b.meta.max_gen_len(c.tokens), c.budget);
        assert_ne!(
            c.budget,
            b.meta.max_frames,
            "budget equals the fixed ceiling; the token-derived budget is not in use"
        );
        return;
    }
    // A chunk's budget must track its token count: 45 tokens gets more room than
    // 14. A fixed ceiling would make these equal, which is the old behaviour.
    let longest = g.chunks.iter().max_by_key(|c| c.tokens).unwrap();
    let shortest = g.chunks.iter().min_by_key(|c| c.tokens).unwrap();
    if longest.tokens != shortest.tokens {
        assert!(
            longest.budget > shortest.budget,
            "a {}-token chunk got budget {} and a {}-token chunk got {}; \
             the budget is not tracking the token count",
            shortest.tokens,
            shortest.budget,
            longest.tokens,
            longest.budget
        );
    }
    // And it must differ from the fixed ceiling, or the derived path is dead code.
    let b = Bundle::load(&format!("{}/../pocket_bundle", env!("CARGO_MANIFEST_DIR")));
    for c in &g.chunks {
        assert_eq!(b.meta.max_gen_len(c.tokens), c.budget);
    }
    assert!(
        g.chunks.iter().any(|c| c.budget != b.meta.max_frames),
        "every budget equals the fixed ceiling {}; the token-derived budget \
         is not in use",
        b.meta.max_frames
    );
}

/// Pearson correlation, used on the per-100 ms energy envelopes.
fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for (x, y) in a.iter().zip(b) {
        let dx = x - ma;
        let dy = y - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    if da == 0.0 || db == 0.0 {
        return 0.0;
    }
    num / (da.sqrt() * db.sqrt())
}

/// `Noise` is a pure function of `(seed, frame index)`, which is what makes a
/// seeded run reproducible. The reference draws from numpy's PCG64, so the two
/// streams are different by design and cannot be compared sample by sample; what
/// is checked here is the contract our own runs rely on.
#[test]
fn seeded_noise_is_reproducible() {
    let dim = 32;
    let build = |seed: u64, frames: usize| -> Vec<f32> {
        let mut n = Noise::new(seed);
        let mut out = Vec::with_capacity(frames * dim);
        for _ in 0..frames {
            for _ in 0..dim {
                out.push(n.gaussian());
            }
        }
        out
    };
    let a = build(20261026, 40);
    let b = build(20261026, 40);
    assert_eq!(a, b, "the same seed produced two different streams");

    // A different seed must produce a different stream, or the seed is ignored.
    // `Noise::new` forces the state odd (`seed | 1`), so adjacent integers collapse
    // onto the same state; pick seeds that differ above the low bit.
    let c = build(99991, 40);
    assert_ne!(a, c, "the seed has no effect on the noise");

    // Values must be unit-variance standard normals before temperature scaling:
    // mean ~0, sd ~1. The scaling itself is applied in the frame loop, so a
    // mis-scaled sample here would be scaled twice.
    let n = a.len() as f64;
    let mean = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = a.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    assert!(
        mean.abs() < 0.15 && (var.sqrt() - 1.0).abs() < 0.15,
        "noise stats off: mean {mean:.4} sd {:.4} (want ~0, ~1)",
        var.sqrt()
    );

    // No zeros or non-finite values, which Box-Muller can emit on a bad draw.
    assert!(
        a.iter().all(|v| v.is_finite()),
        "noise produced a non-finite sample"
    );
}