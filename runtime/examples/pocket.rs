//! Pocket TTS end-to-end: text in, WAV out, using the ORT-dumped voice state.
//!
//! Steps: text -> tokenizer -> text_conditioner -> flow_lm_main (prime with the
//! voice state) -> per-frame flow_lm_main/flow_lm_flow -> batched mimi_decoder ->
//! WAV. Prints the full state allocation table so the working set is auditable.
//!
//! Run:
//!   cargo run --release --example pocket -- <bundle_dir> <text> <out.wav> [--voice <npy_dir>]
//!
//! With `--voice pocket_golden/voice` it uses the states ORT produced (the
//! golden reference), so this run isolates the pipeline from the encoder.

use std::time::Instant;
use tinytts::exec::Exec;
use tinytts::pocket::{read_npy, Bundle, Noise};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!(
            "usage: pocket <bundle_dir> <text> <out.wav> [--voice <dir>] [--ref <wav>] [--noise <seed>] [--z <file>] [--max-frames N]"
        );
        std::process::exit(2);
    }
    let dir = a[1].clone();
    let text = a[2].clone();
    let out = a[3].clone();
    let mut voice_dir: Option<String> = None;
    let mut ref_wav: Option<String> = None;
    let mut seed: u64 = 20261026;
    let mut max_frames: Option<usize> = None;
    let mut z_file: Option<String> = None;
    let mut i = 4;
    while i < a.len() {
        match a[i].as_str() {
            "--voice" => {
                voice_dir = a.get(i + 1).cloned();
                i += 2;
            }
            // `--ref clip.wav` runs the whole cloning path in Rust: WAV -> resample
            // to 24 kHz -> mimi_encoder -> prime. This is the alternative to
            // `--voice`, which loads a state that ONNX Runtime produced.
            "--ref" => {
                ref_wav = a.get(i + 1).cloned();
                i += 2;
            }
            "--noise" => {
                seed = a.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(seed);
                i += 2;
            }
            "--max-frames" => {
                max_frames = a.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            "--z" => {
                z_file = a.get(i + 1).cloned();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let t0 = Instant::now();
    let mut b = Bundle::load(&dir);
    if let Some(mf) = max_frames {
        b.meta.max_frames = mf;
    }
    println!("[pocket] bundle {dir}");
    println!(
        "[pocket] sample_rate={} frame_rate={} samples_per_frame={} latent_dim={} \
         conditioning_dim={} temperature={} eos_threshold={} frames_after_eos={} \
         max_token_per_chunk={}",
        b.meta.sample_rate,
        b.meta.frame_rate,
        b.meta.samples_per_frame,
        b.meta.latent_dim,
        b.meta.conditioning_dim,
        b.meta.temperature,
        b.meta.eos_threshold,
        b.meta.frames_after_eos,
        b.meta.max_token_per_chunk
    );
    let t_load = t0.elapsed();

    // State working-set accounting, per tensor.
    println!("\n[pocket] recurrent state (allocated once, reused per frame):");
    b.print_state_report();
    let (fb, mb) = b.state_bytes();
    let weights: usize = [
        &b.text_conditioner,
        &b.flow_lm_main,
        &b.flow_lm_flow,
        &b.mimi_decoder,
    ]
    .iter()
    .map(|m| {
        m.g.inits
            .iter()
            .map(|(_, t)| t.dims.iter().product::<usize>().max(1) * t.dt.size())
            .sum::<usize>()
    })
    .sum();
    println!(
        "  totals: flow_lm_main={} B, mimi_decoder={} B, state={} B, \
         weights(4 graphs)={} B, weights+state={} B ({:.2} MiB)",
        fb,
        mb,
        fb + mb,
        weights,
        weights + fb + mb,
        (weights + fb + mb) as f64 / 1048576.0
    );

    let mut ex = Exec::new();
    let mut ed = Exec::new();

    // Voice state: from disk (an ORT dump) or built here from the encoder.
    let voice = match &voice_dir {
        Some(vd) => {
            println!("\n[pocket] voice state from {vd} (ORT-dumped reference)");
            let mut v = Vec::new();
            for s in &b.meta.flow_lm_state {
                let p = format!("{vd}/{}.npy", s.input_name);
                let n = read_npy(&p);
                assert_eq!(n.shape, s.shape, "{p}: shape {:?} != {:?}", n.shape, s.shape);
                v.push((s.input_name.clone(), npy_to_t(&n, s.dtype)));
            }
            let bytes: usize = v
                .iter()
                .map(|(_, t)| t.dims.iter().product::<usize>() * t.dt.size())
                .sum();
            println!("[pocket] loaded {} state tensors, {bytes} B", v.len());
            v
        }
        None => {
            if let Some(rw) = &ref_wav {
                println!("\n[pocket] cloning voice from reference clip {rw} (Rust path)");
                let t = Instant::now();
                let (lat, st) = b.voice_from_ref_wav(&mut ex, rw);
                println!(
                    "[pocket] encoder -> latents {:?} ({} B), {} state tensors in {:?}",
                    lat.dims,
                    lat.dims.iter().product::<usize>() * 4,
                    st.len(),
                    t.elapsed()
                );
                st
            } else {
                let enc = b
                    .mimi_encoder
                    .as_ref()
                    .expect("bundle has no encoder and no --voice given");
                println!("\n[pocket] building voice state with mimi_encoder (self-cloned)");
                // Deterministic pseudo-speech: a few harmonics with an envelope, so the
                // encoder sees plausible frames rather than white noise.
                let n = 40 * b.meta.samples_per_frame;
                let sr = b.meta.sample_rate as f32;
                let audio: Vec<f32> = (0..n)
                    .map(|i| {
                        let t = i as f32 / sr;
                        let env = (std::f32::consts::PI * t / 3.2).sin().abs();
                        0.3 * env
                            * ((2.0 * std::f32::consts::PI * 120.0 * t).sin()
                                + 0.5 * (2.0 * std::f32::consts::PI * 240.0 * t).sin()
                                + 0.25 * (2.0 * std::f32::consts::PI * 360.0 * t).sin())
                    })
                    .collect();
                let lat = b.encode_voice(&mut ex, &audio);
                println!(
                    "[pocket] encoder -> latents {:?} ({} B)",
                    lat.dims,
                    lat.dims.iter().product::<usize>() * 4
                );
                let enc_model = enc;
                let _ = enc_model;
                b.prime_voice(&mut ex, lat)
            }
        }
    };

    // Frame loop.
    println!("\n[pocket] synthesizing {:?}", text);
    let t1 = Instant::now();
    let mut noise = Noise::new(seed);
    let dim = b.meta.latent_dim;
    let mut trace: Vec<tinytts::pocket::FrameTrace> = Vec::new();
    // `--z FILE` replays an externally generated noise sequence (raw f32,
    // [frames, dim]). That is what makes an A/B against ONNX Runtime meaningful:
    // both sides then draw the same z and differ only by arithmetic.
    let z_replay: Option<Vec<f32>> = z_file.as_ref().map(|p| {
        let raw = std::fs::read(p).unwrap_or_else(|e| panic!("read {p}: {e}"));
        println!(
            "[pocket] replaying z from {p} ({} frames)",
            raw.len() / 4 / dim
        );
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    });
    // `eos_logit` is computed through int8 chains and is chaotic: a 1e-7 change in
    // the voice state can move the EOS decision by a frame. When replaying a z file
    // that ONNX Runtime produced, our loop can therefore ask for one frame past the
    // end. That is expected, not a crash: reuse the final frame so the extra step
    // still decodes, and report the overrun so the A/B stays honest about it.
    let z_frames = z_replay.as_ref().map(|z| z.len() / dim).unwrap_or(0);
    let mut z_overrun = false;
    let mut noise_fn = |frame: usize| -> Vec<f32> {
        match &z_replay {
            Some(z) => {
                let last = z_frames.saturating_sub(1);
                let f = if frame > last {
                    if !z_overrun {
                        eprintln!(
                            "[pocket] note: reached frame {frame} but the z file has {z_frames} \
                             frames (0..{last}); reusing the last. Our EOS fired later than ONNX \
                             Runtime's on this input."
                        );
                        z_overrun = true;
                    }
                    last
                } else {
                    frame
                };
                z[f * dim..(f + 1) * dim].to_vec()
            }
            None => (0..dim).map(|_| noise.gaussian()).collect(),
        }
    };
    let audio = b.synthesize(
        &mut ex,
        &mut ed,
        &text,
        &voice,
        Some(&mut trace),
        &mut noise_fn,
        z_replay.is_some(),
    );
    let t_synth = t1.elapsed();

    // Dump the trace so scripts/verify/pocket_replay.py can push the same
    // conditioning and z through ONNX Runtime.
    if let Ok(p) = std::env::var("TRACE_OUT") {
        let mut s = String::from("{\"text\":");
        s.push_str(&{
            let mut o = String::from("\"");
            for c in text.chars() {
                match c {
                    '"' => o.push_str("\\\""),
                    '\\' => o.push_str("\\\\"),
                    c => o.push(c),
                }
            }
            o.push('"');
            o
        });
        s.push_str(",\"frames\":[");
        for (i, f) in trace.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!(
                "{{\"chunk\":{},\"frame\":{},\"eos_logit\":{},\"conditioning\":{},\"z\":{},\"latent\":{}}}",
                f.chunk,
                f.frame,
                f.eos_logit,
                fmt_f32s(&f.conditioning),
                fmt_f32s(&f.z),
                fmt_f32s(&f.latent)
            ));
        }
        s.push_str("]}");
        std::fs::write(&p, s).unwrap_or_else(|e| panic!("write {p}: {e}"));
        let mut raw = Vec::with_capacity(audio.len() * 4);
        for v in &audio {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        if let Ok(ap) = std::env::var("AUDIO_OUT") {
            std::fs::write(&ap, raw).unwrap_or_else(|e| panic!("write {ap}: {e}"));
        }
        // Latents as a plain float64 .npy is overkill; write f32 rows so the
        // replay/mel scripts can decode them in their own 12-frame batches.
        let mut lat = Vec::with_capacity(trace.len() * dim * 4);
        for f in &trace {
            for v in &f.latent {
                lat.extend_from_slice(&v.to_le_bytes());
            }
        }
        if let Ok(lp) = std::env::var("LATENTS_OUT") {
            std::fs::write(&lp, lat).unwrap_or_else(|e| panic!("write {lp}: {e}"));
        }
        println!("[pocket] wrote {p} ({} frames)", trace.len());
    }

    let secs = audio.len() as f64 / b.meta.sample_rate as f64;
    let rtf = secs / t_synth.as_secs_f64();
    println!(
        "\n[pocket] load={t_load:?} synth={t_synth:?} audio={secs:.3}s rtf={rtf:.1}x \
         samples={}",
        audio.len()
    );
    let peak = audio.iter().fold(0f32, |m, v| m.max(v.abs()));
    let rms = (audio.iter().map(|v| (v * v) as f64).sum::<f64>() / audio.len().max(1) as f64).sqrt();
    let nan = audio.iter().filter(|v| v.is_nan()).count();
    println!("[pocket] peak={peak:.4} rms={rms:.5} nan={nan}");
    tinytts::pocket::write_wav(&out, &audio, b.meta.sample_rate as u32);
    println!("[pocket] wrote {out} ({} samples, {:.3}s)", audio.len(), secs);
}

fn fmt_f32s(v: &[f32]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{x:.9}"));
    }
    s.push(']');
    s
}

fn npy_to_t(n: &tinytts::pocket::Npy, dt: tinytts::onnx::Dt) -> tinytts::tensor::T {
    use tinytts::onnx::Dt as D;
    match dt {
        D::F32 => {
            let mut t = tinytts::tensor::T::new(D::F32, n.shape.clone());
            t.fm().copy_from_slice(&n.f32s());
            t
        }
        D::I64 => {
            let v: Vec<i64> = n
                .data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect();
            tinytts::tensor::T::from_i64(n.shape.clone(), v)
        }
        D::Bool => {
            let mut t = tinytts::tensor::T::new(D::Bool, n.shape.clone());
            t.dm().copy_from_slice(&n.data);
            t
        }
        other => panic!("voice state dtype {other:?}"),
    }
}
