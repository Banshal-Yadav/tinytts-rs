//! Step 0 of the speed plan: is `Exec` dispatch overhead a real cost?
//!
//! `Exec::acct` already holds (kernel_ns, dispatch_ns, dequant_ns) accumulated in
//! `run` when `account` is set. `ta` brackets `eval`, `tb` brackets the `vals`
//! insert/remove that follows it, so the three numbers split one synthesis into
//! "math", "bookkeeping around the math", and "lazy weight expansion".
//!
//! Read here rather than in `pocketprof` because `pocketprof` also sets
//! `acct_all`/`acct_nodes`, which adds a timer per node and buries the split.
//! This example leaves `acct_min_ns` at 0 so no per-node timer is created; only
//! the two per-node phase timers run.
//!
//! Run:
//!   cargo run --release --example dispatchsplit -- <bundle_dir> <text> --voice <dir> [--reps N]

use std::time::Instant;
use tinytts::exec::Exec;
use tinytts::pocket::{read_npy, Bundle, Noise, Prof};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: dispatchsplit <bundle_dir> <text> --voice <dir> [--reps N]");
        std::process::exit(2);
    }
    let dir = a[1].clone();
    let text = a[2].clone();
    let mut voice_dir = format!("{dir}/voice");
    let mut reps = 5usize;
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--voice" => {
                voice_dir = a.get(i + 1).cloned().unwrap_or(voice_dir);
                i += 2;
            }
            "--reps" => {
                reps = a.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(reps);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let b = Bundle::load(&dir);
    let mut voice = Vec::new();
    for s in &b.meta.flow_lm_state {
        let n = read_npy(&format!("{voice_dir}/{}.npy", s.input_name));
        voice.push((s.input_name.clone(), npy_f32(&n, s.dtype)));
    }
    let dim = b.meta.latent_dim;

    let (n_main, n_flow, n_dec) = (
        b.flow_lm_main.g.nodes.len(),
        b.flow_lm_flow.g.nodes.len(),
        b.mimi_decoder.g.nodes.len(),
    );

    // Warm up so first-touch page faults and lazy weight expansion stay out of the
    // measured pass, then run exactly one instrumented synthesis so `acct` is the
    // split for that one synthesis and needs no division.
    let mut ex = Exec::new();
    let mut ed = Exec::new();
    let mut noise = Noise::new(20261026);
    let mut nf = |_f: usize| -> Vec<f32> { (0..dim).map(|_| noise.gaussian()).collect() };
    let _ = b.synthesize(&mut ex, &mut ed, &text, &voice, None, &mut nf, false);

    // `acct_all`/`acct_nodes` stay false and `acct_min_ns` stays 0: no per-node
    // timer, so the only instrumentation is the two phase timers per node.
    ex.account = true;
    ed.account = true;
    let mut prof = Prof::default();
    let mut noise = Noise::new(20261026);
    let mut nf = |_f: usize| -> Vec<f32> { (0..dim).map(|_| noise.gaussian()).collect() };
    let t0 = Instant::now();
    let audio = b.synthesize_prof(&mut ex, &mut ed, &text, &voice, None, &mut nf, false, &mut prof);
    let wall = t0.elapsed().as_secs_f64();
    ex.account = false;
    ed.account = false;

    let frames = prof.frames;
    let _ = (n_main, n_flow, n_dec);

    let ms = |ns: u64| ns as f64 / 1e6;
    println!(
        "frames={frames} audio={:.3}s wall={wall:.3}s",
        audio.len() as f64 / b.meta.sample_rate as f64
    );
    println!();
    println!(
        "{:<10} {:>10} {:>10} {:>10} {:>10}",
        "exec", "kernel ms", "dispatch ms", "dequant ms", "node evals"
    );
    for (label, e) in [("flow", &ex), ("decoder", &ed)] {
        let (k, d, q, evals) = (ms(e.acct[0]), ms(e.acct[1]), ms(e.acct[2]), e.acct[3]);
        println!("{label:<10} {k:>10.2} {d:>10.2} {q:>10.2} {evals:>10}");
        println!(
            "{:<10} {:>10} {:>10} {:>10}",
            "  ns/node",
            k * 1e6 / evals as f64,
            d * 1e6 / evals as f64,
            q * 1e6 / evals as f64
        );
    }
    let kd = ms(ex.acct[0] + ex.acct[1] + ex.acct[2] + ed.acct[0] + ed.acct[1] + ed.acct[2]);
    let disp = ms(ex.acct[1] + ed.acct[1]);
    println!();
    println!(
        "kernel+dispatch+dequant = {kd:.2} ms of a {:.2} ms synth ({:.1}%); dispatch alone is \
         {disp:.2} ms ({:.1}%)",
        wall * 1e3,
        kd / (wall * 1e3) * 100.0,
        disp / (wall * 1e3) * 100.0
    );
}

/// `.npy` -> `T`. Mirrors the helper in `examples/pocketprof.rs`.
fn npy_f32(n: &tinytts::pocket::Npy, dt: tinytts::onnx::Dt) -> tinytts::tensor::T {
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
        _ => {
            let mut t = tinytts::tensor::T::new(dt, n.shape.clone());
            t.dm().copy_from_slice(&n.data);
            t
        }
    }
}
