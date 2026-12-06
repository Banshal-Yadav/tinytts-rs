//! Diagnose the in-process drift: first synth fast, later synths slower.
//!
//! Two hypotheses are separable:
//!   H1 ALLOCATOR - each synth allocates fresh tensors and never returns memory to
//!      the OS, so RSS grows and every later synth pays page faults / worse
//!      locality. Signature: time tracks RSS, and resetting state does not help.
//!   H2 STATE     - recurrent state is not reset between synths, so the KV cache
//!      is longer and the work per frame grows. Signature: the per-frame time
//!      *inside* a synth climbs with frame index, and state byte size grows.
//!
//! The test runs N synths in one process and reports, for each: wall, RSS before
//! and after, state bytes, and the first/last frame time. It then runs the same N
//! synths but drops and rebuilds the whole Exec each time (fresh allocations, but
//! the same allocator), to see whether reuse of the Exec is what degrades.
//!
//! Run: cargo run --release --example drift -- <bundle> [N]

use std::time::Instant;
use tinytts::pocket::{fresh_state, read_npy, Bundle, Noise};
use tinytts::tensor::T;

fn npy_to_t(n: &tinytts::pocket::Npy, dt: tinytts::onnx::Dt) -> T {
    use tinytts::onnx::Dt as D;
    match dt {
        D::F32 => {
            let mut t = T::new(D::F32, n.shape.clone());
            t.fm().copy_from_slice(&n.f32s());
            t
        }
        D::I64 => T::from_i64(
            n.shape.clone(),
            n.data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect(),
        ),
        _ => {
            let mut t = T::new(dt, n.shape.clone());
            t.dm().copy_from_slice(&n.data);
            t
        }
    }
}

fn rss_kb() -> u64 {
    // Windows: read the working set via the process memory counters. Avoid a
    // crate dependency by shelling out to PowerShell once per sample; the sample
    // count is tiny so the cost does not perturb the measurement.
    let pid = std::process::id();
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "(Get-Process -Id {pid}).WorkingSet64"
            ),
        ])
        .output();
    match out {
        Ok(o) => String::from_utf8_lossy(&o.stdout)
            .trim()
            .parse::<u64>()
            .map(|b| b / 1024)
            .unwrap_or(0),
        Err(_) => 0,
    }
}

/// A fixed, cache-resident, integer-heavy loop. Deliberately unrelated to the
/// model: it touches no model memory and allocates nothing, so if it slows down
/// in lockstep with the synths then the slowdown is the machine (clock/thermal),
/// not the code under test.
fn cpu_calibration() -> f64 {
    let t = Instant::now();
    let mut acc: u64 = 0x9E3779B97F4A7C15;
    for i in 0..20_000_000u64 {
        acc ^= acc >> 33;
        acc = acc.wrapping_mul(0xFF51AFD7ED558CCD);
        acc ^= acc >> 29;
        acc = acc.wrapping_add(i);
    }
    std::hint::black_box(acc);
    t.elapsed().as_secs_f64() * 1e3
}

fn fnv1a(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn main() {
    let dir = std::env::args().nth(1).expect("bundle dir");
    let n: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let text = "Hello, this is a test.";

    println!("=== drift: {n} synths in one process ===");
    println!(
        "{:<5} {:>9} {:>10} {:>10} {:>12} {:>10} {:>10}",
        "run", "wall_s", "rss_pre_MB", "rss_post_MB", "state_B", "ms/frame", "calib_ms"
    );

    // --- Phase 1: one Bundle + one Exec, reused. This is the reported symptom.
    let b = Bundle::load(&dir);
    // Same voice state the gate runner uses: the ORT dump, so priming is fixed.
    let voice: Vec<(String, T)> = b
        .meta
        .flow_lm_state
        .iter()
        .map(|s| {
            let p = format!("../voice_real/{}.npy", s.input_name);
            let t = match std::fs::read(&p) {
                Ok(_) => npy_to_t(&read_npy(&p), s.dtype),
                Err(_) => fresh_state(s),
            };
            (s.input_name.clone(), t)
        })
        .collect();
    let mut ex = tinytts::exec::Exec::new();
    let mut ed = tinytts::exec::Exec::new();
    // Baseline calibration BEFORE any model work. If this is already ~40 ms and
    // the post-synth samples are ~58 ms, the step happens because of the synth and
    // not because of process age.
    println!("[calib] cold, before any synth: {:.1} ms", cpu_calibration());
    println!();
    let mut walls1 = Vec::new();
    for run in 0..n {
        let pre = rss_kb();
        let t = Instant::now();
        let mut noise = Noise::new(1234);
        let dim = b.meta.latent_dim;
        let audio = b.synthesize(
            &mut ex,
            &mut ed,
            text,
            &voice,
            None,
            &mut |_f: usize| (0..dim).map(|_| noise.gaussian()).collect(),
            false,
        );
        let wall = t.elapsed().as_secs_f64();
        let post = rss_kb();
        let (sf, sm) = b.state_bytes();
        let state = sf + sm;
        let frames = (audio.len() as f64 / 1920.0).max(1.0);
        walls1.push(wall);
        // Determinism check: if recurrent state were not reset between synths,
        // run N would start from run N-1's KV cache and the audio would diverge.
        // A stable hash across runs proves the reset is complete.
        let h = fnv1a(&audio);
        // Calibrate right after the synth, while the CPU is still hot.
        let calib = cpu_calibration();
        println!(
            "{:<5} {:>9.3} {:>10.1} {:>10.1} {:>12} {:>10.2} {:>10.1}  {h:016x}",
            run,
            wall,
            pre as f64 / 1024.0,
            post as f64 / 1024.0,
            state,
            wall * 1e3 / frames,
            calib
        );
    }

    // --- Phase 2: rebuild the Execs each time. If the drift is allocator
    // fragmentation this should behave the same; if it is leaked state in the
    // Exec, this should be flat.
    println!();
    println!("--- phase 2: fresh Exec each synth (same Bundle) ---");
    println!(
        "{:<5} {:>9} {:>10} {:>10} {:>12}",
        "run", "wall_s", "rss_pre_MB", "rss_post_MB", "state_B"
    );
    let mut walls2: Vec<f64> = Vec::new();
    for run in 0..n {
        let mut ex2 = tinytts::exec::Exec::new();
        let mut ed2 = tinytts::exec::Exec::new();
        let pre = rss_kb();
        let t = Instant::now();
        let mut noise = Noise::new(1234);
        let dim = b.meta.latent_dim;
        let _audio = b.synthesize(
            &mut ex2,
            &mut ed2,
            text,
            &voice,
            None,
            &mut |_f: usize| (0..dim).map(|_| noise.gaussian()).collect(),
            false,
        );
        let wall = t.elapsed().as_secs_f64();
        let post = rss_kb();
        walls2.push(wall);
        let (sf, sm) = b.state_bytes();
        println!(
            "{:<5} {:>9.3} {:>10.1} {:>10.1} {:>12}",
            run,
            wall,
            pre as f64 / 1024.0,
            post as f64 / 1024.0,
            sf + sm
        );
    }

    println!();
    let f = walls1[0];
    let l = *walls1.last().unwrap();
    println!(
        "phase 1 (reused Exec): first {f:.3}s  last {l:.3}s  ratio {:.2}x",
        l / f
    );
    let f2 = walls2[0];
    let l2 = *walls2.last().unwrap();
    println!(
        "phase 2 (fresh  Exec): first {f2:.3}s  last {l2:.3}s  ratio {:.2}x",
        l2 / f2
    );
    std::process::exit(0);
}
