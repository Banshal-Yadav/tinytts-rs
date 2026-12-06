//! Measure the intermediate-activation peak: how much memory the live tensor set
//! (`Exec::vals`) occupies during a synthesis, with and without dead-tensor freeing.
//!
//! The runtime keeps every node output in `vals` for the whole graph invocation
//! unless `free_dead` is set, so the peak is the sum of all intermediate tensor
//! sizes, not just the weights. This reports both, plus sampled peak RSS.
//!
//! Run: cargo run --release --example peakmem -- <bundle>

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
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
    let pid = std::process::id();
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &format!("(Get-Process -Id {pid}).WorkingSet64")])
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

/// Total bytes held by `vals` right now: this is the live intermediate set.
fn vals_bytes(ex: &tinytts::exec::Exec) -> usize {
    ex.vals
        .values()
        .map(|t| t.dims.iter().product::<usize>() * t.dt.size())
        .sum()
}

fn main() {
    let dir = std::env::args().nth(1).expect("bundle dir");
    let text = "Hello, this is a test.";

    let b = Bundle::load(&dir);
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

    let (sf, sm) = b.state_bytes();
    // Sum the initializer bytes of all loaded graphs.
    let mut wbytes = 0usize;
    for g in [
        Some(&b.text_conditioner),
        Some(&b.flow_lm_main),
        Some(&b.flow_lm_flow),
        Some(&b.mimi_decoder),
        b.mimi_encoder.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        for (_nm, t) in &g.g.inits {
            wbytes += t.dims.iter().product::<usize>() * t.dt.size();
        }
    }
    println!("=== intermediate-activation peak ===");
    println!("weights (all graphs) = {:>10} B", wbytes);
    println!("recurrent state      = {:>10} B", sf + sm);
    println!();

    for &free_dead in &[false, true] {
        let mut ex = tinytts::exec::Exec::new();
        let mut ed = tinytts::exec::Exec::new();
        ex.free_dead = free_dead;
        ed.free_dead = free_dead;

        // Sample peak RSS in the background while the synth runs.
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(0));
        let s2 = stop.clone();
        let p2 = peak.clone();
        let sampler = std::thread::spawn(move || {
            while !s2.load(Ordering::Relaxed) {
                let r = rss_kb();
                p2.fetch_max(r, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        });

        let base = rss_kb();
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
        stop.store(true, Ordering::Relaxed);
        sampler.join().unwrap();

        let live_flow = vals_bytes(&ex);
        let live_dec = vals_bytes(&ed);
        let pk = peak.load(Ordering::Relaxed);
        println!(
            "free_dead = {:<5}  wall {:.3}s  frames {}",
            free_dead,
            wall,
            audio.len() / 1920
        );
        println!(
            "  live vals at end : flow_lm_main {:>10} B   mimi_decoder {:>10} B   sum {:>10} B",
            live_flow,
            live_dec,
            live_flow + live_dec
        );
        println!(
            "  peak RSS         : {:>10.1} MB   (baseline {:.1} MB, delta {:.1} MB)",
            pk as f64 / 1024.0,
            base as f64 / 1024.0,
            (pk.saturating_sub(base)) as f64 / 1024.0
        );
        println!();
    }
}
