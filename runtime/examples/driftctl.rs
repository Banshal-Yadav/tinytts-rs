//! Control experiment for the drift: run ONLY the pure-ALU calibration loop,
//! back to back, with no model work at all.
//!
//! If this alone slows down over the same wall-clock window, the drift is machine
//! state (clock or contention) and has nothing to do with the runtime. If it stays
//! flat, something the model does is responsible and the search continues.
//!
//! It also reports process CPU time vs wall time. wall >> cpu means the thread was
//! descheduled (contention); wall ~= cpu means it ran the whole time and the
//! slowdown is a lower clock.
//!
//! Run: cargo run --release --example driftctl [samples]

use std::time::Instant;

// Process CPU time, to separate "the thread was descheduled" (wall >> cpu) from
// "the core ran slower" (wall ~= cpu).
#[cfg(windows)]
fn cpu_secs() -> f64 {
    // GetProcessTimes via the Win32 API, declared directly to avoid a dependency.
    #[repr(C)]
    #[derive(Default)]
    struct Filetime {
        lo: u32,
        hi: u32,
    }
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(
            h: isize,
            creation: *mut Filetime,
            exit: *mut Filetime,
            kernel: *mut Filetime,
            user: *mut Filetime,
        ) -> i32;
    }
    fn to_u64(f: &Filetime) -> u64 {
        ((f.hi as u64) << 32) | f.lo as u64
    }
    unsafe {
        let h = GetCurrentProcess();
        let mut c = Filetime::default();
        let mut e = Filetime::default();
        let mut k = Filetime::default();
        let mut u = Filetime::default();
        if GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) == 0 {
            return 0.0;
        }
        // 100 ns units.
        (to_u64(&k) + to_u64(&u)) as f64 * 1e-7
    }
}

#[cfg(not(windows))]
fn cpu_secs() -> f64 {
    0.0
}

fn work(iters: u64) -> u64 {
    let mut acc: u64 = 0x9E3779B97F4A7C15;
    for i in 0..iters {
        acc ^= acc >> 33;
        acc = acc.wrapping_mul(0xFF51AFD7ED558CCD);
        acc ^= acc >> 29;
        acc = acc.wrapping_add(i);
    }
    std::hint::black_box(acc)
}

fn main() {
    let samples: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let iters = 20_000_000u64;

    println!("control: pure-ALU loop only, {samples} back-to-back samples");
    println!(
        "{:<6} {:>10} {:>10} {:>10}",
        "i", "wall_ms", "cpu_ms", "cpu/wall"
    );
    let mut best = f64::INFINITY;
    let mut all = Vec::new();
    let t0 = Instant::now();
    for i in 0..samples {
        let c0 = cpu_secs();
        let t = Instant::now();
        work(iters);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let cpu = (cpu_secs() - c0) * 1e3;
        best = best.min(ms);
        all.push(ms);
        println!("{:<6} {:>10.2} {:>10.2} {:>10.3}", i, ms, cpu, cpu / ms);
    }
    let total = t0.elapsed().as_secs_f64();

    println!();
    let first = all[0];
    let last = *all.last().unwrap();
    let mean_early: f64 = all[..all.len().min(5)].iter().sum::<f64>() / all.len().min(5) as f64;
    let mean_late: f64 = all[all.len().saturating_sub(5)..].iter().sum::<f64>() / 5.0;
    println!(
        "first {first:.2} ms  last {last:.2} ms  min {best:.2} ms  ratio last/min {:.2}x",
        last / best
    );
    println!(
        "mean(first5) {mean_early:.2} ms  mean(last5) {mean_late:.2} ms  ratio {:.2}x",
        mean_late / mean_early
    );
    println!("total wall {total:.2} s for {samples} samples");
}
