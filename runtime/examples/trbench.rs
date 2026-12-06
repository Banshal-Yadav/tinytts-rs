//! Microbenchmark the transpose kernel on the shapes the graphs use.
//!
//! The general path is embedded here verbatim as `general` so the comparison is
//! real. An earlier version of this harness built an I32 copy of the input and
//! called `shape::transpose` on it, which runs the *same* general loop: both
//! columns measured identical code and the "speedup" column was noise around
//! 1.0x. Do not reintroduce that.
//!
//! Run: cargo run --release --example trbench

use std::time::Instant;
use tinytts::kernels::shape;
use tinytts::onnx::Dt;
use tinytts::tensor::{strides, T};

/// The pre-fast-path implementation, kept as the oracle and the baseline.
fn general(x: &T, p2: &[i64]) -> T {
    let xr = x.dims.len();
    let r = p2.len().max(xr);
    let od: Vec<usize> = p2.iter().map(|&p| x.dims[p as usize]).collect();
    let mut out = T::new(Dt::F32, od.clone());
    let xs = strides(&x.dims);
    let os = strides(&od);
    let esz = x.dt.size();
    let mut idx = vec![0usize; r];
    for oi in 0..out.len() {
        let mut rem = oi;
        for d in 0..r {
            idx[d] = rem / os[d];
            rem %= os[d];
        }
        let mut xoff = 0usize;
        for d in 0..r {
            xoff += idx[d] * xs[p2[d] as usize];
        }
        out.dm()[oi * esz..(oi + 1) * esz].copy_from_slice(&x.d[xoff * esz..(xoff + 1) * esz]);
    }
    out
}

fn maxdiff(a: &T, b: &T) -> f32 {
    let (av, bv) = (a.f(), b.f());
    if av.len() != bv.len() {
        return f32::INFINITY;
    }
    let mut m = 0f32;
    for i in 0..av.len() {
        m = m.max((av[i] - bv[i]).abs());
    }
    m
}

fn bench(dims: Vec<usize>, perm: Vec<i64>, iters: usize) -> (f64, f64, f32) {
    let n: usize = dims.iter().product();
    let v: Vec<f32> = (0..n).map(|i| (i % 17) as f32 * 0.01).collect();
    let x = T::from_f32(dims.clone(), v);

    for _ in 0..5 {
        std::hint::black_box(shape::transpose(&x, &perm));
        std::hint::black_box(general(&x, &perm));
    }
    let t = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(shape::transpose(&x, &perm));
    }
    let fast = t.elapsed().as_secs_f64() / iters as f64 * 1e6;

    let t = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(general(&x, &perm));
    }
    let gen = t.elapsed().as_secs_f64() / iters as f64 * 1e6;

    let d = maxdiff(&shape::transpose(&x, &perm), &general(&x, &perm));
    (fast, gen, d)
}

fn main() {
    let cases: Vec<(Vec<usize>, Vec<i64>)> = vec![
        // the hot attention K^T nodes: [1,3,133,64] perm [0,1,3,2]
        (vec![1, 3, 133, 64], vec![0, 1, 3, 2]),
        (vec![1, 3, 64, 133], vec![0, 1, 3, 2]),
        (vec![1, 52, 192], vec![0, 2, 1]),
        (vec![1, 160, 274], vec![0, 2, 1]),
        (vec![1, 274, 160], vec![0, 2, 1]),
        (vec![1, 76, 1096], vec![0, 2, 1]),
        (vec![3, 2], vec![1, 0]),
        (vec![1, 192, 1], vec![0, 2, 1]),
        // not a trailing-pair swap: must stay on the general path
        (vec![1, 52, 4, 64], vec![0, 2, 3, 1]),
    ];
    println!(
        "{:>22} {:>16} {:>10} {:>10} {:>9} {:>10}",
        "dims", "perm", "new us", "gen us", "speedup", "maxdiff"
    );
    for (dims, perm) in cases {
        let n: usize = dims.iter().product();
        let iters = if n < 100_000 { 2000 } else { 200 };
        let (f, g, d) = bench(dims.clone(), perm.clone(), iters);
        println!(
            "{:>22} {:>16} {:>10.2} {:>10.2} {:>8.2}x {:>10.3e}",
            format!("{dims:?}"),
            format!("{perm:?}"),
            f,
            g,
            g / f,
            d
        );
        assert_eq!(d, 0.0, "transpose mismatch for {dims:?} {perm:?}");
    }
}