//! Isolated timing for `tile` at the shapes the flow transformer actually uses.
//! Machine drift makes whole-synthesis wall clock useless for a single kernel;
//! this measures the kernel alone over many reps and reports the MINIMUM.
//! Run: cargo run --release --example tilebench
use std::time::Instant;
use tinytts::kernels::shape;
use tinytts::tensor::T;

fn tile_naive(x: &T, repeats: &[i64]) -> T {
    let r = x.dims.len();
    let od: Vec<usize> = (0..r).map(|i| x.dims[i] * repeats[i] as usize).collect();
    let mut out = T::new(x.dt, od.clone());
    let xs = tinytts::tensor::strides(&x.dims);
    let os = tinytts::tensor::strides(&od);
    let esz = x.dt.size();
    let src = &x.d;
    let total = out.len();
    let dst = out.dm();
    let mut idx = vec![0usize; r];
    for oi in 0..total {
        let mut rem = oi;
        for d in 0..r {
            idx[d] = rem / os[d];
            rem %= os[d];
        }
        let mut soff = 0usize;
        for d in 0..r {
            soff += (idx[d] % x.dims[d]) * xs[d];
        }
        let s = soff * esz;
        dst[oi * esz..oi * esz + esz].copy_from_slice(&src[s..s + esz]);
    }
    out
}

fn bench<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best
}

fn main() {
    // The real node: in 1x1x1x127x64, repeats [1,1,3,1,1].
    let dims = vec![1usize, 1, 1, 127, 64];
    let reps = vec![1i64, 1, 3, 1, 1];
    let n: usize = dims.iter().product();
    let x = T::from_f32(dims.clone(), (0..n).map(|i| i as f32 * 0.01).collect());
    let reps_n = 200;

    let fast = bench(reps_n, || {
        std::hint::black_box(shape::tile(&x, &reps));
    });
    let slow = bench(reps_n, || {
        std::hint::black_box(tile_naive(&x, &reps));
    });
    let out = shape::tile(&x, &reps);
    let bytes = out.d.len();

    println!("shape   {:?} x {:?}", dims, reps);
    println!("out     {:?}  = {} B", out.dims, bytes);
    println!();
    println!("naive   {slow:.4} ms/call");
    println!("fast    {fast:.4} ms/call");
    println!("speedup {:.1}x", slow / fast);
    println!();
    // 16 Tile nodes x 23 frames = 368 calls per synthesis.
    let calls = 16.0 * 23.0;
    println!(
        "per synthesis (16 nodes x 23 frames = {calls} calls):\n  naive {:.1} ms   fast {:.1} ms   saved {:.1} ms",
        slow * calls,
        fast * calls,
        (slow - fast) * calls
    );
}
