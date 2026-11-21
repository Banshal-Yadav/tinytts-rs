//! Differential tests for `Tile`, plus the odometer arithmetic the fast path uses.
//!
//! `Tile` runs 16 times per frame in the flow transformer's attention. Its naive
//! form was the largest op in `flow_lm_main` (336.67 ms/synthesis) because it did
//! `r` integer divisions per output element and zero-filled a buffer it then
//! overwrote. The fast form copies whole innermost rows and advances the leading
//! axes as an odometer.
//!
//! The subtlety that matters for correctness: the odometer iterates over **output**
//! extents and takes the source offset *modulo* the source extents, because a tile
//! repeats the source block rather than walking past it. An earlier version
//! compared against source extents and was wrong whenever `repeats[a] > 1`; the
//! `[1,2,3,4] x [2,1,5,1]` and `[5,1,6] x [1,7,1]` cases below are exactly what
//! caught it.

use tinytts::kernels::shape;
use tinytts::tensor::strides;
use tinytts::tensor::T;

/// The original scalar-loop implementation, kept verbatim as the oracle.
fn tile_naive(x: &T, repeats: &[i64]) -> T {
    let r = x.dims.len();
    let od: Vec<usize> = (0..r).map(|i| x.dims[i] * repeats[i] as usize).collect();
    let mut out = T::new(x.dt, od.clone());
    let xs = strides(&x.dims);
    let os = strides(&od);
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

fn check(dims: Vec<usize>, reps: Vec<i64>) {
    let n: usize = dims.iter().product();
    let x = T::from_f32(dims.clone(), (0..n).map(|i| i as f32 * 0.5 - 3.0).collect());
    let fast = shape::tile(&x, &reps);
    let slow = tile_naive(&x, &reps);
    assert_eq!(fast.dims, slow.dims, "dims for {dims:?} x {reps:?}");
    assert!(
        fast.d == slow.d,
        "payload for {dims:?} x {reps:?}: first diff at {:?}",
        fast.f()
            .iter()
            .zip(slow.f())
            .position(|(a, b)| a != b)
    );
}

/// The exact shape the flow transformer's attention uses with the primed state:
/// `[1,1,1,127,64]` tiled by `[1,1,3,1,1]` -> `[1,1,3,127,64]` (97,536 B).
#[test]
fn real_attention_shape() {
    check(vec![1, 1, 1, 127, 64], vec![1, 1, 3, 1, 1]);
    check(vec![1, 1, 1, 127, 64], vec![1, 1, 1, 1, 1]);
    // The unprimed (offset = 0) shape, which profiling must not be run against.
    check(vec![1, 1, 1, 1, 64], vec![1, 1, 3, 1, 1]);
}

/// Tiling a non-innermost axis, where comparing against source extents instead of
/// output extents goes wrong.
#[test]
fn tiles_outer_axes() {
    check(vec![1, 1, 127, 64], vec![1, 3, 1, 1]);
    check(vec![2, 3], vec![4, 2]);
    check(vec![1, 2, 3, 4], vec![2, 1, 5, 1]);
    check(vec![5, 1, 6], vec![1, 7, 1]);
    check(vec![1, 1, 3, 127, 64], vec![2, 2, 2, 2, 2]);
}

/// Degenerate cases: rank 1, no-op repeats, a single element, and a scalar.
#[test]
fn degenerate_shapes() {
    check(vec![7], vec![3]);
    check(vec![7], vec![1]);
    check(vec![3, 4], vec![1, 1]);
    check(vec![1], vec![1]);
    check(vec![], vec![]);
}

/// Repeats of 1 everywhere must be a byte-for-byte copy, not a re-layout.
#[test]
fn identity_repeat_is_exact() {
    let x = T::from_f32(vec![4, 5], (0..20).map(|i| i as f32).collect());
    let out = shape::tile(&x, &[1, 1]);
    assert_eq!(out.dims, x.dims);
    assert_eq!(out.d, x.d);
}
