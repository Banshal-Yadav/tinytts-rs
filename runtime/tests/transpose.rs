//! `transpose` fast path vs the pre-optimization general loop.
//!
//! The general implementation is embedded here verbatim so the fast path cannot
//! be validated against itself. It must stay byte-identical: a transpose is a
//! pure permutation, so any difference is a bug, never tolerance.

use tinytts::kernels::shape;
use tinytts::onnx::Dt;
use tinytts::tensor::{strides, T};

/// The original implementation, kept as the oracle.
fn general(x: &T, perm: &[i64]) -> T {
    let xr = x.dims.len();
    let r = perm.len().max(xr);
    let mut p2 = perm.to_vec();
    if perm.len() < xr {
        let used: std::collections::HashSet<i64> = perm.iter().copied().collect();
        for i in 0..xr as i64 {
            if !used.contains(&i) {
                p2.push(i);
            }
        }
    }
    let od: Vec<usize> = p2.iter().map(|&p| x.dims[p as usize]).collect();
    let mut out = T::new(x.dt, od.clone());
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

fn check(dims: &[usize], perm: &[i64]) {
    let n: usize = dims.iter().product();
    let v: Vec<f32> = (0..n).map(|i| (i % 23) as f32 * 0.5 - 3.0).collect();
    let x = T::from_f32(dims.to_vec(), v);
    let fast = shape::transpose(&x, perm);
    let want = general(&x, perm);
    assert_eq!(fast.dims, want.dims, "dims {dims:?} perm {perm:?}");
    assert_eq!(
        fast.f(),
        want.f(),
        "values differ: dims {dims:?} perm {perm:?}"
    );
}

#[test]
fn attention_k_transpose() {
    // The hot node: 40 of these per frame in flow_lm_main.
    check(&[1, 3, 133, 64], &[0, 1, 3, 2]);
    check(&[1, 3, 64, 133], &[0, 1, 3, 2]);
    check(&[1, 3, 2000, 64], &[0, 1, 3, 2]);
}

#[test]
fn rank2_and_rank3_swaps() {
    check(&[3, 2], &[1, 0]);
    check(&[1, 52, 192], &[0, 2, 1]);
    check(&[160, 274], &[1, 0]);
    check(&[1, 76, 1096], &[0, 2, 1]);
}

#[test]
fn non_adjacent_pairs_stay_exact() {
    // These are not trailing-pair swaps, so they take the general path. They
    // are here so an over-eager fast-path guard fails loudly.
    check(&[1, 52, 4, 64], &[0, 2, 3, 1]);
    check(&[1, 52, 4, 64], &[0, 2, 1, 3]);
    check(&[1, 52, 4, 64], &[2, 0, 1, 3]);
    check(&[2, 3, 4, 5], &[0, 1, 3, 2]);
}

#[test]
fn size_one_axes_are_transparent() {
    check(&[1, 192, 1], &[0, 2, 1]);
    check(&[1, 1, 64, 128], &[0, 1, 3, 2]);
    check(&[4, 5], &[1, 0]);
    // non-square and odd so the 16x16 tiles have a ragged edge on both axes
    check(&[17, 33], &[1, 0]);
    check(&[1, 17, 33], &[0, 2, 1]);
}

#[test]
fn identity_perm_is_exact() {
    check(&[1, 3, 133, 64], &[0, 1, 2, 3]);
    check(&[7, 9], &[0, 1]);
}

#[test]
fn size_one_axis_swaps_are_copies() {
    // The dominant `flow_lm_main` shape is `[1,N,1,64]` perm `[0,2,1,3]`, which
    // swaps a length-1 axis with a length-N one and therefore moves no data. The
    // fast path returns an alias for this; the oracle still produces the same
    // bytes, so `check` pins it.
    for n in [1usize, 2, 3, 17, 64, 133, 2000] {
        check(&[1, n, 1, 64], &[0, 2, 1, 3]);
    }
    check(&[1, 128, 1, 64], &[0, 2, 1, 3]);
    // Two length->1 axes that do reorder: must NOT take the copy path.
    check(&[2, 3, 4], &[0, 2, 1]);
    check(&[3, 4, 5, 6], &[0, 2, 1, 3]);
    check(&[1, 5, 7, 3], &[0, 2, 1, 3]);
}

#[test]
fn f32_tile_kernel_boundaries() {
    // The f32 path dispatches to an 8x8 AVX2 tile kernel and does the ragged
    // bottom band and right column element-wise. Every case where that split
    // changes (exact multiples of 8, one axis exact and the other not, both
    // ragged, sub-tile sizes) is checked against the byte-copy oracle.
    check(&[1, 8, 8], &[0, 2, 1]);
    check(&[1, 16, 16], &[0, 2, 1]);
    check(&[1, 8, 9], &[0, 2, 1]);
    check(&[1, 9, 8], &[0, 2, 1]);
    check(&[1, 17, 33], &[0, 2, 1]);
    check(&[1, 133, 64], &[0, 2, 1]);
    check(&[1, 1, 8, 8], &[0, 1, 3, 2]);
    check(&[1, 3, 133, 64], &[0, 1, 3, 2]);
    check(&[1, 3, 132, 64], &[0, 1, 3, 2]);
    check(&[1, 2, 7, 5], &[0, 1, 3, 2]);
    check(&[5, 3], &[1, 0]);
    check(&[8, 8], &[1, 0]);
}

#[test]
fn wide_planes_round_trip() {
    // 2-D planes large enough that the tile walk covers many 8x8 blocks, and
    // transposing twice must return the original bytes exactly.
    for (r, c) in [(64usize, 576usize), (24, 23042), (2000, 64)] {
        let n = r * c;
        let v: Vec<f32> = (0..n).map(|i| ((i % 977) as f32).sin()).collect();
        let x = T::from_f32(vec![r, c], v);
        let once = shape::transpose(&x, &[1, 0]);
        assert_eq!(once.dims, vec![c, r]);
        assert_eq!(once.f(), general(&x, &[1, 0]).f(), "{r}x{c}");
        let back = shape::transpose(&once, &[1, 0]);
        assert_eq!(back.f(), x.f(), "{r}x{c} round trip");
    }
}

#[test]
fn non_f32_dtypes_take_the_general_path() {
    // esz > 1 gates the fast path; verify an 8-byte dtype is still correct.
    let dims = vec![1, 4, 6];
    let n: usize = dims.iter().product();
    let x = T {
        dt: Dt::F64,
        dims: dims.clone(),
        d: (0..n)
            .map(|i| (i as f64) * 1.25)
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
            .into(),
    };
    let fast = shape::transpose(&x, &[0, 2, 1]);
    let want = general(&x, &[0, 2, 1]);
    assert_eq!(fast.dims, want.dims);
    assert_eq!(fast.d, want.d);
}