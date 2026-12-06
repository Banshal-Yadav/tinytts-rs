//! Elementwise fast paths vs the general strided broadcast path.

// chunks_exact(N) is the idiomatic way to reinterpret a byte buffer as a
// fixed-width scalar; the suggested alternative is not clearer.
#![allow(clippy::chunks_exact_to_as_chunks)]
use tinytts::kernels::elem;
use tinytts::onnx::Dt;
use tinytts::tensor::T;

fn rng(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*seed >> 8) as f32 / (1 << 24) as f32) * 2.0 - 1.0
}

fn mk(dims: &[usize], seed: &mut u32) -> T {
    let n: usize = dims.iter().product();
    let v: Vec<f32> = (0..n).map(|_| rng(seed)).collect();
    T::from_f32(dims.to_vec(), v)
}

/// The general path, forced by using a dtype the fast paths do not cover.
fn general(a: &T, b: &T, op: u8) -> T {
    let af = T {
        dt: Dt::F64,
        dims: a.dims.clone(),
        d: a.f()
            .iter()
            .flat_map(|v| (*v as f64).to_le_bytes())
            .collect::<Vec<u8>>()
            .into(),
    };
    let bf = T {
        dt: Dt::F64,
        dims: b.dims.clone(),
        d: b.f()
            .iter()
            .flat_map(|v| (*v as f64).to_le_bytes())
            .collect::<Vec<u8>>()
            .into(),
    };
    let r = elem::binary(&af, &bf, op);
    let vals: Vec<f32> =
        r.d.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect();
    T::from_f32(r.dims.clone(), vals)
}

fn check(ad: &[usize], bd: &[usize], op: u8) {
    let mut s = 0x9e3779b9u32 ^ (ad.len() as u32) ^ ((bd.len() as u32) << 4) ^ ((op as u32) << 8);
    let a = mk(ad, &mut s);
    let b = mk(bd, &mut s);
    let fast = elem::binary(&a, &b, op);
    let want = general(&a, &b, op);
    assert_eq!(fast.dims, want.dims, "shape {ad:?} {bd:?} op={op}");
    let fv = fast.f();
    let wv = want.f();
    let mut max = 0f32;
    for i in 0..fv.len() {
        max = max.max((fv[i] - wv[i]).abs());
    }
    println!("{ad:?} x {bd:?} op={op}  n={}  max_abs={max:.3e}", fv.len());
    assert!(max < 1e-5, "mismatch {ad:?} {bd:?} op={op}: {max}");
}

#[test]
fn binary_fast_paths_match_general() {
    for op in [0u8, 1, 2, 3, 4, 5] {
        // same shape
        check(&[1, 64, 82200], &[1, 64, 82200], op);
        check(&[3, 5], &[3, 5], op);
        // scalar
        check(&[1, 64, 82200], &[1], op);
        check(&[1], &[1, 64, 82200], op);
        // last-dim broadcast
        check(&[1, 64, 82200], &[1, 64, 1], op);
        // per-channel [1,C,1] x [1,C,L]
        check(&[1, 64, 82200], &[1, 64, 1], op);
        // outer product [1,1,L] x [1,C,1]
        check(&[1, 1, 82200], &[1, 64, 1], op);
        check(&[1, 64, 1], &[1, 1, 82200], op);
        // general (falls through)
        check(&[1, 64, 82200], &[1, 1, 82200], op);
        check(&[2, 3, 4], &[1, 4], op);
        // trailing tile: b is exactly a's last dims
        check(&[1, 8, 40, 50], &[40, 50], op);
        check(&[40, 50], &[1, 8, 40, 50], op);
        check(&[2, 3, 4], &[4], op);
        check(&[2, 1, 4], &[1, 4], op);
        check(&[1, 8, 40, 50], &[1, 40, 50], op);
    }
}

/// `where_` fast paths against the general strided path.
///
/// The general path is forced by making the condition an I64 tensor: the fast
/// path only accepts Bool/U8, and both produce identical f32 output.
#[test]
fn where_fast_paths_match_general() {
    let mut s = 0x1234_5678u32;
    let mask = |dims: &[usize], s: &mut u32| -> T {
        let n: usize = dims.iter().product();
        let v: Vec<u8> = (0..n).map(|_| (rng(s) > 0.0) as u8).collect();
        T {
            dt: Dt::Bool,
            dims: dims.to_vec(),
            d: v.into(),
        }
    };
    let as_i64 = |c: &T| T {
        dt: Dt::I64,
        dims: c.dims.clone(),
        d: c
            .bools()
            .iter()
            .flat_map(|v| (*v as i64).to_le_bytes())
            .collect::<Vec<u8>>()
            .into(),
    };
    let cases: [(&[usize], &[usize], &[usize]); 4] = [
        // the encoder's shape: cond [1,H,L], scalar branch, full branch
        (&[1, 2, 40, 50], &[1], &[1, 2, 40, 50]),
        // mirrored: full branch where the scalar would be
        (&[1, 2, 40, 50], &[1, 2, 40, 50], &[1]),
        // both branches full
        (&[1, 2, 40, 50], &[1, 2, 40, 50], &[1, 2, 40, 50]),
        // falls through to the general path
        (&[1, 40, 50], &[1, 1, 50], &[40, 50]),
    ];
    for (cd, ad, bd) in cases {
        let c = mask(cd, &mut s);
        let a = mk(ad, &mut s);
        let b = mk(bd, &mut s);
        let fast = elem::where_(&c, &a, &b);
        let want = elem::where_(&as_i64(&c), &a, &b);
        assert_eq!(fast.dims, want.dims, "shape {cd:?} {ad:?} {bd:?}");
        let (fv, wv) = (fast.f(), want.f());
        let mut bad = 0usize;
        for i in 0..fv.len() {
            if fv[i] != wv[i] {
                bad += 1;
            }
        }
        println!("where {cd:?} {ad:?} {bd:?} n={} bad={bad}", fv.len());
        assert_eq!(bad, 0, "where mismatch {cd:?} {ad:?} {bd:?}");
    }
}

/// `logical`'s same-shape Path against the general path (I64 operands).
#[test]
fn logical_fast_path_matches_general() {
    let mut s = 0xdead_beefu32;
    for op in [0u8, 1] {
        let n = 8000;
        let mk_bool = |s: &mut u32| -> T {
            let v: Vec<u8> = (0..n).map(|_| (rng(s) > 0.0) as u8).collect();
            T {
                dt: Dt::Bool,
                dims: vec![1, 2, 40, 100],
                d: v.into(),
            }
        };
        let a = mk_bool(&mut s);
        let b = mk_bool(&mut s);
        let fast = elem::logical(&a, &b, op);
        let widen = |t: &T| T {
            dt: Dt::I64,
            dims: t.dims.clone(),
            d: t.bools()
                .iter()
                .flat_map(|v| (*v as i64).to_le_bytes())
                .collect::<Vec<u8>>()
                .into(),
        };
        let want = elem::logical(&widen(&a), &widen(&b), op);
        assert_eq!(fast.dims, want.dims, "op={op}");
        assert_eq!(fast.bools(), want.bools(), "op={op}");
        let ones = fast.bools().iter().filter(|v| **v != 0).count();
        println!("logical op={op} n={n} set={ones}");
        assert!(ones > 0 && ones < n, "op={op} degenerate mask");
    }
}

/// `IsNaN` must mark only the NaN lanes, and must not depend on the buffer
/// being written through a per-element `dm()` call.
#[test]
fn isnan_marks_nan_only() {
    let v = vec![1.0f32, f32::NAN, -0.0, f32::INFINITY, f32::NEG_INFINITY, 0.0];
    let x = T::from_f32(vec![1, 6], v);
    let r = elem::isnan(&x);
    assert_eq!(r.bools(), &[0u8, 1, 0, 0, 0, 0]);
}
