//! `MatMulInteger` AVX2 kernel vs the scalar oracle, on randomized shapes.
//!
//! The oracle here is the pair-sum reference in `mmint::mmint_u8_raw`, computed
//! by the same file's scalar path. The original generic implementation in
//! `shape::matmul_integer` is exercised end to end by the ONNX golden gates
//! (`enc_nodes`, `pocket_diff`), which is what pins it to ONNX Runtime.

use tinytts::kernels::mmint::{mmint_u8, mmint_u8_raw};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn check(m: usize, n: usize, k: usize, azp: i64, bzp: i64, seed: u64) {
    let mut r = Rng(seed);
    let a: Vec<u8> = (0..m * k).map(|_| (r.next() >> 33) as u8).collect();
    let b: Vec<i8> = (0..k * n).map(|_| (r.next() >> 40) as i8).collect();

    let got = mmint_u8(m, n, k, &a, &b, azp, bzp);

    let raw = mmint_u8_raw(m, n, k, &a, &b);
    let colsum: Vec<i64> = (0..n).map(|j| (0..k).map(|p| b[p * n + j] as i64).sum()).collect();
    let mut want = vec![0i32; m * n];
    for i in 0..m {
        let a_sum: i64 = a[i * k..i * k + k].iter().map(|&v| v as i64).sum();
        let corr = k as i64 * azp * bzp;
        for j in 0..n {
            want[i * n + j] =
                (raw[i * n + j] as i64 - azp * colsum[j] - bzp * a_sum + corr) as i32;
        }
    }

    assert_eq!(got, want, "mmint {m}x{n}x{k} azp={azp} bzp={bzp} seed={seed}");
}

#[test]
fn matches_oracle_on_bundle_shapes() {
    // The 9 encoder MatMulInteger nodes, with the bundle's real zero points.
    check(104, 1536, 512, 128, 0, 1);
    check(104, 2048, 512, 100, 0, 2);
    check(104, 512, 2048, 128, 0, 3);
    check(104, 512, 512, 128, 0, 4);
    check(104, 112, 32, 128, 0, 5);
}

#[test]
fn matches_oracle_on_odd_shapes() {
    // k odd, k=1, n and m under/around the 16- and 6-wide blocks.
    for &(m, n, k) in &[
        (1usize, 1usize, 1usize),
        (1, 15, 1),
        (1, 16, 2),
        (5, 17, 3),
        (6, 16, 6),
        (7, 33, 7),
        (12, 64, 65),
        (13, 31, 129),
        (64, 512, 255),
    ] {
        for &(azp, bzp) in &[(0i64, 0i64), (128, 0), (167, -3), (255, 127)] {
            check(m, n, k, azp, bzp, (m * 1000 + n * 10 + k) as u64);
        }
    }
}

#[test]
fn saturation_is_reproduced() {
    // The measured case from shape.rs: 186*(-70) + 230*(-87) = -33030, which
    // VPMADDUBSW clamps to -32768. If the kernel folds the zero points in first,
    // the products change and the sum no longer saturates.
    let a = [186u8, 230];
    let b = [-70i8, -87];
    let raw = mmint_u8_raw(1, 1, 2, &a, &b);
    assert_eq!(raw, [i32::from(-32768i16)]);
    assert_eq!(mmint_u8(1, 1, 2, &a, &b, 0, 0), [i32::from(-32768i16)]);
}
