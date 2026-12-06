//! `MatMulInteger` with `uint8` activations, AVX2.
//!
//! This is the kernel the encoder spends all its time in: 9 nodes, 96% of the
//! 66 s a 4 s clip costs. The general `matmul_integer` in `shape.rs` stays as the
//! oracle and handles every other dtype combination.
//!
//! Two MLAS behaviours have to be reproduced exactly, and the doc on
//! `shape.rs::matmul_integer` records the measurements behind them:
//!
//! * `uint8` A is multiplied with `VPMADDUBSW`, which sums operand *pairs* in
//!   int16 **with saturation** before accumulating. Folding the zero points into
//!   the operands would change which products saturate, so it has to happen
//!   after: `acc - azp*colsum(B)[j] - bzp*rowsum(A)[i] + k*azp*bzp`.
//! * the saturating pair sum is exact when expanded to int32 and accumulated
//!   there, which is what this does rather than saturating the accumulator too.
//!
//! `tests/mmint.rs` re-checks all of that against the scalar oracle on
//! randomized shapes.

use std::sync::OnceLock;

/// `mmint_u8` for `A(m,k) u8`, `B(k,n) i8` with scalar zero points.
///
/// Equivalent to `mmint_u8_raw` plus the zero-point correction; the two are
/// cross-checked by `tests/mmint.rs`.
pub fn mmint_u8(m: usize, n: usize, k: usize, a: &[u8], b: &[i8], azp: i64, bzp: i64) -> Vec<i32> {
    assert!(a.len() >= m * k && b.len() >= k * n, "mmint_u8: operand too small");
    let mut colsum = vec![0i64; n];
    let mut rowsum = vec![0i64; m];
    let mut out = vec![0i32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }
    for p in 0..k {
        let brow = &b[p * n..p * n + n];
        for (j, &v) in brow.iter().enumerate() {
            colsum[j] += v as i64;
        }
    }
    let raw: Vec<i32> = raw_dispatch(m, n, k, a, b);
    for i in 0..m {
        rowsum[i] = a[i * k..i * k + k].iter().map(|&v| v as i64).sum();
    }
    let corr = k as i64 * azp * bzp;
    for i in 0..m {
        let rs = rowsum[i];
        for j in 0..n {
            let v = raw[i * n + j] as i64 - azp * colsum[j] - bzp * rs + corr;
            out[i * n + j] = v as i32;
        }
    }
    out
}

/// AVX2 when available, else the scalar pair-sum reference.
fn raw_dispatch(m: usize, n: usize, k: usize, a: &[u8], b: &[i8]) -> Vec<i32> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static SIMD: OnceLock<bool> = OnceLock::new();
        if *SIMD.get_or_init(|| is_x86_feature_detected!("avx2")) {
            let mut o = vec![0i32; m * n];
            unsafe { simd::raw(m, n, k, a.as_ptr(), b.as_ptr(), o.as_mut_ptr()) };
            return o;
        }
    }
    mmint_u8_raw(m, n, k, a, b)
}

/// Raw `sum_k a[i,k]*b[k,j]`: saturating int16 pair sums, accumulated in int32.
/// This is the oracle the SIMD path is tested against.
pub fn mmint_u8_raw(m: usize, n: usize, k: usize, a: &[u8], b: &[i8]) -> Vec<i32> {
    let mut out = vec![0i32; m * n];
    if m == 0 || n == 0 || k == 0 {
        return out;
    }
    raw_scalar(m, n, k, a, b, &mut out);
    out
}

fn raw_scalar(m: usize, n: usize, k: usize, a: &[u8], b: &[i8], out: &mut [i32]) {
    for i in 0..m {
        let arow = &a[i * k..i * k + k];
        let crow = &mut out[i * n..i * n + n];
        for (j, cv) in crow.iter_mut().enumerate() {
            let mut acc: i32 = 0;
            let mut p = 0usize;
            while p < k {
                let mut s = arow[p] as i32 * b[p * n + j] as i32;
                if p + 1 < k {
                    s += arow[p + 1] as i32 * b[(p + 1) * n + j] as i32;
                }
                acc += s.clamp(-32768, 32767);
                p += 2;
            }
            *cv = acc;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    const MR: usize = 6;
    const NR: usize = 16;

    /// `A` rows are packed one k-pair per `u16` (low byte = even k, high = odd k)
    /// so a single broadcast feeds `VPMADDUBSW`. `B`'s two rows of a k-pair are
    /// loaded as the two 128-bit halves of one ymm, giving 16 outputs per
    /// instruction. The pair sums are 16-bit; they are widened to int32 and
    /// accumulated there, which is exact and matches the int16 saturation the
    /// instruction performs on the pair sum itself.
    #[target_feature(enable = "avx2")]
    pub unsafe fn raw(m: usize, n: usize, k: usize, a: *const u8, b: *const i8, out: *mut i32) {
        let nv = n & !(NR - 1);
        let half = k.div_ceil(2);
        let mut apk = vec![0u16; MR * half];
        let mut i0 = 0usize;
        while i0 < m {
            let mr = MR.min(m - i0);
            for r in 0..mr {
                let arow = a.add((i0 + r) * k);
                for p in 0..half {
                    let lo = *arow.add(2 * p) as u16;
                    let hi = if 2 * p + 1 < k { *arow.add(2 * p + 1) as u16 } else { 0 };
                    *apk.get_unchecked_mut(r * half + p) = lo | (hi << 8);
                }
            }
            let mut j0 = 0usize;
            while j0 < nv {
                let mut acc = [_mm256_setzero_si256(); 2 * MR];
                for p in 0..half {
                    // VPMADDUBSW multiplies *adjacent bytes within one vector*, so
                    // B's two k-rows must be interleaved: output j sits at byte pair
                    // j of the ymm, with the even byte from row 2p and the odd byte
                    // from row 2p+1.
                    let r0 = _mm_loadu_si128(b.add(2 * p * n + j0) as *const __m128i);
                    let r1 = if 2 * p + 1 < k {
                        _mm_loadu_si128(b.add((2 * p + 1) * n + j0) as *const __m128i)
                    } else {
                        _mm_setzero_si128()
                    };
                    let lo = _mm_unpacklo_epi8(r0, r1);
                    let hi = _mm_unpackhi_epi8(r0, r1);
                    let y = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                    for r in 0..mr {
                        let xv = _mm256_set1_epi16(*apk.get_unchecked(r * half + p) as i16);
                        let s = _mm256_maddubs_epi16(xv, y);
                        let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(s));
                        let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(s, 1));
                        acc[r] = _mm256_add_epi32(acc[r], lo);
                        acc[r + MR] = _mm256_add_epi32(acc[r + MR], hi);
                    }
                }
                for r in 0..mr {
                    let dst = out.add((i0 + r) * n + j0);
                    _mm256_storeu_si256(dst as *mut __m256i, acc[r]);
                    _mm256_storeu_si256(dst.add(8) as *mut __m256i, acc[r + MR]);
                }
                j0 += NR;
            }
            if nv < n {
                for r in 0..mr {
                    let arow = a.add((i0 + r) * k);
                    for j in nv..n {
                        let mut s: i32 = 0;
                        let mut p = 0usize;
                        while p < k {
                            let mut ps = *arow.add(p) as i32 * *b.add(p * n + j) as i32;
                            if p + 1 < k {
                                ps += *arow.add(p + 1) as i32 * *b.add((p + 1) * n + j) as i32;
                            }
                            s += ps.clamp(-32768, 32767);
                            p += 2;
                        }
                        *out.add((i0 + r) * n + j) = s;
                    }
                }
            }
            i0 += mr;
        }
    }
}
