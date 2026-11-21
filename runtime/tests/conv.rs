//! Differential tests for `conv_transpose`.
//!
//! `conv_transpose_naive` is the scalar oracle; every optimized path must agree
//! with it. Two optimized paths exist:
//!
//!  * `conv_transpose_gemm`      - `group=1`, `Cout == 1` (`w` shaped `[Cin, 1, K]`)
//!  * `conv_transpose_gemm_wide` - `group=1`, `Cout > 1` (`w` shaped `[Cin, Cout, K]`)
//!  * `conv_transpose_depthwise` - `groups == Cin == Cout` (`w` shaped `[C, 1, K]`)
//!
//! The GEMM paths reorder the summation, so they are compared on
//! error-normalized-by-peak rather than bit equality: a ConvTranspose output
//! crosses zero (overlap-add makes taps cancel), so per-element relative error
//! explodes at those points and is not a meaningful metric. `err/peak` is
//! scale-invariant and is ~1e-6 for a few hundred ULP of accumulated rounding.

use tinytts::kernels::conv;
use tinytts::tensor::T;

/// Compare on max-abs-error normalized by the reference's peak magnitude.
fn assert_close(label: &str, got: &T, want: &T, tol: f32) {
    assert_eq!(got.dims, want.dims, "{label}: shape mismatch");
    let g = got.f();
    let w = want.f();
    let mut max_abs = 0f32;
    let mut peak = 0f32;
    for (a, b) in g.iter().zip(w.iter()) {
        max_abs = max_abs.max((a - b).abs());
        peak = peak.max(b.abs());
    }
    let err = max_abs / peak.max(1e-30);
    assert!(
        err < tol,
        "{label}: err/peak = {err:.3e} (max_abs {max_abs:.3e}, peak {peak:.3e}) exceeds {tol:.1e}"
    );
}

fn mk_x(cin: usize, lin: usize) -> T {
    T::from_f32(
        vec![1, cin, lin],
        (0..cin * lin)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
            .collect(),
    )
}

fn mk_w(cin: usize, cout: usize, k: usize) -> T {
    T::from_f32(
        vec![cin, cout, k],
        (0..cin * cout * k)
            .map(|i| ((i * 17 % 29) as f32 - 14.0) * 0.01)
            .collect(),
    )
}

fn mk_b(cout: usize) -> T {
    T::from_f32(vec![cout], (0..cout).map(|i| i as f32 * 0.001).collect())
}

/// The three stages that dominate the mimi decoder.
#[test]
fn wide_matches_oracle_at_decoder_shapes() {
    for (name, cin, cout, lin, k, stride) in [
        ("model.8", 48, 24, 5760, 8, 4),
        ("model.5", 96, 48, 1152, 10, 5),
        ("model.2", 192, 96, 192, 12, 6),
    ] {
        let x = mk_x(cin, lin);
        let w = mk_w(cin, cout, k);
        let b = mk_b(cout);
        let got = conv::conv_transpose(&x, &w, Some(&b), &[stride], &[0, 0], &[0], 1);
        let want = conv::conv_transpose_naive(&x, &w, Some(&b), &[stride], &[0, 0], &[0], 1);
        assert_close(name, &got, &want, 1e-5);
    }
}

/// Boundary shapes: Cout == 1, K == 1, stride == 1, K > stride, and a 1x1x1 input.
#[test]
fn wide_matches_oracle_at_edges() {
    for (name, cin, cout, lin, k, stride) in [
        ("cout1", 8, 1, 40, 4, 2),
        ("k1", 6, 3, 20, 1, 3),
        ("stride1", 4, 2, 10, 5, 1),
        ("k>stride", 4, 2, 10, 7, 2),
        ("tiny", 1, 1, 1, 1, 1),
    ] {
        let x = mk_x(cin, lin);
        let w = mk_w(cin, cout, k);
        let b = mk_b(cout);
        let got = conv::conv_transpose(&x, &w, Some(&b), &[stride], &[0, 0], &[0], 1);
        let want = conv::conv_transpose_naive(&x, &w, Some(&b), &[stride], &[0, 0], &[0], 1);
        assert_close(name, &got, &want, 1e-5);
    }
}

/// Depthwise path: `groups == Cin == Cout`, `w` is `[C, 1, K]`.
#[test]
fn depthwise_matches_oracle() {
    for (name, c, lin, k, stride) in [
        ("dw_big", 192, 192, 32, 16),
        ("dw_mid", 96, 128, 12, 6),
        ("dw_odd", 3, 5, 4, 2),
        ("dw_k1", 5, 7, 1, 3),
        ("dw_1", 1, 1, 3, 1),
    ] {
        let x = mk_x(c, lin);
        let w = mk_w(c, 1, k);
        let b = mk_b(c);
        let got = conv::conv_transpose(&x, &w, Some(&b), &[stride], &[0, 0], &[0], c as i64);
        let want =
            conv::conv_transpose_naive(&x, &w, Some(&b), &[stride], &[0, 0], &[0], c as i64);
        assert_close(name, &got, &want, 1e-5);
    }
}

/// No bias must still be correct on every path.
#[test]
fn no_bias_matches_oracle() {
    let x = mk_x(12, 64);
    let w = mk_w(12, 6, 5);
    let got = conv::conv_transpose(&x, &w, None, &[3], &[0, 0], &[0], 1);
    let want = conv::conv_transpose_naive(&x, &w, None, &[3], &[0, 0], &[0], 1);
    assert_close("no_bias", &got, &want, 1e-5);
}
