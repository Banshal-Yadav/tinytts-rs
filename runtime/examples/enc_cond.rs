//! Is the encoder ill-conditioned, or is there a bug?
//!
//! Feed the encoder the same clip twice, the second time with a relative
//! perturbation far below f32 epsilon on every sample, and measure how far the
//! output moves. If a 1e-7 input change moves the latents by ~1e-2, then no f32
//! implementation can match ORT to better than that and the residual is
//! conditioning, not a kernel. If the output barely moves, the residual in
//! `enc_gate` is a real bug and the perturbation test does not explain it.
//!
//! Usage: cargo run --release --example enc_cond

use tinytts::exec::Exec;
use tinytts::pocket::{read_npy, Bundle};
use tinytts::tensor::T;

fn main() {
    let dir = std::env::var("BUNDLE").unwrap_or_else(|_| "../pocket_bundle".to_string());
    let b = Bundle::load(&dir);
    let enc = b.mimi_encoder.as_ref().expect("bundle has no mimi_encoder");

    let padded = read_npy("../pocket_golden/encoder/_padded.npy");
    let base = padded.f32s();
    let gold = read_npy("../pocket_golden/encoder/latents.npy").f32s();

    let run = |x: &[f32]| -> Vec<f32> {
        let mut e = Exec::new();
        let out = e.run(
            enc,
            vec![("audio".into(), T::from_f32(vec![1, 1, x.len()], x.to_vec()))],
        );
        out.into_iter().next().expect("latents").f().to_vec()
    };

    let ours = run(&base);
    report("our f32 vs ORT golden", &ours, &gold);

    // One perturbation is enough to answer the question; each encoder pass costs
    // ~40 s, so do not loop over epsilons here.
    let mut state = 0x2545_f491u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state as f32 / u32::MAX as f32) - 0.5
    };
    let perturbed: Vec<f32> = base.iter().map(|&v| v + 1e-7 * next()).collect();
    report("input perturbed by 1e-7", &run(&perturbed), &ours);

    let peak = gold.iter().fold(0f32, |a, &v| a.max(v.abs()));
    println!("\ngolden latents: peak {peak:.4}, n {}", gold.len());

    // The encoder result above only matters if it survives priming. Prime twice
    // from ORT's own golden latents, the second time with the same 1e-7 noise, and
    // compare the resulting 16 voice-state tensors. If that also collapses to a
    // few tens of dB, the whole cloning path is chaotic and no implementation can
    // reproduce ORT's state - which makes the 35 dB encoder gap a floor, not a bug.
    let dim = b.meta.latent_dim;
    let frames = gold.len() / dim;
    let to_t = |v: &[f32]| T::from_f32(vec![1, frames, dim], v.to_vec());

    eprintln!("[1] prime base"); let base_state = b.prime_voice(&mut Exec::new(), to_t(&gold));
    let noisy: Vec<f32> = gold.iter().map(|&v| v + 1e-7 * next()).collect();
    // A fresh Exec per priming call: reusing one across two graphs trips a
    // re-entrancy assumption in the loader and aborts with a stack overrun.
    eprintln!("[2] prime noisy"); let noisy_state = b.prime_voice(&mut Exec::new(), to_t(&noisy));

    println!("\npriming from golden latents, perturbed by 1e-7:");
    let mut worst = f64::INFINITY;
    for ((_, a), (_, c)) in base_state.iter().zip(noisy_state.iter()) {
        worst = worst.min(snr_of(a.f(), c.f()));
    }
    println!("  worst of 16 states: {worst:.2} dB");
}

fn snr_of(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let (mut se, mut syy) = (0f64, 0f64);
    for i in 0..n {
        let (x, y) = (a[i] as f64, b[i] as f64);
        se += (x - y) * (x - y);
        syy += y * y;
    }
    let nn = n as f64;
    let rms_err = (se / nn).sqrt();
    if rms_err == 0.0 {
        return f64::INFINITY;
    }
    20.0 * ((syy / nn).sqrt() / rms_err).log10()
}

fn report(label: &str, a: &[f32], b: &[f32]) {
    let n = a.len().min(b.len());
    let (mut se, mut syy, mut sxy, mut sx, mut sy, mut sxx) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    let mut max_abs = 0f32;
    for i in 0..n {
        let (x, y) = (a[i] as f64, b[i] as f64);
        se += (x - y) * (x - y);
        syy += y * y;
        sxx += x * x;
        sxy += x * y;
        sx += x;
        sy += y;
        max_abs = max_abs.max((a[i] - b[i]).abs());
    }
    let nn = n as f64;
    let rms_err = (se / nn).sqrt();
    let rms_sig = (syy / nn).sqrt();
    let snr = 20.0 * (rms_sig / rms_err).log10();
    let den = ((nn * sxx - sx * sx) * (nn * syy - sy * sy)).sqrt();
    let corr = if den > 0.0 { (nn * sxy - sx * sy) / den } else { 0.0 };
    println!("{label:<28} SNR {snr:>7.2} dB  corr {corr:.8}  max|diff| {max_abs:.4e}");
}