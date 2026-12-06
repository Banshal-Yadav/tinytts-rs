//! End-to-end voice cloning check.
//!
//! Synthesizes the same text twice from the same noise:
//!   A. voice state primed from the ONNX Runtime encoder latents (the reference)
//!   B. voice state from `Bundle::voice_from_ref_wav`, i.e. our own encoder
//!
//! Both paths then run the identical flow loop and decoder, so the only difference
//! is which encoder produced the latents. This is the number that decides whether
//! cloning works, as opposed to the encoder's per-node SNR.
//!
//! Usage: cargo run --release --example clone_e2e [out_dir]

use tinytts::exec::Exec;
use tinytts::pocket::{read_npy, read_wav, resample_sinc, write_wav, Bundle, Noise};

fn main() {
    let out = std::env::args().nth(1).unwrap_or_else(|| ".".to_string());
    let dir = std::env::var("BUNDLE").unwrap_or_else(|_| "../pocket_bundle".to_string());
    let b = Bundle::load(&dir);
    let text = "Hello, this is a test.";

    let gold = read_npy("../pocket_golden/encoder/latents.npy");
    // The encoder emits conditioning_dim (112) vectors, not latent_dim (32).
    let dim = b.meta.conditioning_dim;
    let frames = gold.f32s().len() / dim;
    let lat = tinytts::tensor::T::from_f32(vec![1, frames, dim], gold.f32s());

    println!("reference latents: [1, {frames}, {dim}]");

    // A: state from ORT's latents.
    let state_ort = b.prime_voice(&mut Exec::new(), lat.clone());
    let a = synth(&b, text, &state_ort);

    // B: state from our encoder, via the real cloning entry point. The reference
    // clip itself is gone, so re-encode the golden padded audio instead: same
    // bytes the ORT encoder saw, one call in.
    let padded = read_npy("../pocket_golden/encoder/_padded.npy");
    let audio = padded.f32s();
    let ours = b.encode_voice(&mut Exec::new(), &audio);
    let state_rust = b.prime_voice(&mut Exec::new(), ours.clone());
    let c = synth(&b, text, &state_rust);

    report("latents  ORT vs Rust", &gold.f32s().to_vec(), ours.f());
    report("audio    ORT vs Rust", &a, &c);

    // Control: perturb the encoder INPUT by 1e-7, re-encode, re-prime, re-synthesize.
    // This is the same magnitude of latent difference we have against ORT (35.26 dB),
    // so if the audio correlation also collapses here, our result is the graph own
    // noise floor and not a defect we can fix.
    let mut st = 0x2545_f491u32;
    let mut rnd = || {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        (st as f32 / u32::MAX as f32) - 0.5
    };
    let jittered: Vec<f32> = audio.iter().map(|&v| v + 1e-7 * rnd()).collect();
    let ours_j = b.encode_voice(&mut Exec::new(), &jittered);
    let state_j = b.prime_voice(&mut Exec::new(), ours_j.clone());
    let e = synth(&b, text, &state_j);
    report("latents  input+1e-7", ours.f(), ours_j.f());
    report("audio    input+1e-7", &c, &e);

    // Sanity: the same state twice must be bit-identical, or the flow loop is
    // non-deterministic and the comparison above means nothing.
    let d = synth(&b, text, &state_ort);
    println!(
        "determinism: same state twice -> {}",
        if a == d { "identical" } else { "DIFFERS (noise source or state leak)" }
    );

    let sr = b.meta.sample_rate as u32;
    write_wav(&format!("{out}/clone_ort.wav"), &a, sr);
    write_wav(&format!("{out}/clone_rust.wav"), &c, sr);
    let _ = write_wav;
    let _ = (read_wav, resample_sinc);
    println!("\nwrote {out}/clone_ort.wav and {out}/clone_rust.wav");
}

/// Same noise for both calls: `Noise` is seeded per frame index, so the two runs
/// see identical z.
fn synth(b: &Bundle, text: &str, state: &[(String, tinytts::tensor::T)]) -> Vec<f32> {
    let dim_frames = b.meta.latent_dim;
    let mut noise = Noise::new(20261026);
    b.synthesize(
        &mut Exec::new(),
        &mut Exec::new(),
        text,
        state,
        None,
        &mut |_| (0..dim_frames).map(|_| noise.gaussian()).collect(),
        false,
    )
}

fn report(label: &str, a: &[f32], c: &[f32]) {
    let n = a.len().min(c.len());
    if n == 0 {
        println!("{label}: nothing to compare (len {} vs {})", a.len(), c.len());
        return;
    }
    let (mut se, mut syy, mut sxy, mut sx, mut sy, mut sxx) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    let mut max_abs = 0f32;
    for i in 0..n {
        let (x, y) = (a[i] as f64, c[i] as f64);
        se += (x - y) * (x - y);
        syy += y * y;
        sxx += x * x;
        sxy += x * y;
        sx += x;
        sy += y;
        max_abs = max_abs.max((a[i] - c[i]).abs());
    }
    let nn = n as f64;
    let rms_err = (se / nn).sqrt();
    let snr = if rms_err > 0.0 {
        20.0 * ((syy / nn).sqrt() / rms_err).log10()
    } else {
        f64::INFINITY
    };
    let den = ((nn * sxx - sx * sx) * (nn * syy - sy * sy)).sqrt();
    let corr = if den > 0.0 { (nn * sxy - sx * sy) / den } else { 0.0 };
    println!(
        "{label}: n {n} ({:.2} s) SNR {snr:.2} dB corr {corr:.7} max|diff| {max_abs:.3e}",
        n as f64 / 24000.0
    );
}