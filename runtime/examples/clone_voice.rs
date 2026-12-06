//! Voice cloning from a reference WAV, end to end, through our own encoder.
//!
//! This is the user-facing path: reference clip -> resample -> mimi_encoder ->
//! prime -> synthesize. Nothing here is loaded from an ORT-produced golden, so a
//! pass means the full cloning pipeline works from an arbitrary WAV.
//!
//! It also re-runs the same voice with the golden encoder latents as a control,
//! so the two WAVs can be compared by ear and by number.
//!
//! Usage: cargo run --release --example clone_voice <ref.wav> [out_dir] [text]

use tinytts::exec::Exec;
use tinytts::pocket::{write_wav, Bundle, Noise};

fn main() {
    let ref_wav = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../pocket_bundle/voice/ref.wav".to_string());
    let out = std::env::args().nth(2).unwrap_or_else(|| "../audio_out".to_string());
    let text = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "Hello, this is my cloned voice speaking.".to_string());

    let dir = std::env::var("BUNDLE").unwrap_or_else(|_| "../pocket_bundle".to_string());
    let b = Bundle::load(&dir);
    println!("bundle: {dir}");

    // The whole cloning path, in Rust: read, resample, cap, pad, encode, prime.
    let t = std::time::Instant::now();
    let (latents, state) = b.voice_from_ref_wav(&mut Exec::new(), &ref_wav);
    let enc_ms = t.elapsed().as_secs_f64() * 1000.0;
    println!(
        "encoded {ref_wav}\n  latents {:?}, {} state tensors, {enc_ms:.0} ms",
        latents.dims,
        state.len()
    );

    let audio = synth(&b, &text, &state);
    let sr = b.meta.sample_rate as u32;
    let path = format!("{out}/cloned.wav");
    write_wav(&path, &audio, sr);
    stats(&format!("cloned ({})", short(&text)), &audio, sr);
    println!("wrote {path}");

    // Control: same text, same noise, but the ORT encoder's latents. If the two
    // WAVs sound the same, the Rust encoder is doing its job.
    let gold_path = std::env::args()
        .nth(4)
        .unwrap_or_else(|| "../ort_ref_latents.npy".to_string());
    let gold = tinytts::pocket::read_npy(&gold_path);
    let dim = b.meta.conditioning_dim;
    let frames = gold.f32s().len() / dim;
    let lat = tinytts::tensor::T::from_f32(vec![1, frames, dim], gold.f32s());
    // How close are our latents to ORT on this same clip?
    let ours = latents.f();
    let theirs = gold.f32s();
    let n = ours.len().min(theirs.len());
    let (mut se, mut syy) = (0f64, 0f64);
    for i in 0..n {
        let (x, y) = (ours[i] as f64, theirs[i] as f64);
        se += (x - y) * (x - y);
        syy += y * y;
    }
    let snr = 20.0 * ((syy / n as f64).sqrt() / (se / n as f64).sqrt()).log10();
    println!("encoder latents vs ORT on this clip: SNR {snr:.2} dB over {n} values");
    let state_ort = b.prime_voice(&mut Exec::new(), lat);
    let audio_ort = synth(&b, &text, &state_ort);
    let path_ort = format!("{out}/cloned_ort.wav");
    write_wav(&path_ort, &audio_ort, sr);
    stats("control (ORT encoder)", &audio_ort, sr);
    println!("wrote {path_ort}");
}

fn short(t: &str) -> String {
    if t.len() > 32 {
        format!("{}...", &t[..32])
    } else {
        t.to_string()
    }
}

fn synth(b: &Bundle, text: &str, state: &[(String, tinytts::tensor::T)]) -> Vec<f32> {
    let dim = b.meta.latent_dim;
    let mut noise = Noise::new(20261026);
    b.synthesize(
        &mut Exec::new(),
        &mut Exec::new(),
        text,
        state,
        None,
        &mut |_| (0..dim).map(|_| noise.gaussian()).collect(),
        false,
    )
}

fn stats(label: &str, audio: &[f32], sr: u32) {
    if audio.is_empty() {
        println!("  {label}: EMPTY");
        return;
    }
    let peak = audio.iter().fold(0f32, |a, &v| a.max(v.abs()));
    let rms = (audio.iter().map(|v| v * v).sum::<f32>() / audio.len() as f32).sqrt();
    let nan = audio.iter().filter(|v| !v.is_finite()).count();
    println!(
        "  {label}: {:.2}s peak {peak:.3} rms {rms:.4} nonfinite {nan}",
        audio.len() as f64 / sr as f64
    );
}