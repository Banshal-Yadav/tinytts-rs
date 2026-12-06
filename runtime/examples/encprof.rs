//! Where does the encoder's time go? Run the mimi_encoder once with the exec
//! profiler on and print the per-op split. Used to answer "why does cloning a
//! 5 s clip take minutes".
//!
//! Usage: cargo run --release --example encprof <ref.wav>

use tinytts::exec::Exec;
use tinytts::pocket::{read_npy, resample_sinc, Bundle};
use tinytts::tensor::T;

fn main() {
    let ref_wav = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "../pocket_golden/encoder/_padded.npy".to_string());
    let dir = std::env::var("BUNDLE").unwrap_or_else(|_| "../pocket_bundle".to_string());
    let b = Bundle::load(&dir);
    let enc = b.mimi_encoder.as_ref().expect("bundle has no mimi_encoder");

    let audio: Vec<f32> = if ref_wav.ends_with(".npy") {
        read_npy(&ref_wav).f32s()
    } else {
        let (a, rate) = tinytts::pocket::read_wav(&ref_wav);
        resample_sinc(&a, rate, b.meta.sample_rate as u32)
    };
    let spf = b.meta.samples_per_frame;
    let n = audio.len().div_ceil(spf) * spf;
    let mut padded = vec![0f32; n];
    padded[..audio.len()].copy_from_slice(&audio);
    let frames = n / spf;
    println!(
        "encprof: {ref_wav}, {} samples @ {} Hz -> {frames} latent frames, positions {}",
        n,
        b.meta.sample_rate,
        frames * 2
    );

    let mut e = Exec::new();
    e.acct_tag = "mimi_encoder".into();
    e.profile = true;
    e.acct_all = true;
    e.acct_nodes = true;
    let t = std::time::Instant::now();
    let out = e.run(enc, vec![("audio".into(), T::from_f32(vec![1, 1, n], padded))]);
    let dt = t.elapsed().as_secs_f64();
    let lat = out.into_iter().next().expect("encoder output");
    println!("wall {dt:.1} s, latents {:?}", lat.dims);
    println!("\nMatMulInteger nodes:");
    for n in &enc.g.nodes {
        if n.op != "MatMulInteger" {
            continue;
        }
        let mut d = String::new();
        for (k, i) in n.ins.iter().enumerate() {
            let sh = enc
                .g
                .inits
                .iter()
                .find(|(nm, _)| nm == i)
                .map(|(_, t)| format!("{:?}/{}", t.dims, t.dt.name()))
                .unwrap_or_else(|| "?".into());
            d += &format!(" [{}] {} {}", k, i, sh);
        }
        println!("  {}\n    {}", n.name, d);
    }
    let mut nd: Vec<_> = e
        .acct_node
        .iter()
        .filter_map(|(k, ns)| {
            e.acct_node_info.get(k).map(|i| {
                (
                    i.op.clone(),
                    i.in_shapes.clone(),
                    i.out_shapes.clone(),
                    *ns as f64 / 1e6,
                    *e.acct_node_calls.get(k).unwrap_or(&1),
                )
            })
        })
        .collect();
    nd.sort_by(|a, b| b.3.total_cmp(&a.3));
    println!("\ntop 20 nodes (ms, calls, in -> out):");
    for (op, ins, outs, ms, calls) in nd.iter().take(20) {
        println!("  {op:<16} {ms:>9.1} x{calls}  {ins} -> {outs}");
    }
    let mut v: Vec<_> = e
        .acct_op_tag
        .iter()
        .map(|((g, op), ns)| (g.clone(), op.clone(), *ns))
        .collect();
    v.sort_by_key(|e| std::cmp::Reverse(e.2));
    println!("\nper-(graph,op) ms:");
    for (g, op, ns) in v {
        println!("  {g:<14} {op:<22} {:>9.1} ms", ns as f64 / 1e6);
    }
}
