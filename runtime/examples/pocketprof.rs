//! Frame-loop profiler: where does a synthesized frame actually go?
//!
//! Answers three questions with one run:
//!
//!   1. RTF definition and thread count. RTF here is `synth_seconds / audio_seconds`,
//!      i.e. wall time per unit of audio produced. RTF < 1 means faster than
//!      realtime. `rtf=0.7x` in `examples/pocket.rs` prints `audio_seconds /
//!      synth_seconds` (a speed, where higher is better) - this harness prints
//!      both so the two are never confused.
//!   2. Per-graph split of a frame: `flow_lm_main`, `flow_lm_flow`, `mimi_decoder`.
//!   3. Top ops by time within the dominant graph, via `Exec::acct_op_tag`.
//!
//! Threads: this runtime is single-threaded by construction - there is no rayon
//! or thread pool dependency (`Cargo.toml` has none), and the only `std::thread`
//! use in the crate is `live.rs` spawning a WAV writer. `gemm_avx2` uses AVX2+FMA
//! in one core. So all numbers here are 1 thread, 1 core.
//!
//! Run:
//!   cargo run --release --example pocketprof -- <bundle_dir> <text> [--voice <dir>] [--z <file>]

use std::time::Instant;
use tinytts::exec::Exec;
use tinytts::pocket::{read_npy, Bundle, Noise, Prof};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!("usage: pocketprof <bundle_dir> <text> [--voice <dir>] [--z <file>] [--reps N]");
        std::process::exit(2);
    }
    let dir = a[1].clone();
    let text = a[2].clone();
    let mut voice_dir: Option<String> = None;
    let mut z_file: Option<String> = None;
    let mut reps: usize = 3;
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--voice" => {
                voice_dir = a.get(i + 1).cloned();
                i += 2;
            }
            "--z" => {
                z_file = a.get(i + 1).cloned();
                i += 2;
            }
            "--reps" => {
                reps = a.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(reps);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let b = Bundle::load(&dir);
    let vd = voice_dir.clone().unwrap_or_else(|| format!("{dir}/voice"));
    let mut voice = Vec::new();
    for s in &b.meta.flow_lm_state {
        let n = read_npy(&format!("{vd}/{}.npy", s.input_name));
        voice.push((s.input_name.clone(), npy_f32(&n, s.dtype)));
    }

    let z: Option<Vec<f32>> = z_file.as_ref().map(|p| {
        std::fs::read(p)
            .unwrap_or_else(|e| panic!("read {p}: {e}"))
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    });
    let dim = b.meta.latent_dim;

    println!("=== environment ===");
    println!("graph node counts, and whether each graph is timed:");
    println!(
        "  text_conditioner {} nodes | flow_lm_main {} | flow_lm_flow {} | mimi_decoder {}{}",
        b.text_conditioner.g.nodes.len(),
        b.flow_lm_main.g.nodes.len(),
        b.flow_lm_flow.g.nodes.len(),
        b.mimi_decoder.g.nodes.len(),
        b.mimi_encoder
            .as_ref()
            .map(|e| format!(" | mimi_encoder {}", e.g.nodes.len()))
            .unwrap_or_default()
    );
    println!("threads: 1 (no rayon/thread-pool dependency; AVX2+FMA on one core)");
    println!();

    // Warm up once so the first-touch page faults and any lazy weight expansion
    // do not land in the measured reps.
    let mut ex = Exec::new();
    let mut ed = Exec::new();
    let mut zip = |f: usize| -> Vec<f32> {
        match &z {
            Some(all) => {
                let end = (f + 1) * dim;
                if end > all.len() {
                    panic!("z exhausted at frame {f}");
                }
                all[f * dim..end].to_vec()
            }
            None => {
                let mut n = Noise::new(12345);
                (0..dim).map(|_| n.gaussian()).collect()
            }
        }
    };
    let t_w0 = Instant::now();
    let _ = b.synthesize(&mut ex, &mut ed, &text, &voice, None, &mut zip, z.is_some());
    let warm = t_w0.elapsed();

    // --- measured reps -----------------------------------------------------
    // Clean and fully-instrumented passes are run ALTERNATELY, not in two blocks.
    // The machine drifts ~1.5x within a single process (thermal/boost), and two
    // sequential blocks land on different drift states, so comparing block-minima
    // can even come out negative. Alternating keeps each clean/instrumented pair
    // adjacent, and the per-pair difference is what isolates timer overhead.
    let mut all_wall: Vec<f64> = Vec::new();
    let mut timed_walls: Vec<f64> = Vec::new();
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let mut best: Option<(Prof, f64)> = None;
    ex.acct_all = true;
    ed.acct_all = true;
    ex.acct_nodes = true;
    ed.acct_nodes = true;
    for r in 0..reps {
        // The same z is replayed with the same per-rep seed on both passes.
        let seed = 20261026u64.wrapping_add(r as u64);

        // (a) clean, phase timers only
        let mut prof = Prof::default();
        let mut noise = Noise::new(seed);
        let zc = z.clone();
        let mut nf = |f: usize| -> Vec<f32> {
            match &zc {
                Some(all) => all[f * dim..(f + 1) * dim].to_vec(),
                None => (0..dim).map(|_| noise.gaussian()).collect(),
            }
        };
        ex.account = false;
        ed.account = false;
        let t0 = Instant::now();
        let audio = b.synthesize_prof(
            &mut ex,
            &mut ed,
            &text,
            &voice,
            None,
            &mut nf,
            z.is_some(),
            &mut prof,
        );
        let clean = t0.elapsed().as_secs_f64();
        all_wall.push(clean);

        // (b) instrumented, every node timed
        let mut noise = Noise::new(seed);
        let zc = z.clone();
        let mut nf = |f: usize| -> Vec<f32> {
            match &zc {
                Some(all) => all[f * dim..(f + 1) * dim].to_vec(),
                None => (0..dim).map(|_| noise.gaussian()).collect(),
            }
        };
        ex.account = true;
        ed.account = true;
        let t1 = Instant::now();
        let _ = b.synthesize(&mut ex, &mut ed, &text, &voice, None, &mut nf, z.is_some());
        let timed = t1.elapsed().as_secs_f64();
        timed_walls.push(timed);
        pairs.push((clean, timed));

        println!(
            "rep {r}: clean={clean:.3}s  instrumented={timed:.3}s  delta={:+.3}s frames={} audio={:.3}s",
            timed - clean,
            prof.frames,
            audio.len() as f64 / b.meta.sample_rate as f64
        );
        if best.as_ref().map(|(_, w)| clean < *w).unwrap_or(true) {
            best = Some((prof.clone(), clean));
        }
    }
    ex.account = false;
    ed.account = false;
    let (prof, wall) = best.unwrap();
    let audio_secs = prof.frames as f64 / b.meta.frame_rate;
    let sr = b.meta.sample_rate as f64;

    // Divide the instrumented accumulators by the number of instrumented passes so
    // every per-op / per-node figure is per synthesis, comparable with the phase
    // table above.
    let runs = timed_walls.len().max(1) as f64;
    for v in ex.acct_op.values_mut() {
        *v = (*v as f64 / runs) as u64;
    }
    for v in ed.acct_op.values_mut() {
        *v = (*v as f64 / runs) as u64;
    }
    for v in ex.acct_op_tag.values_mut() {
        *v = (*v as f64 / runs) as u64;
    }
    for v in ed.acct_op_tag.values_mut() {
        *v = (*v as f64 / runs) as u64;
    }
    for v in ex.acct_node.values_mut() {
        *v = (*v as f64 / runs) as u64;
    }
    for v in ed.acct_node.values_mut() {
        *v = (*v as f64 / runs) as u64;
    }

    // Timer overhead is measured DIRECTLY, not inferred from clean-vs-instrumented
    // pair deltas. Adjacent pairs differ by up to 0.9 s here purely from machine
    // drift, which swamps the few-ms timer cost, so a pair delta cannot resolve it.
    // A tight loop on the same `Instant::now()/elapsed()` pair gives the cost per
    // node-timer, which is then multiplied by the node-timer count per synthesis.
    let timer_ns = {
        let mut acc = 0u64;
        for _ in 0..3 {
            let t = Instant::now();
            acc = acc.wrapping_add(t.elapsed().as_nanos() as u64);
        }
        let iters = 1_000_000u64;
        let t = Instant::now();
        for _ in 0..iters {
            let t0 = Instant::now();
            acc = acc.wrapping_add(t0.elapsed().as_nanos() as u64);
        }
        std::hint::black_box(acc);
        t.elapsed().as_nanos() as f64 / iters as f64
    };
    // Node-timers per synthesis: flow graphs run once per frame, the decoder runs
    // ceil(frames/12) times; node counts are from the graph listing above.
    let node_timers = b.flow_lm_main.g.nodes.len() as f64 * prof.frames as f64
        + (b.flow_lm_flow.g.nodes.len() + prof.n("flow_lm_main(text)") as usize * 0)
            as f64
            * prof.frames as f64
        + b.mimi_decoder.g.nodes.len() as f64 * prof.n("mimi_decoder") as f64;
    let dmean = timer_ns * node_timers / 1e9;
    println!();
    println!("=== timestamping overhead ===");
    println!("measured Instant::now()+elapsed() cost : {timer_ns:.0} ns per node-timer");
    println!("node-timers per synthesis             : {node_timers:.0}");
    println!(
        "  -> {:.3} s total, {:+.2}% of the {:.3} s synthesis",
        dmean,
        dmean / wall * 100.0,
        wall
    );
    println!(
        "     (clean-vs-instrumented pair deltas are also printed per rep above, but\n\
         they swing +/-0.9 s on machine drift alone and cannot resolve this.)"
    );

    println!();
    println!("=== RTF definition ===");
    println!(
        "RTF (time/audio)      = synth_wall / audio_wall = {:.4}s / {:.4}s = {:.3}",
        wall, audio_secs, wall / audio_secs
    );
    println!(
        "speed (audio/time)    = audio_wall / synth_wall = {:.3}x  <-- this is the 'rtf=0.7x' style print",
        audio_secs / wall
    );
    println!(
        "per-frame realtime budget is {:.1} ms; measured {:.2} ms/frame",
        1000.0 / b.meta.frame_rate,
        wall * 1e3 / prof.frames as f64
    );
    println!("threads: 1;  frames={}; warmup={:.3}s", prof.frames, warm.as_secs_f64());
    println!();

    println!("=== per-graph split of the frame loop (wall phase timers) ===");
    println!(
        "{:<22} {:>10} {:>9} {:>9} {:>10}",
        "phase", "ms", "calls", "ms/call", "% of loop"
    );
    let loop_total = wall * 1e3;
    let mut rows = prof.phase.clone();
    rows.sort_by_key(|a| std::cmp::Reverse(a.1));
    for (label, ns) in &rows {
        let ms = *ns as f64 / 1e6;
        let calls = prof.n(label);
        println!(
            "{label:<22} {ms:>10.2} {calls:>9} {:>9.2} {:>9.1}%",
            if calls > 0 { ms / calls as f64 } else { 0.0 },
            ms / loop_total * 100.0
        );
    }
    println!("{:<22} {:>10.2}", "TOTAL (phases)", prof.total_ms());
    println!(
        "{:<22} {:>10.2}  ({:.1}% of wall; remainder is noise sampling, tensor\n{}\
         clone/copy of the state vectors, EOS bookkeeping and decode batching)",
        "WALL", loop_total,
        prof.total_ms() / loop_total * 100.0,
        " ".repeat(22)
    );

    // --- per-op inside each graph ---------------------------------------------
    // The accumulators were filled by the interleaved instrumented passes above, and
    // averaged to per-synthesis. `merge_nodes` folds the two Execs' per-node maps
    // together, since flow/decoder share one Exec each and the tag identifies which
    // graph a node belongs to.
    let mut nodes: Vec<(String, u64)> = Vec::new();
    for (e, tag) in [(&ex, "flow"), (&ed, "decoder")] {
        let _ = tag;
        for (k, v) in &e.acct_node {
            nodes.push((k.clone(), *v));
        }
    }
    nodes.sort_by_key(|a| std::cmp::Reverse(a.1));
    let info: std::collections::HashMap<String, tinytts::exec::NodeInfo> = ex
        .acct_node_info
        .iter()
        .chain(ed.acct_node_info.iter())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    println!();
    println!("=== top 5 nodes by time, all graphs, per synthesis (ms, calls, shapes) ===");
    for (nm, ns) in nodes.iter().take(5) {
        let calls = ex
            .acct_node_calls
            .get(nm)
            .or_else(|| ed.acct_node_calls.get(nm))
            .copied()
            .unwrap_or(1);
        let ms_total = *ns as f64 / 1e6;
        // `calls` is the raw count across every instrumented pass, so the per-call
        // figure is total / calls; showing the raw count would invite reading a
        // 12-invocation node as if it were 12x slower than it is.
        println!(
            "  {:<22} per-synth {:>8.2} ms   per-call {:>8.3} ms   calls/synth {:.1}",
            info.get(nm).map(|i| i.op.as_str()).unwrap_or("?"),
            ms_total,
            ms_total / calls as f64,
            calls as f64 / runs
        );
        println!("      name    {nm}");
        if let Some(i) = info.get(nm) {
            println!("      graph   {}", if i.graph.is_empty() { "-" } else { &i.graph });
            println!("      in      {}", i.in_shapes);
            println!("      out     {}", i.out_shapes);
            println!("      attrs   {}", if i.attrs.is_empty() { "-" } else { &i.attrs });
        }
    }
    ex.acct_nodes = false;
    ed.acct_nodes = false;

    let mut tagged: Vec<((String, String), u64)> =
        ex.acct_op_tag.iter().map(|(k, v)| (k.clone(), *v)).collect();
    tagged.extend(ed.acct_op_tag.iter().map(|(k, v)| (k.clone(), *v)));
    let grand: u64 = tagged.iter().map(|(_, v)| *v).sum();
    let _ = grand;

    println!();
    println!("=== top 5 ops by time, per graph (all nodes timed) ===");
    println!("    'nodes' is the op's node count. Timestamping overhead is measured above");
    println!("    and is small, so these ms are close to absolute, not only a ranking.");
    let op_counts = |label: &str| -> std::collections::HashMap<String, usize> {
        let m = match label {
            "text_conditioner" => &b.text_conditioner,
            "flow_lm_flow" => &b.flow_lm_flow,
            "mimi_decoder" => &b.mimi_decoder,
            _ => &b.flow_lm_main,
        };
        let mut h = std::collections::HashMap::new();
        for n in &m.g.nodes {
            *h.entry(n.op.clone()).or_insert(0) += 1;
        }
        h
    };
    let mut graphs: Vec<String> = tagged.iter().map(|((g, _), _)| g.clone()).collect();
    graphs.sort();
    graphs.dedup();
    for g in &graphs {
        let mut ops: Vec<(&str, u64)> = tagged
            .iter()
            .filter(|((gg, _), _)| gg == g)
            .map(|((_, op), v)| (op.as_str(), *v))
            .collect();
        ops.sort_by_key(|a| std::cmp::Reverse(a.1));
        let gt: u64 = ops.iter().map(|(_, v)| *v).sum::<u64>();
        let counts = op_counts(g);
        let phase_total = match g.as_str() {
            "flow_lm_main" => prof.ms("flow_lm_main") + prof.ms("flow_lm_main(text)"),
            other => prof.ms(other),
        };
        println!();
        println!(
            "  {g}  (per synthesis; {:.2} ms attributed, clean phase {:.2} ms)",
            gt as f64 / 1e6,
            phase_total
        );
        println!(
            "    {:<22} {:>9} {:>8} {:>7}",
            "op", "ms", "% graph", "nodes"
        );
        for (op, ns) in ops.iter().take(5) {
            let n_nodes = *counts.get(*op).unwrap_or(&0) as u64;
            println!(
                "    {op:<22} {:>9.2} {:>7.1}% {:>7}",
                *ns as f64 / 1e6,
                *ns as f64 / gt as f64 * 100.0,
                n_nodes
            );
        }
    }
    println!();
    println!(
        "note: per-graph ms come from the clean pass; per-op and per-node ms are the\n\
         mean over {reps} instrumented passes."
    );
    let _ = sr;
}

/// `.npy` -> `T`. Mirrors the helper in `examples/pocket.rs`.
fn npy_f32(n: &tinytts::pocket::Npy, dt: tinytts::onnx::Dt) -> tinytts::tensor::T {
    use tinytts::onnx::Dt as D;
    match dt {
        D::F32 => {
            let mut t = tinytts::tensor::T::new(D::F32, n.shape.clone());
            t.fm().copy_from_slice(&n.f32s());
            t
        }
        D::I64 => {
            let v: Vec<i64> = n
                .data
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            tinytts::tensor::T::from_i64(n.shape.clone(), v)
        }
        D::Bool => {
            let mut t = tinytts::tensor::T::new(D::Bool, n.shape.clone());
            t.dm().copy_from_slice(&n.data);
            t
        }
        _ => {
            let mut t = tinytts::tensor::T::new(dt, n.shape.clone());
            t.dm().copy_from_slice(&n.data);
            t
        }
    }
}
