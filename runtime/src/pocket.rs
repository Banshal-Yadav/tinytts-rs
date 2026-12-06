//! Pocket TTS pipeline: the host-side glue that is not in any ONNX graph.
//!
//! The bundle is five graphs wired together by code, not by ONNX:
//!
//! ```text
//!   text --tokenizer--> token_ids --text_conditioner--> text_embeddings
//!                                                          |
//!   voice clip --mimi_encoder--> latents --+ bos_before_voice --+
//!                                                          v
//!                            flow_lm_main (priming) --> 16 voice state tensors
//!                                                          |
//!   per frame: flow_lm_main(prev latent) --> conditioning, eos_logit
//!              sample z ~ N(0, sqrt(temperature))
//!              flow_lm_flow(c = conditioning, x = z) --> latent
//!              flow_lm_main state updated
//!   every N frames: mimi_decoder(latent batch) --> audio
//! ```
//!
//! Everything the graphs do not own lives here: tokenization, the frame loop,
//! the Gaussian noise, EOS handling, WAV IO, resampling and the priming step.
//! Parameter defaults come from `bundle.json`, not from constants, so another
//! bundle in the same family works without a code change.

use crate::exec::Exec;
use crate::graph::Model;
use crate::json::{self, J};
use crate::onnx::{self, Dt};
use crate::tensor::T;
use crate::tok::Tokenizer;

/// Reference clips are capped at this length before the voice is encoded.
///
/// Mirrors `MAX_CLIP_SECONDS` in `scripts/verify/pocket_voice.py`; a longer clip
/// only makes priming slower and the attention cache is fixed at 1000 positions.
pub const MAX_CLIP_SECONDS: f64 = 30.0;

/// Latents per `mimi_decoder` call. The reference decodes every latent the
/// generator has queued, so the batch size only bounds latency, not output.
pub const DECODE_FRAMES: usize = 12;

/// Tokens per second the reference uses to size a chunk's frame budget.
const TOKENS_PER_SECOND_ESTIMATE: f64 = 3.0;
/// Slack on that estimate, in seconds.
const GEN_SECONDS_PADDING: f64 = 2.0;

/// The `max_frames` value that means "size the budget from the token count".
const DEFAULT_MAX_FRAMES: usize = 500;

/// Wall-clock accounting for the pipeline glue.
///
/// Per-node `Instant::now()` inside `Exec::run` costs ~7 us per node, which is
/// larger than most nodes in these graphs, so it cannot answer "which graph
/// dominates a frame". This instead puts one timer around each whole graph
/// invocation: ~6 timers per frame, overhead in the microseconds, and the phase
/// numbers add up to the measured synthesis wall.
/// Phase and call accumulators for one synthesis run. `Clone` so the harness can
/// keep the fastest run's phase split while still averaging per-op totals.
#[derive(Clone, Default)]
pub struct Prof {
    /// (label, nanoseconds) summed over the whole run.
    pub phase: Vec<(String, u64)>,
    /// Number of invocations per label, so per-frame cost is derivable.
    pub calls: Vec<(String, u64)>,
    /// Frame count actually generated (for per-frame normalisation).
    pub frames: usize,
}

impl Prof {
    pub fn add(&mut self, label: &str, ns: u64) {
        match self.phase.iter_mut().find(|(l, _)| l == label) {
            Some(e) => e.1 += ns,
            None => self.phase.push((label.to_string(), ns)),
        }
        match self.calls.iter_mut().find(|(l, _)| l == label) {
            Some(e) => e.1 += 1,
            None => self.calls.push((label.to_string(), 1)),
        }
    }
    pub fn ms(&self, label: &str) -> f64 {
        self.phase
            .iter()
            .find(|(l, _)| l == label)
            .map(|(_, ns)| *ns as f64 / 1e6)
            .unwrap_or(0.0)
    }
    pub fn n(&self, label: &str) -> u64 {
        self.calls
            .iter()
            .find(|(l, _)| l == label)
            .map(|(_, c)| *c)
            .unwrap_or(0)
    }
    pub fn total_ms(&self) -> f64 {
        self.phase.iter().map(|(_, ns)| *ns as f64).sum::<f64>() / 1e6
    }
}

/// Everything in `bundle.json`.
pub struct Meta {
    pub raw: J,
    pub sample_rate: usize,
    pub frame_rate: f64,
    pub samples_per_frame: usize,
    pub latent_dim: usize,
    pub conditioning_dim: usize,
    pub temperature: f32,
    pub eos_threshold: f32,
    pub min_frames_before_eos: usize,
    pub frames_after_eos: usize,
    pub max_token_per_chunk: usize,
    pub max_decode_frames: usize,
    pub max_frames: usize,
    pub chunk_opts: crate::chunk::ChunkOpts,
    pub insert_bos_before_voice: bool,
    pub bos_before_voice_file: String,
    pub tokenizer_file: String,
    pub has_voice_cloning: bool,
    pub flow_lm_state: Vec<StateEntry>,
    pub mimi_state: Vec<StateEntry>,
}

/// One recurrent-state tensor, as `bundle.json` describes it.
#[derive(Clone)]
pub struct StateEntry {
    pub index: usize,
    pub path: String,
    pub dtype: Dt,
    pub shape: Vec<usize>,
    pub fill: String,
    pub input_name: String,
    pub output_name: String,
}

impl StateEntry {
    /// Byte size, for the working-set report.
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>().max(1) * self.dtype.size()
    }
}

impl Meta {
    /// Frames to generate for a chunk of `tokens` tokens.
    ///
    /// The reference does not run to a fixed ceiling: it sizes the budget from the
    /// token count, so a long chunk gets room to finish and a short one cannot
    /// ramble. `max_frames` overrides it when set from the CLI.
    pub fn max_gen_len(&self, tokens: usize) -> usize {
        if self.max_frames != DEFAULT_MAX_FRAMES {
            return self.max_frames;
        }
        let secs = tokens as f64 / TOKENS_PER_SECOND_ESTIMATE + GEN_SECONDS_PADDING;
        (secs * self.frame_rate).ceil() as usize
    }

    /// Frames to keep generating after EOS fires.
    ///
    /// Depends on the chunk's word count: the reference uses 3 for very short
    /// chunks (<= 4 words) and 1 otherwise, then adds a fixed 2. The bundle's
    /// `frames_after_eos_offset` records that same 2, so it is read when present
    /// and defaulted to 2 otherwise; an explicit recommendation overrides both.
    pub fn frames_after_eos(&self, chunk: &str) -> usize {
        if let Some(J::Num(n)) = self.raw.get("model_recommended_frames_after_eos") {
            return *n as usize;
        }
        let words = chunk.split_whitespace().count();
        let base = if words <= 4 { 3 } else { 1 };
        let offset = self
            .raw
            .get("frames_after_eos_offset")
            .map(|v| v.as_usize())
            .unwrap_or(2);
        base + offset
    }
}

impl Meta {
    pub fn load(dir: &str) -> Meta {
        let p = format!("{dir}/bundle.json");
        let raw = json::parse_file(&p);
        let get_f = |k: &str| raw.get(k).map(|v| v.as_f64());
        let get_u = |k: &str| raw.get(k).map(|v| v.as_usize());
        let val: Option<f64> = match raw.get("model_recommended_frames_after_eos") {
            Some(J::Num(n)) => Some(*n),
            _ => None,
        };
        let offset = get_u("frames_after_eos_offset").unwrap_or(0);
        let frames_after_eos = match val {
            Some(v) => v as usize,
            // Per-chunk; `Meta::frames_after_eos` recomputes this from the chunk
            // text. Kept here only for the load-time report.
            None => 1 + offset,
        };
        Meta {
            sample_rate: get_u("sample_rate").expect("sample_rate"),
            frame_rate: get_f("frame_rate").expect("frame_rate"),
            samples_per_frame: get_u("samples_per_frame").expect("samples_per_frame"),
            latent_dim: get_u("latent_dim").expect("latent_dim"),
            conditioning_dim: get_u("conditioning_dim").expect("conditioning_dim"),
            temperature: get_f("default_temperature").unwrap_or(0.7) as f32,
            eos_threshold: get_f("default_eos_threshold").unwrap_or(-4.0) as f32,
            min_frames_before_eos: get_u("min_frames_before_eos").unwrap_or(0),
            frames_after_eos,
            max_token_per_chunk: get_u("max_token_per_chunk").unwrap_or(50),
            max_decode_frames: get_u("max_decode_frames").unwrap_or(DECODE_FRAMES),
            max_frames: DEFAULT_MAX_FRAMES,
            chunk_opts: crate::chunk::ChunkOpts::from_meta(&raw),
            insert_bos_before_voice: raw
                .get("insert_bos_before_voice")
                .map(|v| v.as_bool())
                .unwrap_or(false),
            bos_before_voice_file: raw
                .get("bos_before_voice_file")
                .map(|v| v.as_str().to_string())
                .unwrap_or_else(|| "bos_before_voice.npy".into()),
            tokenizer_file: raw
                .get("tokenizer_file")
                .map(|v| v.as_str().to_string())
                .unwrap_or_else(|| "tokenizer.model".into()),
            has_voice_cloning: raw
                .get("has_voice_cloning")
                .map(|v| v.as_bool())
                .unwrap_or(false),
            flow_lm_state: parse_manifest(raw.get("flow_lm_state_manifest").expect("manifest")),
            mimi_state: parse_manifest(raw.get("mimi_state_manifest").expect("manifest")),
            raw,
        }
    }
}

fn parse_manifest(v: &J) -> Vec<StateEntry> {
    v.as_arr()
        .iter()
        .map(|e| {
            let dtype = match e.get("dtype").unwrap().as_str() {
                "float32" => Dt::F32,
                "float64" => Dt::F64,
                "int64" => Dt::I64,
                "int32" => Dt::I32,
                "bool" => Dt::Bool,
                other => panic!("state dtype {other}"),
            };
            StateEntry {
                index: e.get("index").unwrap().as_usize(),
                path: e.get("path").unwrap().as_str().to_string(),
                dtype,
                shape: e.get("shape").unwrap().shape(),
                fill: e
                    .get("fill")
                    .map(|f| f.as_str().to_string())
                    .unwrap_or_else(|| "zeros".into()),
                input_name: e.get("input_name").unwrap().as_str().to_string(),
                output_name: e.get("output_name").unwrap().as_str().to_string(),
            }
        })
        .collect()
}

/// One synthesized frame, recorded for replay in a reference implementation.
pub struct FrameTrace {
    pub chunk: usize,
    pub frame: usize,
    pub conditioning: Vec<f32>,
    /// Post-temperature-scale noise actually fed to the flow.
    pub z: Vec<f32>,
    pub latent: Vec<f32>,
    pub eos_logit: f32,
}

/// Build a fresh state tensor exactly as `bundle.json` prescribes.
///
/// `fill` is `nan` for flow_lm_main's attention caches, `ones` for the decoder's
/// `first` flags, otherwise `zeros`. Getting this wrong produces silent garbage
/// rather than an error, so it is read from the metadata rather than assumed.
pub fn fresh_state(e: &StateEntry) -> T {
    let n: usize = e.shape.iter().product::<usize>().max(1);
    let mut t = T::new(e.dtype, e.shape.clone());
    match e.dtype {
        Dt::F32 => {
            let v = t.fm();
            match e.fill.as_str() {
                "nan" => v.iter_mut().for_each(|x| *x = f32::NAN),
                "ones" => v.iter_mut().for_each(|x| *x = 1.0),
                _ => {}
            }
        }
        Dt::I64 => {
            let s = unsafe {
                std::slice::from_raw_parts_mut(t.dm().as_mut_ptr() as *mut i64, n)
            };
            if e.fill == "ones" {
                s.iter_mut().for_each(|x| *x = 1);
            }
        }
        Dt::Bool => {
            let d = t.dm();
            if e.fill == "ones" {
                d.iter_mut().for_each(|x| *x = 1);
            }
        }
        _ => {}
    }
    t
}

/// The reference's 5 ms linear fade-in (`sample_rate // 200` samples).
///
/// A freshly initialised Mimi decoder emits a small step in its first samples,
/// about -41 dBFS, which is audible as a click at the start of every chunk.
fn fade_ramp(sample_rate: usize) -> Vec<f32> {
    let n = (sample_rate / 200).max(1);
    (0..n).map(|i| i as f32 / n as f32).collect()
}

/// Decode the queued latents and apply the one-shot fade-in.
#[allow(clippy::too_many_arguments)]
fn decode_batch(
    ed: &mut Exec,
    decoder: &Model,
    md: &Meta,
    mimi_state: &mut Vec<(String, T)>,
    pending: &mut Vec<f32>,
    audio: &mut Vec<f32>,
    fade_in: &mut Option<Vec<f32>>,
    prof: &mut Prof,
) {
    let dim = md.latent_dim;
    let nf = pending.len() / dim;
    let mut feeds: Vec<(String, T)> = vec![(
        "latent".into(),
        T::from_f32(vec![1, nf, dim], std::mem::take(pending)),
    )];
    feeds.extend(mimi_state.iter().cloned());
    ed.acct_tag = "mimi_decoder".into();
    let t_dec = std::time::Instant::now();
    let dout = ed.run(decoder, feeds);
    prof.add("mimi_decoder", t_dec.elapsed().as_nanos() as u64);
    ed.acct_tag.clear();
    let mut pcm = dout[0].f().to_vec();
    if let Some(ramp) = fade_in.take() {
        let n = ramp.len().min(pcm.len());
        for (s, g) in pcm.iter_mut().zip(ramp.iter()).take(n) {
            *s *= g;
        }
    }
    audio.append(&mut pcm);
    *mimi_state = md
        .mimi_state
        .iter()
        .enumerate()
        .map(|(i, s)| (s.input_name.clone(), dout[1 + i].clone()))
        .collect();
}

/// The five graphs plus the tokenizer and metadata.
pub struct Bundle {
    pub dir: String,
    pub meta: Meta,
    pub tok: Tokenizer,
    pub text_conditioner: Model,
    pub flow_lm_main: Model,
    pub flow_lm_flow: Model,
    pub mimi_decoder: Model,
    pub mimi_encoder: Option<Model>,
}

impl Bundle {
    pub fn load(dir: &str) -> Bundle {
        let meta = Meta::load(dir);
        let m = |name: &str| {
            let p = format!("{dir}/{name}.onnx");
            let b = std::fs::read(&p).unwrap_or_else(|e| panic!("read {p}: {e}"));
            Model::new(onnx::parse(&b))
        };
        let tok = Tokenizer::load(&format!("{dir}/{}", meta.tokenizer_file));
        Bundle {
            dir: dir.to_string(),
            text_conditioner: m("text_conditioner_int8"),
            flow_lm_main: m("flow_lm_main_int8"),
            flow_lm_flow: m("flow_lm_flow_int8"),
            mimi_decoder: m("mimi_decoder_int8"),
            mimi_encoder: if meta.has_voice_cloning {
                Some(m("mimi_encoder_int8"))
            } else {
                None
            },
            tok,
            meta,
        }
    }

    /// Report the byte size of every state tensor, for working-set accounting.
    pub fn state_bytes(&self) -> (usize, usize) {
        let f: usize = self.meta.flow_lm_state.iter().map(StateEntry::bytes).sum();
        let m: usize = self.meta.mimi_state.iter().map(StateEntry::bytes).sum();
        (f, m)
    }

    /// Print the per-tensor state table.
    pub fn print_state_report(&self) {
        for (label, list) in [
            ("flow_lm_main", &self.meta.flow_lm_state),
            ("mimi_decoder", &self.meta.mimi_state),
        ] {
            let total: usize = list.iter().map(StateEntry::bytes).sum();
            println!(
                "  {label}: {} tensors, {total} B ({} KiB)",
                list.len(),
                total / 1024
            );
            for e in list {
                println!(
                    "    [{:>2}] {:<52} {:<8} {:<24} {:<6} {:>10} B",
                    e.index,
                    truncate(&e.path, 52),
                    dtype_name(e.dtype),
                    format!("{:?}", e.shape),
                    e.fill,
                    e.bytes()
                );
            }
        }
    }

    // --- stage 1: text ------------------------------------------------------

    /// Text -> `text_embeddings [1, tokens, conditioning_dim]`.
    pub fn text_embeddings(&self, e: &mut Exec, text: &str) -> T {
        let ids = self.tok.encode(text);
        let n = ids.len();
        e.acct_tag = "text_conditioner".into();
        let out = e.run(
            &self.text_conditioner,
            vec![("token_ids".into(), T::from_i64(vec![1, n], ids))],
        );
        e.acct_tag.clear();
        out.into_iter().next().expect("text_conditioner output")
    }

    // --- stage 2: voice -----------------------------------------------------

    /// Reference audio -> `latents [1, frames, 112]`.
    pub fn encode_voice(&self, e: &mut Exec, audio: &[f32]) -> T {
        let enc = self.mimi_encoder.as_ref().expect("bundle has no mimi_encoder");
        let spf = self.meta.samples_per_frame;
        let frames = audio.len().div_ceil(spf);
        let n = frames * spf;
        let mut padded = vec![0f32; n];
        let take = audio.len().min(n);
        padded[..take].copy_from_slice(&audio[..take]);
        // The encoder takes whole frames and returns one latent per frame.
        e.acct_tag = "mimi_encoder".into();
        let out = e.run(enc, vec![("audio".into(), T::from_f32(vec![1, 1, n], padded))]);
        e.acct_tag.clear();
        out.into_iter()
            .next()
            .expect("encoder output")
    }

    /// Voice latents (+ `bos_before_voice`) -> the 16 primed `flow_lm_main` states.
    pub fn prime_voice(&self, e: &mut Exec, voice_latents: T) -> Vec<(String, T)> {
        let dim = self.meta.conditioning_dim;
        let mut embeds: Vec<f32> = Vec::new();
        let mut frames = 0usize;
        if self.meta.insert_bos_before_voice {
            let npy = read_npy(&format!("{}/{}", self.dir, self.meta.bos_before_voice_file));
            assert_eq!(
                npy.shape.len(),
                3,
                "bos_before_voice should be [1, frames, dim], got {:?}",
                npy.shape
            );
            assert_eq!(
                npy.shape[2], dim,
                "bos_before_voice last dim {} != conditioning_dim {dim}",
                npy.shape[2]
            );
            embeds.extend_from_slice(&npy.f32s());
            frames += npy.shape[1];
        }
        embeds.extend_from_slice(voice_latents.f());
        frames += voice_latents.dims[1];

        let mut feeds: Vec<(String, T)> = vec![
            (
                "sequence".into(),
                T::from_f32(vec![1, 0, self.meta.latent_dim], Vec::new()),
            ),
            (
                "text_embeddings".into(),
                T::from_f32(vec![1, frames, dim], embeds),
            ),
        ];
        for s in &self.meta.flow_lm_state {
            feeds.push((s.input_name.clone(), fresh_state(s)));
        }
        e.acct_tag = "flow_lm_main(prime)".into();
        let out = e.run(&self.flow_lm_main, feeds);
        e.acct_tag.clear();
        // Output order is [conditioning, eos_logit, out_state_0..N]; the states are
        // the tail, one per manifest entry.
        let states = &out[2..];
        self.meta
            .flow_lm_state
            .iter()
            .enumerate()
            .map(|(i, s)| (s.input_name.clone(), states[i].clone()))
            .collect()
    }

    /// Reference clip (any WAV) -> primed voice state, entirely in Rust.
    ///
    /// This is the whole cloning path: read, resample to the model rate with the
    /// windowed-sinc resampler, cap at 30 s, pad to a whole frame, encode, prime.
    /// Every step mirrors `scripts/verify/pocket_voice.py`, which is the ONNX
    /// Runtime reference for the same operation; `tests/enc_gate.rs` checks that
    /// the two agree on the intermediate latents and on the final state.
    pub fn voice_from_ref_wav(
        &self,
        e: &mut Exec,
        path: &str,
    ) -> (T, Vec<(String, T)>) {
        let (audio, rate) = read_wav(path);
        let mut audio = resample_sinc(&audio, rate, self.meta.sample_rate as u32);
        let cap = (MAX_CLIP_SECONDS * self.meta.sample_rate as f64) as usize;
        if audio.len() > cap {
            audio.truncate(cap);
        }
        let latents = self.encode_voice(e, &audio);
        let state = self.prime_voice(e, latents.clone());
        (latents, state)
    }

    // --- stage 3: frame loop ------------------------------------------------

    /// Synthesize `text` with a given voice state and noise source.
    ///
    /// `noise` supplies the per-frame latent samples; it is a parameter so the
    /// exact same noise can be fed to a second runtime for comparison.
    /// `trace`, when set, records `(chunk, frame, conditioning[64], z[32],
    /// latent[32])` for every frame so an external reference can replay it.
    pub fn synthesize<F: FnMut(usize) -> Vec<f32>>(
        &self,
        ex: &mut Exec,
        ed: &mut Exec,
        text: &str,
        voice_state: &[(String, T)],
        trace: Option<&mut Vec<FrameTrace>>,
        noise: &mut F,
        z_prescaled: bool,
    ) -> Vec<f32> {
        let mut prof = Prof::default();
        self.synthesize_prof(
            ex,
            ed,
            text,
            voice_state,
            trace,
            noise,
            z_prescaled,
            &mut prof,
        )
    }

    /// `synthesize` with one wall timer around each graph invocation.
    ///
    /// The extra cost is ~6 `Instant::now()` per frame, which is negligible
    /// against a ~100 ms frame, and unlike per-node timing it does not perturb
    /// the measurement it reports.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_prof<F: FnMut(usize) -> Vec<f32>>(
        &self,
        ex: &mut Exec,
        ed: &mut Exec,
        text: &str,
        voice_state: &[(String, T)],
        trace: Option<&mut Vec<FrameTrace>>,
        noise: &mut F,
        z_prescaled: bool,
        prof: &mut Prof,
    ) -> Vec<f32> {
        let md = &self.meta;
        let dim = md.latent_dim;
        let chunks = self.chunk_text(text);
        let std = md.temperature.sqrt();
        let mut audio: Vec<f32> = Vec::new();
        let mut frame_idx = 0usize;
        let mut trace = trace;

        for (ci, chunk) in chunks.iter().enumerate() {
            // Working state for this chunk: the voice state.
            let mut flow_state: Vec<(String, T)> = voice_state.to_vec();
            let mut mimi_state: Vec<(String, T)> = md
                .mimi_state
                .iter()
                .map(|s| (s.input_name.clone(), fresh_state(s)))
                .collect();

            // Condition on the text. Empty sequence, so the transformer consumes
            // only the text embeddings.
            let embeds = self.text_embeddings(ex, chunk);
            let chunk_tokens = self.tok.encode(chunk).len();
            {
                let mut feeds: Vec<(String, T)> = vec![
                    (
                        "sequence".into(),
                        T::from_f32(vec![1, 0, dim], Vec::new()),
                    ),
                    ("text_embeddings".into(), embeds),
                ];
                feeds.extend(flow_state.iter().cloned());
                ex.acct_tag = "flow_lm_main(text)".into();
                let t_ = std::time::Instant::now();
                let out = ex.run(&self.flow_lm_main, feeds);
                prof.add("flow_lm_main(text)", t_.elapsed().as_nanos() as u64);
                ex.acct_tag.clear();
                flow_state = md
                    .flow_lm_state
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.input_name.clone(), out[2 + i].clone()))
                    .collect();
            }

            // Autoregressive frame loop.
            let mut current = T::from_f32(vec![1, 1, dim], vec![f32::NAN; dim]);
            let mut pending: Vec<f32> = Vec::new();
            let mut eos_step: Option<usize> = None;
            let empty_text = T::from_f32(vec![1, 0, md.conditioning_dim], Vec::new());
            let frames_after = md.frames_after_eos(chunk);
            let max_gen_len = md.max_gen_len(chunk_tokens);

            // A fresh Mimi decoder state puts a small step (about -41 dBFS) in its
            // first samples, heard as a click at the start of every chunk. The
            // reference fades the first 5 ms in; without it the onset is a step.
            let mut fade_in = Some(fade_ramp(md.sample_rate));

            for step in 0..max_gen_len {
                let mut feeds: Vec<(String, T)> = vec![
                    ("sequence".into(), current.clone()),
                    ("text_embeddings".into(), empty_text.clone()),
                ];
                feeds.extend(flow_state.iter().cloned());
                ex.acct_tag = "flow_lm_main".into();
                let t_main = std::time::Instant::now();
                let out = ex.run(&self.flow_lm_main, feeds);
                prof.add("flow_lm_main", t_main.elapsed().as_nanos() as u64);
                ex.acct_tag.clear();
                let conditioning = out[0].clone();
                let eos_logit = out[1].f()[0];
                if std::env::var("EOS_DEBUG").is_ok() {
                    eprintln!(
                        "[eos] chunk={ci} step={step} logit={eos_logit:+.4} \
                         threshold={:+.4} eos_step={eos_step:?} min_before={}",
                        md.eos_threshold, md.min_frames_before_eos
                    );
                }
                if eos_logit > md.eos_threshold
                    && eos_step.is_none()
                    && step >= md.min_frames_before_eos
                {
                    eos_step = Some(step);
                }
                // The frame that crosses `eos_step + frames_after` is not emitted.
                // It is generated from a state that has already decided to stop, so
                // its latent is unconstrained; keeping it adds 80 ms of babble per
                // chunk and is the reference's explicit choice, not an off-by-one.
                if eos_step.is_some_and(|s| step >= s + frames_after) {
                    break;
                }

                // z ~ N(0, sqrt(temperature)) from the caller's noise source, then
                // the one-step flow maps it to the latent.
                //
                // The scaling happens here, not in the noise source, so the
                // caller supplies unit-variance samples. A replayed z file already
                // contains the scaled values (it is a dump of what was fed to the
                // flow), so it must bypass this step - otherwise it gets scaled
                // twice and every frame after 0 diverges.
                let mut z = noise(frame_idx);
                assert_eq!(z.len(), dim, "noise frame {frame_idx} has wrong length");
                if !z_prescaled {
                    for v in z.iter_mut() {
                        *v *= std;
                    }
                }
                let z_for_trace = if trace.is_some() { z.clone() } else { Vec::new() };
                let c_for_trace = if trace.is_some() {
                    conditioning.f().to_vec()
                } else {
                    Vec::new()
                };
                ex.acct_tag = "flow_lm_flow".into();
                let t_flow = std::time::Instant::now();
                let latent = ex
                    .run(
                        &self.flow_lm_flow,
                        vec![
                            ("c".into(), conditioning),
                            ("x".into(), T::from_f32(vec![1, dim], z)),
                        ],
                    )
                    .into_iter()
                    .next()
                    .expect("flow output");
                prof.add("flow_lm_flow", t_flow.elapsed().as_nanos() as u64);
                ex.acct_tag.clear();
                pending.extend_from_slice(latent.f());
                current = T::from_f32(vec![1, 1, dim], latent.f().to_vec());

                flow_state = md
                    .flow_lm_state
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.input_name.clone(), out[2 + i].clone()))
                    .collect();
                if let Some(tr) = trace.as_deref_mut() {
                    tr.push(FrameTrace {
                        chunk: ci,
                        frame: frame_idx,
                        conditioning: c_for_trace,
                        z: z_for_trace,
                        latent: latent.f().to_vec(),
                        eos_logit,
                    });
                }
                frame_idx += 1;
                prof.frames += 1;

                // Decode in batches; the decoder is stateful across batches.
                if pending.len() / dim >= md.max_decode_frames {
                    decode_batch(
                        ed,
                        &self.mimi_decoder,
                        md,
                        &mut mimi_state,
                        &mut pending,
                        &mut audio,
                        &mut fade_in,
                        prof,
                    );
                }
            }

            // Flush the tail of the chunk. The reference does this through a queue
            // sentinel; batching it here is the same set of frames.
            if !pending.is_empty() {
                decode_batch(
                    ed,
                    &self.mimi_decoder,
                    md,
                    &mut mimi_state,
                    &mut pending,
                    &mut audio,
                    &mut fade_in,
                    prof,
                );
            }
        }
        audio
    }

    /// Split `text` the way the reference implementation does.
    ///
    /// See `crate::chunk`: the rules are not obvious (inner punctuation, closing
    /// quotes, decimal gluing, comma sub-split) and each one changes the chunk
    /// count, so this delegates rather than re-deriving them.
    pub fn chunk_text(&self, text: &str) -> Vec<String> {
        crate::chunk::split_into_best_sentences(
            &self.tok,
            text,
            self.meta.max_token_per_chunk,
            &self.meta.chunk_opts,
        )
    }

    /// `prepare_text_prompt` on its own, for the chunker differential test.
    pub fn prepare_text(&self, text: &str) -> String {
        crate::chunk::prepare_text_prompt(text, &self.meta.chunk_opts).0
    }

    /// Token count of a prepared string, as the reference counts it.
    pub fn token_count(&self, text: &str) -> usize {
        let (prepared, _) = crate::chunk::prepare_text_prompt(text, &self.meta.chunk_opts);
        self.tok.encode(prepared.trim()).len()
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        s[..n].to_string()
    }
}

fn dtype_name(d: Dt) -> &'static str {
    match d {
        Dt::F32 => "f32",
        Dt::F16 => "f16",
        Dt::I8 => "i8",
        Dt::U8 => "u8",
        Dt::I32 => "i32",
        Dt::I64 => "i64",
        Dt::F64 => "f64",
        Dt::Bool => "bool",
    }
}

/// A `.npy` array (v1.0/v2.0, C-order, little-endian).
pub struct Npy {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Npy {
    pub fn f32s(&self) -> Vec<f32> {
        assert!(self.dtype.starts_with("<f4") || self.dtype == "float32", "npy dtype {}", self.dtype);
        self.data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Parse a `.npy`. Only the header fields that matter are read: `descr`, `shape`.
pub fn read_npy(path: &str) -> Npy {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert!(b.len() > 10, "npy {path}: too short");
    assert_eq!(&b[0..6], b"\x93NUMPY", "npy {path}: bad magic");
    let major = b[6];
    let (hlen, hstart) = if major == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10usize)
    } else {
        (
            u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize,
            12usize,
        )
    };
    let header = std::str::from_utf8(&b[hstart..hstart + hlen]).expect("npy header utf8");
    let (dtype, shape) = parse_header(header);
    let data = b[hstart + hlen..].to_vec();
    let expect: usize = shape.iter().product::<usize>() * dtype_size(&dtype);
    assert_eq!(data.len(), expect, "npy {path}: {} bytes != {expect}", data.len());
    Npy { dtype, shape, data }
}

fn parse_header(h: &str) -> (String, Vec<usize>) {
    let di = h.find("'descr'").expect("descr");
    let rest = &h[di + 7..];
    let q1 = rest.find('\'').unwrap();
    let q2 = rest[q1 + 1..].find('\'').unwrap() + q1 + 1;
    let dtype = rest[q1 + 1..q2].to_string();

    let si = h.find("'shape'").expect("shape");
    let rest = &h[si..];
    let open = rest.find('(').unwrap();
    let close = rest.find(')').unwrap();
    let shape = rest[open + 1..close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().expect("npy shape dim"))
        .collect();
    (dtype, shape)
}

fn dtype_size(d: &str) -> usize {
    match d {
        "<f4" | "<i4" => 4,
        "<f8" | "<i8" => 8,
        "<f2" | "<i2" => 2,
        _ => 1,
    }
}

// --- WAV --------------------------------------------------------------------

/// Read a WAV: PCM16, PCM24, PCM32-float or PCM32-int, mono or stereo.
///
/// Returns `(samples, sample_rate)` with channels averaged to mono.
pub fn read_wav(path: &str) -> (Vec<f32>, u32) {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    assert!(b.len() > 44 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "not a WAV: {path}");
    let mut p = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // format, channels, rate, bits
    let mut data: Option<&[u8]> = None;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let sz = u32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap()) as usize;
        let body = &b[p + 8..(p + 8 + sz).min(b.len())];
        match id {
            b"fmt " => {
                let format = u16::from_le_bytes(body[0..2].try_into().unwrap());
                let ch = u16::from_le_bytes(body[2..4].try_into().unwrap());
                let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                let bits = u16::from_le_bytes(body[14..16].try_into().unwrap());
                fmt = Some((format, ch, rate, bits));
            }
            b"data" => data = Some(body),
            _ => {}
        }
        p += 8 + sz + (sz & 1);
    }
    let (format, ch, rate, bits) = fmt.expect("WAV has no fmt chunk");
    let data = data.expect("WAV has no data chunk");
    let ch = ch as usize;
    let frames = data.len() / (bits as usize / 8) / ch;
    let mut out = vec![0f32; frames];
    for (f, o) in out.iter_mut().enumerate() {
        let mut acc = 0f32;
        for c in 0..ch {
            let off = (f * ch + c) * (bits as usize / 8);
            acc += match (format, bits) {
                (3, 32) => f32::from_le_bytes(data[off..off + 4].try_into().unwrap()),
                (1, 16) => i16::from_le_bytes(data[off..off + 2].try_into().unwrap()) as f32 / 32768.0,
                (1, 24) => {
                    let v = i32::from_le_bytes([data[off], data[off + 1], data[off + 2], 0]);
                    (v << 8 >> 8) as f32 / 8388608.0
                }
                (1, 32) => i32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as f32
                    / 2147483648.0,
                (1, 8) => (data[off] as f32 - 128.0) / 128.0,
                (f, b) => panic!("unsupported WAV format {f} / {b}-bit"),
            };
        }
        *o = acc / ch as f32;
    }
    (out, rate)
}

/// Write 16-bit PCM mono WAV.
pub fn write_wav(path: &str, samples: &[f32], rate: u32) {
    let n = samples.len() * 2;
    let mut b = Vec::with_capacity(44 + n);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&((36 + n) as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(n as u32).to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        b.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, b).unwrap_or_else(|e| panic!("write {path}: {e}"));
}

/// Windowed-sinc resampler with a Kaiser window, for reference clips.
///
/// `live.rs` has a linear interpolator for 24 kHz -> device rate, which is fine
/// for playback. Reference audio for voice cloning needs better: it is resampled
/// once and then baked into the voice, so aliasing there is audible in the
/// cloned timbre forever. This is 16 taps per side of a Kaiser(beta=8.6) window.
pub fn resample_sinc(src: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || src.is_empty() {
        return src.to_vec();
    }
    const HALF: isize = 16;
    const BETA: f64 = 8.6;
    let ratio = from as f64 / to as f64;
    let out_len = ((src.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    let cutoff = if to < from { to as f64 / from as f64 } else { 1.0 };
    let i0b = bessel_i0(BETA);
    let mut w = [0f64; (2 * HALF + 1) as usize];
    for (i, wi) in w.iter_mut().enumerate() {
        let x = (i as isize - HALF) as f64 / HALF as f64;
        if x.abs() <= 1.0 {
            *wi = bessel_i0(BETA * (1.0 - x * x).max(0.0).sqrt()) / i0b;
        }
    }
    for i in 0..out_len {
        let center = i as f64 * ratio;
        let base = center.floor() as isize;
        let mut acc = 0f64;
        let mut norm = 0f64;
        for t in -HALF..=HALF {
            let idx = base + t;
            if idx < 0 || idx as usize >= src.len() {
                continue;
            }
            let x = center - idx as f64;
            let s = if x == 0.0 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                (px * cutoff).sin() / px
            };
            let a = w[(t + HALF) as usize];
            let c = s * a;
            acc += src[idx as usize] as f64 * c;
            norm += c;
        }
        out.push(if norm != 0.0 { (acc / norm) as f32 } else { 0.0 });
    }
    out
}

fn bessel_i0(x: f64) -> f64 {
    // Series expansion; accurate to ~1e-12 for the beta used here.
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..=32 {
        term *= (x / (2.0 * k as f64)) * (x / (2.0 * k as f64));
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Deterministic Gaussian noise, so two runtimes can be compared frame by frame.
///
/// `noise: &mut F` in `synthesize` is what makes the comparison meaningful: seed
/// both sides identically and the only difference left is the arithmetic.
pub struct Noise {
    state: u64,
    spare: Option<f32>,
}

impl Noise {
    pub fn new(seed: u64) -> Noise {
        Noise {
            state: seed | 1,
            spare: None,
        }
    }
    /// xorshift64*, then Box-Muller.
    fn uniform(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((v >> 40) as f32) / (1u32 << 24) as f32
    }
    pub fn gaussian(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let mut u = self.uniform();
        if u <= f32::MIN_POSITIVE {
            u = f32::MIN_POSITIVE;
        }
        let v = self.uniform();
        let r = (-2.0 * u.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * v;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}
