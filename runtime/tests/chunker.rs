//! Chunker differential test: our `split_text` against the reference implementation.
//!
//! The reference is `pocket_tts/models/text_chunking.py` from kyutai-labs/pocket-tts.
//! `scripts/verify/chunker_ref.py` ports it verbatim and dumps
//! `pocket_golden/chunker.json`, one entry per corpus text:
//!
//!   {"text": <input>, "prepared": <after prepare_text_prompt>,
//!    "chunks": [{"text": <chunk>, "tokens": <n>}, ...]}
//!
//! Our chunker must agree on the chunk boundaries and the text. Token counts are
//! checked too, because a boundary that lands on the wrong token shows up there
//! first even when the decoded text looks identical.
//!
//! Regenerate:
//!   python scripts/verify/chunker_ref.py pocket_bundle --json

use tinytts::pocket::Bundle;

fn repo_path(rel: &str) -> String {
    format!("{}/../{rel}", env!("CARGO_MANIFEST_DIR"))
}

fn bundle_dir() -> String {
    std::env::var("BUNDLE").unwrap_or_else(|_| repo_path("pocket_bundle"))
}

/// `(input, prepared, [(chunk_text, tokens)])`
type Case = (String, String, Vec<(String, usize)>);

fn cases() -> Vec<Case> {
    let p = repo_path("pocket_golden/chunker.json");
    if !std::path::Path::new(&p).exists() {
        return Vec::new();
    }
    let j = tinytts::json::parse_file(&p);
    j.as_arr()
        .iter()
        .map(|c| {
            let text = c.get("text").unwrap().as_str().to_string();
            let prepared = c.get("prepared").unwrap().as_str().to_string();
            let chunks = c
                .get("chunks")
                .unwrap()
                .as_arr()
                .iter()
                .map(|ch| {
                    (
                        ch.get("text").unwrap().as_str().to_string(),
                        ch.get("tokens").unwrap().as_usize(),
                    )
                })
                .collect();
            (text, prepared, chunks)
        })
        .collect()
}

#[test]
fn chunks_match_reference() {
    if !std::path::Path::new(&bundle_dir()).exists() {
        eprintln!("SKIP: bundle not found at {}", bundle_dir());
        return;
    }
    let cs = cases();
    if cs.is_empty() {
        eprintln!("SKIP: pocket_golden/chunker.json missing");
        return;
    }
    let b = Bundle::load(&bundle_dir());
    let mut failures: Vec<String> = Vec::new();
    for (input, prepared, want) in &cs {
        // `prepare_text_prompt` is the first half of the reference chunker; our
        // `split_text` folds it in, so compare the prepared form separately.
        let got_prepared = b.prepare_text(input);
        if &got_prepared != prepared {
            failures.push(format!(
                "prepare_text:\n   in  {input:?}\n   got {got_prepared:?}\n   want {prepared:?}"
            ));
        }
        let got = b.chunk_text(input);
        if got.len() != want.len() {
            failures.push(format!(
                "chunk count for {input:?}: got {} want {} \
                 (got {got:?}, want {:?})",
                got.len(),
                want.len(),
                want.iter().map(|w| &w.0).collect::<Vec<_>>()
            ));
            continue;
        }
        for (i, (wtext, wtokens)) in want.iter().enumerate() {
            if &got[i] != wtext {
                failures.push(format!(
                    "chunk {i} text for {input:?}:\n   got  {got:?}\n   want {wtext:?}",
                ));
            }
            let nt = b.token_count(&got[i]);
            if nt != *wtokens {
                failures.push(format!(
                    "chunk {i} tokens for {input:?}: got {nt} want {wtokens} ({:?})",
                    got[i]
                ));
            }
        }
        let total: usize = want.iter().map(|w| w.1).sum();
        let got_total: usize = got.iter().map(|c| b.token_count(c)).sum();
        if total != got_total {
            failures.push(format!(
                "total tokens for {input:?}: got {got_total} want {total}"
            ));
        }
    }
    for f in &failures {
        eprintln!("FAIL {f}");
    }
    assert!(
        failures.is_empty(),
        "{} chunker failure(s) across {} cases",
        failures.len(),
        cs.len()
    );
    eprintln!("chunker: {} cases match the reference", cs.len());
}

/// Single-chunk input must stay a single chunk; a split there means the
/// sentence-boundary detector fires on punctuation that is not a sentence end.
#[test]
fn short_text_is_one_chunk() {
    if !std::path::Path::new(&bundle_dir()).exists() {
        eprintln!("SKIP: bundle not found");
        return;
    }
    let b = Bundle::load(&bundle_dir());
    for text in [
        "Hello world.",
        "hello world",
        "The quick brown fox jumps over the lazy dog.",
        "A line without any final punctuation",
    ] {
        let got = b.chunk_text(text);
        assert_eq!(got.len(), 1, "{text:?} split into {got:?}");
    }
}

/// The EOS delay is per chunk and depends on the chunk's word count, so both the
/// reference count and ours must come from the chunk text, not from the whole input.
#[test]
fn frames_after_eos_is_per_chunk() {
    if !std::path::Path::new(&bundle_dir()).exists() {
        eprintln!("SKIP: bundle not found");
        return;
    }
    let b = Bundle::load(&bundle_dir());
    let offset = b.meta.raw.get("frames_after_eos_offset").map_or(0, |v| v.as_usize());
    assert_eq!(b.meta.frames_after_eos("Short one."), 3 + offset);
    assert_eq!(
        b.meta.frames_after_eos("This sentence has more than four words in it."),
        1 + offset
    );
}