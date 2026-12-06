//! Shared test plumbing for the Pocket-TTS suites.
//!
//! The bundle (`bundle.json` plus five `*_int8.onnx` graphs) is a third-party
//! download and is not in this repository. When it is absent these tests must
//! say so and skip, not fail with `read ...: The system cannot find the path`,
//! which reads like a regression and costs a session to re-diagnose.

#![allow(dead_code)]

use std::path::Path;

/// Where the bundle lives. Set `BUNDLE` to point at a checkout elsewhere.
///
/// Default is `<repo>/pocket_bundle`, so a clone plus one download is enough and
/// no test depends on a previous session's scratch directory.
pub fn bundle_dir() -> String {
    std::env::var("BUNDLE").unwrap_or_else(|_| "../pocket_bundle".to_string())
}

/// `true` if the bundle is present and usable, printing the reason when it is not.
///
/// Callers return early rather than panicking: a missing third-party download is
/// a configuration state, not a test failure. `cargo test` stays green and the
/// skip line names the exact file that is missing.
pub fn bundle_ready() -> bool {
    let dir = bundle_dir();
    let need = ["bundle.json", "mimi_encoder_int8.onnx"];
    for f in need {
        let p = format!("{dir}/{f}");
        if !Path::new(&p).exists() {
            eprintln!(
                "SKIP: bundle not found ({p} missing).\n      \
                 Download ken107/pocket-tts-onnx tag english_2m_refl_2026-10 into \
                 {dir}, or set BUNDLE=<dir>."
            );
            return false;
        }
    }
    true
}

/// Skip unless a golden directory exists. Used by the Milestone-B suites whose
/// `.npy` fixtures are gitignored (they are ~4.5k files).
pub fn golden_ready(root: &str) -> bool {
    if Path::new(root).exists() {
        return true;
    }
    eprintln!(
        "SKIP: golden tensors not found ({root} missing).\n      \
         Regenerate with scripts/verify/dump_pocket_golden.py, or set GOLDEN=<dir>."
    );
    false
}