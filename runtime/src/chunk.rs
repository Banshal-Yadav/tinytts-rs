//! Text chunking, ported from the reference implementation.
//!
//! Source: `pocket_tts/models/text_chunking.py` in kyutai-labs/pocket-tts. This is
//! a verbatim port, not a reimplementation: the sentence boundary rules, the
//! inner-punctuation exceptions (`Dr.`, `3.14`, `p.m.`), the closing-quote
//! handling, the comma sub-split for oversized segments, the decimal gluing and
//! the greedy regrouping all have to agree, because each one changes either the
//! chunk count or the text the model sees.
//!
//! `tests/chunker.rs` checks this against `scripts/verify/chunker_ref.py`, which
//! runs the same algorithm, on a corpus that exercises every branch.

use crate::json::J;
use crate::tok::Tokenizer;
use std::collections::HashSet;

const TERMINAL: [char; 4] = ['.', '!', '?', '\u{2026}'];
const WEAK: [char; 5] = [',', ';', ':', '-', '\u{2013}'];
const CLOSERS: [char; 7] = ['"', '\'', '\u{201d}', '\u{2019}', ')', ']', '\u{00bb}'];
const OPENERS: [char; 7] = ['"', '\'', '\u{201c}', '\u{2018}', '(', '[', '\u{00ab}'];
const TITLES: [&str; 9] = ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e."];
/// A closing quote can span several byte tokens; bound the lookahead.
const MAX_CLOSER_TOKENS: usize = 8;
/// How many tokens to look back for a title like `Dr.`.
const TITLE_WINDOW: usize = 6;

/// `bundle.json` fields that steer text preparation.
#[derive(Clone, Default)]
pub struct ChunkOpts {
    pub pad_with_spaces_for_short_inputs: bool,
    pub remove_semicolons: bool,
    pub append_terminal_punctuation: bool,
    pub capitalize_first_letter: bool,
    pub replace_characters: Vec<(char, char)>,
}

impl ChunkOpts {
    /// Read the options from a parsed `bundle.json`, defaulting the way the
    /// reference model's constructor does: append punctuation and capitalize are on.
    pub fn from_meta(raw: &J) -> ChunkOpts {
        let flag = |k: &str, dflt: bool| raw.get(k).map(|v| v.as_bool()).unwrap_or(dflt);
        let replace_characters = raw
            .get("replace_characters")
            .map(|v| {
                v.as_obj()
                    .iter()
                    .filter_map(|(from, to)| {
                        let f = from.chars().next()?;
                        let t = to.as_str().chars().next()?;
                        Some((f, t))
                    })
                    .collect()
            })
            .unwrap_or_default();
        ChunkOpts {
            pad_with_spaces_for_short_inputs: flag("pad_with_spaces_for_short_inputs", false),
            remove_semicolons: flag("remove_semicolons", false),
            append_terminal_punctuation: flag("append_terminal_punctuation", true),
            capitalize_first_letter: flag("capitalize_first_letter", true),
            replace_characters,
        }
    }
}

/// `\s` in the reference's regular expressions.
fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{b}' | '\u{c}')
}

/// `_ensure_terminal_punctuation`: the model is trained on sentences that end with
/// `.`, `!` or `?`. Without one the last word is mispronounced or repeated.
fn ensure_terminal_punctuation(text: &str) -> String {
    let cs: Vec<char> = text.chars().collect();
    let mut core_end = cs.len();
    while core_end > 0 && (CLOSERS.contains(&cs[core_end - 1]) || cs[core_end - 1] == ' ') {
        core_end -= 1;
    }
    let core = &cs[..core_end];
    let closers: String = cs[core_end..].iter().collect::<String>().trim().to_string();
    let Some(&last) = core.last() else {
        return text.to_string();
    };
    if TERMINAL.contains(&last) {
        return text.to_string();
    }
    if WEAK.contains(&last) {
        let mut w = core.len();
        while w > 0 && (WEAK.contains(&core[w - 1]) || core[w - 1] == ' ') {
            w -= 1;
        }
        let mut out: String = core[..w].iter().collect();
        out.push('.');
        out.push_str(&closers);
        return out;
    }
    format!("{text}.")
}

/// `re.sub(r"([.!?\u2026])\s*[,;:]", r"\1", ...)`: deleting a quote leaves
/// `"Hi?", she said` reading as a sentence end followed by a stray comma.
fn collapse_punct_comma(text: &str) -> String {
    let cs: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        out.push(c);
        i += 1;
        if TERMINAL.contains(&c) {
            let mut j = i;
            while j < cs.len() && is_space(cs[j]) {
                j += 1;
            }
            if j < cs.len() && matches!(cs[j], ',' | ';' | ':') {
                i = j + 1;
            }
        }
    }
    out
}

/// `prepare_text_prompt`: normalise the prompt and return
/// `(text, frames_after_eos_guess)`.
pub fn prepare_text_prompt(text: &str, o: &ChunkOpts) -> (String, usize) {
    let mut t = text.trim().to_string();
    if !o.replace_characters.is_empty() {
        let mapped: String = t
            .chars()
            .map(|c| {
                o.replace_characters
                    .iter()
                    .find(|(from, _)| *from == c)
                    .map_or(c, |(_, to)| *to)
            })
            .collect();
        t = mapped.split_whitespace().collect::<Vec<_>>().join(" ");
    }
    t = collapse_punct_comma(&t);
    assert!(!t.is_empty(), "Text prompt cannot be empty");
    for (from, to) in [("\n", " "), ("\r", " "), ("  ", " ")] {
        t = t.replace(from, to);
    }
    if o.remove_semicolons {
        t = t.replace(';', ",");
    }
    let words = t.split_whitespace().count();
    let frames_after_eos_guess = if words <= 4 { 3 } else { 1 };

    if o.capitalize_first_letter {
        let mut cs: Vec<char> = t.chars().collect();
        let start = cs.iter().take_while(|c| OPENERS.contains(c)).count();
        if start < cs.len() && !cs[start].is_uppercase() {
            cs[start] = cs[start].to_uppercase().next().unwrap_or(cs[start]);
            t = cs.into_iter().collect();
        }
    }
    if o.append_terminal_punctuation {
        t = ensure_terminal_punctuation(&t);
    }
    if o.pad_with_spaces_for_short_inputs && t.split_whitespace().count() < 5 {
        t = format!("{}{t}", " ".repeat(8));
    }
    (t, frames_after_eos_guess)
}

/// Punctuation that sits inside a token, not at a sentence end: `3.14`, `p.m.`,
/// `Dr. Miller`, `e.g. this`.
fn is_inner_punctuation(tokens: &[i64], idx: usize, tok: &Tokenizer) -> bool {
    let after = tok.decode(&tokens[idx - 1..=idx]);
    let mut it = after.chars();
    it.next();
    if let Some(second) = it.next() {
        if second.is_alphanumeric() {
            return true;
        }
    }
    let window_start = idx.saturating_sub(TITLE_WINDOW);
    let words = tok.decode(&tokens[window_start..idx]);
    let last = words.split_whitespace().last().unwrap_or("");
    TITLES.contains(&last) && (words.split_whitespace().count() > 1 || window_start == 0)
}

/// Skip the closing quotes and brackets that follow a sentence end, so they stay
/// with their sentence instead of starting the next one.
fn skip_closers(tokens: &[i64], idx: usize, tok: &Tokenizer) -> usize {
    let punctuation = tok.decode(&tokens[idx - 1..idx]);
    let mut start = idx;
    let stop = (idx + MAX_CLOSER_TOKENS).min(tokens.len());
    for end in idx + 1..=stop {
        let window = tok.decode(&tokens[idx - 1..end]);
        let after = &window[punctuation.len().min(window.len())..];
        if after.is_empty() || after.chars().any(|c| !CLOSERS.contains(&c) && c != '\u{fffd}') {
            break;
        }
        if !after.contains('\u{fffd}') {
            start = end;
        }
    }
    start
}

/// Token indices where a segment starts. Always begins at 0 and ends at `len`.
fn find_boundary_indices(
    tokens: &[i64],
    boundary: &HashSet<i64>,
    tok: Option<&Tokenizer>,
    skip_inner: bool,
) -> Vec<usize> {
    let mut indices = vec![0usize];
    let mut previous_was_boundary = false;
    for (idx, token) in tokens.iter().enumerate() {
        if boundary.contains(token) {
            previous_was_boundary = true;
        } else if previous_was_boundary {
            if skip_inner && tok.is_some_and(|t| is_inner_punctuation(tokens, idx, t)) {
                previous_was_boundary = false;
                continue;
            }
            let start = tok.map_or(idx, |t| skip_closers(tokens, idx, t));
            if start < tokens.len() {
                indices.push(start);
            }
            previous_was_boundary = false;
        }
    }
    indices.push(tokens.len());
    indices
}

/// `(token_count, text)` per segment.
fn segments(tokens: &[i64], bounds: &[usize], tok: &Tokenizer) -> Vec<(usize, String)> {
    bounds
        .windows(2)
        .map(|w| (w[1] - w[0], tok.decode(&tokens[w[0]..w[1]])))
        .collect()
}

/// `\d[.,]\d+\W*$`: never end a chunk on a decimal number, or the model reads the
/// decimal point as the sentence end and stops before the decimals.
fn ends_with_decimal_number(text: &str) -> bool {
    let cs: Vec<char> = text.chars().collect();
    let mut end = cs.len();
    while end > 0 && !cs[end - 1].is_alphanumeric() && cs[end - 1] != '_' {
        end -= 1;
    }
    if end < 3 {
        return false;
    }
    if !matches!(cs[end - 2], '.' | ',') {
        return false;
    }
    if !cs[end - 1].is_ascii_digit() || !cs[end - 3].is_ascii_digit() {
        return false;
    }
    // `\d+` before the separator.
    let mut i = end - 3;
    while i > 0 && cs[i - 1].is_ascii_digit() {
        i -= 1;
    }
    true
}

/// Tokenize a punctuation probe and drop the leading dummy-prefix token, the way
/// the reference does (`_, *end_of_sentence_tokens = tokenizer(".!...?")`).
fn boundary_tokens(tok: &Tokenizer, probe: &str) -> HashSet<i64> {
    let ids = tok.encode(probe);
    ids.into_iter().skip(1).collect()
}

/// Split `text` into chunks of at most `max_tokens` tokens.
pub fn split_into_best_sentences(
    tok: &Tokenizer,
    text: &str,
    max_tokens: usize,
    o: &ChunkOpts,
) -> Vec<String> {
    let (prepared, _) = prepare_text_prompt(text, o);
    let tokens = tok.encode(prepared.trim());
    let eos_set = boundary_tokens(tok, ".!...?");
    let bounds = find_boundary_indices(&tokens, &eos_set, Some(tok), true);
    let sentences = segments(&tokens, &bounds, tok);

    // Sub-split oversized sentences on commas, semicolons and colons so the model
    // does not skip words.
    let fallback_set = boundary_tokens(tok, ",;:");
    let mut refined: Vec<(usize, String)> = Vec::new();
    for (n, seg) in sentences {
        if n <= max_tokens {
            refined.push((n, seg));
            continue;
        }
        let sub = tok.encode(seg.trim());
        let sub_bounds = find_boundary_indices(&sub, &fallback_set, Some(tok), true);
        let sub_segs = segments(&sub, &sub_bounds, tok);
        if sub_segs.len() > 1 {
            refined.extend(sub_segs);
        } else {
            refined.push((n, seg));
        }
    }

    let mut glued: Vec<(usize, String)> = Vec::new();
    for (n, seg) in refined {
        match glued.last_mut() {
            Some((pn, ptxt)) if ends_with_decimal_number(ptxt) => {
                *pn += n;
                *ptxt = format!("{} {}", ptxt.trim_end(), seg.trim());
            }
            _ => glued.push((n, seg)),
        }
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_n = 0usize;
    for (n, sentence) in glued {
        if cur.is_empty() {
            cur = sentence;
            cur_n = n;
            continue;
        }
        if cur_n + n > max_tokens {
            chunks.push(cur.trim().to_string());
            cur = sentence;
            cur_n = n;
        } else {
            cur.push(' ');
            cur.push_str(&sentence);
            cur_n += n;
        }
    }
    if !cur.is_empty() {
        chunks.push(cur.trim().to_string());
    }
    chunks
}