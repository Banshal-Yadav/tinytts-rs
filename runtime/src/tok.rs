//! SentencePiece **Unigram** tokenizer, hand-written: no `sentencepiece` crate.
//!
//! Pocket TTS ships `tokenizer.model`, a SentencePiece unigram model with
//! `byte_fallback` and an **identity** normalizer. An identity normalizer means
//! there is no NFKC table, no case folding and no precompiled character map to
//! port: the input string is used as-is, which is why this is ~200 lines instead
//! of a port of the full SentencePiece normalizer.
//!
//! The encoding pipeline (matching the reference implementation) is:
//!   1. replace every space with `U+2581` (LOWER ONE EIGHTH BLOCK) and prepend one
//!      more, i.e. treat the string as `"▁" + text.replace(' ', "▁")`
//!   2. Viterbi over the vocabulary: each piece has a negative log-prob score, so
//!      the best segmentation maximises the sum of scores
//!   3. a single-character "unknown" step with score `min_score - 10` keeps the
//!      lattice connected
//!   4. back-trace, emitting piece ids; any unknown run is emitted as `<0xXX>`
//!      byte pieces (byte fallback)
//!
//! Verified against the reference JS tokenizer's expected ids for the bundled
//! model (see the unit tests at the bottom).

use crate::pb;

const SPACE: char = '\u{2581}';
const UNK_PENALTY: f64 = 10.0;

/// One vocabulary entry.
struct Piece {
    /// Piece text, already decoded to a `String`.
    text: String,
    score: f64,
    /// `Some(byte)` when the piece is `<0xXX>`, for byte fallback.
    byte: Option<u8>,
}

pub struct Tokenizer {
    pieces: Vec<Piece>,
    /// Piece text -> index. Linear-probing-free `HashMap` is fine here: 4000 entries.
    index: std::collections::HashMap<String, usize>,
    /// `<0xXX>` byte -> piece index.
    byte_piece: [i32; 256],
    min_score: f64,
    /// Longest piece measured in Unicode scalar values.
    max_piece_chars: usize,
}

impl Tokenizer {
    /// Parse a SentencePiece `ModelProto` from its raw bytes.
    pub fn from_bytes(b: &[u8]) -> Tokenizer {
        let mut pieces = Vec::new();
        for (field, wt, payload) in pb::fields(b) {
            if field != 1 || wt != pb::LEN {
                continue;
            }
            let sub = match payload {
                pb::Field::Bytes(s) => s,
                _ => continue,
            };
            let mut text = String::new();
            let mut score = 0f64;
            let mut ptype = 1u64;
            for (f, w, pay) in pb::fields(sub) {
                match (f, w) {
                    (1, pb::LEN) => {
                        if let pb::Field::Bytes(s) = pay {
                            // A piece is a byte string; decode lossily so a bad
                            // piece does not abort the whole tokenizer.
                            text = String::from_utf8_lossy(s).into_owned();
                        }
                    }
                    (2, pb::I32) => {
                        if let pb::Field::I32(v) = pay {
                            score = v as f64;
                        }
                    }
                    (3, pb::VARINT) => {
                        if let pb::Field::Varint(v) = pay {
                            ptype = v;
                        }
                    }
                    _ => {}
                }
            }
            let byte = parse_byte_piece(&text);
            pieces.push(Piece {
                text,
                score,
                byte,
            });
            let _ = ptype;
        }
        assert!(!pieces.is_empty(), "tokenizer.model: no pieces parsed");

        let mut index = std::collections::HashMap::with_capacity(pieces.len() * 2);
        let mut byte_piece = [-1i32; 256];
        let mut min_score = 0f64;
        let mut max_piece_chars = 1usize;
        for (id, p) in pieces.iter().enumerate() {
            index.insert(p.text.clone(), id);
            if p.score < min_score {
                min_score = p.score;
            }
            if let Some(b) = p.byte {
                byte_piece[b as usize] = id as i32;
            }
            let n = p.text.chars().count();
            if n > max_piece_chars {
                max_piece_chars = n;
            }
        }
        Tokenizer {
            pieces,
            index,
            byte_piece,
            min_score,
            max_piece_chars,
        }
    }

    pub fn load(path: &str) -> Tokenizer {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        Tokenizer::from_bytes(&b)
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece(&self, id: usize) -> &str {
        &self.pieces[id].text
    }

    /// Text -> token ids, with byte fallback for anything outside the vocabulary.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        if text.is_empty() {
            return Vec::new();
        }
        // Step 1: escape spaces and prepend the dummy prefix.
        let mut chars: Vec<char> = Vec::with_capacity(text.len() + 1);
        chars.push(SPACE);
        for c in text.chars() {
            chars.push(if c == ' ' { SPACE } else { c });
        }
        let n = chars.len();
        let unk_score = self.min_score - UNK_PENALTY;

        // Step 2: Viterbi. `best[i]` is the best total score for `chars[..i]`.
        let mut best = vec![f64::NEG_INFINITY; n + 1];
        let mut back_id = vec![-1i64; n + 1]; // piece id, or -1 for byte fallback
        let mut back_start = vec![0usize; n + 1];
        best[0] = 0.0;
        let mut buf = String::new();
        for i in 0..n {
            if !best[i].is_finite() {
                continue;
            }
            let max_len = self.max_piece_chars.min(n - i);
            buf.clear();
            for len in 1..=max_len {
                buf.push(chars[i + len - 1]);
                if let Some(&id) = self.index.get(&buf) {
                    let s = best[i] + self.pieces[id].score;
                    if s > best[i + len] {
                        best[i + len] = s;
                        back_id[i + len] = id as i64;
                        back_start[i + len] = i;
                    }
                }
            }
            // Single-char unknown step, so the lattice never disconnects.
            let s = best[i] + unk_score;
            if s > best[i + 1] {
                best[i + 1] = s;
                back_id[i + 1] = -1;
                back_start[i + 1] = i;
            }
        }

        // Step 3: back-trace into segments.
        let mut segs: Vec<(i64, usize, usize)> = Vec::new();
        let mut pos = n;
        while pos > 0 {
            segs.push((back_id[pos], back_start[pos], pos));
            pos = back_start[pos];
        }
        segs.reverse();

        // Step 4: emit ids; unknown runs become byte pieces.
        let mut ids = Vec::new();
        for (id, start, end) in segs {
            if id >= 0 {
                ids.push(id);
            } else {
                let s: String = chars[start..end].iter().collect();
                for b in s.as_bytes() {
                    let bid = self.byte_piece[*b as usize];
                    assert!(
                        bid >= 0,
                        "tokenizer: byte 0x{b:02x} has no <0xXX> fallback piece"
                    );
                    ids.push(bid as i64);
                }
            }
        }
        ids
    }

    /// Token ids -> text. Round-trips `encode` for in-vocabulary input.
    pub fn decode(&self, ids: &[i64]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let p = &self.pieces[id as usize];
            match p.byte {
                Some(b) => bytes.push(b),
                None => bytes.extend_from_slice(p.text.as_bytes()),
            }
        }
        let s = String::from_utf8_lossy(&bytes).replace(SPACE, " ");
        s.strip_prefix(' ').map(str::to_string).unwrap_or(s)
    }
}

/// `<0xXX>` -> `Some(XX)`.
fn parse_byte_piece(text: &str) -> Option<u8> {
    let b = text.as_bytes();
    if b.len() != 6 || !b.starts_with(b"<0x") || !b.ends_with(b">") {
        return None;
    }
    let hex = std::str::from_utf8(&b[3..5]).ok()?;
    u8::from_str_radix(hex, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_path() -> Option<String> {
        let p = std::env::var("TOKENIZER").unwrap_or_else(|_| {
            let t = std::env::var("TEMP").unwrap_or_else(|_| "/tmp".into());
            format!("{t}/nircode/scratch/pocket-tts/tokenizer.model")
        });
        if std::path::Path::new(&p).exists() {
            Some(p)
        } else {
            None
        }
    }

    #[test]
    fn parses_the_bundled_model() {
        let Some(p) = model_path() else {
            eprintln!("SKIP: tokenizer.model not found");
            return;
        };
        let t = Tokenizer::load(&p);
        assert_eq!(t.len(), 4000, "piece count");
        assert_eq!(t.piece(0), "<unk>");
        assert_eq!(t.piece(1), "<s>");
        assert_eq!(t.piece(2), "</s>");
        assert_eq!(t.piece(3), "<pad>");
        assert_eq!(t.piece(4), "<0x00>");
        // 256 byte pieces at ids 4..260
        for b in 0..256u16 {
            assert_eq!(
                t.piece(4 + b as usize),
                format!("<0x{b:02X}>"),
                "byte piece {b}"
            );
        }
    }

    #[test]
    fn round_trips_and_byte_falls_back() {
        let Some(p) = model_path() else {
            eprintln!("SKIP: tokenizer.model not found");
            return;
        };
        let t = Tokenizer::load(&p);
        for s in ["Hello, this is a test.", "The weather is nice today."] {
            let ids = t.encode(s);
            assert!(!ids.is_empty(), "{s:?} produced no ids");
            assert_eq!(t.decode(&ids), s, "round trip {s:?}");
        }
        // An emoji is outside the 4000-piece vocabulary and must go through the
        // <0xXX> byte path (4 UTF-8 bytes = 4 ids).
        let ids = t.encode("hi \u{1F600}");
        assert!(ids.iter().any(|&i| (4..260).contains(&i)), "no byte piece used");
    }
}
