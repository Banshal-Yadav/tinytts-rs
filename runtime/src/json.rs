//! Minimal JSON reader and writer. No dependencies.
//!
//! Only the subset the Pocket TTS `bundle.json` and the golden manifests use:
//! objects, arrays, strings, numbers, bools, null. Enough to read the bundle
//! metadata that describes the streaming state layout.

use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(kv) => kv.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> &str {
        match self {
            J::Str(s) => s,
            other => panic!("json: not a string: {other:?}"),
        }
    }
    pub fn as_f64(&self) -> f64 {
        match self {
            J::Num(n) => *n,
            other => panic!("json: not a number: {other:?}"),
        }
    }
    pub fn as_usize(&self) -> usize {
        self.as_f64() as usize
    }
    pub fn as_bool(&self) -> bool {
        match self {
            J::Bool(b) => *b,
            other => panic!("json: not a bool: {other:?}"),
        }
    }
    pub fn as_arr(&self) -> &[J] {
        match self {
            J::Arr(a) => a,
            other => panic!("json: not an array: {other:?}"),
        }
    }
    pub fn as_obj(&self) -> &[(String, J)] {
        match self {
            J::Obj(kv) => kv,
            other => panic!("json: not an object: {other:?}"),
        }
    }
    /// String array convenience: `["a","b"]` -> `["a","b"]`.
    pub fn str_arr(&self) -> Vec<String> {
        self.as_arr().iter().map(|x| x.as_str().to_string()).collect()
    }
    /// `[[1,2],[3,4]]` -> `vec![vec![1,2], vec![3,4]]`, for state shapes.
    pub fn shape(&self) -> Vec<usize> {
        self.as_arr().iter().map(|d| d.as_usize()).collect()
    }
}

pub fn parse(s: &str) -> J {
    let b = s.as_bytes();
    let mut p = 0;
    let v = value(b, &mut p);
    ws(b, &mut p);
    assert_eq!(p, b.len(), "json: trailing data at {p}");
    v
}

pub fn parse_file(path: &str) -> J {
    let s = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    parse(&s)
}

fn ws(b: &[u8], p: &mut usize) {
    while *p < b.len() && matches!(b[*p], b' ' | b'\t' | b'\n' | b'\r') {
        *p += 1;
    }
}

fn value(b: &[u8], p: &mut usize) -> J {
    ws(b, p);
    assert!(*p < b.len(), "json: unexpected end");
    match b[*p] {
        b'{' => obj(b, p),
        b'[' => arr(b, p),
        b'"' => J::Str(string(b, p)),
        b't' => {
            expect(b, p, "true");
            J::Bool(true)
        }
        b'f' => {
            expect(b, p, "false");
            J::Bool(false)
        }
        b'n' => {
            expect(b, p, "null");
            J::Null
        }
        _ => num(b, p),
    }
}

fn expect(b: &[u8], p: &mut usize, lit: &str) {
    assert!(b[*p..].starts_with(lit.as_bytes()), "json: expected {lit}");
    *p += lit.len();
}

fn obj(b: &[u8], p: &mut usize) -> J {
    *p += 1;
    let mut kv = Vec::new();
    loop {
        ws(b, p);
        if b[*p] == b'}' {
            *p += 1;
            break;
        }
        let k = string(b, p);
        ws(b, p);
        assert_eq!(b[*p], b':');
        *p += 1;
        let v = value(b, p);
        kv.push((k, v));
        ws(b, p);
        if b[*p] == b',' {
            *p += 1;
        }
    }
    J::Obj(kv)
}

fn arr(b: &[u8], p: &mut usize) -> J {
    *p += 1;
    let mut a = Vec::new();
    loop {
        ws(b, p);
        if b[*p] == b']' {
            *p += 1;
            break;
        }
        a.push(value(b, p));
        ws(b, p);
        if b[*p] == b',' {
            *p += 1;
        }
    }
    J::Arr(a)
}

/// JSON string with `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t` and `\uXXXX`
/// escapes (including surrogate pairs). The bundle has non-ASCII keys in
/// `replace_characters`, so `\u` handling is required.
fn string(b: &[u8], p: &mut usize) -> String {
    assert_eq!(b[*p], b'"');
    *p += 1;
    let mut s = String::new();
    loop {
        let c = b[*p];
        match c {
            b'"' => {
                *p += 1;
                break;
            }
            b'\\' => {
                *p += 1;
                let e = b[*p];
                *p += 1;
                match e {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'b' => s.push('\u{8}'),
                    b'f' => s.push('\u{c}'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        let mut cp = hex4(b, p);
                        if (0xD800..0xDC00).contains(&cp) {
                            // high surrogate: pair it with the following \uXXXX
                            assert_eq!(&b[*p..*p + 2], b"\\u", "json: lone high surrogate");
                            *p += 2;
                            let lo = hex4(b, p);
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        s.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                    }
                    other => panic!("json: bad escape \\{}", other as char),
                }
            }
            _ => {
                // Copy one UTF-8 sequence verbatim.
                let start = *p;
                let len = utf8_len(c);
                *p += len;
                s.push_str(std::str::from_utf8(&b[start..*p]).expect("json: bad utf8"));
            }
        }
    }
    s
}

fn utf8_len(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        _ => 4,
    }
}

fn hex4(b: &[u8], p: &mut usize) -> u32 {
    let s = std::str::from_utf8(&b[*p..*p + 4]).expect("json: bad \\u");
    *p += 4;
    u32::from_str_radix(s, 16).expect("json: bad hex")
}

fn num(b: &[u8], p: &mut usize) -> J {
    let start = *p;
    while *p < b.len() && matches!(b[*p], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
        *p += 1;
    }
    let s = std::str::from_utf8(&b[start..*p]).expect("json: bad number");
    J::Num(s.parse().expect("json: bad number"))
}

/// Convenience: tensor name -> file name, from a golden manifest.
pub struct TensorMeta {
    pub file: String,
}

pub fn tensors(manifest: &J) -> HashMap<String, TensorMeta> {
    let mut out = HashMap::new();
    for (name, v) in manifest.get("tensors").expect("manifest: tensors").as_obj() {
        out.insert(
            name.clone(),
            TensorMeta {
                file: v.get("file").expect("tensor: file").as_str().to_string(),
            },
        );
    }
    out
}

/// Serialize. Numbers use `{}` so shapes stay integers, and NaN/Inf become
/// `null` (JSON has no representation for them).
pub fn to_string(v: &J) -> String {
    let mut s = String::new();
    write_j(v, &mut s);
    s
}

fn write_j(v: &J, out: &mut String) {
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => {
            let _ = write!(out, "{b}");
        }
        J::Num(n) => {
            if n.is_finite() {
                if *n == n.trunc() && n.abs() < 1e15 {
                    let _ = write!(out, "{}", *n as i64);
                } else {
                    let _ = write!(out, "{n}");
                }
            } else {
                out.push_str("null");
            }
        }
        J::Str(s) => write_str(s, out),
        J::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_j(x, out);
            }
            out.push(']');
        }
        J::Obj(kv) => {
            out.push('{');
            for (i, (k, x)) in kv.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(k, out);
                out.push(':');
                write_j(x, out);
            }
            out.push('}');
        }
    }
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
