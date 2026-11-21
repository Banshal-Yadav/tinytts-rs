pub const VARINT: u8 = 0;
pub const I64: u8 = 1;
pub const LEN: u8 = 2;
pub const I32: u8 = 5;

#[inline]
pub fn varint(b: &[u8], p: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut s = 0;
    loop {
        if *p >= b.len() {
            panic!("varint overrun at {} of {}", p, b.len());
        }
        let c = b[*p];
        *p += 1;
        v |= ((c & 0x7f) as u64) << s;
        if c < 0x80 {
            return v;
        }
        s += 7;
    }
}

#[inline]
pub fn key(b: &[u8], p: &mut usize) -> (u32, u8) {
    let k = varint(b, p);
    ((k >> 3) as u32, (k & 7) as u8)
}

/// Borrowed field value, for schema-free walks (the SentencePiece model).
///
/// `onnx.rs` reads fields with a fixed cursor because it knows the schema. The
/// tokenizer's `ModelProto` is walked generically instead - it only cares about
/// `pieces` (field 1) and, inside each, `piece`/`score` - so this returns a
/// borrowed view rather than a cursor update.
#[derive(Debug, Clone, Copy)]
pub enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    I32(f32),
    I64(f64),
    SGroup(&'a [u8]),
}

/// Iterate the top-level fields of a protobuf message.
pub fn fields(b: &[u8]) -> Vec<(u32, u8, Field<'_>)> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < b.len() {
        let (f, wt) = key(b, &mut p);
        let v = match wt {
            VARINT => Field::Varint(varint(b, &mut p)),
            I64 => {
                let v = f64::from_le_bytes(b[p..p + 8].try_into().unwrap());
                p += 8;
                Field::I64(v)
            }
            LEN => Field::Bytes(bytes(b, &mut p)),
            I32 => Field::I32(f32le(b, &mut p)),
            3 => {
                // Skip the group's contents to its matching end marker.
                let start = p;
                loop {
                    let (_, w2) = key(b, &mut p);
                    if w2 == 4 {
                        break;
                    }
                    skip(b, &mut p, w2);
                }
                Field::SGroup(&b[start..p])
            }
            4 => continue,
            _ => panic!("pb::fields: bad wire type {wt}"),
        };
        out.push((f, wt, v));
    }
    out
}

#[inline]
pub fn skip(b: &[u8], p: &mut usize, wt: u8) {
    match wt {
        VARINT => {
            varint(b, p);
        }
        I64 => *p += 8,
        LEN => {
            let n = varint(b, p) as usize;
            *p += n;
        }
        I32 => *p += 4,
        3 => loop {
            if *p >= b.len() {
                panic!("sgroup overrun");
            }
            let (_, w2) = key(b, p);
            if w2 == 4 {
                break;
            }
        },
        4 => {}
        _ => panic!("bad wire type {wt}"),
    }
}

#[inline]
pub fn bytes<'a>(b: &'a [u8], p: &mut usize) -> &'a [u8] {
    let n = varint(b, p) as usize;
    let s = &b[*p..*p + n];
    *p += n;
    s
}

#[inline]
pub fn f32le(b: &[u8], p: &mut usize) -> f32 {
    let v = f32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4;
    v
}

#[inline]
pub fn i32le(b: &[u8], p: &mut usize) -> i32 {
    let v = i32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4;
    v
}

#[inline]
pub fn i64le(b: &[u8], p: &mut usize) -> i64 {
    let v = i64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
    *p += 8;
    v
}

pub fn f32s(b: &[u8], p: &mut usize) -> Vec<f32> {
    let n = varint(b, p) as usize;
    let s = &b[*p..*p + n];
    *p += n;
    s.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn i64s(b: &[u8], p: &mut usize) -> Vec<i64> {
    let n = varint(b, p) as usize;
    let s = &b[*p..*p + n];
    *p += n;
    let mut q = 0;
    let mut v = Vec::new();
    while q < s.len() {
        v.push(varint(s, &mut q) as i64);
    }
    v
}

pub fn i32s(b: &[u8], p: &mut usize) -> Vec<i32> {
    let n = varint(b, p) as usize;
    let s = &b[*p..*p + n];
    *p += n;
    s.chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
