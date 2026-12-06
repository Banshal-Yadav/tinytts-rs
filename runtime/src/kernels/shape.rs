use crate::onnx::Dt;
use crate::tensor::{norm_axis, strides, T};
use std::sync::OnceLock;

pub fn reshape(x: &T, shape: &[i64]) -> T {
    let mut d = Vec::with_capacity(shape.len());
    let mut neg = None;
    for (i, &s) in shape.iter().enumerate() {
        if s == 0 {
            d.push(*x.dims.get(i).unwrap_or(&1));
        } else if s < 0 {
            neg = Some(i);
            d.push(1);
        } else {
            d.push(s as usize);
        }
    }
    if let Some(i) = neg {
        let known: usize = d.iter().product();
        d[i] = x.len() / known;
    }
    T {
        dt: x.dt,
        dims: d,
        d: x.d.clone(),
    }
}

pub fn transpose(x: &T, perm: &[i64]) -> T {
    let xr = x.dims.len();
    if xr <= 1 {
        return T {
            dt: x.dt,
            dims: x.dims.clone(),
            d: x.d.clone(),
        };
    }
    let r = perm.len().max(xr);
    let mut p2 = perm.to_vec();
    if perm.len() < xr {
        let used: std::collections::HashSet<i64> = perm.iter().copied().collect();
        for i in 0..xr as i64 {
            if !used.contains(&i) {
                p2.push(i);
            }
        }
    }
    let od: Vec<usize> = p2.iter().map(|&p| x.dims[norm_axis(p, xr)]).collect();
    let xs = strides(&x.dims);
    let os = strides(&od);
    let esz = x.dt.size();

    // Layout-identity permutation. A transpose only moves data when it reorders
    // axes of length > 1: a size-1 axis carries no information, and a contiguous
    // offset is unchanged if the surviving axes keep their relative order, since
    // a stride is the product of the dims that follow and size-1 dims contribute
    // 1 to that product wherever they sit.
    //
    // This is the dominant `flow_lm_main` case: `[1,N,1,64]` perm `[0,2,1,3]`
    // swaps a length-1 axis with a length-N one, so it is a pure copy. Sending it
    // through the general loop cost two integer divisions per element to perform
    // a memcpy, which is why speeding up the scatter kernel itself changed
    // nothing end to end.
    let mut pos = vec![0usize; xr];
    for (d, &p) in p2.iter().enumerate() {
        pos[norm_axis(p, xr)] = d;
    }
    let mut last: Option<usize> = None;
    let mut reorders = false;
    for a in 0..xr {
        if x.dims[a] <= 1 {
            continue;
        }
        if last.is_some_and(|l| pos[a] < l) {
            reorders = true;
            break;
        }
        last = Some(pos[a]);
    }
    if !reorders {
        return T {
            dt: x.dt,
            dims: od,
            d: x.d.clone(),
        };
    }

    let mut out = T::new(x.dt, od);

    // Fast path. Without it the general loop below recomputes `r` integer
    // divisions per output element and stores one element at a time, so the
    // destination line is thrashed for a whole source sweep. The hot nodes are
    // `[1,3,133,64] perm [0,1,3,2]` (attention K^T, 40 per frame). Blocking it
    // turns a scatter into a copy: a 16x16 tile stores 16 contiguous f32/row.
    if esz > 1 {
        if let Some((rows, cols, batches)) = plain_transpose_2d(&x.dims, &p2, xr) {
            block_transpose(&x.d, out.dm(), esz, rows, cols, batches);
            return out;
        }
    }

    let mut idx = vec![0usize; r];
    for oi in 0..out.len() {
        let mut rem = oi;
        for d in 0..r {
            idx[d] = rem / os[d];
            rem %= os[d];
        }
        let mut xoff = 0usize;
        for d in 0..r {
            xoff += idx[d] * xs[norm_axis(p2[d], xr)];
        }
        out.dm()[oi * esz..(oi + 1) * esz].copy_from_slice(&x.d[xoff * esz..(xoff + 1) * esz]);
    }
    out
}

/// Recognise "identity prefix, then swap the trailing two axes" and return
/// `(rows, cols, batches)` for a batched 2-D transpose of contiguous planes.
///
/// Restricted to the shapes the models emit: every leading axis must map to
/// itself, so the planes really are contiguous and a flat block copy is valid.
/// Anything else returns `None` and the general path below stays the oracle.
fn plain_transpose_2d(dims: &[usize], p2: &[i64], xr: usize) -> Option<(usize, usize, usize)> {
    if xr < 2 {
        return None;
    }
    let (a, b) = (xr - 2, xr - 1);
    // The trailing two output axes are the input's trailing two, swapped.
    if p2[b] != a as i64 || p2[a] != b as i64 {
        return None;
    }
    for (i, p) in p2.iter().take(a).enumerate() {
        if *p != i as i64 {
            return None;
        }
    }
    let rows = dims[a];
    let cols = dims[b];
    if rows == 0 || cols == 0 {
        return None;
    }
    Some((rows, cols, dims[..a].iter().product()))
}

/// Blocked transpose of `batches` contiguous `rows x cols` planes, `esz` bytes
/// per element.
///
/// Walks in tiles so both the source row and the destination row being written
/// are contiguous runs, which keeps every store landing in a line that is
/// already open. A scalar double loop would stride the destination by
/// `rows * esz` and miss on nearly every element.
///
/// f32 takes the SIMD 8x8 tile below. The byte-copy loop here is kept as the
/// oracle for every other element size (the models transpose i64 only).
fn block_transpose(src: &[u8], dst: &mut [u8], esz: usize, rows: usize, cols: usize, batches: usize) {
    if esz == 4 {
        block_transpose_f32(src, dst, rows, cols, batches);
        return;
    }
    const T: usize = 16;
    let plane_src = rows * cols * esz;
    let plane_dst = cols * rows * esz;
    for bi in 0..batches {
        let s = &src[bi * plane_src..bi * plane_src + plane_src];
        let d = &mut dst[bi * plane_dst..bi * plane_dst + plane_dst];
        let mut r0 = 0;
        while r0 < rows {
            let r1 = (r0 + T).min(rows);
            let mut c0 = 0;
            while c0 < cols {
                let c1 = (c0 + T).min(cols);
                for r in r0..r1 {
                    for c in c0..c1 {
                        // src[r][c] -> dst[c][r]
                        let si = (r * cols + c) * esz;
                        let di = (c * rows + r) * esz;
                        d[di..di + esz].copy_from_slice(&s[si..si + esz]);
                    }
                }
                c0 = c1;
            }
            r0 = r1;
        }
    }
}

/// One 8x8 f32 tile: `(src, dst, src_row_stride_elems, dst_row_stride_elems)`,
/// both pointers at the tile origin.
type TileF32 = unsafe fn(*const u8, *mut u8, usize, usize);

/// The AVX2 f32 tile kernel, resolved once like `sgemm::gemm`'s. `None` when the
/// target has no AVX2, in which case `block_transpose_f32` never calls it and
/// every tile goes through the byte loop.
fn avx2_tile() -> Option<TileF32> {
    #[cfg(target_arch = "x86_64")]
    {
        static K: OnceLock<Option<TileF32>> = OnceLock::new();
        *K.get_or_init(|| {
            if is_x86_feature_detected!("avx2") {
                Some(avx2::tile_f32)
            } else {
                None
            }
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// Transpose an 8x8 f32 tile whose origin is `src` into `dst`.
    ///
    /// 8 loads, 24 shuffles, 8 stores for 64 elements. The byte-at-a-time tile it
    /// replaces did 64 separate 4-byte moves, which is why the hot
    /// `[1,3,133,64]` transpose ran at 2.3 GB/s against ~30 GB/s of available
    /// bandwidth: it was bound by instruction count, not by memory. A transpose
    /// has no arithmetic, so the entire win is issuing fewer instructions per
    /// element. Row strides (`srs` in the source, `drs` in the destination) are
    /// in elements.
    #[target_feature(enable = "avx2")]
    pub unsafe fn tile_f32(src: *const u8, dst: *mut u8, srs: usize, drs: usize) {
        let s = src as *const f32;
        let d = dst as *mut f32;
        let a0 = _mm256_loadu_ps(s);
        let a1 = _mm256_loadu_ps(s.add(srs));
        let a2 = _mm256_loadu_ps(s.add(2 * srs));
        let a3 = _mm256_loadu_ps(s.add(3 * srs));
        let a4 = _mm256_loadu_ps(s.add(4 * srs));
        let a5 = _mm256_loadu_ps(s.add(5 * srs));
        let a6 = _mm256_loadu_ps(s.add(6 * srs));
        let a7 = _mm256_loadu_ps(s.add(7 * srs));

        // Interleave rows pairwise, combine the pairs, then cross the 128-bit
        // lane. `unpack*` and `shuffle` both act within a lane, so the final
        // `permute2f128` is what actually moves elements between the halves.
        let t0 = _mm256_unpacklo_ps(a0, a1);
        let t1 = _mm256_unpackhi_ps(a0, a1);
        let t2 = _mm256_unpacklo_ps(a2, a3);
        let t3 = _mm256_unpackhi_ps(a2, a3);
        let t4 = _mm256_unpacklo_ps(a4, a5);
        let t5 = _mm256_unpackhi_ps(a4, a5);
        let t6 = _mm256_unpacklo_ps(a6, a7);
        let t7 = _mm256_unpackhi_ps(a6, a7);

        let u0 = _mm256_shuffle_ps(t0, t2, 0x44);
        let u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        let u2 = _mm256_shuffle_ps(t1, t3, 0x44);
        let u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        let u4 = _mm256_shuffle_ps(t4, t6, 0x44);
        let u5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        let u6 = _mm256_shuffle_ps(t5, t7, 0x44);
        let u7 = _mm256_shuffle_ps(t5, t7, 0xEE);

        // Destination row c is source column c, so each store is a contiguous run
        // of 8 floats taken from 8 different source rows.
        _mm256_storeu_ps(d, _mm256_permute2f128_ps(u0, u4, 0x20));
        _mm256_storeu_ps(d.add(drs), _mm256_permute2f128_ps(u1, u5, 0x20));
        _mm256_storeu_ps(d.add(2 * drs), _mm256_permute2f128_ps(u2, u6, 0x20));
        _mm256_storeu_ps(d.add(3 * drs), _mm256_permute2f128_ps(u3, u7, 0x20));
        _mm256_storeu_ps(d.add(4 * drs), _mm256_permute2f128_ps(u0, u4, 0x31));
        _mm256_storeu_ps(d.add(5 * drs), _mm256_permute2f128_ps(u1, u5, 0x31));
        _mm256_storeu_ps(d.add(6 * drs), _mm256_permute2f128_ps(u2, u6, 0x31));
        _mm256_storeu_ps(d.add(7 * drs), _mm256_permute2f128_ps(u3, u7, 0x31));
    }
}

/// f32 blocked transpose: 8x8 tiles through the AVX2 kernel, with the ragged
/// bottom band and right column done a element at a time.
///
/// `[1,3,133,64]` leaves a 5-row band below 16 full tiles and no right column,
/// so the edge work is ~4% of the plane. With no AVX2 the whole thing takes the
/// byte loop, i.e. the pre-SIMD behaviour.
fn block_transpose_f32(src: &[u8], dst: &mut [u8], rows: usize, cols: usize, batches: usize) {
    const T: usize = 8;
    let kernel = avx2_tile();
    let plane_src = rows * cols * 4;
    let plane_dst = cols * rows * 4;
    for bi in 0..batches {
        let s = &src[bi * plane_src..bi * plane_src + plane_src];
        let d = &mut dst[bi * plane_dst..bi * plane_dst + plane_dst];
        // Full tiles cover the top-left `rdone x cdone` block; the rest is edge.
        let (rdone, cdone) = match kernel {
            Some(_) => (rows - rows % T, cols - cols % T),
            None => (0, 0),
        };
        if let Some(f) = kernel {
            let sb = s.as_ptr();
            let db = d.as_mut_ptr();
            let mut r0 = 0;
            while r0 < rdone {
                let mut c0 = 0;
                while c0 < cdone {
                    // Tile origin in each plane; the kernel applies its own strides.
                    let tp = sb.wrapping_add((r0 * cols + c0) * 4);
                    let tq = db.wrapping_add((c0 * rows + r0) * 4);
                    unsafe { f(tp, tq, cols, rows) };
                    c0 += T;
                }
                r0 += T;
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                if r < rdone && c < cdone {
                    continue;
                }
                let si = (r * cols + c) * 4;
                let di = (c * rows + r) * 4;
                d[di..di + 4].copy_from_slice(&s[si..si + 4]);
            }
        }
    }
}

pub fn slice(x: &T, starts: &[i64], ends: &[i64], axes: &[i64], steps: &[i64]) -> T {
    let r = x.dims.len();
    if r == 0 {
        return T {
            dt: x.dt,
            dims: vec![],
            d: x.d.clone(),
        };
    }
    let mut st = vec![0i64; r];
    let mut en: Vec<i64> = x.dims.iter().map(|&d| d as i64).collect();
    let mut sp = vec![1i64; r];
    for (i, &a) in axes.iter().enumerate() {
        let ax = norm_axis(a, r);
        let dim = x.dims[ax] as i64;
        let s = steps.get(i).copied().unwrap_or(1);
        let mut b = starts[i];
        let mut e = ends[i];
        if b < 0 {
            b += dim;
        }
        if e < 0 {
            e += dim;
        }
        if s > 0 {
            b = b.clamp(0, dim);
            e = e.clamp(0, dim);
        } else {
            b = b.clamp(0, dim - 1);
            e = e.clamp(-1, dim - 1);
        }
        st[ax] = b;
        en[ax] = e;
        sp[ax] = s;
    }
    let mut od = vec![0usize; r];
    for d in 0..r {
        let n = if sp[d] > 0 {
            (en[d] - st[d] + sp[d] - 1) / sp[d]
        } else if sp[d] < 0 {
            (st[d] - en[d] + (-sp[d]) - 1) / (-sp[d])
        } else {
            0
        };
        od[d] = n.max(0) as usize;
    }
    let mut out = T::new(x.dt, od.clone());
    let xs = strides(&x.dims);
    let os = strides(&od);
    let esz = x.dt.size();
    // Fast path: a single-axis slice with step 1 over a contiguous run. The
    // `/head` STFT blocks are exactly this (`[0:301]` and `[301:602]` on the row
    // axis of a `[1,602,frames]` tensor), and the general path below pays a `/`
    // and a `%` per element for them.
    if let Some(()) = slice_contiguous(x, &st, &en, &sp, &od, &xs, &os, esz, &mut out) {
        return out;
    }
    let mut idx = vec![0usize; r];
    for oi in 0..out.len() {
        let mut rem = oi;
        for d in 0..r {
            idx[d] = rem / os[d];
            rem %= os[d];
        }
        let mut xoff = 0isize;
        for d in 0..r {
            xoff += (st[d] + idx[d] as i64 * sp[d]) as isize * xs[d] as isize;
        }
        out.dm()[oi * esz..(oi + 1) * esz]
            .copy_from_slice(&x.d[xoff as usize * esz..(xoff as usize + 1) * esz]);
    }
    out
}

/// Bulk-copy a slice when it is a contiguous run along one axis.
///
/// Returns `Some(())` when it handled the copy. The condition is: exactly one
/// axis is narrowed, its step is 1, and the narrowed axis is the outermost one
/// that is not fully selected â€” so the selected elements form `outer` runs of
/// `inner` contiguous elements each.
#[allow(clippy::too_many_arguments)]
fn slice_contiguous(
    x: &T,
    st: &[i64],
    _en: &[i64],
    sp: &[i64],
    od: &[usize],
    xs: &[usize],
    _os: &[usize],
    esz: usize,
    out: &mut T,
) -> Option<()> {
    let r = x.dims.len();
    // Find the narrowed axes.
    let mut narrowed: Vec<usize> = Vec::new();
    for d in 0..r {
        if sp[d] != 1 {
            return None;
        }
        if od[d] != x.dims[d] {
            narrowed.push(d);
        }
    }
    if narrowed.len() != 1 {
        return None;
    }
    let ax = narrowed[0];
    // Everything before `ax` must be fully selected, so the runs are contiguous.
    for d in 0..ax {
        if od[d] != x.dims[d] {
            return None;
        }
    }
    let outer: usize = x.dims[..ax].iter().product();
    let inner: usize = x.dims[ax + 1..].iter().product();
    let take = od[ax];
    let src_run = x.dims[ax];
    let start = st[ax] as usize;
    let dst = out.dm();
    for o in 0..outer {
        let s = (o * src_run + start) * inner * esz;
        let d = o * take * inner * esz;
        dst[d..d + take * inner * esz].copy_from_slice(&x.d[s..s + take * inner * esz]);
    }
    let _ = xs;
    Some(())
}

pub fn gather(x: &T, idx: &T, axis: i64) -> T {
    if x.dims.is_empty() {
        let esz = x.dt.size();
        let mut out = T::new(x.dt, idx.dims.clone());
        for j in 0..idx.len() {
            out.dm()[j * esz..(j + 1) * esz].copy_from_slice(&x.d[..esz]);
        }
        return out;
    }
    let ax = norm_axis(axis, x.dims.len());
    let outer: usize = x.dims[..ax].iter().product();
    let inner: usize = x.dims[ax + 1..].iter().product();
    let dim = x.dims[ax];
    let nidx = idx.len();
    let mut od = x.dims[..ax].to_vec();
    od.extend_from_slice(&idx.dims);
    od.extend_from_slice(&x.dims[ax + 1..]);
    let mut out = T::new(x.dt, od);
    let esz = x.dt.size();
    let iv: Vec<i64> = match idx.dt {
        Dt::I64 => idx.i64s().to_vec(),
        Dt::I32 => idx.i32s().iter().map(|&v| v as i64).collect(),
        Dt::F32 => idx.f().iter().map(|&v| v as i64).collect(),
        _ => panic!("gather idx {:?}", idx.dt),
    };
    for o in 0..outer {
        for (j, &i) in iv.iter().enumerate() {
            let i = if i < 0 { i + dim as i64 } else { i } as usize;
            let src = (o * dim + i) * inner;
            let dst = (o * nidx + j) * inner;
            out.dm()[dst * esz..(dst + inner) * esz]
                .copy_from_slice(&x.d[src * esz..(src + inner) * esz]);
        }
    }
    out
}

pub fn concat(ts: &[&T], axis: i64) -> T {
    if ts[0].dims.is_empty() {
        let esz = ts[0].dt.size();
        let mut out = T::new(ts[0].dt, vec![ts.len()]);
        for (off, t) in ts.iter().enumerate() {
            if !t.d.is_empty() {
                out.dm()[off * esz..(off + 1) * esz].copy_from_slice(&t.d[..esz]);
            }
        }
        return out;
    }
    let ax = norm_axis(axis, ts[0].dims.len());
    let mut od = ts[0].dims.clone();
    od[ax] = ts.iter().map(|t| t.dims[ax]).sum();
    let mut out = T::new(ts[0].dt, od.clone());
    let outer: usize = od[..ax].iter().product();
    let inner: usize = od[ax + 1..].iter().product();
    let esz = ts[0].dt.size();
    let mut off = 0usize;
    for t in ts {
        let w = t.dims[ax] * inner;
        for o in 0..outer {
            let dst = (o * od[ax] + off) * inner;
            let src = o * w;
            out.dm()[dst * esz..(dst + w) * esz]
                .copy_from_slice(&t.d[(src) * esz..(src + w) * esz]);
        }
        off += t.dims[ax];
    }
    out
}

pub fn unsqueeze(x: &T, axes: &[i64]) -> T {
    let mut d = x.dims.clone();
    let mut ax: Vec<usize> = axes
        .iter()
        .map(|&a| norm_axis(a, x.dims.len() + axes.len()))
        .collect();
    ax.sort_unstable();
    for a in ax {
        d.insert(a, 1);
    }
    T {
        dt: x.dt,
        dims: d,
        d: x.d.clone(),
    }
}

pub fn squeeze(x: &T, axes: &[i64]) -> T {
    let r = x.dims.len();
    let mut d = Vec::new();
    if axes.is_empty() {
        for &v in &x.dims {
            if v != 1 {
                d.push(v);
            }
        }
    } else {
        let ax: Vec<usize> = axes.iter().map(|&a| norm_axis(a, r)).collect();
        for (i, &v) in x.dims.iter().enumerate() {
            if !ax.contains(&i) {
                d.push(v);
            }
        }
    }
    T {
        dt: x.dt,
        dims: d,
        d: x.d.clone(),
    }
}

pub fn expand(x: &T, shape: &[i64]) -> T {
    let r = shape.len();
    let mut od = vec![0usize; r];
    for i in 0..r {
        let s = shape[i];
        od[i] = if s <= 0 {
            if r >= x.dims.len() && i >= r - x.dims.len() {
                x.dims[i - (r - x.dims.len())]
            } else {
                1
            }
        } else {
            s as usize
        };
    }
    let mut xd = vec![1usize; r];
    if x.dims.len() <= r {
        let off = r - x.dims.len();
        xd[off..].copy_from_slice(&x.dims);
    } else {
        for i in 0..r {
            xd[i] = x.dims[x.dims.len() - r + i];
        }
    }
    for i in 0..r {
        if od[i] == 1 && xd[i] != 1 {
            od[i] = xd[i];
        }
    }
    let mut out = T::new(x.dt, od.clone());
    let os = strides(&od);
    let xs = strides(&xd);
    let esz = x.dt.size();
    let mut idx = vec![0usize; r];
    for oi in 0..out.len() {
        let mut rem = oi;
        for d in 0..r {
            idx[d] = rem / os[d];
            rem %= os[d];
        }
        let mut xoff = 0usize;
        for d in 0..r {
            let p = if xd[d] == 1 { 0 } else { idx[d] };
            xoff += p * xs[d];
        }
        out.dm()[oi * esz..(oi + 1) * esz].copy_from_slice(&x.d[xoff * esz..(xoff + 1) * esz]);
    }
    out
}

/// ONNX Pad. `mode` is 0=constant, 1=reflect, 2=edge.
/// Never silently falls back: an unknown mode panics.
pub fn pad(x: &T, pads: &[i64], val: f32, mode: u8) -> T {
    let r = x.dims.len();
    let mut od = vec![0usize; r];
    for i in 0..r {
        od[i] = (x.dims[i] as i64 + pads[i] + pads[i + r]) as usize;
    }
    let mut out = T::new(x.dt, od.clone());
    let esz = x.dt.size();
    let xs = strides(&x.dims);
    let os = strides(&od);
    let mut idx = vec![0usize; r];

    // Constant mode: fill with `val` (dtype-aware), then copy the interior.
    if mode == 0 {
        match x.dt {
            Dt::F32 => out.fm().fill(val),
            Dt::F64 => {
                let o = unsafe {
                    std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut f64, out.len())
                };
                o.fill(val as f64);
            }
            Dt::I64 => {
                let o = unsafe {
                    std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut i64, out.len())
                };
                o.fill(val as i64);
            }
            Dt::I32 => {
                let o = unsafe {
                    std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut i32, out.len())
                };
                o.fill(val as i32);
            }
            Dt::F16 => {
                let o = unsafe {
                    std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut u16, out.len())
                };
                o.fill(crate::quant::f32_to_f16(val));
            }
            Dt::I8 => out.dm().fill(val as i8 as u8),
            Dt::U8 | Dt::Bool => out.dm().fill(val as u8),
        }
    }

    for oi in 0..out.len() {
        let mut rem = oi;
        for d in 0..r {
            idx[d] = rem / os[d];
            rem %= os[d];
        }
        // Map each output index back to an input index per the pad mode.
        let mut src = 0usize;
        let mut inside = true;
        for d in 0..r {
            let dim = x.dims[d] as i64;
            let mut p = idx[d] as i64 - pads[d];
            if p < 0 || p >= dim {
                match mode {
                    0 => {
                        inside = false;
                        break;
                    }
                    1 => {
                        // reflect: mirror without repeating the edge sample
                        if dim == 1 {
                            p = 0;
                        } else {
                            let period = 2 * (dim - 1);
                            p = p.rem_euclid(period);
                            if p >= dim {
                                p = period - p;
                            }
                        }
                    }
                    2 => {
                        // edge: clamp to the nearest valid index
                        p = p.clamp(0, dim - 1);
                    }
                    m => panic!("Pad: unsupported mode {m}"),
                }
            }
            src += p as usize * xs[d];
        }
        if inside {
            out.dm()[oi * esz..(oi + 1) * esz].copy_from_slice(&x.d[src * esz..(src + 1) * esz]);
        }
    }
    out
}

/// ONNX Range: dtype follows the inputs (all three must share a dtype).
pub fn range(start: &T, limit: &T, delta: &T) -> T {
    let dt = start.dt;
    let (s, l, d) = (start.scalar_f(), limit.scalar_f(), delta.scalar_f());
    let n = (((l - s) / d).ceil()).max(0.0) as usize;
    match dt {
        Dt::I64 => {
            let (s, d) = (start.scalar_i(), delta.scalar_i());
            T::from_i64(vec![n], (0..n).map(|i| s + d * i as i64).collect())
        }
        Dt::I32 => {
            let (s, d) = (start.scalar_i(), delta.scalar_i());
            let v: Vec<i32> = (0..n).map(|i| (s + d * i as i64) as i32).collect();
            T::from_i32(vec![n], v)
        }
        Dt::F64 => {
            let (s, d) = (start.scalar_f64(), delta.scalar_f64());
            let mut out = T::new(Dt::F64, vec![n]);
            let o = unsafe { std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut f64, n) };
            for i in 0..n {
                o[i] = s + d * i as f64;
            }
            out
        }
        _ => {
            let v: Vec<f32> = (0..n).map(|i| s + d * i as f32).collect();
            T::from_f32(vec![n], v)
        }
    }
}

pub fn cumsum(x: &T, axis: i64) -> T {
    let ax = norm_axis(axis, x.dims.len());
    let inner: usize = x.dims[ax + 1..].iter().product();
    let dim = x.dims[ax];
    let outer = x.len() / (inner * dim);
    let xv = x.ints();
    if x.dt == Dt::I64 || x.dt == Dt::I32 {
        let dt = x.dt;
        let mut out = T::new(dt, x.dims.clone());
        let n = out.len();
        if dt == Dt::I64 {
            let ov =
                unsafe { std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut i64, n) };
            for o in 0..outer {
                for i in 0..inner {
                    let mut acc = 0i64;
                    for a in 0..dim {
                        let p = (o * dim + a) * inner + i;
                        acc += xv[p];
                        ov[p] = acc;
                    }
                }
            }
        } else {
            let ov =
                unsafe { std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut i32, n) };
            for o in 0..outer {
                for i in 0..inner {
                    let mut acc = 0i64;
                    for a in 0..dim {
                        let p = (o * dim + a) * inner + i;
                        acc += xv[p];
                        ov[p] = acc as i32;
                    }
                }
            }
        }
        return out;
    }
    let mut out = T::new(x.dt, x.dims.clone());
    let n = out.len();
    if x.dt == Dt::F64 {
        let xf: Vec<f64> =
            x.d.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
        let ov = unsafe { std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut f64, n) };
        for o in 0..outer {
            for i in 0..inner {
                let mut acc = 0f64;
                for a in 0..dim {
                    let p = (o * dim + a) * inner + i;
                    acc += xf[p];
                    ov[p] = acc;
                }
            }
        }
        return out;
    }
    let ov = out.fm();
    for o in 0..outer {
        for i in 0..inner {
            let mut acc = 0f32;
            for a in 0..dim {
                let p = (o * dim + a) * inner + i;
                acc += xv[p] as f32;
                ov[p] = acc;
            }
        }
    }
    out
}

pub fn gather_elements(x: &T, idx: &T, axis: i64) -> T {
    let ax = norm_axis(axis, x.dims.len());
    let r = x.dims.len();
    let xs = strides(&x.dims);
    let is = strides(&idx.dims);
    let mut out = T::new(x.dt, idx.dims.clone());
    let iv: Vec<i64> = match idx.dt {
        Dt::I64 => idx.i64s().to_vec(),
        Dt::I32 => idx.i32s().iter().map(|&v| v as i64).collect(),
        _ => panic!("gather_elements idx"),
    };
    let mut c = vec![0usize; r];
    for oi in 0..out.len() {
        let mut rem = oi;
        for d in 0..r {
            c[d] = rem / is[d];
            rem %= is[d];
        }
        let mut xoff = 0usize;
        for d in 0..r {
            let p = if d == ax {
                let v = iv[oi];
                if v < 0 {
                    (v + x.dims[d] as i64) as usize
                } else {
                    v as usize
                }
            } else {
                c[d]
            };
            xoff += p * xs[d];
        }
        out.fm()[oi] = x.f()[xoff];
    }
    out
}

pub fn reduce_sum(x: &T, axes: &[i64], keep: bool) -> T {
    let r = x.dims.len();
    let ax: Vec<usize> = if axes.is_empty() {
        (0..r).collect()
    } else {
        axes.iter().map(|&a| norm_axis(a, r)).collect()
    };
    let mut od = Vec::new();
    for i in 0..r {
        if ax.contains(&i) {
            if keep {
                od.push(1);
            }
        } else {
            od.push(x.dims[i]);
        }
    }
    let mut out = T::new(Dt::F32, od.clone());
    let xs = strides(&x.dims);
    let os = strides(&od);
    let mut idx = vec![0usize; r];
    let ov = out.fm();
    let xv = x.f();
    let mut omap = vec![usize::MAX; r];
    {
        let mut oi = 0;
        for i in 0..r {
            if ax.contains(&i) {
                // A reduced axis always addresses output index 0: with
                // `keepdims` it is a size-1 axis, without it, it is gone. It must
                // never contribute `idx[i]` to the output offset, or the write
                // runs off the end of the buffer.
                if keep {
                    oi += 1;
                }
            } else {
                omap[i] = oi;
                oi += 1;
            }
        }
    }
    for oi in 0..x.len() {
        let mut rem = oi;
        for d in 0..r {
            idx[d] = rem / xs[d];
            rem %= xs[d];
        }
        let mut doff = 0usize;
        for d in 0..r {
            if omap[d] != usize::MAX {
                doff += idx[d] * os[omap[d]];
            }
        }
        ov[doff] += xv[oi];
    }
    out
}

/// ONNX `ReduceMean`. Shares the reduction indexing with `reduce_sum`, then
/// divides by the number of elements reduced.
pub fn reduce_mean(x: &T, axes: &[i64], keep: bool) -> T {
    let r = x.dims.len();
    let ax: Vec<usize> = if axes.is_empty() {
        (0..r).collect()
    } else {
        axes.iter().map(|&a| norm_axis(a, r)).collect()
    };
    let count: usize = ax.iter().map(|&a| x.dims[a]).product::<usize>().max(1);
    let mut out = reduce_sum(x, axes, keep);
    let inv = 1.0 / count as f32;
    for v in out.fm().iter_mut() {
        *v *= inv;
    }
    out
}

/// ONNX `Tile`: repeat `x` `repeats[i]` times along axis `i`.
///
/// The naive form decodes the flat output index into a multi-index with `r`
/// integer divisions *per element*. For the flow transformer this was the single
/// largest op in `flow_lm_main` (337 ms/synthesis, 46% of the graph) despite
/// moving only 1.56 MB/frame - the divisions, not the bytes, were the cost.
///
/// The innermost axis is contiguous in both source and destination, so it can be
/// copied as whole rows; the leading `r-1` axes then advance as an odometer with
/// no division at all. Source offsets are rebuilt from precomputed strides.
pub fn tile(x: &T, repeats: &[i64]) -> T {
    let r = x.dims.len();
    assert_eq!(repeats.len(), r, "Tile repeats rank mismatch");
    let od: Vec<usize> = (0..r).map(|i| x.dims[i] * repeats[i].max(0) as usize).collect();
    let mut out = T::new(x.dt, od.clone());
    let total = out.len();
    if total == 0 {
        return out;
    }
    let esz = x.dt.size();
    let src = &x.d;
    let dst = out.dm();

    // Scalar / empty-rank source: every output element is the same value.
    if r == 0 {
        let b = src[..esz].to_vec();
        for c in dst.chunks_exact_mut(esz) {
            c.copy_from_slice(&b);
        }
        return out;
    }

    let tail = x.dims[r - 1]; // contiguous run shared by both layouts
    let row_bytes = tail * esz;
    let rep_tail = repeats[r - 1].max(0) as usize;
    let xs = strides(&x.dims);

    // Leading r-1 axes, advanced as an odometer over the OUTPUT extents. The
    // source offset is taken modulo the source extents, because a tile repeats
    // the source block rather than walking past it. This is per-row work, not
    // per-element, so the modulo costs nothing next to the row copy.
    let outer: usize = od[..r - 1].iter().product();
    let mut idx = vec![0usize; r - 1];
    let mut doff = 0usize; // byte offset of the current destination row

    for _ in 0..outer {
        let mut soff = 0usize;
        for a in 0..r - 1 {
            soff += (idx[a] % x.dims[a]) * xs[a];
        }
        let s = soff * esz;
        let mut d = doff;
        for _ in 0..rep_tail {
            dst[d..d + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
            d += row_bytes;
        }
        doff += rep_tail * row_bytes;

        // Increment the odometer; a carry off the top ends the iteration.
        let mut a = r - 1;
        loop {
            if a == 0 {
                return out;
            }
            a -= 1;
            idx[a] += 1;
            if idx[a] < od[a] {
                break;
            }
            idx[a] = 0;
        }
    }
    out
}

/// ONNX `Split`. `sizes` is `None` when the node uses the `split` attribute;
/// `n_out` is the number of node outputs (used for the equal-split default).
pub fn split(x: &T, axis: i64, sizes: Option<&[i64]>, n_out: usize) -> Vec<T> {
    let r = x.dims.len();
    let ax = norm_axis(axis, r);
    let total = x.dims[ax];
    let sz: Vec<usize> = match sizes {
        None => {
            let each = total / n_out.max(1);
            vec![each; n_out]
        }
        Some(s) => {
            let mut v: Vec<usize> = s
                .iter()
                .map(|&e| if e < 0 { 0 } else { e as usize })
                .collect();
            let known: usize = v.iter().sum();
            let neg = v.iter().filter(|&&e| e == 0).count();
            if let Some(each) = total.saturating_sub(known).checked_div(neg) {
                for e in v.iter_mut().filter(|e| **e == 0) {
                    *e = each;
                }
            }
            v
        }
    };
    let outer: usize = x.dims[..ax].iter().product();
    let inner: usize = x.dims[ax + 1..].iter().product();
    let esz = x.dt.size();
    let src = &x.d;
    let mut outs = Vec::with_capacity(sz.len());
    let mut off = 0usize;
    for &len in &sz {
        let mut od = x.dims.clone();
        od[ax] = len;
        let mut out = T::new(x.dt, od);
        let dst = out.dm();
        for o in 0..outer {
            let s = (o * total + off) * inner * esz;
            let d = o * len * inner * esz;
            let n = len * inner * esz;
            if n > 0 {
                dst[d..d + n].copy_from_slice(&src[s..s + n]);
            }
        }
        off += len;
        outs.push(out);
    }
    outs
}

/// ONNX `ScatterND` (reduction="none"): copy `data`, then write `updates` at
/// the positions named by `indices`. `indices` has shape `[..., k]`; each tuple
/// indexes the first `k` axes of `data` and the remaining axes are a slice.
pub fn scatter_nd(data: &T, indices: &T, updates: &T) -> T {
    let r = data.dims.len();
    let k = *indices.dims.last().expect("ScatterND: indices rank 0");
    assert!(k <= r, "ScatterND: index depth {k} > data rank {r}");
    let n_idx: usize = indices.dims[..indices.dims.len() - 1]
        .iter()
        .product::<usize>()
        .max(1);
    let idx = indices.ints();
    let tail: usize = data.dims[k..].iter().product();
    let esz = data.dt.size();
    let usz = updates.dt.size();
    let mut out = T::new(data.dt, data.dims.clone());
    out.dm().copy_from_slice(&data.d);
    let ds = strides(&data.dims);
    let dst = out.dm();
    let up = &updates.d;
    for i in 0..n_idx {
        let mut off = 0usize;
        for d in 0..k {
            let mut v = idx[i * k + d];
            if v < 0 {
                v += data.dims[d] as i64;
            }
            assert!(
                v >= 0 && (v as usize) < data.dims[d],
                "ScatterND: index {v} out of range on axis {d}"
            );
            off += v as usize * ds[d];
        }
        for s in 0..tail {
            let d = (off + s) * esz;
            let u = (i * tail + s) * usz;
            dst[d..d + esz].copy_from_slice(&up[u..u + usz]);
        }
    }
    out
}

/// ONNX `MatMulInteger`: `A(i8|u8) x B(i8) + zero points -> i32`.
///
/// **The accumulation is not exact, and this matters.** When `A` is `uint8`,
/// ONNX Runtime's MLAS kernel multiplies with `VPMADDUBSW`, which sums operand
/// *pairs* in **int16 with saturation** before accumulating into int32. On this
/// model's activations that clamping fires: e.g. `186*(-70) + 230*(-87) =
/// -33030` saturates to `-32768`, a 262 difference against exact arithmetic.
/// Verified against ORT on all five graphs: exact int64 accumulation disagrees
/// on 1-188 elements per node; the saturating pair sum matches every element.
///
/// The zero points are **not** folded into the operands either (that would
/// change which products saturate). ORT computes `sat_pair_sum(A, B)` on the raw
/// values, then corrects by `- a_zp*sum(B) - b_zp*sum(A) + k*a_zp*b_zp`.
///
/// `A` int8 uses `VPMADDWD`, which does not saturate, so that path accumulates
/// exactly.
pub fn matmul_integer(a: &T, b: &T, azp: Option<&T>, bzp: Option<&T>) -> T {
    let ar = a.dims.len();
    let br = b.dims.len();
    let (m, k) = (a.dims[ar - 2], a.dims[ar - 1]);
    let (k2, n) = (b.dims[br - 2], b.dims[br - 1]);
    assert_eq!(k, k2, "MatMulInteger k mismatch {k} {k2}");
    let mut od: Vec<usize> = if ar >= br {
        a.dims[..ar - 2].to_vec()
    } else {
        b.dims[..br - 2].to_vec()
    };
    od.push(m);
    od.push(n);
    let mut out = T::new(Dt::I32, od);
    let abatch: usize = a.dims[..ar - 2].iter().product::<usize>().max(1);
    let bbatch: usize = b.dims[..br - 2].iter().product::<usize>().max(1);
    let batch = abatch.max(bbatch);
    let scalar = |t: Option<&T>| -> i64 {
        t.map(|t| t.ints().first().copied().unwrap_or(0)).unwrap_or(0)
    };
    // Fast path: uint8 activations against int8 weights, no batch dims. Every
    // MatMulInteger in the bundle has this shape, and it is 96% of the encoder's
    // runtime. The generic loop below stays as the oracle (tests/mmint.rs).
    if a.dt == Dt::U8 && b.dt == Dt::I8 && abatch == 1 && bbatch == 1 {
        let r = crate::kernels::mmint::mmint_u8(m, n, k, a.u8s(), b.i8s(), scalar(azp), scalar(bzp));
        out.dm().copy_from_slice(unsafe {
            std::slice::from_raw_parts(r.as_ptr() as *const u8, r.len() * 4)
        });
        return out;
    }
    let av = a.ints();
    let bv = b.ints();
    let az = azp.map(|t| t.ints());
    let bz = bzp.map(|t| t.ints());
    let o = unsafe { std::slice::from_raw_parts_mut(out.dm().as_mut_ptr() as *mut i32, m * n) };
    let pick = |v: &Option<Vec<i64>>, bi: usize| -> i64 {
        match v {
            None => 0,
            Some(s) if s.is_empty() => 0,
            Some(s) if s.len() == 1 => s[0],
            Some(s) => s[bi.min(s.len() - 1)],
        }
    };
    let saturating = a.dt == Dt::U8;
    for bi in 0..batch {
        let ao = if abatch == 1 { 0 } else { bi * m * k };
        let bo = if bbatch == 1 { 0 } else { bi * k * n };
        let za = pick(&az, bi);
        let zb = pick(&bz, bi);
        let base = if batch == 1 { 0 } else { bi * m * n };
        for i in 0..m {
            let arow = &av[ao + i * k..ao + (i + 1) * k];
            let a_sum: i64 = arow.iter().sum();
            for j in 0..n {
                let mut acc: i64 = 0;
                if saturating {
                    // VPMADDUBSW: saturate each adjacent-pair sum to int16.
                    let mut kk = 0;
                    while kk < k {
                        let mut p = arow[kk] * bv[bo + kk * n + j];
                        if kk + 1 < k {
                            p += arow[kk + 1] * bv[bo + (kk + 1) * n + j];
                        }
                        acc += p.clamp(-32768, 32767);
                        kk += 2;
                    }
                } else {
                    // VPMADDWD: exact i16 x i16 -> i32, no saturation.
                    for kk in 0..k {
                        acc += arow[kk] * bv[bo + kk * n + j];
                    }
                }
                let mut b_sum: i64 = 0;
                for kk in 0..k {
                    b_sum += bv[bo + kk * n + j];
                }
                o[base + i * n + j] =
                    (acc - za * b_sum - zb * a_sum + k as i64 * za * zb) as i32;
            }
        }
    }
    out
}

