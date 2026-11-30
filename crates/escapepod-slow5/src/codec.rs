//! Record and signal codecs for BLOW5 (slow5lib 1.5.0, file format 0.2.0).
//!
//! Two independent layers:
//!
//! * **Signal compression** ([`SignalCompression`]) turns a `&[i16]` into the
//!   payload stored inside a record: `svb-zd` is `[u32 n][keys][data]`, `ex-zd`
//!   is a self-describing frame. Neither is SVB16/VBZ, so nothing here is shared
//!   with `escapepod_pod5::compression`.
//! * **Record compression** ([`RecordCompression`]) wraps the whole record body:
//!   one zlib stream (RFC 1950, not gzip) or one zstd frame (with content size)
//!   per record.
//!
//! Encoders **append** to `out`; decoders **replace** the contents of `out`.
//! Decoders are strict: trailing bytes, a count that disagrees with the payload
//! and absurd sizes are errors, and no allocation is sized from an unchecked
//! length field.

use std::cell::RefCell;

use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};

use crate::error::{Error, Result};

/// A decompressed record is never allowed to exceed this (slow5lib's own cap).
const MAX_RECORD_BYTES: usize = 2 << 30;
/// zlib level written for records (slow5lib uses `Z_DEFAULT_COMPRESSION`, i.e. 6).
const ZLIB_LEVEL: u32 = 6;
/// zstd level written for records.
const ZSTD_LEVEL: i32 = 1;
/// Largest quantisation shift ex-zd ever writes.
const EXZD_MAX_Q: u8 = 5;

fn codec_err(msg: impl Into<String>) -> Error {
    Error::Codec(msg.into())
}

/// Record-level compression, byte 9 of the BLOW5 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecordCompression {
    None,
    Zlib,
    Zstd,
}

impl RecordCompression {
    pub fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Zlib => 1,
            Self::Zstd => 2,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Zlib),
            2 => Some(Self::Zstd),
            _ => None,
        }
    }
}

/// Signal compression, byte 14 of the BLOW5 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignalCompression {
    None,
    SvbZd,
    ExZd,
}

impl SignalCompression {
    pub fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::SvbZd => 1,
            Self::ExZd => 2,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::SvbZd),
            2 => Some(Self::ExZd),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Record compression
// ---------------------------------------------------------------------------

thread_local! {
    static ZLIB_ENC: RefCell<Option<Compress>> = const { RefCell::new(None) };
    static ZLIB_DEC: RefCell<Option<Decompress>> = const { RefCell::new(None) };
    static ZSTD_ENC: RefCell<Option<zstd::bulk::Compressor<'static>>> = const { RefCell::new(None) };
    static ZSTD_DEC: RefCell<Option<zstd::bulk::Decompressor<'static>>> = const { RefCell::new(None) };
}

/// Compress one record body, appending to `out`.
pub fn compress_record(c: RecordCompression, body: &[u8], out: &mut Vec<u8>) -> Result<()> {
    match c {
        RecordCompression::None => {
            out.extend_from_slice(body);
            Ok(())
        }
        RecordCompression::Zlib => zlib_compress(body, out),
        RecordCompression::Zstd => zstd_compress(body, out),
    }
}

/// Decompress one record body into `out` (which is cleared first).
pub fn decompress_record(c: RecordCompression, data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    out.clear();
    match c {
        RecordCompression::None => {
            if data.len() > MAX_RECORD_BYTES {
                return Err(codec_err("record exceeds the 2 GiB limit"));
            }
            out.extend_from_slice(data);
            Ok(())
        }
        RecordCompression::Zlib => zlib_decompress(data, out),
        RecordCompression::Zstd => zstd_decompress(data, out),
    }
}

fn zlib_compress(body: &[u8], out: &mut Vec<u8>) -> Result<()> {
    ZLIB_ENC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let c = slot.get_or_insert_with(|| Compress::new(Compression::new(ZLIB_LEVEL), true));
        c.reset();
        out.reserve(body.len() / 2 + 64);
        loop {
            let consumed = c.total_in() as usize;
            let status = c
                .compress_vec(&body[consumed..], out, FlushCompress::Finish)
                .map_err(|e| codec_err(format!("zlib compress: {e}")))?;
            match status {
                Status::StreamEnd => return Ok(()),
                Status::Ok | Status::BufError => {
                    if out.len() == out.capacity() {
                        out.reserve(out.capacity().max(256));
                    }
                }
            }
        }
    })
}

fn zlib_decompress(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    ZLIB_DEC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let d = slot.get_or_insert_with(|| Decompress::new(true));
        d.reset(true);
        out.reserve(data.len().saturating_mul(4).clamp(256, MAX_RECORD_BYTES));
        loop {
            let consumed = d.total_in() as usize;
            let before_out = out.len();
            let status = d
                .decompress_vec(&data[consumed..], out, FlushDecompress::Finish)
                .map_err(|e| codec_err(format!("zlib decompress: {e}")))?;
            if out.len() > MAX_RECORD_BYTES {
                return Err(codec_err("record exceeds the 2 GiB limit"));
            }
            match status {
                Status::StreamEnd => {
                    if d.total_in() as usize != data.len() {
                        return Err(codec_err(format!(
                            "zlib stream ends {} byte(s) before the end of the record",
                            data.len() - d.total_in() as usize
                        )));
                    }
                    return Ok(());
                }
                Status::Ok | Status::BufError => {
                    if out.len() == out.capacity() {
                        let room = MAX_RECORD_BYTES + 1 - out.len();
                        out.reserve(out.capacity().max(256).min(room));
                    } else if d.total_in() as usize == consumed && out.len() == before_out {
                        return Err(codec_err("zlib stream is truncated"));
                    }
                }
            }
        }
    })
}

fn zstd_compress(body: &[u8], out: &mut Vec<u8>) -> Result<()> {
    ZSTD_ENC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let cctx = match &mut *slot {
            Some(c) => c,
            empty => {
                let mut c = zstd::bulk::Compressor::new(ZSTD_LEVEL)
                    .map_err(|e| codec_err(format!("zstd encoder init: {e}")))?;
                // slow5lib refuses frames without the content size.
                c.include_contentsize(true)
                    .map_err(|e| codec_err(format!("zstd set content size: {e}")))?;
                empty.insert(c)
            }
        };
        let start = out.len();
        out.resize(start + zstd::zstd_safe::compress_bound(body.len()), 0);
        match cctx.compress_to_buffer(body, &mut out[start..]) {
            Ok(n) => {
                out.truncate(start + n);
                Ok(())
            }
            Err(e) => {
                out.truncate(start);
                Err(codec_err(format!("zstd compress: {e}")))
            }
        }
    })
}

fn zstd_decompress(data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let size = match zstd::zstd_safe::get_frame_content_size(data) {
        Ok(Some(n)) => n,
        Ok(None) => return Err(codec_err("zstd frame does not record its content size")),
        Err(_) => return Err(codec_err("not a zstd frame")),
    };
    if size > MAX_RECORD_BYTES as u64 {
        return Err(codec_err("record exceeds the 2 GiB limit"));
    }
    let frame = zstd::zstd_safe::find_frame_compressed_size(data).map_err(|c| {
        codec_err(format!(
            "zstd frame: {}",
            zstd::zstd_safe::get_error_name(c)
        ))
    })?;
    if frame != data.len() {
        return Err(codec_err(format!(
            "{} trailing byte(s) after the zstd frame",
            data.len() - frame
        )));
    }
    let size = size as usize;
    ZSTD_DEC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let dctx = match &mut *slot {
            Some(d) => d,
            empty => empty.insert(
                zstd::bulk::Decompressor::new()
                    .map_err(|e| codec_err(format!("zstd decoder init: {e}")))?,
            ),
        };
        out.resize(size, 0);
        match dctx.decompress_to_buffer(data, &mut out[..]) {
            Ok(n) if n == size => Ok(()),
            Ok(n) => {
                out.clear();
                Err(codec_err(format!(
                    "zstd frame declares {size} bytes but holds {n}"
                )))
            }
            Err(e) => {
                out.clear();
                Err(codec_err(format!("zstd decompress: {e}")))
            }
        }
    })
}

// ---------------------------------------------------------------------------
// svb-zd
// ---------------------------------------------------------------------------

/// Sum of `code + 1` over the four 2-bit codes of a key byte.
const KEY_BYTES: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = ((i & 3) + ((i >> 2) & 3) + ((i >> 4) & 3) + ((i >> 6) & 3) + 4) as u8;
        i += 1;
    }
    t
};

/// Data bytes the key stream of `n` values declares (`keys.len() == ceil(n/4)`).
/// The reference is a `KEY_BYTES` lookup per key byte (`svb_zd_data_len_ref`);
/// this sums eight key bytes at a time with SWAR adds, which is what keeps the
/// length check from costing a third of the decode.
fn svb_zd_data_len(keys: &[u8], n: usize) -> usize {
    let full = n / 4;
    let (whole, tail) = keys.split_at(full);
    const M2: u64 = 0x3333_3333_3333_3333;
    const M4: u64 = 0x0f0f_0f0f_0f0f_0f0f;
    let (words, rest) = whole.as_chunks::<8>();
    let mut total = 4 * full;
    for w in words {
        let x = u64::from_le_bytes(*w);
        // Per nibble: sum of its two 2-bit codes (0..=6).
        let s = (x & M2) + ((x >> 2) & M2);
        // Per byte: sum of its four codes (0..=12).
        let b = (s & M4) + ((s >> 4) & M4);
        // Horizontal byte sum (at most 96, so no carry crosses a byte).
        total += (b.wrapping_mul(0x0101_0101_0101_0101) >> 56) as usize;
    }
    for &k in rest {
        total += KEY_BYTES[k as usize] as usize - 4;
    }
    if let Some(&k) = tail.first() {
        // Partial final key byte: only the low `n % 4` codes are values.
        let m = n % 4;
        let k = k & ((1u16 << (2 * m)) - 1) as u8;
        // The masked-off codes read as 0 and would count 1 byte each.
        total += KEY_BYTES[k as usize] as usize - (4 - m);
    }
    total
}

/// Encode `s` as svb-zd (`[u32 n][keys][data]`), appending to `out`.
pub fn svb_zd_encode(s: &[i16], out: &mut Vec<u8>) -> Result<()> {
    let n = u32::try_from(s.len()).map_err(|_| codec_err("signal longer than u32::MAX samples"))?;
    out.extend_from_slice(&n.to_le_bytes());
    svb::encode_svbzd_into(s, out);
    Ok(())
}

/// Decode an svb-zd payload into `out` (cleared first). The payload must be
/// consumed exactly.
pub fn svb_zd_decode(data: &[u8], out: &mut Vec<i16>) -> Result<()> {
    out.clear();
    let Some((head, payload)) = data.split_first_chunk::<4>() else {
        return Err(codec_err("svb-zd payload shorter than its count prefix"));
    };
    let n = u32::from_le_bytes(*head) as usize;
    let keys = n.div_ceil(4);
    // Every value takes 1..=4 data bytes. Checked before anything is allocated
    // so a forged count cannot size a buffer.
    if payload.len() < keys + n {
        return Err(codec_err(format!(
            "svb-zd payload truncated: {n} samples need at least {} bytes, have {}",
            keys + n,
            payload.len()
        )));
    }
    if payload.len() > keys + 4 * n {
        return Err(codec_err(format!(
            "svb-zd payload has trailing bytes: {n} samples take at most {} bytes, have {}",
            keys + 4 * n,
            payload.len()
        )));
    }
    let data_len = svb_zd_data_len(&payload[..keys], n);
    if keys + data_len != payload.len() {
        return Err(codec_err(format!(
            "svb-zd payload length {} disagrees with its key stream ({} expected)",
            payload.len(),
            keys + data_len
        )));
    }
    out.reserve(n);
    // The fused decoder (one SIMD pass: key decode, inverse zigzag, prefix
    // sum) rather than `decode_svbzd_into`'s three passes and its `Vec<u32>`
    // of codes; identical output (`svb_zd_fused_matches_three_pass`).
    svb::decode_svbzd_fused_into(payload, n, out).map_err(|e| {
        out.clear();
        codec_err(format!("svb-zd: {e}"))
    })
}

// ---------------------------------------------------------------------------
// ex-zd
// ---------------------------------------------------------------------------

/// Encode `s` as an ex-zd v0 frame, appending to `out`. An empty signal is an
/// error: slow5lib's encoder reads past its buffer on one and its decoder
/// returns a single sample, so there is no value to be faithful to.
pub fn ex_zd_encode(s: &[i16], out: &mut Vec<u8>) -> Result<()> {
    if s.is_empty() {
        return Err(codec_err(
            "ex-zd cannot encode an empty signal (slow5lib cannot decode it); use svb-zd or none",
        ));
    }
    EXZD_ENC.with(|cell| ex_zd_encode_with(s, &mut cell.borrow_mut(), out));
    Ok(())
}

/// Reusable buffers for the ex-zd encoder.
#[derive(Default)]
struct ExZdEncodeScratch {
    zd: Vec<u16>,
    pos: Vec<u32>,
    gaps: Vec<u32>,
    val: Vec<u32>,
    bytes: Vec<u8>,
}

thread_local! {
    static EXZD_ENC: RefCell<ExZdEncodeScratch> = RefCell::new(ExZdEncodeScratch::default());
}

/// Zigzag an `i16` delta into the `u16` domain.
#[inline(always)]
fn zigzag16(d: i16) -> u16 {
    ((d as u16) << 1) ^ ((d >> 15) as u16)
}

/// ex-zd v0 of a non-empty `s`, appended to `out`; byte-identical to
/// `svb::encode_exzd_into` (`ex_zd_encode_matches_svb`). That one runs the
/// pipeline as separate passes, each into a fresh `Vec`, and pushes literals
/// a byte at a time; here the shift, delta and zigzag are one vectorisable
/// pass into a reused buffer and literal runs are narrowed in bulk.
fn ex_zd_encode_with(s: &[i16], sc: &mut ExZdEncodeScratch, out: &mut Vec<u8>) {
    // qts: the largest q <= EXZD_MAX_Q leaving every sample's low q bits zero
    // (all-zero input: the maximum).
    let or = s.iter().fold(0u16, |a, &x| a | x as u16);
    let q = or.trailing_zeros().min(u32::from(EXZD_MAX_Q)) as u8;

    // Zigzag deltas of the shifted samples, from an initial 0.
    sc.zd.clear();
    sc.zd.reserve(s.len());
    sc.zd.push(zigzag16(s[0] >> q));
    sc.zd.extend(
        s[1..]
            .iter()
            .zip(s)
            .map(|(&b, &a)| zigzag16((b >> q).wrapping_sub(a >> q))),
    );

    out.reserve(EXZD_HEAD + 2 + 4 + s.len());
    out.push(0); // frame version
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.push(q);
    out.extend_from_slice(&sc.zd[0].to_le_bytes());

    // Patched coding of zd[1..]: values above a byte are exceptions, stored
    // as position gaps and `value - 256`, each stream U32Classic-coded.
    let rest = &sc.zd[1..];
    sc.pos.clear();
    sc.val.clear();
    for (i, &v) in rest.iter().enumerate() {
        if v > 255 {
            sc.pos.push(i as u32);
            sc.val.push(u32::from(v - 256));
        }
    }
    out.extend_from_slice(&(sc.pos.len() as u32).to_le_bytes());
    match sc.pos.len() {
        0 => {}
        1 => {
            out.extend_from_slice(&sc.pos[0].to_le_bytes());
            out.extend_from_slice(&sc.val[0].to_le_bytes());
        }
        _ => {
            sc.gaps.clear();
            sc.gaps.push(sc.pos[0]);
            sc.gaps.extend(sc.pos.windows(2).map(|w| w[1] - w[0] - 1));
            for stream in [&sc.gaps, &sc.val] {
                sc.bytes.clear();
                svb::u32::U32Classic.encode_into(stream, &mut sc.bytes);
                out.extend_from_slice(&(sc.bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(&sc.bytes);
            }
        }
    }
    // Literals: every value that fits a byte, in order.
    let mut start = 0;
    for &p in &sc.pos {
        out.extend(rest[start..p as usize].iter().map(|&v| v as u8));
        start = p as usize + 1;
    }
    out.extend(rest[start..].iter().map(|&v| v as u8));
}

/// Reusable decoder state for [`ex_zd_decode`]; keeps `svb` out of the public API.
#[derive(Default)]
pub struct ExZdScratch(svb::ExzdDecoder);

impl ExZdScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Fixed part of a frame: version, `nin`, `q`.
const EXZD_HEAD: usize = 10;

/// Check the frame's declared structure against its real length in O(1) and
/// return `nin`.
fn exzd_check_frame(data: &[u8]) -> Result<usize> {
    if data.len() < EXZD_HEAD + 2 + 4 {
        return Err(codec_err("ex-zd frame truncated"));
    }
    if data[0] != 0 {
        return Err(codec_err(format!(
            "unsupported ex-zd frame version {}",
            data[0]
        )));
    }
    let nin = u64::from_le_bytes(data[1..9].try_into().unwrap());
    let q = data[9];
    if q > EXZD_MAX_Q {
        return Err(codec_err(format!(
            "ex-zd quantisation shift {q} out of range"
        )));
    }
    if nin == 0 {
        return Err(codec_err("ex-zd frame with zero samples is not valid"));
    }
    let u32_at = |off: usize| -> Result<usize> {
        data.get(off..off + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
            .ok_or_else(|| codec_err("ex-zd frame truncated"))
    };
    // After the head: u16 zd[0], then ex_press(zd[1..]).
    let mut off = EXZD_HEAD + 2;
    let nex = u32_at(off)?;
    off += 4;
    match nex {
        0 => {}
        1 => off += 8,
        _ => {
            for _ in 0..2 {
                let len = u32_at(off)?;
                off = off
                    .checked_add(4)
                    .and_then(|o| o.checked_add(len))
                    .ok_or_else(|| codec_err("ex-zd frame truncated"))?;
            }
        }
    }
    let literals = (nin - 1)
        .checked_sub(nex as u64)
        .ok_or_else(|| codec_err("ex-zd frame declares more exceptions than samples"))?;
    let total = (off as u64)
        .checked_add(literals)
        .ok_or_else(|| codec_err("ex-zd frame length overflow"))?;
    if total != data.len() as u64 {
        return Err(codec_err(format!(
            "ex-zd frame is {} bytes but its header implies {total}",
            data.len()
        )));
    }
    // `total == len` bounds nin by the real payload size.
    Ok(nin as usize)
}

/// Decode an ex-zd frame into `out` (cleared first). The frame must be
/// consumed exactly.
pub fn ex_zd_decode(data: &[u8], scratch: &mut ExZdScratch, out: &mut Vec<i16>) -> Result<()> {
    out.clear();
    let nin = exzd_check_frame(data)?;
    out.reserve(nin);
    scratch.0.decode_into(data, out).map_err(|e| {
        out.clear();
        codec_err(format!("ex-zd: {e}"))
    })?;
    if out.len() != nin {
        let got = out.len();
        out.clear();
        return Err(codec_err(format!(
            "ex-zd frame declares {nin} samples but decoded {got}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    const LENGTHS: [usize; 20] = [
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255, 256, 4096, 102_400, 102_401,
    ];

    /// Named signal shapes of a given length.
    fn shapes(rng: &mut StdRng, len: usize) -> Vec<(String, Vec<i16>)> {
        let mut v = Vec::new();
        v.push((
            "uniform".into(),
            (0..len)
                .map(|_| rng.random_range(i16::MIN..=i16::MAX))
                .collect(),
        ));
        let mut x = 0i32;
        v.push((
            "walk".into(),
            (0..len)
                .map(|_| {
                    x = (x + rng.random_range(-50..=50)).clamp(i16::MIN as i32, i16::MAX as i32);
                    x as i16
                })
                .collect(),
        ));
        v.push(("min".into(), vec![i16::MIN; len]));
        v.push(("max".into(), vec![i16::MAX; len]));
        v.push((
            "alternating".into(),
            (0..len)
                .map(|i| if i % 2 == 0 { i16::MIN } else { i16::MAX })
                .collect(),
        ));
        for k in 1..=5 {
            v.push((
                format!("mult2^{k}"),
                (0..len)
                    .map(|_| (rng.random_range(i16::MIN..=i16::MAX) >> k) << k)
                    .collect(),
            ));
        }
        v
    }

    fn hex(s: &str) -> Vec<u8> {
        s.split_whitespace()
            .map(|b| u8::from_str_radix(b, 16).unwrap())
            .collect()
    }

    #[test]
    fn svb_zd_roundtrip() {
        let mut rng = StdRng::seed_from_u64(0x5b10);
        let (mut enc, mut dec) = (Vec::new(), Vec::new());
        for len in LENGTHS {
            for (name, s) in shapes(&mut rng, len) {
                enc.clear();
                svb_zd_encode(&s, &mut enc).unwrap();
                svb_zd_decode(&enc, &mut dec).unwrap();
                assert_eq!(dec, s, "{name} len {len}");
            }
        }
    }

    #[test]
    fn ex_zd_roundtrip() {
        let mut rng = StdRng::seed_from_u64(0xe7d);
        let (mut enc, mut dec) = (Vec::new(), Vec::new());
        let mut scratch = ExZdScratch::new();
        for len in LENGTHS {
            if len == 0 {
                let err = ex_zd_encode(&[], &mut enc).unwrap_err();
                assert!(matches!(err, Error::Codec(ref m) if m.contains("empty signal")));
                continue;
            }
            for (name, s) in shapes(&mut rng, len) {
                enc.clear();
                ex_zd_encode(&s, &mut enc).unwrap();
                ex_zd_decode(&enc, &mut scratch, &mut dec).unwrap();
                assert_eq!(dec, s, "{name} len {len}");
            }
        }
    }

    /// The per-byte lookup `svb_zd_data_len` replaced.
    fn svb_zd_data_len_ref(keys: &[u8], n: usize) -> usize {
        let mut data_len = 0usize;
        for (i, &k) in keys.iter().enumerate() {
            let k = if (i + 1) * 4 > n {
                k & ((1u16 << (2 * (n - i * 4))) - 1) as u8
            } else {
                k
            };
            let pad = ((i + 1) * 4).saturating_sub(n);
            data_len += KEY_BYTES[k as usize] as usize - pad;
        }
        data_len
    }

    #[test]
    fn svb_zd_data_len_matches_reference() {
        let mut rng = StdRng::seed_from_u64(0xda7a);
        for n in (0..200usize).chain([1023, 1024, 1025, 4097, 100_003]) {
            for fill in [None, Some(0u8), Some(0xff), Some(0x55), Some(0xaa)] {
                let keys: Vec<u8> = (0..n.div_ceil(4))
                    .map(|_| fill.unwrap_or_else(|| rng.random()))
                    .collect();
                assert_eq!(
                    svb_zd_data_len(&keys, n),
                    svb_zd_data_len_ref(&keys, n),
                    "n {n} fill {fill:?}"
                );
            }
        }
    }

    #[test]
    fn ex_zd_encode_matches_svb() {
        let mut rng = StdRng::seed_from_u64(0xe2c0);
        let (mut ours, mut theirs) = (Vec::new(), Vec::new());
        let mut check = |s: &[i16], what: &str| {
            ours.clear();
            theirs.clear();
            ex_zd_encode(s, &mut ours).unwrap();
            svb::encode_exzd_into(s, &mut theirs);
            assert_eq!(ours, theirs, "{what} len {}", s.len());
        };
        for len in LENGTHS.into_iter().filter(|&l| l > 0) {
            for (name, s) in shapes(&mut rng, len) {
                check(&s, &name);
            }
            // Exceptions at every density, and q > 0 with exceptions.
            for (rate, shift) in [(1u32, 0u32), (10, 0), (50, 0), (95, 0), (10, 3), (50, 5)] {
                let mut x = 0i16;
                let s: Vec<i16> = (0..len)
                    .map(|_| {
                        let step = if rng.random_range(0..100) < rate {
                            rng.random_range(-20_000i16..=20_000)
                        } else {
                            rng.random_range(-60i16..=60)
                        };
                        x = x.wrapping_add(step);
                        (x >> shift) << shift
                    })
                    .collect();
                check(&s, &format!("spiky {rate}% q{shift}"));
            }
            check(&vec![0; len], "zeros");
        }
    }

    /// Payloads with arbitrary keys and data bytes, so codes of every width
    /// (including deltas no encoder writes) reach both decoders.
    #[test]
    fn svb_zd_fused_matches_three_pass() {
        let mut rng = StdRng::seed_from_u64(0xf05e);
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for n in (0..300usize).chain([4095, 4096, 4097, 65_537]) {
            for _ in 0..4 {
                let keys: Vec<u8> = (0..n.div_ceil(4)).map(|_| rng.random()).collect();
                let data_len = svb_zd_data_len(&keys, n);
                let mut payload = keys;
                payload.extend((0..data_len).map(|_| rng.random::<u8>()));
                a.clear();
                b.clear();
                svb::decode_svbzd_into(&payload, n, &mut a).unwrap();
                svb::decode_svbzd_fused_into(&payload, n, &mut b).unwrap();
                assert_eq!(a, b, "n {n}");
            }
        }
        // And real encoder output.
        for len in LENGTHS {
            for (name, s) in shapes(&mut rng, len) {
                let mut enc = Vec::new();
                svb::encode_svbzd_into(&s, &mut enc);
                b.clear();
                svb::decode_svbzd_fused_into(&enc, len, &mut b).unwrap();
                assert_eq!(b, s, "{name} len {len}");
            }
        }
    }

    #[test]
    fn svb_zd_wire_vectors() {
        let cases: [(&[i16], &str); 4] = [
            (&[], "00 00 00 00"),
            (&[-1], "01 00 00 00 00 01"),
            (&[10, 11, 12, 11, 9], "05 00 00 00 00 00 14 02 02 01 03"),
            (
                &[0, 300, -32768, 32767],
                "04 00 00 00 a4 00 58 02 57 02 01 fe ff 01",
            ),
        ];
        let mut dec = Vec::new();
        for (s, want) in cases {
            let mut got = Vec::new();
            svb_zd_encode(s, &mut got).unwrap();
            assert_eq!(got, hex(want), "{s:?}");
            svb_zd_decode(&hex(want), &mut dec).unwrap();
            assert_eq!(dec, s);
        }
    }

    #[test]
    fn ex_zd_wire_vectors() {
        let cases: [(&[i16], &str); 6] = [
            (&[7], "00 01 00 00 00 00 00 00 00 00 0e 00 00 00 00 00"),
            (
                &[10, 11, 12, 11, 9],
                "00 05 00 00 00 00 00 00 00 00 14 00 00 00 00 00 02 02 01 03",
            ),
            (
                &[32, 64, -96, 0],
                "00 04 00 00 00 00 00 00 00 05 02 00 00 00 00 00 02 09 06",
            ),
            (
                &[0, 301],
                "00 02 00 00 00 00 00 00 00 00 00 00 01 00 00 00 00 00 00 00 5a 01 00 00",
            ),
            (
                &[0, 1000, 0, 300, 300],
                "00 05 00 00 00 00 00 00 00 02 00 00 02 00 00 00 03 00 00 00 00 00 00 03 00 00 00 00 f4 f3 96 00",
            ),
            (
                &[-32768, 32767, -32768, 32767],
                "00 04 00 00 00 00 00 00 00 00 ff ff 00 00 00 00 01 02 01",
            ),
        ];
        let mut dec = Vec::new();
        let mut scratch = ExZdScratch::new();
        for (s, want) in cases {
            let mut got = Vec::new();
            ex_zd_encode(s, &mut got).unwrap();
            assert_eq!(got, hex(want), "{s:?}");
            ex_zd_decode(&hex(want), &mut scratch, &mut dec).unwrap();
            assert_eq!(dec, s);
        }
    }

    #[test]
    fn zlib_roundtrip() {
        let mut rng = StdRng::seed_from_u64(1);
        let (mut enc, mut dec) = (Vec::new(), Vec::new());
        for len in [0usize, 1, 2, 100, 4096, 1 << 20] {
            let body: Vec<u8> = (0..len).map(|_| rng.random_range(0..=255u8)).collect();
            enc.clear();
            compress_record(RecordCompression::Zlib, &body, &mut enc).unwrap();
            assert_eq!(enc[0], 0x78, "zlib header, len {len}");
            decompress_record(RecordCompression::Zlib, &enc, &mut dec).unwrap();
            assert_eq!(dec, body);
        }
        // Compressible input grows the output buffer past its first guess.
        let body = vec![7u8; 1 << 22];
        enc.clear();
        compress_record(RecordCompression::Zlib, &body, &mut enc).unwrap();
        decompress_record(RecordCompression::Zlib, &enc, &mut dec).unwrap();
        assert_eq!(dec, body);
    }

    #[test]
    fn zstd_roundtrip() {
        let mut rng = StdRng::seed_from_u64(2);
        let (mut enc, mut dec) = (Vec::new(), Vec::new());
        for len in [0usize, 1, 2, 100, 4096, 1 << 20] {
            let body: Vec<u8> = (0..len).map(|_| rng.random_range(0..=255u8)).collect();
            enc.clear();
            compress_record(RecordCompression::Zstd, &body, &mut enc).unwrap();
            assert_eq!(
                zstd::zstd_safe::get_frame_content_size(&enc).unwrap(),
                Some(len as u64),
                "content size, len {len}"
            );
            decompress_record(RecordCompression::Zstd, &enc, &mut dec).unwrap();
            assert_eq!(dec, body);
        }
    }

    #[test]
    fn none_roundtrip_and_append_semantics() {
        let mut enc = vec![9u8];
        compress_record(RecordCompression::None, b"abc", &mut enc).unwrap();
        assert_eq!(enc, b"\x09abc");
        let mut dec = vec![1u8, 2];
        decompress_record(RecordCompression::None, b"abc", &mut dec).unwrap();
        assert_eq!(dec, b"abc");
    }

    #[test]
    fn svb_zd_rejects_trailing_bytes() {
        let mut enc = Vec::new();
        svb_zd_encode(&[10, 11, 12, 11, 9], &mut enc).unwrap();
        enc.push(0);
        assert!(svb_zd_decode(&enc, &mut Vec::new()).is_err());
        // Trailing bytes beyond the 4n ceiling too.
        enc.extend_from_slice(&[0; 64]);
        assert!(svb_zd_decode(&enc, &mut Vec::new()).is_err());
    }

    #[test]
    fn svb_zd_rejects_truncated() {
        let mut enc = Vec::new();
        svb_zd_encode(&[0, 300, -32768, 32767], &mut enc).unwrap();
        for cut in 0..enc.len() {
            assert!(
                svb_zd_decode(&enc[..cut], &mut Vec::new()).is_err(),
                "cut {cut}"
            );
        }
    }

    #[test]
    fn svb_zd_rejects_absurd_count() {
        let mut data = u32::MAX.to_le_bytes().to_vec();
        data.extend_from_slice(&[0; 5]);
        assert_eq!(data.len(), 9);
        let mut out = Vec::new();
        assert!(svb_zd_decode(&data, &mut out).is_err());
        assert_eq!(out.capacity(), 0, "must not allocate from the forged count");
    }

    #[test]
    fn ex_zd_rejects_trailing_bytes() {
        let mut scratch = ExZdScratch::new();
        for s in [&[10i16, 11, 12, 11, 9][..], &[0, 1000, 0, 300, 300][..]] {
            let mut enc = Vec::new();
            ex_zd_encode(s, &mut enc).unwrap();
            enc.push(0);
            assert!(ex_zd_decode(&enc, &mut scratch, &mut Vec::new()).is_err());
        }
    }

    #[test]
    fn ex_zd_rejects_bad_version() {
        let mut enc = Vec::new();
        ex_zd_encode(&[10, 11, 12], &mut enc).unwrap();
        enc[0] = 1;
        let mut scratch = ExZdScratch::new();
        let err = ex_zd_decode(&enc, &mut scratch, &mut Vec::new()).unwrap_err();
        assert!(err.to_string().contains("version"), "{err}");
    }

    #[test]
    fn zlib_rejects_trailing_bytes() {
        let mut enc = Vec::new();
        compress_record(RecordCompression::Zlib, b"hello hello hello", &mut enc).unwrap();
        enc.push(0);
        assert!(decompress_record(RecordCompression::Zlib, &enc, &mut Vec::new()).is_err());
        // And a stream cut short.
        enc.truncate(enc.len() - 4);
        assert!(decompress_record(RecordCompression::Zlib, &enc, &mut Vec::new()).is_err());
    }

    #[test]
    fn zstd_requires_content_size() {
        // The streaming encoder does not know the size up front, so it omits it.
        use std::io::Write;
        let mut enc = zstd::stream::Encoder::new(Vec::new(), 1).unwrap();
        enc.write_all(b"no pledged size here").unwrap();
        let frame = enc.finish().unwrap();
        assert_eq!(
            zstd::zstd_safe::get_frame_content_size(&frame).unwrap(),
            None
        );
        let err = decompress_record(RecordCompression::Zstd, &frame, &mut Vec::new()).unwrap_err();
        assert!(err.to_string().contains("content size"), "{err}");
    }

    #[test]
    fn codes_roundtrip() {
        for c in [
            RecordCompression::None,
            RecordCompression::Zlib,
            RecordCompression::Zstd,
        ] {
            assert_eq!(RecordCompression::from_code(c.code()), Some(c));
        }
        for c in [
            SignalCompression::None,
            SignalCompression::SvbZd,
            SignalCompression::ExZd,
        ] {
            assert_eq!(SignalCompression::from_code(c.code()), Some(c));
        }
        assert_eq!(RecordCompression::from_code(250), None);
        assert_eq!(SignalCompression::from_code(251), None);
    }
}
