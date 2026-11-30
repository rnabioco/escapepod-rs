//! The in-memory SLOW5 record and its binary body (before record
//! compression), pinned to slow5lib `slow5.c:2884-2949,3088-3166,3970-4044`.
//!
//! Sentinels (`INT*_MAX`, NaN, 255 for enums, ...) are carried as ordinary
//! numbers and never re-interpreted, so every value round-trips.

use std::path::PathBuf;

use crate::codec::{
    ExZdScratch, SignalCompression, ex_zd_decode, ex_zd_encode, svb_zd_decode, svb_zd_encode,
};
use crate::error::{Error, Result};
use crate::header::{AuxType, Slow5Header};

/// One auxiliary value. The variant must match the header's [`AuxType`].
#[derive(Debug, Clone, PartialEq)]
pub enum AuxValue {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
    Char(u8),
    Enum(u8),
    I8Array(Vec<i8>),
    I16Array(Vec<i16>),
    I32Array(Vec<i32>),
    I64Array(Vec<i64>),
    U8Array(Vec<u8>),
    U16Array(Vec<u16>),
    U32Array(Vec<u32>),
    U64Array(Vec<u64>),
    F32Array(Vec<f32>),
    F64Array(Vec<f64>),
    /// `char*`, without a NUL. Empty means missing.
    Str(Vec<u8>),
    EnumArray(Vec<u8>),
}

/// One read.
#[derive(Debug, Clone, PartialEq)]
pub struct Slow5Record {
    pub read_id: String,
    pub read_group: u32,
    pub digitisation: f64,
    pub offset: f64,
    pub range: f64,
    pub sampling_rate: f64,
    pub signal: Vec<i16>,
    /// One value per header aux field, in header order.
    pub aux: Vec<AuxValue>,
}

/// Reusable buffers for [`encode_body`].
#[derive(Default)]
pub struct EncodeScratch {
    pub(crate) body: Vec<u8>,
    pub(crate) sig: Vec<u8>,
}

/// Reusable buffers for decoding a record.
#[derive(Default)]
pub struct DecodeScratch {
    pub(crate) body: Vec<u8>,
    pub(crate) ex: ExZdScratch,
}

fn invalid(r: &Slow5Record, detail: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("read {}: {detail}", r.read_id))
}

/// Encode the record body (uncompressed), appending to `out`.
pub fn encode_body(
    r: &Slow5Record,
    h: &Slow5Header,
    sc: SignalCompression,
    sig_scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let id = r.read_id.as_bytes();
    let id_len =
        u16::try_from(id.len()).map_err(|_| invalid(r, "read id longer than 65535 bytes"))?;
    if (r.read_group as usize) >= h.read_groups.len() {
        return Err(invalid(
            r,
            format!(
                "read group {} out of range (file has {})",
                r.read_group,
                h.read_groups.len()
            ),
        ));
    }
    if r.aux.len() != h.aux.len() {
        return Err(invalid(
            r,
            format!(
                "{} auxiliary values for {} header fields",
                r.aux.len(),
                h.aux.len()
            ),
        ));
    }
    out.extend_from_slice(&id_len.to_le_bytes());
    out.extend_from_slice(id);
    out.extend_from_slice(&r.read_group.to_le_bytes());
    for v in [r.digitisation, r.offset, r.range, r.sampling_rate] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    match sc {
        SignalCompression::None => {
            out.extend_from_slice(&(r.signal.len() as u64).to_le_bytes());
            // Sized once and filled in place: a per-sample `extend_from_slice`
            // re-checks capacity every two bytes and does not vectorise.
            let start = out.len();
            out.resize(start + r.signal.len() * 2, 0);
            for (d, s) in out[start..]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&r.signal)
            {
                *d = s.to_le_bytes();
            }
        }
        SignalCompression::SvbZd | SignalCompression::ExZd => {
            sig_scratch.clear();
            let res = if sc == SignalCompression::SvbZd {
                svb_zd_encode(&r.signal, sig_scratch)
            } else {
                ex_zd_encode(&r.signal, sig_scratch)
            };
            res.map_err(|e| invalid(r, e))?;
            out.extend_from_slice(&(sig_scratch.len() as u64).to_le_bytes());
            out.extend_from_slice(sig_scratch);
        }
    }
    for (f, v) in h.aux.iter().zip(&r.aux) {
        encode_aux(&f.ty, v, out).map_err(|e| invalid(r, format!("field {:?}: {e}", f.name)))?;
    }
    Ok(())
}

fn put_array<T: Copy, const N: usize>(out: &mut Vec<u8>, v: &[T], to: impl Fn(T) -> [u8; N]) {
    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
    out.reserve(v.len() * N);
    for &x in v {
        out.extend_from_slice(&to(x));
    }
}

fn encode_aux(ty: &AuxType, v: &AuxValue, out: &mut Vec<u8>) -> std::result::Result<(), String> {
    use AuxType as T;
    use AuxValue as V;
    match (ty, v) {
        (T::I8, V::I8(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::I16, V::I16(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::I32, V::I32(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::I64, V::I64(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::U8, V::U8(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::U16, V::U16(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::U32, V::U32(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::U64, V::U64(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::F32, V::F32(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::F64, V::F64(x)) => out.extend_from_slice(&x.to_le_bytes()),
        (T::Char, V::Char(x)) | (T::Enum(_), V::Enum(x)) => out.push(*x),
        (T::I8Array, V::I8Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::I16Array, V::I16Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::I32Array, V::I32Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::I64Array, V::I64Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::U8Array, V::U8Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::U16Array, V::U16Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::U32Array, V::U32Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::U64Array, V::U64Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::F32Array, V::F32Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::F64Array, V::F64Array(a)) => put_array(out, a, |x| x.to_le_bytes()),
        (T::Str, V::Str(a)) | (T::EnumArray(_), V::EnumArray(a)) => {
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            out.extend_from_slice(a);
        }
        (t, v) => {
            return Err(format!(
                "value {v:?} does not match the declared type {}",
                t.type_str()
            ));
        }
    }
    Ok(())
}

/// A bounds-checked cursor over a record body.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> std::result::Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                format!(
                    "record body ends early: need {n} bytes at {}, {} remain",
                    self.pos,
                    self.buf.len() - self.pos
                )
            })?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn fixed<const N: usize>(&mut self) -> std::result::Result<[u8; N], String> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }

    fn u64(&mut self) -> std::result::Result<u64, String> {
        Ok(u64::from_le_bytes(self.fixed()?))
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// An element count followed by `count * width` bytes; the count is
    /// checked against the bytes left before anything is allocated.
    fn counted(&mut self, width: usize) -> std::result::Result<&'a [u8], String> {
        let n = self.u64()?;
        let bytes = usize::try_from(n)
            .ok()
            .and_then(|n| n.checked_mul(width))
            .filter(|&b| b <= self.remaining())
            .ok_or_else(|| {
                format!(
                    "element count {n} exceeds the {} bytes left in the record",
                    self.remaining()
                )
            })?;
        self.take(bytes)
    }
}

fn get_array<T, const N: usize>(bytes: &[u8], from: impl Fn([u8; N]) -> T) -> Vec<T> {
    let (chunks, _) = bytes.as_chunks::<N>();
    chunks.iter().map(|c| from(*c)).collect()
}

fn decode_aux(ty: &AuxType, c: &mut Cursor<'_>) -> std::result::Result<AuxValue, String> {
    use AuxType as T;
    use AuxValue as V;
    Ok(match ty {
        T::I8 => V::I8(i8::from_le_bytes(c.fixed()?)),
        T::I16 => V::I16(i16::from_le_bytes(c.fixed()?)),
        T::I32 => V::I32(i32::from_le_bytes(c.fixed()?)),
        T::I64 => V::I64(i64::from_le_bytes(c.fixed()?)),
        T::U8 => V::U8(u8::from_le_bytes(c.fixed()?)),
        T::U16 => V::U16(u16::from_le_bytes(c.fixed()?)),
        T::U32 => V::U32(u32::from_le_bytes(c.fixed()?)),
        T::U64 => V::U64(u64::from_le_bytes(c.fixed()?)),
        T::F32 => V::F32(f32::from_le_bytes(c.fixed()?)),
        T::F64 => V::F64(f64::from_le_bytes(c.fixed()?)),
        T::Char => V::Char(c.fixed::<1>()?[0]),
        T::Enum(_) => V::Enum(c.fixed::<1>()?[0]),
        T::I8Array => V::I8Array(get_array(c.counted(1)?, i8::from_le_bytes)),
        T::I16Array => V::I16Array(get_array(c.counted(2)?, i16::from_le_bytes)),
        T::I32Array => V::I32Array(get_array(c.counted(4)?, i32::from_le_bytes)),
        T::I64Array => V::I64Array(get_array(c.counted(8)?, i64::from_le_bytes)),
        T::U8Array => V::U8Array(c.counted(1)?.to_vec()),
        T::U16Array => V::U16Array(get_array(c.counted(2)?, u16::from_le_bytes)),
        T::U32Array => V::U32Array(get_array(c.counted(4)?, u32::from_le_bytes)),
        T::U64Array => V::U64Array(get_array(c.counted(8)?, u64::from_le_bytes)),
        T::F32Array => V::F32Array(get_array(c.counted(4)?, f32::from_le_bytes)),
        T::F64Array => V::F64Array(get_array(c.counted(8)?, f64::from_le_bytes)),
        T::Str => V::Str(c.counted(1)?.to_vec()),
        T::EnumArray(_) => V::EnumArray(c.counted(1)?.to_vec()),
    })
}

/// Decode a record body. The body must be consumed exactly. Errors carry an
/// empty path (see [`Error::with_path`]) and the record's byte `offset`.
pub fn decode_body(
    body: &[u8],
    h: &Slow5Header,
    sc: SignalCompression,
    ex: &mut ExZdScratch,
    offset: u64,
) -> Result<Slow5Record> {
    let mut read_id: Option<String> = None;
    decode_inner(body, h, sc, ex, &mut read_id).map_err(|detail| Error::Record {
        path: PathBuf::new(),
        offset,
        read_id,
        detail,
    })
}

fn decode_inner(
    body: &[u8],
    h: &Slow5Header,
    sc: SignalCompression,
    ex: &mut ExZdScratch,
    read_id_out: &mut Option<String>,
) -> std::result::Result<Slow5Record, String> {
    let mut c = Cursor { buf: body, pos: 0 };
    let id_len = u16::from_le_bytes(c.fixed()?) as usize;
    let read_id = std::str::from_utf8(c.take(id_len)?)
        .map_err(|_| "read id is not valid UTF-8".to_string())?
        .to_string();
    *read_id_out = Some(read_id.clone());
    let read_group = u32::from_le_bytes(c.fixed()?);
    if read_group as usize >= h.read_groups.len() {
        return Err(format!(
            "read group {read_group} out of range (file has {})",
            h.read_groups.len()
        ));
    }
    let digitisation = f64::from_le_bytes(c.fixed()?);
    let offset = f64::from_le_bytes(c.fixed()?);
    let range = f64::from_le_bytes(c.fixed()?);
    let sampling_rate = f64::from_le_bytes(c.fixed()?);
    let len = c.u64()?;
    let mut signal = Vec::new();
    match sc {
        SignalCompression::None => {
            let bytes = usize::try_from(len)
                .ok()
                .and_then(|n| n.checked_mul(2))
                .filter(|&b| b <= c.remaining())
                .ok_or_else(|| {
                    format!(
                        "signal of {len} samples exceeds the {} bytes left",
                        c.remaining()
                    )
                })?;
            signal = get_array(c.take(bytes)?, i16::from_le_bytes);
        }
        SignalCompression::SvbZd | SignalCompression::ExZd => {
            let payload = usize::try_from(len)
                .ok()
                .filter(|&b| b <= c.remaining())
                .ok_or_else(|| {
                    format!(
                        "signal payload of {len} bytes exceeds the {} bytes left",
                        c.remaining()
                    )
                })
                .and_then(|n| c.take(n))?;
            let res = if sc == SignalCompression::SvbZd {
                svb_zd_decode(payload, &mut signal)
            } else {
                ex_zd_decode(payload, ex, &mut signal)
            };
            res.map_err(|e| format!("signal: {e}"))?;
        }
    }
    let mut aux = Vec::with_capacity(h.aux.len());
    for f in &h.aux {
        aux.push(decode_aux(&f.ty, &mut c).map_err(|e| format!("field {:?}: {e}", f.name))?);
    }
    if c.remaining() != 0 {
        return Err(format!(
            "{} unread bytes after the last field",
            c.remaining()
        ));
    }
    Ok(Slow5Record {
        read_id,
        read_group,
        digitisation,
        offset,
        range,
        sampling_rate,
        signal,
        aux,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::AuxField;

    fn pinned_record() -> Slow5Record {
        Slow5Record {
            read_id: "r1".into(),
            read_group: 0,
            digitisation: 8192.0,
            offset: 0.0,
            range: 1.0,
            sampling_rate: 4000.0,
            signal: vec![1, -1],
            aux: vec![],
        }
    }

    fn hex(s: &str) -> Vec<u8> {
        s.split_whitespace()
            .map(|b| u8::from_str_radix(b, 16).unwrap())
            .collect()
    }

    const NONE_NONE_BODY: &str = "02 00 72 31 00 00 00 00 00 00 00 00 00 00 c0 40 \
         00 00 00 00 00 00 00 00 00 00 00 00 00 00 f0 3f 00 00 00 00 00 40 af 40 \
         02 00 00 00 00 00 00 00 01 00 ff ff";

    #[test]
    fn pinned_none_none_body() {
        let h = Slow5Header::new(1);
        let mut out = Vec::new();
        encode_body(
            &pinned_record(),
            &h,
            SignalCompression::None,
            &mut Vec::new(),
            &mut out,
        )
        .unwrap();
        assert_eq!(out, hex(NONE_NONE_BODY));
        let mut ex = ExZdScratch::new();
        let back = decode_body(&out, &h, SignalCompression::None, &mut ex, 0).unwrap();
        assert_eq!(back, pinned_record());
    }

    #[test]
    fn pinned_none_svbzd_body() {
        let h = Slow5Header::new(1);
        let mut out = Vec::new();
        encode_body(
            &pinned_record(),
            &h,
            SignalCompression::SvbZd,
            &mut Vec::new(),
            &mut out,
        )
        .unwrap();
        let mut expect = hex("02 00 72 31 00 00 00 00 00 00 00 00 00 00 c0 40 \
             00 00 00 00 00 00 00 00 00 00 00 00 00 00 f0 3f 00 00 00 00 00 40 af 40");
        expect.extend(hex("07 00 00 00 00 00 00 00 02 00 00 00 00 02 03"));
        assert_eq!(out, expect);
        let mut ex = ExZdScratch::new();
        let back = decode_body(&out, &h, SignalCompression::SvbZd, &mut ex, 0).unwrap();
        assert_eq!(back, pinned_record());
    }

    fn all_types_header() -> Slow5Header {
        use AuxType as T;
        let names_types = [
            ("i8", T::I8),
            ("i16", T::I16),
            ("i32", T::I32),
            ("i64", T::I64),
            ("u8", T::U8),
            ("u16", T::U16),
            ("u32", T::U32),
            ("u64", T::U64),
            ("f32", T::F32),
            ("f64", T::F64),
            ("ch", T::Char),
            ("en", T::Enum(vec!["a".into(), "b".into()])),
            ("i8a", T::I8Array),
            ("i16a", T::I16Array),
            ("i32a", T::I32Array),
            ("i64a", T::I64Array),
            ("u8a", T::U8Array),
            ("u16a", T::U16Array),
            ("u32a", T::U32Array),
            ("u64a", T::U64Array),
            ("f32a", T::F32Array),
            ("f64a", T::F64Array),
            ("st", T::Str),
            ("ea", T::EnumArray(vec!["a".into(), "b".into()])),
        ];
        let mut h = Slow5Header::new(2);
        h.aux = names_types
            .into_iter()
            .map(|(n, ty)| AuxField { name: n.into(), ty })
            .collect();
        h
    }

    fn all_types_record(sentinels: bool) -> Slow5Record {
        use AuxValue as V;
        let aux = if sentinels {
            vec![
                V::I8(i8::MAX),
                V::I16(i16::MAX),
                V::I32(i32::MAX),
                V::I64(i64::MAX),
                V::U8(u8::MAX),
                V::U16(u16::MAX),
                V::U32(u32::MAX),
                V::U64(u64::MAX),
                V::F32(f32::NAN),
                V::F64(f64::NAN),
                V::Char(0),
                V::Enum(255),
                V::I8Array(vec![]),
                V::I16Array(vec![]),
                V::I32Array(vec![]),
                V::I64Array(vec![]),
                V::U8Array(vec![]),
                V::U16Array(vec![]),
                V::U32Array(vec![]),
                V::U64Array(vec![]),
                V::F32Array(vec![]),
                V::F64Array(vec![]),
                V::Str(vec![]),
                V::EnumArray(vec![]),
            ]
        } else {
            vec![
                V::I8(-5),
                V::I16(-300),
                V::I32(-70_000),
                V::I64(-5_000_000_000),
                V::U8(7),
                V::U16(65_000),
                V::U32(4_000_000_000),
                V::U64(1 << 60),
                V::F32(-1.5),
                V::F64(std::f64::consts::PI),
                V::Char(b'x'),
                V::Enum(1),
                V::I8Array(vec![-1, 0, 1]),
                V::I16Array(vec![-300, 300]),
                V::I32Array(vec![i32::MIN, i32::MAX]),
                V::I64Array(vec![i64::MIN]),
                V::U8Array(vec![1, 2, 3, 4]),
                V::U16Array(vec![9, 65535]),
                V::U32Array(vec![0, u32::MAX]),
                V::U64Array(vec![u64::MAX]),
                V::F32Array(vec![0.25, -0.5]),
                V::F64Array(vec![1e300, -1e-300]),
                V::Str(b"hello world".to_vec()),
                V::EnumArray(vec![0, 1, 1, 0]),
            ]
        };
        Slow5Record {
            read_id: "0aaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee".into(),
            read_group: 1,
            digitisation: 2048.0,
            offset: -3.5,
            range: 748.5,
            sampling_rate: 5000.0,
            signal: vec![i16::MIN, -1, 0, 1, i16::MAX],
            aux,
        }
    }

    fn assert_same(a: &Slow5Record, b: &Slow5Record) {
        // NaN != NaN, so compare through the encoded form.
        let h = all_types_header();
        let enc = |r: &Slow5Record| {
            let mut o = Vec::new();
            encode_body(r, &h, SignalCompression::None, &mut Vec::new(), &mut o).unwrap();
            o
        };
        assert_eq!(enc(a), enc(b));
    }

    #[test]
    fn round_trip_every_aux_type() {
        let h = all_types_header();
        for sc in [
            SignalCompression::None,
            SignalCompression::SvbZd,
            SignalCompression::ExZd,
        ] {
            for sentinels in [false, true] {
                let r = all_types_record(sentinels);
                let mut body = Vec::new();
                encode_body(&r, &h, sc, &mut Vec::new(), &mut body).unwrap();
                let mut ex = ExZdScratch::new();
                let back = decode_body(&body, &h, sc, &mut ex, 0).unwrap();
                assert_same(&r, &back);
                if !sentinels {
                    assert_eq!(r, back);
                }
            }
        }
    }

    #[test]
    fn rejects_trailing_and_truncated_bodies() {
        let h = Slow5Header::new(1);
        let mut body = hex(NONE_NONE_BODY);
        let mut ex = ExZdScratch::new();
        let mut extra = body.clone();
        extra.push(0);
        assert!(decode_body(&extra, &h, SignalCompression::None, &mut ex, 9).is_err());
        body.pop();
        let err = decode_body(&body, &h, SignalCompression::None, &mut ex, 9).unwrap_err();
        assert!(matches!(
            &err,
            Error::Record { offset: 9, read_id: Some(id), .. } if id == "r1"
        ));
    }

    #[test]
    fn read_group_out_of_range() {
        let h = Slow5Header::new(1);
        let mut body = hex(NONE_NONE_BODY);
        body[4] = 1; // read_group = 1 with one group
        let mut ex = ExZdScratch::new();
        let err = decode_body(&body, &h, SignalCompression::None, &mut ex, 0).unwrap_err();
        assert!(err.to_string().contains("read group"), "{err}");
        let mut r = pinned_record();
        r.read_group = 1;
        let mut out = Vec::new();
        assert!(encode_body(&r, &h, SignalCompression::None, &mut Vec::new(), &mut out).is_err());
    }

    #[test]
    fn absurd_counts_do_not_allocate() {
        let mut h = Slow5Header::new(1);
        h.aux = vec![AuxField {
            name: "a".into(),
            ty: AuxType::F64Array,
        }];
        let mut r = pinned_record();
        r.aux = vec![AuxValue::F64Array(vec![])];
        let mut body = Vec::new();
        encode_body(&r, &h, SignalCompression::None, &mut Vec::new(), &mut body).unwrap();
        let n = body.len();
        body[n - 8..].copy_from_slice(&u64::MAX.to_le_bytes());
        let mut ex = ExZdScratch::new();
        assert!(decode_body(&body, &h, SignalCompression::None, &mut ex, 0).is_err());
    }

    #[test]
    fn aux_type_mismatch_and_count_mismatch_refused() {
        let mut h = Slow5Header::new(1);
        h.aux = vec![AuxField {
            name: "a".into(),
            ty: AuxType::U8,
        }];
        let mut r = pinned_record();
        let mut out = Vec::new();
        assert!(encode_body(&r, &h, SignalCompression::None, &mut Vec::new(), &mut out).is_err());
        r.aux = vec![AuxValue::I8(1)];
        assert!(encode_body(&r, &h, SignalCompression::None, &mut Vec::new(), &mut out).is_err());
    }

    #[test]
    fn empty_signal_ex_zd_refused_svb_ok() {
        let h = Slow5Header::new(1);
        let mut r = pinned_record();
        r.signal.clear();
        let mut out = Vec::new();
        assert!(encode_body(&r, &h, SignalCompression::ExZd, &mut Vec::new(), &mut out).is_err());
        out.clear();
        encode_body(&r, &h, SignalCompression::SvbZd, &mut Vec::new(), &mut out).unwrap();
        let mut ex = ExZdScratch::new();
        let back = decode_body(&out, &h, SignalCompression::SvbZd, &mut ex, 0).unwrap();
        assert!(back.signal.is_empty());
    }
}
