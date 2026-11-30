//! ASCII SLOW5 (`.slow5`), pinned to slow5lib `slow5.c:2647-2809,3824-3927`.
//!
//! A text file: `#slow5_version`, `#num_read_groups`, the shared header text
//! (see [`Slow5Header::to_text`]), then one tab-separated line per read:
//! `read_id read_group digitisation offset range sampling_rate len_raw_signal
//! signal[,..] aux...`.
//!
//! **Floats.** slow5tools writes doubles as `%f` with trailing zeros stripped,
//! which keeps six decimals and is lossy; slow5lib then parses only
//! `[0-9.-]`. Our writer uses Rust's shortest round-trip form, which is
//! lossless, never an exponent, and so readable by slow5lib. NaN is written as
//! `.` (a NaN inside an array as `nan`), and an infinity is an error. Our
//! reader is lenient: `str::parse`, with `.` meaning missing.
//!
//! **Missing values.** A sentinel (`INT*_MAX`, NaN, `0` for `char`, `255` for
//! enums) and an empty array or string are written as `.`, and `.` reads back
//! as the sentinel or empty. A value that would itself be ambiguous (a `char`
//! or string equal to `.`, or containing TAB/LF/CR) is refused on write.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use escapepod_pod5::AtomicFile;

use crate::blow5::WriterOpts;
use crate::error::{Error, Result};
use crate::header::{AuxType, Slow5Header, Version};
use crate::idx::{IdxEntry, idx_path, write_idx};
use crate::record::{AuxValue, Slow5Record};

const IO_BUF: usize = 8 << 20;
const NAMES_LINE_START: &[u8] = b"#read_id\t";

/// One record line as it sits in the file: its bytes without the LF, and the
/// byte offset of the line start.
#[derive(Debug, Clone)]
pub struct RawLine {
    pub offset: u64,
    pub bytes: Vec<u8>,
}

/// Sequential ASCII SLOW5 reader.
pub struct AsciiReader {
    path: PathBuf,
    header: Slow5Header,
    file: BufReader<File>,
    pos: u64,
}

/// Read one LF-terminated header line (LF stripped), advancing `pos`.
fn header_line(
    file: &mut BufReader<File>,
    path: &Path,
    pos: &mut u64,
    line: &mut Vec<u8>,
) -> Result<()> {
    line.clear();
    let n = file.read_until(b'\n', line).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if n == 0 || line.last() != Some(&b'\n') {
        return Err(Error::Truncated {
            path: path.to_path_buf(),
            detail: "the header is cut short".into(),
        });
    }
    *pos += n as u64;
    line.pop();
    Ok(())
}

impl AsciiReader {
    /// Open a file and parse the header.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let f = File::open(&path).map_err(|source| Error::Io {
            path: path.clone(),
            source,
        })?;
        let mut file = BufReader::with_capacity(IO_BUF, f);
        let mut pos = 0u64;
        let mut line = Vec::new();
        let bad = |detail: String| Error::Header {
            path: path.clone(),
            detail,
        };

        header_line(&mut file, &path, &mut pos, &mut line)?;
        let Some(version_field) = line.strip_prefix(b"#slow5_version\t") else {
            return Err(bad("missing #slow5_version line".into()));
        };
        let version = parse_version(version_field).ok_or_else(|| {
            bad(format!(
                "bad version {:?}",
                String::from_utf8_lossy(version_field)
            ))
        })?;
        if version > Version::MAX_READ {
            return Err(Error::UnsupportedVersion {
                path,
                found: version,
            });
        }
        header_line(&mut file, &path, &mut pos, &mut line)?;
        let num_rg: u32 = line
            .strip_prefix(b"#num_read_groups\t")
            .and_then(|v| std::str::from_utf8(v).ok())
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| bad("missing or bad #num_read_groups line".into()))?;

        let mut text = Vec::new();
        loop {
            header_line(&mut file, &path, &mut pos, &mut line)?;
            text.extend_from_slice(&line);
            text.push(b'\n');
            if line.starts_with(NAMES_LINE_START) {
                break;
            }
        }
        let text =
            String::from_utf8(text).map_err(|_| bad("header text is not valid UTF-8".into()))?;
        let header = Slow5Header::parse_text(&text, version, num_rg, &path)?;
        Ok(Self {
            path,
            header,
            file,
            pos,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &Slow5Header {
        &self.header
    }

    /// Read up to `max` record lines (always at least one when any remain).
    /// Returns an empty vector at end of file. A last line without its LF is
    /// [`Error::Truncated`]; a blank line is a record error.
    pub fn next_lines(&mut self, max: usize) -> Result<Vec<RawLine>> {
        let mut out = Vec::new();
        while out.len() < max.max(1) {
            let mut bytes = Vec::new();
            let n = self
                .file
                .read_until(b'\n', &mut bytes)
                .map_err(|source| Error::Io {
                    path: self.path.clone(),
                    source,
                })?;
            if n == 0 {
                break;
            }
            if bytes.last() != Some(&b'\n') {
                return Err(Error::Truncated {
                    path: self.path.clone(),
                    detail: format!(
                        "the last line (byte {}) does not end in a newline",
                        self.pos
                    ),
                });
            }
            bytes.pop();
            if bytes.is_empty() {
                return Err(Error::Record {
                    path: self.path.clone(),
                    offset: self.pos,
                    read_id: None,
                    detail: "blank line".into(),
                });
            }
            out.push(RawLine {
                offset: self.pos,
                bytes,
            });
            self.pos += n as u64;
        }
        Ok(out)
    }
}

fn parse_version(b: &[u8]) -> Option<Version> {
    let s = std::str::from_utf8(b).ok()?;
    let mut it = s.split('.').map(|p| p.parse::<u8>().ok());
    let v = Version::new(it.next()??, it.next()??, it.next()??);
    it.next().is_none().then_some(v)
}

/// Parse one record line. Errors carry an empty path; fill it with
/// [`Error::with_path`].
pub fn parse_record_line(line: &RawLine, h: &Slow5Header) -> Result<Slow5Record> {
    let mut read_id = None;
    parse_inner(&line.bytes, h, &mut read_id).map_err(|detail| Error::Record {
        path: PathBuf::new(),
        offset: line.offset,
        read_id,
        detail,
    })
}

fn utf8(b: &[u8]) -> std::result::Result<&str, String> {
    std::str::from_utf8(b).map_err(|_| "field is not valid UTF-8".to_string())
}

fn num<T: std::str::FromStr>(b: &[u8], what: &str) -> std::result::Result<T, String> {
    utf8(b)?
        .parse()
        .map_err(|_| format!("bad {what} {:?}", String::from_utf8_lossy(b)))
}

/// Append `v` in decimal, as `Display` would.
#[cfg(test)]
fn push_i16(out: &mut Vec<u8>, v: i16) {
    let mut buf = [0u8; 7];
    let n = put_i16(&mut buf, 0, v);
    out.extend_from_slice(&buf[..n]);
}

/// `"00".."99"`, two bytes per entry.
const DIGIT_PAIRS: [u8; 200] = {
    let mut t = [0u8; 200];
    let mut i = 0;
    while i < 100 {
        t[2 * i] = b'0' + (i / 10) as u8;
        t[2 * i + 1] = b'0' + (i % 10) as u8;
        i += 1;
    }
    t
};

/// Write `v` in decimal at `buf[p..]` (at most 6 bytes) and return the new end.
#[inline(always)]
fn put_i16(buf: &mut [u8], mut p: usize, v: i16) -> usize {
    if v < 0 {
        buf[p] = b'-';
        p += 1;
    }
    let u = u32::from(v.unsigned_abs());
    let n = match u {
        0..=9 => 1,
        10..=99 => 2,
        100..=999 => 3,
        1000..=9999 => 4,
        _ => 5,
    };
    let end = p + n;
    let (mut u, mut i) = (u, end);
    while u >= 100 {
        let r = (u % 100) as usize;
        u /= 100;
        i -= 2;
        buf[i..i + 2].copy_from_slice(&DIGIT_PAIRS[2 * r..2 * r + 2]);
    }
    if u >= 10 {
        i -= 2;
        buf[i..i + 2].copy_from_slice(&DIGIT_PAIRS[2 * u as usize..2 * u as usize + 2]);
    } else {
        buf[i - 1] = b'0' + u as u8;
    }
    end
}

/// Append the signal as comma-separated decimals, as `Display` would write
/// each sample. Samples are formatted into a stack block and appended a block
/// at a time.
fn push_signal(out: &mut Vec<u8>, signal: &[i16]) {
    const BLOCK: usize = 256;
    let mut buf = [0u8; BLOCK * 7];
    out.reserve(signal.len() * 7);
    for (bi, block) in signal.chunks(BLOCK).enumerate() {
        let mut p = 0;
        for (i, &s) in block.iter().enumerate() {
            if bi > 0 || i > 0 {
                buf[p] = b',';
                p += 1;
            }
            p = put_i16(&mut buf, p, s);
        }
        out.extend_from_slice(&buf[..p]);
    }
}

/// Parse a comma-separated signal field (non-empty) into `out`, one pass.
/// Each token is exactly what [`parse_i16`] accepts.
fn parse_signal(field: &[u8], out: &mut Vec<i16>) -> std::result::Result<(), String> {
    let bad = |start: usize| {
        let end = memchr::memchr(b',', &field[start..]).map_or(field.len(), |e| start + e);
        // The same message `num` gives for this token.
        let tok = &field[start..end];
        num::<i16>(tok, "signal sample")
            .err()
            .unwrap_or_else(|| format!("bad signal sample {:?}", String::from_utf8_lossy(tok)))
    };
    let mut i = 0;
    loop {
        let start = i;
        let neg = match field.get(i) {
            Some(b'-') => {
                i += 1;
                true
            }
            Some(b'+') => {
                i += 1;
                false
            }
            _ => false,
        };
        let digits = i;
        let mut acc: u32 = 0;
        while let Some(&c) = field.get(i) {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            acc = acc * 10 + u32::from(d);
            if acc > 32768 {
                return Err(bad(start));
            }
            i += 1;
        }
        if i == digits || (!neg && acc > 32767) {
            return Err(bad(start));
        }
        out.push(if neg {
            (-(acc as i32)) as i16
        } else {
            acc as i16
        });
        match field.get(i) {
            None => return Ok(()),
            Some(b',') => i += 1,
            Some(_) => return Err(bad(start)),
        }
    }
}

fn parse_f64(b: &[u8], what: &str) -> std::result::Result<f64, String> {
    if b == b"." {
        Ok(f64::NAN)
    } else {
        num(b, what)
    }
}

fn parse_inner(
    line: &[u8],
    h: &Slow5Header,
    read_id_out: &mut Option<String>,
) -> std::result::Result<Slow5Record, String> {
    let mut fields: Vec<&[u8]> = Vec::with_capacity(8 + h.aux.len());
    let mut start = 0;
    for tab in memchr::memchr_iter(b'\t', line) {
        fields.push(&line[start..tab]);
        start = tab + 1;
    }
    fields.push(&line[start..]);
    let want = 8 + h.aux.len();
    if fields.len() != want {
        return Err(format!("{} fields, expected {want}", fields.len()));
    }
    let read_id = utf8(fields[0])?.to_string();
    if read_id.is_empty() {
        return Err("empty read id".into());
    }
    *read_id_out = Some(read_id.clone());
    let read_group: u32 = num(fields[1], "read group")?;
    if read_group as usize >= h.read_groups.len() {
        return Err(format!(
            "read group {read_group} out of range (file has {})",
            h.read_groups.len()
        ));
    }
    let digitisation = parse_f64(fields[2], "digitisation")?;
    let offset = parse_f64(fields[3], "offset")?;
    let range = parse_f64(fields[4], "range")?;
    let sampling_rate = parse_f64(fields[5], "sampling rate")?;
    let len: u64 = num(fields[6], "signal length")?;
    let mut signal = Vec::new();
    if !fields[7].is_empty() {
        // Every sample takes at least one digit and a comma, so the field
        // bounds the reservation whatever `len` claims.
        signal.reserve((len as usize).min(fields[7].len() / 2 + 1));
        parse_signal(fields[7], &mut signal)?;
    }
    if signal.len() as u64 != len {
        return Err(format!(
            "len_raw_signal is {len} but the line holds {} samples",
            signal.len()
        ));
    }
    let mut aux = Vec::with_capacity(h.aux.len());
    for (f, v) in h.aux.iter().zip(&fields[8..]) {
        aux.push(parse_aux(&f.ty, v).map_err(|e| format!("field {:?}: {e}", f.name))?);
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

fn parse_aux(ty: &AuxType, b: &[u8]) -> std::result::Result<AuxValue, String> {
    let missing = b == b".";
    macro_rules! int {
        ($t:ty, $v:ident) => {
            AuxValue::$v(if missing {
                <$t>::MAX
            } else {
                num::<$t>(b, "integer")?
            })
        };
    }
    macro_rules! arr {
        ($t:ty, $v:ident) => {
            AuxValue::$v(if missing {
                Vec::new()
            } else {
                b.split(|&c| c == b',')
                    .map(|s| num::<$t>(s, "array element"))
                    .collect::<std::result::Result<Vec<$t>, String>>()?
            })
        };
    }
    macro_rules! farr {
        ($t:ty, $v:ident) => {
            AuxValue::$v(if missing {
                Vec::new()
            } else {
                b.split(|&c| c == b',')
                    .map(|s| {
                        if s == b"." {
                            Ok(<$t>::NAN)
                        } else {
                            num::<$t>(s, "array element")
                        }
                    })
                    .collect::<std::result::Result<Vec<$t>, String>>()?
            })
        };
    }
    Ok(match ty {
        AuxType::I8 => int!(i8, I8),
        AuxType::I16 => int!(i16, I16),
        AuxType::I32 => int!(i32, I32),
        AuxType::I64 => int!(i64, I64),
        AuxType::U8 => int!(u8, U8),
        AuxType::U16 => int!(u16, U16),
        AuxType::U32 => int!(u32, U32),
        AuxType::U64 => int!(u64, U64),
        AuxType::F32 => AuxValue::F32(if missing { f32::NAN } else { num(b, "float")? }),
        AuxType::F64 => AuxValue::F64(parse_f64(b, "double")?),
        AuxType::Char => AuxValue::Char(if missing {
            0
        } else if b.len() == 1 {
            b[0]
        } else {
            return Err(format!(
                "char field {:?} is not one byte",
                String::from_utf8_lossy(b)
            ));
        }),
        AuxType::Enum(_) => AuxValue::Enum(if missing { 255 } else { num(b, "enum index")? }),
        AuxType::I8Array => arr!(i8, I8Array),
        AuxType::I16Array => arr!(i16, I16Array),
        AuxType::I32Array => arr!(i32, I32Array),
        AuxType::I64Array => arr!(i64, I64Array),
        AuxType::U8Array => arr!(u8, U8Array),
        AuxType::U16Array => arr!(u16, U16Array),
        AuxType::U32Array => arr!(u32, U32Array),
        AuxType::U64Array => arr!(u64, U64Array),
        AuxType::F32Array => farr!(f32, F32Array),
        AuxType::F64Array => farr!(f64, F64Array),
        AuxType::Str => AuxValue::Str(if missing { Vec::new() } else { b.to_vec() }),
        AuxType::EnumArray(_) => arr!(u8, EnumArray),
    })
}

fn invalid(r: &Slow5Record, detail: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("read {}: {detail}", r.read_id))
}

/// Append one record line, LF included, to `out`. On error `out` is restored
/// to its length on entry.
pub fn format_record_line(r: &Slow5Record, h: &Slow5Header, out: &mut Vec<u8>) -> Result<()> {
    let start = out.len();
    let res = format_inner(r, h, out);
    if res.is_err() {
        out.truncate(start);
    }
    res
}

fn put_f64(r: &Slow5Record, out: &mut Vec<u8>, v: f64, what: &str) -> Result<()> {
    if v.is_nan() {
        out.push(b'.');
    } else if v.is_infinite() {
        return Err(invalid(r, format!("{what} is infinite")));
    } else {
        write!(out, "{v}").expect("write to Vec");
    }
    Ok(())
}

fn format_inner(r: &Slow5Record, h: &Slow5Header, out: &mut Vec<u8>) -> Result<()> {
    if r.read_id.is_empty() || r.read_id.contains(['\t', '\n', '\r']) {
        return Err(invalid(r, "read id is empty or contains TAB/LF/CR"));
    }
    if r.read_group as usize >= h.read_groups.len() {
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
                "{} auxiliary values for {} fields",
                r.aux.len(),
                h.aux.len()
            ),
        ));
    }
    out.extend_from_slice(r.read_id.as_bytes());
    write!(out, "\t{}", r.read_group).expect("write to Vec");
    for (v, what) in [
        (r.digitisation, "digitisation"),
        (r.offset, "offset"),
        (r.range, "range"),
        (r.sampling_rate, "sampling rate"),
    ] {
        out.push(b'\t');
        put_f64(r, out, v, what)?;
    }
    write!(out, "\t{}\t", r.signal.len()).expect("write to Vec");
    push_signal(out, &r.signal);
    for (f, v) in h.aux.iter().zip(&r.aux) {
        out.push(b'\t');
        format_aux(r, &f.name, &f.ty, v, out)?;
    }
    out.push(b'\n');
    Ok(())
}

fn format_aux(
    r: &Slow5Record,
    name: &str,
    ty: &AuxType,
    v: &AuxValue,
    out: &mut Vec<u8>,
) -> Result<()> {
    macro_rules! int {
        ($x:expr, $t:ty) => {
            if *$x == <$t>::MAX {
                out.push(b'.');
            } else {
                write!(out, "{}", $x).expect("write to Vec");
            }
        };
    }
    macro_rules! arr {
        ($xs:expr) => {
            if $xs.is_empty() {
                out.push(b'.');
            }
            for (i, x) in $xs.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write!(out, "{x}").expect("write to Vec");
            }
        };
    }
    macro_rules! farr {
        ($xs:expr) => {
            if $xs.is_empty() {
                out.push(b'.');
            }
            for (i, x) in $xs.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                if x.is_infinite() {
                    return Err(invalid(r, format!("field {name:?} holds an infinity")));
                }
                if x.is_nan() {
                    out.extend_from_slice(b"nan");
                } else {
                    write!(out, "{x}").expect("write to Vec");
                }
            }
        };
    }
    match (ty, v) {
        (AuxType::I8, AuxValue::I8(x)) => int!(x, i8),
        (AuxType::I16, AuxValue::I16(x)) => int!(x, i16),
        (AuxType::I32, AuxValue::I32(x)) => int!(x, i32),
        (AuxType::I64, AuxValue::I64(x)) => int!(x, i64),
        (AuxType::U8, AuxValue::U8(x)) => int!(x, u8),
        (AuxType::U16, AuxValue::U16(x)) => int!(x, u16),
        (AuxType::U32, AuxValue::U32(x)) => int!(x, u32),
        (AuxType::U64, AuxValue::U64(x)) => int!(x, u64),
        (AuxType::F32, AuxValue::F32(x)) => {
            if x.is_infinite() {
                return Err(invalid(r, format!("field {name:?} is infinite")));
            }
            if x.is_nan() {
                out.push(b'.');
            } else {
                write!(out, "{x}").expect("write to Vec");
            }
        }
        (AuxType::F64, AuxValue::F64(x)) => put_f64(r, out, *x, name)?,
        (AuxType::Char, AuxValue::Char(c)) => match *c {
            0 => out.push(b'.'),
            b'\t' | b'\n' | b'\r' | b'.' => {
                return Err(invalid(
                    r,
                    format!("char field {name:?} ({c}) cannot be written in ASCII"),
                ));
            }
            c => out.push(c),
        },
        (AuxType::Enum(_), AuxValue::Enum(x)) => int!(x, u8),
        (AuxType::I8Array, AuxValue::I8Array(x)) => {
            arr!(x);
        }
        (AuxType::I16Array, AuxValue::I16Array(x)) => {
            arr!(x);
        }
        (AuxType::I32Array, AuxValue::I32Array(x)) => {
            arr!(x);
        }
        (AuxType::I64Array, AuxValue::I64Array(x)) => {
            arr!(x);
        }
        (AuxType::U8Array, AuxValue::U8Array(x)) => {
            arr!(x);
        }
        (AuxType::U16Array, AuxValue::U16Array(x)) => {
            arr!(x);
        }
        (AuxType::U32Array, AuxValue::U32Array(x)) => {
            arr!(x);
        }
        (AuxType::U64Array, AuxValue::U64Array(x)) => {
            arr!(x);
        }
        (AuxType::EnumArray(_), AuxValue::EnumArray(x)) => {
            arr!(x);
        }
        (AuxType::F32Array, AuxValue::F32Array(x)) => {
            farr!(x);
        }
        (AuxType::F64Array, AuxValue::F64Array(x)) => {
            farr!(x);
        }
        (AuxType::Str, AuxValue::Str(s)) => {
            if s.is_empty() {
                out.push(b'.');
            } else if s == b"." || s.iter().any(|c| matches!(c, b'\t' | b'\n' | b'\r')) {
                return Err(invalid(
                    r,
                    format!("string field {name:?} cannot be written in ASCII"),
                ));
            } else {
                out.extend_from_slice(s);
            }
        }
        _ => {
            return Err(invalid(
                r,
                format!(
                    "field {name:?} holds {v:?}, which does not match its type {}",
                    ty.type_str()
                ),
            ));
        }
    }
    Ok(())
}

/// ASCII SLOW5 writer. The file appears at its destination only on
/// [`finish`](AsciiWriter::finish); dropping the writer discards the staging
/// file. The version written is always 0.2.0.
pub struct AsciiWriter {
    dest: PathBuf,
    atomic: AtomicFile,
    out: BufWriter<File>,
    pos: u64,
    opts: WriterOpts,
    entries: Option<Vec<IdxEntry>>,
    seen: HashSet<String>,
}

impl AsciiWriter {
    pub fn create(path: impl AsRef<Path>, header: &Slow5Header, opts: WriterOpts) -> Result<Self> {
        let dest = path.as_ref().to_path_buf();
        if header.read_groups.is_empty() {
            return Err(Error::Invalid(
                "a SLOW5 file needs at least one read group".into(),
            ));
        }
        let text = format!(
            "#slow5_version\t{}\n#num_read_groups\t{}\n{}",
            Version::WRITE,
            header.read_groups.len(),
            header.to_text()?
        );
        let atomic = AtomicFile::with_durability(&dest, opts.durability)?;
        let mut out = BufWriter::with_capacity(1 << 20, atomic.reopen()?);
        out.write_all(text.as_bytes()).map_err(|source| Error::Io {
            path: dest.clone(),
            source,
        })?;
        Ok(Self {
            pos: text.len() as u64,
            entries: opts.index.then(Vec::new),
            dest,
            atomic,
            out,
            opts,
            seen: HashSet::new(),
        })
    }

    /// Append one line as produced by [`format_record_line`] (LF included).
    pub fn write_line(&mut self, read_id: &str, bytes: &[u8]) -> Result<()> {
        if let Some(entries) = &mut self.entries {
            if !self.seen.insert(read_id.to_string()) {
                return Err(Error::Invalid(format!(
                    "{}: duplicate read id {read_id} cannot be indexed",
                    self.dest.display()
                )));
            }
            entries.push(IdxEntry {
                read_id: read_id.to_string(),
                offset: self.pos,
                size: bytes.len() as u64,
            });
        }
        self.out.write_all(bytes).map_err(|source| Error::Io {
            path: self.dest.clone(),
            source,
        })?;
        self.pos += bytes.len() as u64;
        Ok(())
    }

    /// Flush, move the file into place, then write the `.idx` if requested.
    pub fn finish(mut self) -> Result<()> {
        self.out.flush().map_err(|source| Error::Io {
            path: self.dest.clone(),
            source,
        })?;
        drop(self.out);
        self.atomic.commit()?;
        if let Some(entries) = &self.entries {
            write_idx(
                &idx_path(&self.dest),
                Version::WRITE,
                entries,
                self.opts.durability,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::AuxField;
    use std::collections::BTreeMap;

    fn all_types_header() -> Slow5Header {
        let labels: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
        let tys = [
            ("i8", AuxType::I8),
            ("i16", AuxType::I16),
            ("i32", AuxType::I32),
            ("i64", AuxType::I64),
            ("u8", AuxType::U8),
            ("u16", AuxType::U16),
            ("u32", AuxType::U32),
            ("u64", AuxType::U64),
            ("f32", AuxType::F32),
            ("f64", AuxType::F64),
            ("ch", AuxType::Char),
            ("en", AuxType::Enum(labels.clone())),
            ("i8a", AuxType::I8Array),
            ("i16a", AuxType::I16Array),
            ("i32a", AuxType::I32Array),
            ("i64a", AuxType::I64Array),
            ("u8a", AuxType::U8Array),
            ("u16a", AuxType::U16Array),
            ("u32a", AuxType::U32Array),
            ("u64a", AuxType::U64Array),
            ("f32a", AuxType::F32Array),
            ("f64a", AuxType::F64Array),
            ("st", AuxType::Str),
            ("ena", AuxType::EnumArray(labels)),
        ];
        let mut h = Slow5Header::new(2);
        h.read_groups[0].insert("run".into(), "r0".into());
        h.read_groups[1].insert("run".into(), "r1".into());
        h.read_groups[0].insert("other".into(), "y".into());
        h.read_groups[1].insert("other".into(), "x".into());
        h.aux = tys
            .into_iter()
            .map(|(n, ty)| AuxField { name: n.into(), ty })
            .collect();
        h
    }

    fn rec(id: &str, rg: u32, aux: Vec<AuxValue>) -> Slow5Record {
        Slow5Record {
            read_id: id.into(),
            read_group: rg,
            digitisation: 2048.0,
            offset: -3.125,
            range: 1479.123456789012,
            sampling_rate: 4000.0,
            signal: vec![1, -1, i16::MIN, i16::MAX, 0],
            aux,
        }
    }

    fn full_aux() -> Vec<AuxValue> {
        vec![
            AuxValue::I8(-5),
            AuxValue::I16(-300),
            AuxValue::I32(-70000),
            AuxValue::I64(-5_000_000_000),
            AuxValue::U8(200),
            AuxValue::U16(60000),
            AuxValue::U32(4_000_000_000),
            AuxValue::U64(18_000_000_000_000_000_000),
            AuxValue::F32(0.1),
            AuxValue::F64(-1.0e-10),
            AuxValue::Char(b'x'),
            AuxValue::Enum(2),
            AuxValue::I8Array(vec![-1, 0, 1]),
            AuxValue::I16Array(vec![-1, 0, 1]),
            AuxValue::I32Array(vec![-1, 0, 1]),
            AuxValue::I64Array(vec![-1, 0, 1]),
            AuxValue::U8Array(vec![0, 1, 254]),
            AuxValue::U16Array(vec![0, 1, 2]),
            AuxValue::U32Array(vec![0, 1, 2]),
            AuxValue::U64Array(vec![0, 1, 2]),
            AuxValue::F32Array(vec![0.5, f32::NAN, -2.25]),
            AuxValue::F64Array(vec![1e300, f64::NAN, 0.1]),
            AuxValue::Str(b"hello world".to_vec()),
            AuxValue::EnumArray(vec![0, 1, 2, 255]),
        ]
    }

    fn missing_aux() -> Vec<AuxValue> {
        vec![
            AuxValue::I8(i8::MAX),
            AuxValue::I16(i16::MAX),
            AuxValue::I32(i32::MAX),
            AuxValue::I64(i64::MAX),
            AuxValue::U8(u8::MAX),
            AuxValue::U16(u16::MAX),
            AuxValue::U32(u32::MAX),
            AuxValue::U64(u64::MAX),
            AuxValue::F32(f32::NAN),
            AuxValue::F64(f64::NAN),
            AuxValue::Char(0),
            AuxValue::Enum(255),
            AuxValue::I8Array(vec![]),
            AuxValue::I16Array(vec![]),
            AuxValue::I32Array(vec![]),
            AuxValue::I64Array(vec![]),
            AuxValue::U8Array(vec![]),
            AuxValue::U16Array(vec![]),
            AuxValue::U32Array(vec![]),
            AuxValue::U64Array(vec![]),
            AuxValue::F32Array(vec![]),
            AuxValue::F64Array(vec![]),
            AuxValue::Str(vec![]),
            AuxValue::EnumArray(vec![]),
        ]
    }

    /// Equality that treats NaN as equal to NaN and compares floats bitwise.
    fn same(a: &Slow5Record, b: &Slow5Record) {
        fn v(x: &AuxValue) -> String {
            // `{:?}` prints NaN as "NaN" and shortest round-trip floats, so it
            // is bit-faithful for finite values.
            format!("{x:?}")
        }
        assert_eq!(a.read_id, b.read_id);
        assert_eq!(a.read_group, b.read_group);
        for (x, y) in [
            (a.digitisation, b.digitisation),
            (a.offset, b.offset),
            (a.range, b.range),
            (a.sampling_rate, b.sampling_rate),
        ] {
            assert!(x == y && x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan());
        }
        assert_eq!(a.signal, b.signal);
        assert_eq!(
            a.aux.iter().map(v).collect::<Vec<_>>(),
            b.aux.iter().map(v).collect::<Vec<_>>()
        );
    }

    fn line_of(r: &Slow5Record, h: &Slow5Header) -> String {
        let mut out = Vec::new();
        format_record_line(r, h, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    fn parse(line: &str, h: &Slow5Header) -> Result<Slow5Record> {
        let raw = RawLine {
            offset: 0,
            bytes: line.trim_end_matches('\n').as_bytes().to_vec(),
        };
        parse_record_line(&raw, h)
    }

    #[test]
    fn roundtrip() {
        let h = all_types_header();
        for r in [rec("r1", 0, full_aux()), rec("r2", 1, missing_aux())] {
            let line = line_of(&r, &h);
            assert!(line.ends_with('\n'));
            same(&r, &parse(&line, &h).unwrap());
        }
        // Whole file, through the writer and reader, with an index.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.slow5");
        let opts = WriterOpts {
            index: true,
            ..Default::default()
        };
        let mut w = AsciiWriter::create(&path, &h, opts).unwrap();
        let recs = [rec("r1", 0, full_aux()), rec("r2", 1, missing_aux())];
        for r in &recs {
            w.write_line(&r.read_id, line_of(r, &h).as_bytes()).unwrap();
        }
        w.finish().unwrap();
        let mut rd = AsciiReader::open(&path).unwrap();
        assert_eq!(rd.header().read_groups, h.read_groups);
        assert_eq!(rd.header().aux, h.aux);
        let lines = rd.next_lines(10).unwrap();
        assert_eq!(lines.len(), 2);
        assert!(rd.next_lines(10).unwrap().is_empty());
        for (l, r) in lines.iter().zip(&recs) {
            same(r, &parse_record_line(l, rd.header()).unwrap());
        }
        let (_, entries) = crate::idx::read_idx(&idx_path(&path)).unwrap();
        let data = std::fs::read(&path).unwrap();
        for (e, l) in entries.iter().zip(&lines) {
            assert_eq!(e.offset, l.offset);
            assert_eq!(e.size, l.bytes.len() as u64 + 1);
            assert_eq!(
                data[e.offset as usize..][..e.size as usize - 1],
                l.bytes[..]
            );
        }
    }

    #[test]
    fn header_text_layout() {
        let mut h = Slow5Header::new(2);
        h.read_groups[0].insert("b".into(), "1".into());
        h.read_groups[0].insert("a".into(), "x y".into());
        h.read_groups[1].insert("a".into(), String::new());
        h.aux = vec![
            AuxField {
                name: "end_reason".into(),
                ty: AuxType::Enum(vec!["unknown".into(), "mux_change".into()]),
            },
            AuxField {
                name: "n".into(),
                ty: AuxType::U32,
            },
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.slow5");
        let w = AsciiWriter::create(&path, &h, WriterOpts::default()).unwrap();
        w.finish().unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "#slow5_version\t0.2.0\n#num_read_groups\t2\n@a\tx y\t.\n@b\t1\t.\n\
             #char*\tuint32_t\tdouble\tdouble\tdouble\tdouble\tuint64_t\tint16_t*\tenum{unknown,mux_change}\tuint32_t\n\
             #read_id\tread_group\tdigitisation\toffset\trange\tsampling_rate\tlen_raw_signal\traw_signal\tend_reason\tn\n"
        );
        let rd = AsciiReader::open(&path).unwrap();
        assert_eq!(rd.header().read_groups[1]["a"], "");
        assert_eq!(rd.header().aux, h.aux);
    }

    #[test]
    fn record_line_layout() {
        let h = Slow5Header::new(1);
        let r = rec("abc", 0, vec![]);
        assert_eq!(
            line_of(&r, &h),
            "abc\t0\t2048\t-3.125\t1479.123456789012\t4000\t5\t1,-1,-32768,32767,0\n"
        );
    }

    #[test]
    fn refuses_infinity() {
        let h = all_types_header();
        let mut r = rec("r", 0, full_aux());
        r.range = f64::INFINITY;
        let mut out = b"keep".to_vec();
        assert!(format_record_line(&r, &h, &mut out).is_err());
        assert_eq!(out, b"keep");
        let mut r = rec("r", 0, full_aux());
        r.aux[8] = AuxValue::F32(f32::NEG_INFINITY);
        assert!(format_record_line(&r, &h, &mut out).is_err());
        let mut r = rec("r", 0, full_aux());
        r.aux[21] = AuxValue::F64Array(vec![1.0, f64::INFINITY]);
        assert!(format_record_line(&r, &h, &mut out).is_err());
    }

    #[test]
    fn sentinel_is_dot() {
        let h = all_types_header();
        let line = line_of(&rec("r", 0, missing_aux()), &h);
        let fields: Vec<&str> = line.trim_end().split('\t').collect();
        assert_eq!(fields.len(), 8 + 24);
        assert!(fields[8..].iter().all(|f| *f == "."), "{fields:?}");
        let mut nan = rec("r", 0, missing_aux());
        nan.digitisation = f64::NAN;
        let line = line_of(&nan, &h);
        assert_eq!(line.split('\t').nth(2), Some("."));
        assert!(parse(&line, &h).unwrap().digitisation.is_nan());
    }

    #[test]
    fn empty_signal() {
        let h = Slow5Header::new(1);
        let mut r = rec("r", 0, vec![]);
        r.signal.clear();
        let line = line_of(&r, &h);
        assert!(line.ends_with("\t0\t\n"), "{line:?}");
        assert!(parse(&line, &h).unwrap().signal.is_empty());
    }

    #[test]
    fn truncated_last_line_is_error() {
        let h = Slow5Header::new(1);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.slow5");
        let mut w = AsciiWriter::create(&path, &h, WriterOpts::default()).unwrap();
        w.write_line("r", line_of(&rec("r", 0, vec![]), &h).as_bytes())
            .unwrap();
        w.finish().unwrap();
        let mut data = std::fs::read(&path).unwrap();
        data.pop();
        std::fs::write(&path, &data).unwrap();
        let mut rd = AsciiReader::open(&path).unwrap();
        let err = rd.next_lines(10).unwrap_err();
        assert!(matches!(err, Error::Truncated { .. }), "{err}");
        assert!(err.to_string().contains("t.slow5"));
    }

    #[test]
    fn reads_percent_f_doubles() {
        let h = Slow5Header::new(1);
        let r = parse("r\t0\t8192.000000\t-12.5\t1479.1\t4000\t2\t5,-6\n", &h).unwrap();
        assert_eq!(r.digitisation, 8192.0);
        assert_eq!(r.offset, -12.5);
        assert_eq!(r.range, 1479.1);
        assert_eq!(r.signal, vec![5, -6]);
    }

    /// The pre-optimisation parse: split on commas, `str::parse` each token.
    fn parse_signal_ref(field: &[u8]) -> std::result::Result<Vec<i16>, String> {
        field
            .split(|&c| c == b',')
            .map(|s| num::<i16>(s, "signal sample"))
            .collect()
    }

    #[test]
    fn parse_signal_matches_std() {
        let mut cases: Vec<Vec<u8>> = [
            "",
            "+",
            "-",
            "--1",
            "+-1",
            "-+1",
            "1-",
            " 1",
            "1 ",
            "0",
            "-0",
            "+0",
            "00",
            "-00",
            "007",
            "+007",
            "-0032768",
            "32767",
            "32768",
            "-32768",
            "-32769",
            "99999",
            "100000",
            "000000000000000000032767",
            "1e3",
            "1.0",
            "0x10",
            "\u{661}",
            "\u{0}",
            ",",
            "1,",
            ",1",
            "1,,2",
            "1,2",
            "-32768,32767,0",
            "1,x,3",
            "1,99999",
            "5,-6",
        ]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
        for v in i16::MIN..=i16::MAX {
            cases.push(v.to_string().into_bytes());
            cases.push(format!("+{v}").into_bytes());
        }
        for v in [32768i32, 40000, 65535, 65536, -32769, -40000, -65536] {
            cases.push(v.to_string().into_bytes());
        }
        // Every 1- and 2-byte string, and random strings over the characters
        // that matter, commas included.
        for a in 0..=255u8 {
            cases.push(vec![a]);
            for b in 0..=255u8 {
                cases.push(vec![a, b]);
            }
        }
        let alphabet = b"0123456789+-,,. x";
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..300_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let len = (s % 14) as usize;
            let mut t = s;
            cases.push(
                (0..len)
                    .map(|_| {
                        t = t.rotate_left(5) ^ 0x5bd1_e995;
                        alphabet[(t % alphabet.len() as u64) as usize]
                    })
                    .collect(),
            );
        }
        let mut got = Vec::new();
        for c in cases.iter().filter(|c| !c.is_empty()) {
            got.clear();
            let res = parse_signal(c, &mut got).map(|()| got.clone());
            assert_eq!(res, parse_signal_ref(c), "{:?}", String::from_utf8_lossy(c));
        }
    }

    #[test]
    fn push_i16_matches_display() {
        let mut out = Vec::new();
        for v in i16::MIN..=i16::MAX {
            out.clear();
            push_i16(&mut out, v);
            assert_eq!(out, v.to_string().as_bytes());
        }
        // Across block boundaries.
        let all: Vec<i16> = (i16::MIN..=i16::MAX).collect();
        for n in [0, 1, 255, 256, 257, 513, all.len()] {
            out.clear();
            push_signal(&mut out, &all[..n]);
            let want: Vec<String> = all[..n].iter().map(i16::to_string).collect();
            assert_eq!(out, want.join(",").as_bytes(), "n {n}");
        }
    }

    #[test]
    fn rejects_malformed_lines() {
        let h = Slow5Header::new(1);
        // wrong field count, group out of range, length mismatch, bad sample
        for bad in [
            "r\t0\t1\t2\t3\t4\t1\n",
            "r\t1\t1\t2\t3\t4\t1\t5\n",
            "r\t0\t1\t2\t3\t4\t2\t5\n",
            "r\t0\t1\t2\t3\t4\t1\tx\n",
        ] {
            assert!(
                matches!(parse(bad, &h), Err(Error::Record { .. })),
                "{bad:?}"
            );
        }
        let _ = BTreeMap::<u8, u8>::new();
    }

    #[test]
    fn unsupported_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.slow5");
        std::fs::write(
            &path,
            "#slow5_version\t2.0.0\n#num_read_groups\t1\n#char*\tuint32_t\tdouble\tdouble\tdouble\tdouble\tuint64_t\tint16_t*\n\
             #read_id\tread_group\tdigitisation\toffset\trange\tsampling_rate\tlen_raw_signal\traw_signal\n",
        )
        .unwrap();
        assert!(matches!(
            AsciiReader::open(&path),
            Err(Error::UnsupportedVersion { .. })
        ));
    }
}
