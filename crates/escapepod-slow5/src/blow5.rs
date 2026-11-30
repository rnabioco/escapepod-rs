//! BLOW5 container reader and writer, pinned to slow5lib 1.5.0
//! (`slow5.c:803-880,1005-1150,3233-3282,4046-4064,4206-4216`).
//!
//! The reader is sequential: it never consults the `.idx`. Splitting a file
//! into raw records ([`Blow5Reader::next_raw_batch`]) is separate from
//! decoding them ([`decode_record`]) so callers can fan the CPU work out.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use escapepod_pod5::{AtomicFile, Durability};

use crate::codec::{RecordCompression, SignalCompression, compress_record, decompress_record};
use crate::error::{Error, Result};
use crate::header::{Slow5Header, Version};
use crate::idx::{IdxEntry, idx_path, write_idx};
use crate::record::{Slow5Record, decode_body, encode_body};

pub use crate::record::{DecodeScratch, EncodeScratch};

const MAGIC: &[u8; 6] = b"BLOW5\x01";
const EOF_MAGIC: &[u8; 5] = b"5WOLB";
/// Bytes before the header text: 64 fixed + the u32 `header_size`.
const PREAMBLE: u64 = 68;
const IO_BUF: usize = 8 << 20;
/// A decompressed or raw record above this is refused.
const MAX_RECORD: u64 = 2 << 30;

/// One record as it sits on disk: the (compressed) body without its u64 size
/// prefix, and the byte offset of that prefix.
#[derive(Debug, Clone)]
pub struct RawRecord {
    pub offset: u64,
    pub bytes: Vec<u8>,
}

/// Sequential BLOW5 reader.
pub struct Blow5Reader {
    path: PathBuf,
    header: Slow5Header,
    rc: RecordCompression,
    sc: SignalCompression,
    file: BufReader<File>,
    pos: u64,
    /// Offset of the EOF marker: the record walk must land exactly here.
    end: u64,
}

impl Blow5Reader {
    /// Open a file, validating the preamble, header and EOF marker.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let io = |source| Error::Io {
            path: path.clone(),
            source,
        };
        let mut file = File::open(&path).map_err(io)?;
        let len = file.metadata().map_err(io)?.len();

        let mut pre = Vec::with_capacity(PREAMBLE as usize);
        (&mut file)
            .take(PREAMBLE)
            .read_to_end(&mut pre)
            .map_err(io)?;
        let magic_n = pre.len().min(MAGIC.len());
        if pre[..magic_n] != MAGIC[..magic_n] {
            return Err(Error::BadMagic { path });
        }
        if (pre.len() as u64) < PREAMBLE {
            return Err(Error::Truncated {
                path,
                detail: format!("{len} bytes is shorter than the {PREAMBLE}-byte preamble"),
            });
        }

        let version = Version::new(pre[6], pre[7], pre[8]);
        if version > Version::MAX_READ {
            return Err(Error::UnsupportedVersion {
                path,
                found: version,
            });
        }
        let rc = RecordCompression::from_code(pre[9]).ok_or(Error::UnsupportedCompression {
            path: path.clone(),
            what: "record",
            code: pre[9],
        })?;
        let num_rg = u32::from_le_bytes(pre[10..14].try_into().expect("4 bytes"));
        // Before 0.2.0 this byte is padding and the signal is uncompressed.
        let sc = if version >= Version::WRITE {
            SignalCompression::from_code(pre[14]).ok_or(Error::UnsupportedCompression {
                path: path.clone(),
                what: "signal",
                code: pre[14],
            })?
        } else {
            SignalCompression::None
        };
        let header_size = u64::from(u32::from_le_bytes(pre[64..68].try_into().expect("4 bytes")));
        if len < PREAMBLE + header_size + EOF_MAGIC.len() as u64 {
            return Err(Error::Truncated {
                path,
                detail: format!(
                    "{len} bytes cannot hold a {header_size}-byte header and the EOF marker"
                ),
            });
        }
        let end = len - EOF_MAGIC.len() as u64;
        let mut tail = [0u8; 5];
        file.seek(SeekFrom::Start(end)).map_err(io)?;
        file.read_exact(&mut tail).map_err(io)?;
        if &tail != EOF_MAGIC {
            return Err(Error::Truncated {
                path,
                detail: "missing the 5WOLB end-of-file marker".into(),
            });
        }

        file.seek(SeekFrom::Start(PREAMBLE)).map_err(io)?;
        let mut text = vec![0u8; header_size as usize];
        file.read_exact(&mut text).map_err(io)?;
        let text = String::from_utf8(text).map_err(|_| Error::Header {
            path: path.clone(),
            detail: "header text is not valid UTF-8".into(),
        })?;
        let header = Slow5Header::parse_text(&text, version, num_rg, &path)?;

        let pos = PREAMBLE + header_size;
        let mut file = BufReader::with_capacity(IO_BUF, file);
        file.seek(SeekFrom::Start(pos)).map_err(io)?;
        Ok(Self {
            path,
            header,
            rc,
            sc,
            file,
            pos,
            end,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &Slow5Header {
        &self.header
    }

    /// Record compression and signal compression of this file.
    pub fn compression(&self) -> (RecordCompression, SignalCompression) {
        (self.rc, self.sc)
    }

    /// Read up to `max_records` records or about `max_bytes` of raw record
    /// bytes (always at least one record when any remain). Returns an empty
    /// vector once the walk has landed on the EOF marker.
    pub fn next_raw_batch(
        &mut self,
        max_records: usize,
        max_bytes: usize,
    ) -> Result<Vec<RawRecord>> {
        let mut out = Vec::new();
        let mut bytes = 0usize;
        while out.len() < max_records.max(1) && (out.is_empty() || bytes < max_bytes) {
            if self.pos == self.end {
                break;
            }
            let left = self.end - self.pos;
            let trunc = |detail: String| Error::Truncated {
                path: self.path.clone(),
                detail,
            };
            if left < 8 {
                return Err(trunc(format!(
                    "{left} stray bytes before the EOF marker at byte {}",
                    self.pos
                )));
            }
            let mut size = [0u8; 8];
            self.file
                .read_exact(&mut size)
                .map_err(|source| Error::Io {
                    path: self.path.clone(),
                    source,
                })?;
            let size = u64::from_le_bytes(size);
            if size > left - 8 {
                return Err(trunc(format!(
                    "record at byte {} claims {size} bytes but only {} remain",
                    self.pos,
                    left - 8
                )));
            }
            if size > MAX_RECORD {
                return Err(Error::Record {
                    path: self.path.clone(),
                    offset: self.pos,
                    read_id: None,
                    detail: format!("record of {size} bytes exceeds the 2 GiB limit"),
                });
            }
            let mut buf = vec![0u8; size as usize];
            self.file.read_exact(&mut buf).map_err(|source| Error::Io {
                path: self.path.clone(),
                source,
            })?;
            out.push(RawRecord {
                offset: self.pos,
                bytes: buf,
            });
            bytes += size as usize + 8;
            self.pos += 8 + size;
        }
        Ok(out)
    }
}

/// Decompress and decode one record. Errors carry an empty path; fill it with
/// [`Error::with_path`].
pub fn decode_record(
    raw: &RawRecord,
    h: &Slow5Header,
    rc: RecordCompression,
    sc: SignalCompression,
    scratch: &mut DecodeScratch,
) -> Result<Slow5Record> {
    decompress_record(rc, &raw.bytes, &mut scratch.body).map_err(|e| Error::Record {
        path: PathBuf::new(),
        offset: raw.offset,
        read_id: None,
        detail: e.to_string(),
    })?;
    decode_body(&scratch.body, h, sc, &mut scratch.ex, raw.offset)
}

/// Encode one record: signal codec, record codec, and the u64 size prefix.
pub fn encode_record(
    r: &Slow5Record,
    h: &Slow5Header,
    rc: RecordCompression,
    sc: SignalCompression,
    scratch: &mut EncodeScratch,
) -> Result<Vec<u8>> {
    scratch.body.clear();
    encode_body(r, h, sc, &mut scratch.sig, &mut scratch.body)?;
    let mut out = Vec::with_capacity(8 + scratch.body.len() / 2 + 64);
    out.extend_from_slice(&[0u8; 8]);
    compress_record(rc, &scratch.body, &mut out)
        .map_err(|e| Error::Invalid(format!("read {}: {e}", r.read_id)))?;
    let size = (out.len() - 8) as u64;
    out[..8].copy_from_slice(&size.to_le_bytes());
    Ok(out)
}

/// Writer options.
#[derive(Debug, Clone, Copy, Default)]
pub struct WriterOpts {
    /// Also write `<path>.idx`.
    pub index: bool,
    pub durability: Durability,
}

/// BLOW5 writer. The file appears at its destination only on [`finish`];
/// dropping the writer discards the staging file.
///
/// [`finish`]: Blow5Writer::finish
pub struct Blow5Writer {
    dest: PathBuf,
    atomic: AtomicFile,
    out: BufWriter<File>,
    pos: u64,
    opts: WriterOpts,
    entries: Option<Vec<IdxEntry>>,
    seen: HashSet<String>,
}

impl Blow5Writer {
    /// Create a writer. The version bytes written are always 0.2.0
    /// ([`Version::WRITE`]), whatever `header.version` says.
    pub fn create(
        path: impl AsRef<Path>,
        header: &Slow5Header,
        rc: RecordCompression,
        sc: SignalCompression,
        opts: WriterOpts,
    ) -> Result<Self> {
        let dest = path.as_ref().to_path_buf();
        if header.read_groups.is_empty() {
            return Err(Error::Invalid(
                "a BLOW5 file needs at least one read group".into(),
            ));
        }
        let text = header.to_text()?;
        let text_len = u32::try_from(text.len())
            .map_err(|_| Error::Invalid("header text exceeds 4 GiB".into()))?;
        let num_rg = u32::try_from(header.read_groups.len())
            .map_err(|_| Error::Invalid("too many read groups".into()))?;

        let atomic = AtomicFile::with_durability(&dest, opts.durability)?;
        let file = atomic.reopen()?;
        let mut out = BufWriter::with_capacity(1 << 20, file);

        let mut pre = [0u8; PREAMBLE as usize];
        pre[..6].copy_from_slice(MAGIC);
        let v = Version::WRITE;
        pre[6..9].copy_from_slice(&[v.major, v.minor, v.patch]);
        pre[9] = rc.code();
        pre[10..14].copy_from_slice(&num_rg.to_le_bytes());
        pre[14] = sc.code();
        pre[64..68].copy_from_slice(&text_len.to_le_bytes());
        let io = |source| Error::Io {
            path: dest.clone(),
            source,
        };
        out.write_all(&pre).map_err(io)?;
        out.write_all(text.as_bytes()).map_err(io)?;

        Ok(Self {
            pos: PREAMBLE + u64::from(text_len),
            entries: opts.index.then(Vec::new),
            dest,
            atomic,
            out,
            opts,
            seen: HashSet::new(),
        })
    }

    /// Append one record as produced by [`encode_record`] (it includes the
    /// u64 size prefix).
    pub fn write_encoded(&mut self, read_id: &str, bytes: &[u8]) -> Result<()> {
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

    /// Write the EOF marker, move the file into place, then the `.idx`.
    pub fn finish(mut self) -> Result<()> {
        let io = |source| Error::Io {
            path: self.dest.clone(),
            source,
        };
        self.out.write_all(EOF_MAGIC).map_err(io)?;
        self.out.flush().map_err(io)?;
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
    use crate::header::{AuxField, AuxType};
    use crate::record::AuxValue;

    fn header() -> Slow5Header {
        let mut h = Slow5Header::new(1);
        h.read_groups[0].insert("run_id".into(), "abc".into());
        h
    }

    fn rec(id: &str, signal: Vec<i16>) -> Slow5Record {
        Slow5Record {
            read_id: id.into(),
            read_group: 0,
            digitisation: 8192.0,
            offset: 0.0,
            range: 1.0,
            sampling_rate: 4000.0,
            signal,
            aux: vec![],
        }
    }

    fn write_file(
        dir: &Path,
        name: &str,
        h: &Slow5Header,
        rc: RecordCompression,
        sc: SignalCompression,
        recs: &[Slow5Record],
        index: bool,
    ) -> PathBuf {
        let p = dir.join(name);
        let mut w = Blow5Writer::create(
            &p,
            h,
            rc,
            sc,
            WriterOpts {
                index,
                durability: Durability::None,
            },
        )
        .unwrap();
        let mut s = EncodeScratch::default();
        for r in recs {
            let b = encode_record(r, h, rc, sc, &mut s).unwrap();
            w.write_encoded(&r.read_id, &b).unwrap();
        }
        w.finish().unwrap();
        p
    }

    fn read_all(p: &Path) -> Result<Vec<Slow5Record>> {
        let mut r = Blow5Reader::open(p)?;
        let (rc, sc) = r.compression();
        let h = r.header().clone();
        let mut s = DecodeScratch::default();
        let mut out = Vec::new();
        loop {
            let batch = r.next_raw_batch(2, 1 << 20)?;
            if batch.is_empty() {
                return Ok(out);
            }
            for raw in &batch {
                out.push(decode_record(raw, &h, rc, sc, &mut s).map_err(|e| e.with_path(p))?);
            }
        }
    }

    fn hex(s: &str) -> Vec<u8> {
        s.split_whitespace()
            .map(|b| u8::from_str_radix(b, 16).unwrap())
            .collect()
    }

    #[test]
    fn pinned_header_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let p = write_file(
            dir.path(),
            "a.blow5",
            &header(),
            RecordCompression::Zlib,
            SignalCompression::SvbZd,
            &[],
            false,
        );
        let b = std::fs::read(&p).unwrap();
        // 228-byte header + the 5-byte EOF marker.
        assert_eq!(b.len(), 228 + 5);
        assert_eq!(
            &b[..16],
            &hex("42 4c 4f 57 35 01 00 02 00 01 01 00 00 00 01 00")[..]
        );
        assert!(b[15..64].iter().all(|&x| x == 0));
        assert_eq!(&b[64..68], &hex("a0 00 00 00")[..]);
        assert_eq!(&b[68..80], b"@run_id\tabc\n");
        assert_eq!(&b[228..], b"5WOLB");
        let r = Blow5Reader::open(&p).unwrap();
        assert_eq!(r.header().read_groups[0]["run_id"], "abc");
        assert!(read_all(&p).unwrap().is_empty());
    }

    #[test]
    fn pinned_record_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let p = write_file(
            dir.path(),
            "a.blow5",
            &header(),
            RecordCompression::None,
            SignalCompression::None,
            &[rec("r1", vec![1, -1])],
            false,
        );
        let b = std::fs::read(&p).unwrap();
        let expect = hex(
            "34 00 00 00 00 00 00 00 02 00 72 31 00 00 00 00 00 00 00 00 00 00 c0 40 \
             00 00 00 00 00 00 00 00 00 00 00 00 00 00 f0 3f 00 00 00 00 00 40 af 40 \
             02 00 00 00 00 00 00 00 01 00 ff ff",
        );
        let start = 68 + 160;
        assert_eq!(&b[start..start + 60], &expect[..]);
    }

    #[test]
    fn round_trip_all_codec_pairs_with_aux() {
        let mut h = header();
        h.aux = vec![
            AuxField {
                name: "s".into(),
                ty: AuxType::Str,
            },
            AuxField {
                name: "x".into(),
                ty: AuxType::F32,
            },
        ];
        let mut recs = vec![
            rec("a", vec![5, 6, 7, -300]),
            rec("b", vec![]),
            rec("c", vec![i16::MIN; 100]),
        ];
        for r in &mut recs {
            r.aux = vec![AuxValue::Str(b"hi".to_vec()), AuxValue::F32(1.25)];
        }
        let dir = tempfile::tempdir().unwrap();
        for rc in [
            RecordCompression::None,
            RecordCompression::Zlib,
            RecordCompression::Zstd,
        ] {
            for sc in [
                SignalCompression::None,
                SignalCompression::SvbZd,
                SignalCompression::ExZd,
            ] {
                let use_recs: Vec<_> = if sc == SignalCompression::ExZd {
                    recs.iter()
                        .filter(|r| !r.signal.is_empty())
                        .cloned()
                        .collect()
                } else {
                    recs.clone()
                };
                let p = write_file(dir.path(), "rt.blow5", &h, rc, sc, &use_recs, true);
                let r = Blow5Reader::open(&p).unwrap();
                assert_eq!(r.compression(), (rc, sc));
                assert_eq!(read_all(&p).unwrap(), use_recs, "{rc:?} {sc:?}");
                let (v, idx) = crate::idx::read_idx(&idx_path(&p)).unwrap();
                assert_eq!(v, Version::WRITE);
                assert_eq!(idx.len(), use_recs.len());
                assert_eq!(idx[0].offset, 68 + h.to_text().unwrap().len() as u64);
            }
        }
    }

    fn one_record_file(dir: &Path) -> (PathBuf, Vec<u8>) {
        let p = write_file(
            dir,
            "base.blow5",
            &header(),
            RecordCompression::None,
            SignalCompression::None,
            &[rec("r1", vec![1, -1]), rec("r2", vec![3, 4, 5])],
            false,
        );
        let b = std::fs::read(&p).unwrap();
        (p, b)
    }

    #[test]
    fn eof_required() {
        let dir = tempfile::tempdir().unwrap();
        let (_, good) = one_record_file(dir.path());
        let n = good.len();
        let rec_start = 68 + 160;
        let mut cases: Vec<(&str, Vec<u8>)> = vec![
            ("drop eof", good[..n - 5].to_vec()),
            ("drop one byte", good[..n - 1].to_vec()),
            ("bytes after eof", [&good[..], b"x"].concat()),
        ];
        // Cut mid-record and re-suffix with the EOF marker.
        let mut cut = good[..rec_start + 30].to_vec();
        cut.extend_from_slice(b"5WOLB");
        cases.push(("mid-record cut", cut));
        for (name, bytes) in cases {
            let p = dir.path().join("cut.blow5");
            std::fs::write(&p, &bytes).unwrap();
            let err = read_all(&p).unwrap_err();
            assert!(
                matches!(err, Error::Truncated { .. } | Error::Record { .. }),
                "{name}: {err:?}"
            );
            assert!(err.to_string().contains("cut.blow5"), "{name}: {err}");
        }
        let p = dir.path().join("ok.blow5");
        std::fs::write(&p, &good).unwrap();
        assert_eq!(read_all(&p).unwrap().len(), 2);
    }

    #[test]
    fn bad_magic() {
        let dir = tempfile::tempdir().unwrap();
        let (_, mut b) = one_record_file(dir.path());
        b[0] = b'X';
        let p = dir.path().join("bad.blow5");
        std::fs::write(&p, &b).unwrap();
        let err = Blow5Reader::open(&p).err().unwrap();
        assert!(matches!(err, Error::BadMagic { .. }));
        assert!(err.to_string().contains("bad.blow5"));
        std::fs::write(&p, b"").unwrap();
        assert!(Blow5Reader::open(&p).is_err());
        std::fs::write(&p, b"BLOW5\x01\x00").unwrap();
        assert!(matches!(
            Blow5Reader::open(&p).err().unwrap(),
            Error::Truncated { .. }
        ));
    }

    #[test]
    fn unsupported_version() {
        let dir = tempfile::tempdir().unwrap();
        let (_, good) = one_record_file(dir.path());
        let p = dir.path().join("v.blow5");
        for (v, ok) in [
            ([1u8, 0, 1], false),
            ([2, 0, 0], false),
            ([0, 1, 0], true),
            ([0, 2, 0], true),
            ([1, 0, 0], true),
        ] {
            let mut b = good.clone();
            b[6..9].copy_from_slice(&v);
            std::fs::write(&p, &b).unwrap();
            let r = Blow5Reader::open(&p);
            if ok {
                assert_eq!(read_all(&p).unwrap().len(), 2, "{v:?}");
            } else {
                assert!(
                    matches!(r.err().unwrap(), Error::UnsupportedVersion { .. }),
                    "{v:?}"
                );
            }
        }
    }

    #[test]
    fn version_below_0_2_ignores_signal_byte() {
        let dir = tempfile::tempdir().unwrap();
        let (_, good) = one_record_file(dir.path());
        let p = dir.path().join("v.blow5");
        let mut b = good;
        b[6..9].copy_from_slice(&[0, 1, 0]);
        b[14] = 250; // padding in 0.1.0
        std::fs::write(&p, &b).unwrap();
        let r = Blow5Reader::open(&p).unwrap();
        assert_eq!(r.compression().1, SignalCompression::None);
        b[6..9].copy_from_slice(&[0, 2, 0]);
        std::fs::write(&p, &b).unwrap();
        assert!(matches!(
            Blow5Reader::open(&p).err().unwrap(),
            Error::UnsupportedCompression {
                what: "signal",
                code: 250,
                ..
            }
        ));
    }

    #[test]
    fn unknown_compression_code() {
        let dir = tempfile::tempdir().unwrap();
        let (_, good) = one_record_file(dir.path());
        let p = dir.path().join("c.blow5");
        for code in [250u8, 251, 3] {
            let mut b = good.clone();
            b[9] = code;
            std::fs::write(&p, &b).unwrap();
            assert!(matches!(
                Blow5Reader::open(&p).err().unwrap(),
                Error::UnsupportedCompression { what: "record", .. }
            ));
            let mut b = good.clone();
            b[14] = code;
            std::fs::write(&p, &b).unwrap();
            assert!(matches!(
                Blow5Reader::open(&p).err().unwrap(),
                Error::UnsupportedCompression { what: "signal", .. }
            ));
        }
    }

    #[test]
    fn record_must_consume_exactly() {
        let dir = tempfile::tempdir().unwrap();
        let (_, good) = one_record_file(dir.path());
        let start = 68 + 160;
        // Grow the first record by one byte: size prefix + 1, insert a byte.
        let mut grown = good[..start + 8 + 52].to_vec();
        grown.push(0);
        grown.extend_from_slice(&good[start + 8 + 52..]);
        grown[start..start + 8].copy_from_slice(&53u64.to_le_bytes());
        let p = dir.path().join("g.blow5");
        std::fs::write(&p, &grown).unwrap();
        let err = read_all(&p).unwrap_err();
        assert!(matches!(err, Error::Record { .. }), "{err:?}");
        assert!(err.to_string().contains("g.blow5"));
        // Shrink it by one byte instead.
        let mut shrunk = good[..start + 8 + 51].to_vec();
        shrunk.extend_from_slice(&good[start + 8 + 52..]);
        shrunk[start..start + 8].copy_from_slice(&51u64.to_le_bytes());
        std::fs::write(&p, &shrunk).unwrap();
        assert!(read_all(&p).is_err());
    }

    #[test]
    fn read_group_out_of_range() {
        let dir = tempfile::tempdir().unwrap();
        let (_, mut b) = one_record_file(dir.path());
        let start = 68 + 160;
        // body: 2-byte id_len, 2-byte id, then the u32 read group.
        b[start + 8 + 4] = 1;
        let p = dir.path().join("rg.blow5");
        std::fs::write(&p, &b).unwrap();
        let err = read_all(&p).unwrap_err();
        assert!(err.to_string().contains("read group"), "{err}");
        assert!(err.to_string().contains("rg.blow5"));
    }

    #[test]
    fn writer_discards_on_drop_and_refuses_duplicates_with_index() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("never.blow5");
        {
            let _w = Blow5Writer::create(
                &dest,
                &header(),
                RecordCompression::None,
                SignalCompression::None,
                WriterOpts::default(),
            )
            .unwrap();
        }
        assert!(!dest.exists());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

        let mut w = Blow5Writer::create(
            &dest,
            &header(),
            RecordCompression::None,
            SignalCompression::None,
            WriterOpts {
                index: true,
                durability: Durability::None,
            },
        )
        .unwrap();
        let h = header();
        let b = encode_record(
            &rec("x", vec![1]),
            &h,
            RecordCompression::None,
            SignalCompression::None,
            &mut EncodeScratch::default(),
        )
        .unwrap();
        w.write_encoded("x", &b).unwrap();
        assert!(w.write_encoded("x", &b).is_err());
    }
}
