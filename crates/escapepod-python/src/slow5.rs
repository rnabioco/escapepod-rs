//! SLOW5 / BLOW5 reading.
//!
//! Marshal only: parsing, codecs and record layout live in `escapepod-slow5`.
//! `Slow5Reader` is a cheap handle (path + parsed header); iterating it opens
//! its own sequential stream, reads a window of raw records on one thread
//! (single stream: parallel demand paging on a network filesystem is slow),
//! decodes the window over rayon with the GIL released, and hands records out
//! one at a time. Nothing holds more than one window.

use std::collections::VecDeque;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use escapepod_slow5::ascii::{AsciiReader, RawLine, parse_record_line};
use escapepod_slow5::blow5::{Blow5Reader, RawRecord, decode_record};
use escapepod_slow5::codec::{RecordCompression, SignalCompression};
use escapepod_slow5::header::{AuxType, Slow5Header};
use escapepod_slow5::record::{AuxValue, DecodeScratch, Slow5Record};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyIOError, PyStopIteration};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

pyo3::create_exception!(escapepod, Slow5Error, pyo3::exceptions::PyException);

/// Records per window and the raw-byte cap, smaller than the Rust convert
/// pipeline's (4096 / 64 MiB) because here a window is decoded signal held in
/// Python-visible memory, not a pipeline hand-off.
const WINDOW_RECORDS: usize = 2048;
const WINDOW_BYTES: usize = 32 << 20;

fn to_py_err(e: escapepod_slow5::Error) -> PyErr {
    match e {
        escapepod_slow5::Error::Io { path, source } => {
            PyIOError::new_err(format!("{}: {source}", path.display()))
        }
        other => Slow5Error::new_err(other.to_string()),
    }
}

/// `(adc + offset) * (range / digitisation)` through the workspace's one
/// calibration definition, the same one POD5 reads go through.
fn to_pa(raw: &[i16], offset: f64, range: f64, digitisation: f64) -> Vec<f32> {
    escapepod_signal::pod5::calibrate_pa_slice(raw, offset as f32, (range / digitisation) as f32)
}

enum Raw {
    Blow5(RawRecord),
    Ascii(RawLine),
}

enum Source {
    Blow5(Blow5Reader),
    Ascii(AsciiReader),
}

#[derive(Clone, Copy)]
struct Codecs(RecordCompression, SignalCompression);

impl Source {
    fn open(path: &PathBuf) -> escapepod_slow5::Result<(Self, Codecs)> {
        let mut magic = [0u8; 5];
        let blow5 = std::fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .is_ok()
            && &magic == b"BLOW5";
        if blow5 {
            let r = Blow5Reader::open(path)?;
            let (rc, sc) = r.compression();
            Ok((Source::Blow5(r), Codecs(rc, sc)))
        } else {
            // Anything else is ASCII; a missing file or bad header is reported
            // by the ASCII reader with the path.
            let r = AsciiReader::open(path)?;
            Ok((
                Source::Ascii(r),
                Codecs(RecordCompression::None, SignalCompression::None),
            ))
        }
    }

    fn header(&self) -> &Slow5Header {
        match self {
            Source::Blow5(r) => r.header(),
            Source::Ascii(r) => r.header(),
        }
    }

    fn next_window(&mut self) -> escapepod_slow5::Result<Vec<Raw>> {
        match self {
            Source::Blow5(r) => Ok(r
                .next_raw_batch(WINDOW_RECORDS, WINDOW_BYTES)?
                .into_iter()
                .map(Raw::Blow5)
                .collect()),
            Source::Ascii(r) => {
                let mut out = Vec::new();
                let mut bytes = 0usize;
                while out.len() < WINDOW_RECORDS && bytes < WINDOW_BYTES {
                    let lines = r.next_lines(64)?;
                    if lines.is_empty() {
                        break;
                    }
                    for l in lines {
                        bytes += l.bytes.len() + 1;
                        out.push(Raw::Ascii(l));
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Decode one window in parallel, in input order; errors carry the path.
fn decode_window(
    raws: Vec<Raw>,
    h: &Slow5Header,
    codecs: Codecs,
    path: &Path,
) -> escapepod_slow5::Result<Vec<Slow5Record>> {
    raws.par_iter()
        .map_init(DecodeScratch::default, |scratch, raw| {
            match raw {
                Raw::Blow5(r) => decode_record(r, h, codecs.0, codecs.1, scratch),
                Raw::Ascii(l) => parse_record_line(l, h),
            }
            .map_err(|e| e.with_path(path))
        })
        .collect()
}

fn rc_name(rc: RecordCompression) -> &'static str {
    match rc {
        RecordCompression::None => "none",
        RecordCompression::Zlib => "zlib",
        RecordCompression::Zstd => "zstd",
    }
}

fn sc_name(sc: SignalCompression) -> &'static str {
    match sc {
        SignalCompression::None => "none",
        SignalCompression::SvbZd => "svb-zd",
        SignalCompression::ExZd => "ex-zd",
    }
}

/// One aux value as a Python object. Sentinels (`INT*_MAX`, NaN, an enum index
/// with no label) are returned as stored, never reinterpreted, except that an
/// empty `char*` (which SLOW5 uses for "missing") and an unlabelled enum index
/// become `None`.
fn aux_to_py<'py>(py: Python<'py>, v: &AuxValue, ty: &AuxType) -> PyResult<Bound<'py, PyAny>> {
    use AuxValue as V;
    fn labels_of(ty: &AuxType) -> &[String] {
        match ty {
            AuxType::Enum(l) | AuxType::EnumArray(l) => l,
            _ => &[],
        }
    }
    let label = |i: u8| labels_of(ty).get(usize::from(i)).cloned();
    Ok(match v {
        V::I8(x) => x.into_pyobject(py)?.into_any(),
        V::I16(x) => x.into_pyobject(py)?.into_any(),
        V::I32(x) => x.into_pyobject(py)?.into_any(),
        V::I64(x) => x.into_pyobject(py)?.into_any(),
        V::U8(x) => x.into_pyobject(py)?.into_any(),
        V::U16(x) => x.into_pyobject(py)?.into_any(),
        V::U32(x) => x.into_pyobject(py)?.into_any(),
        V::U64(x) => x.into_pyobject(py)?.into_any(),
        V::F32(x) => f64::from(*x).into_pyobject(py)?.into_any(),
        V::F64(x) => x.into_pyobject(py)?.into_any(),
        V::Char(c) => char::from(*c).to_string().into_pyobject(py)?.into_any(),
        V::Enum(i) => label(*i).into_pyobject(py)?.into_any(),
        V::I8Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::I16Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::I32Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::I64Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::U8Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::U16Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::U32Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::U64Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::F32Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::F64Array(a) => PyArray1::from_slice(py, a).into_any(),
        V::Str(s) if s.is_empty() => py.None().into_bound(py),
        V::Str(s) => String::from_utf8_lossy(s)
            .into_owned()
            .into_pyobject(py)?
            .into_any(),
        V::EnumArray(a) => {
            let l: Vec<Option<String>> = a.iter().map(|&i| label(i)).collect();
            l.into_pyobject(py)?.into_any()
        }
    })
}

/// A header's per-read-group attributes as a list of dicts.
fn read_groups_py<'py>(py: Python<'py>, h: &Slow5Header) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for g in &h.read_groups {
        let d = PyDict::new(py);
        for (k, v) in g {
            d.set_item(k, v)?;
        }
        out.append(d)?;
    }
    Ok(out)
}

/// One SLOW5/BLOW5 read.
///
/// Carries the raw int16 signal and the record's own calibration
/// (`digitisation`, `offset`, `range`), so `pA = (ADC + offset) * range /
/// digitisation`. Aux fields are in `aux`, keyed by the header's names.
#[pyclass(name = "Slow5Read", frozen, skip_from_py_object)]
pub struct PySlow5Read {
    rec: Slow5Record,
    header: Arc<Slow5Header>,
}

impl PySlow5Read {
    fn aux_get(&self, name: &str) -> Option<&AuxValue> {
        self.header
            .aux
            .iter()
            .position(|f| f.name == name)
            .and_then(|i| self.rec.aux.get(i))
    }
}

#[pymethods]
impl PySlow5Read {
    #[getter]
    fn read_id(&self) -> &str {
        &self.rec.read_id
    }
    #[getter]
    fn read_group(&self) -> u32 {
        self.rec.read_group
    }
    #[getter]
    fn digitisation(&self) -> f64 {
        self.rec.digitisation
    }
    #[getter]
    fn offset(&self) -> f64 {
        self.rec.offset
    }
    #[getter]
    fn range(&self) -> f64 {
        self.rec.range
    }
    #[getter]
    fn sampling_rate(&self) -> f64 {
        self.rec.sampling_rate
    }
    #[getter]
    fn num_samples(&self) -> usize {
        self.rec.signal.len()
    }

    /// Picoamperes per ADC count: `range / digitisation`.
    #[getter]
    fn calibration_scale(&self) -> f64 {
        self.rec.range / self.rec.digitisation
    }

    /// Pore channel, from the `channel_number` aux field (SLOW5 stores it as
    /// a string); `None` when the field is absent, empty or not an integer.
    #[getter]
    fn channel(&self) -> Option<u32> {
        match self.aux_get("channel_number")? {
            AuxValue::Str(s) => std::str::from_utf8(s).ok()?.trim().parse().ok(),
            AuxValue::U8(v) => Some(u32::from(*v)),
            AuxValue::U16(v) => Some(u32::from(*v)),
            AuxValue::U32(v) => Some(*v),
            AuxValue::I32(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Raw ADC signal as a numpy int16 array (a fresh copy per access).
    #[getter]
    fn signal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i16>> {
        PyArray1::from_slice(py, &self.rec.signal)
    }

    /// Calibrated signal in picoamperes as a numpy float32 array.
    #[getter]
    fn signal_pa<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let r = &self.rec;
        PyArray1::from_vec(py, to_pa(&r.signal, r.offset, r.range, r.digitisation))
    }

    /// Calibrate an int16 ADC array with this read's calibration, like
    /// `ReadData.calibrate_signal_array` does for POD5 reads.
    fn calibrate_signal_array<'py>(
        &self,
        py: Python<'py>,
        signal_adc: &Bound<'py, PyArray1<i16>>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let raw: Vec<i16> = signal_adc.to_vec()?;
        let r = &self.rec;
        Ok(PyArray1::from_vec(
            py,
            to_pa(&raw, r.offset, r.range, r.digitisation),
        ))
    }

    /// Aux fields as `{name: value}` in header order. Scalars are Python
    /// numbers, `char` a one-character str, `char*` a str (`None` when empty),
    /// enums their label, numeric arrays numpy arrays.
    #[getter]
    fn aux<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (f, v) in self.header.aux.iter().zip(&self.rec.aux) {
            d.set_item(&f.name, aux_to_py(py, v, &f.ty)?)?;
        }
        Ok(d)
    }

    /// This read's read-group attributes (run-level header values) as a dict.
    #[getter]
    fn read_group_attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        if let Some(g) = self.header.read_groups.get(self.rec.read_group as usize) {
            for (k, v) in g {
                d.set_item(k, v)?;
            }
        }
        Ok(d)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.rec == other.rec
    }

    fn __repr__(&self) -> String {
        format!(
            "Slow5Read(read_id={:?}, read_group={}, num_samples={})",
            self.rec.read_id,
            self.rec.read_group,
            self.rec.signal.len()
        )
    }
}

/// Reader for BLOW5 and ASCII SLOW5 files (format detected from the content).
///
/// Opening parses only the header. Iterating (`for read in reader`) streams
/// the file once from the start, decoding signal in parallel a window at a
/// time with the GIL released; each `iter()` is independent. The read count is
/// not stored in the file, so there is no `len()`.
///
///     with Slow5Reader("reads.blow5") as reader:
///         for read in reader:
///             pa = read.signal_pa
#[pyclass(name = "Slow5Reader", frozen, skip_from_py_object)]
pub struct PySlow5Reader {
    path: PathBuf,
    header: Arc<Slow5Header>,
    codecs: Codecs,
    is_blow5: bool,
}

#[pymethods]
impl PySlow5Reader {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let p = path.clone();
        let (source, codecs) = py.detach(|| Source::open(&p)).map_err(to_py_err)?;
        Ok(Self {
            path,
            header: Arc::new(source.header().clone()),
            codecs,
            is_blow5: matches!(source, Source::Blow5(_)),
        })
    }

    #[getter]
    fn path(&self) -> String {
        self.path.display().to_string()
    }

    /// `"blow5"` or `"slow5"` (ASCII).
    #[getter]
    fn format(&self) -> &'static str {
        if self.is_blow5 { "blow5" } else { "slow5" }
    }

    /// SLOW5 format version string, e.g. `"0.2.0"`.
    #[getter]
    fn version(&self) -> String {
        self.header.version.to_string()
    }

    /// Record compression (`none`, `zlib`, `zstd`); `none` for ASCII.
    #[getter]
    fn record_compression(&self) -> &'static str {
        rc_name(self.codecs.0)
    }

    /// Signal compression (`none`, `svb-zd`, `ex-zd`); `none` for ASCII.
    #[getter]
    fn signal_compression(&self) -> &'static str {
        sc_name(self.codecs.1)
    }

    #[getter]
    fn num_read_groups(&self) -> usize {
        self.header.read_groups.len()
    }

    /// Per-read-group header attributes: a list of `{name: value}` dicts.
    #[getter]
    fn read_group_attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        read_groups_py(py, &self.header)
    }

    /// Aux field schema: `{name: type}` in header order (`"uint8_t"`, `"char*"`,
    /// `"enum{a,b}"`, ...).
    #[getter]
    fn aux_fields<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for f in &self.header.aux {
            d.set_item(&f.name, f.ty.type_str())?;
        }
        Ok(d)
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<PySlow5Iter> {
        let p = self.path.clone();
        let (source, codecs) = py.detach(|| Source::open(&p)).map_err(to_py_err)?;
        Ok(PySlow5Iter {
            source,
            codecs,
            path: self.path.clone(),
            header: self.header.clone(),
            buf: VecDeque::new(),
            done: false,
        })
    }

    /// All read ids, in file order (decodes the file once; the id lives inside
    /// the compressed record, so there is no cheaper column scan).
    fn read_ids(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let mut it = self.__iter__(py)?;
        let mut ids = Vec::new();
        while it.fill(py)? {
            ids.extend(it.buf.drain(..).map(|r| r.read_id));
        }
        Ok(ids)
    }

    /// Per-read metadata as a column dict (no signal): `read_id`,
    /// `read_group`, `digitisation`, `offset`, `range`, `sampling_rate`,
    /// `num_samples`, then one column per aux field. Streams the file a window
    /// at a time and keeps only metadata.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_columns(py)
    }

    /// `to_dict()` as a `pandas.DataFrame` (pandas imported lazily).
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::read_data::dict_to_pandas(py, self.build_columns(py)?)
    }

    /// `to_dict()` as a `polars.DataFrame` (polars imported lazily).
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::read_data::dict_to_polars(py, self.build_columns(py)?)
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(&self, _args: &Bound<'_, pyo3::types::PyTuple>) -> bool {
        false
    }

    fn __repr__(&self) -> String {
        format!(
            "Slow5Reader({:?}, format={:?})",
            self.path.display().to_string(),
            self.format()
        )
    }
}

impl PySlow5Reader {
    fn build_columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut it = self.__iter__(py)?;
        let mut read_id = Vec::new();
        let mut group = Vec::new();
        let (mut dig, mut off, mut range, mut rate) = (vec![], vec![], vec![], vec![]);
        let mut n = Vec::new();
        let mut aux: Vec<Vec<Bound<'py, PyAny>>> = vec![Vec::new(); self.header.aux.len()];
        while it.fill(py)? {
            for r in it.buf.drain(..) {
                for ((col, f), v) in aux.iter_mut().zip(&self.header.aux).zip(&r.aux) {
                    col.push(aux_to_py(py, v, &f.ty)?);
                }
                n.push(r.signal.len());
                read_id.push(r.read_id);
                group.push(r.read_group);
                dig.push(r.digitisation);
                off.push(r.offset);
                range.push(r.range);
                rate.push(r.sampling_rate);
            }
        }
        let d = PyDict::new(py);
        d.set_item("read_id", read_id)?;
        d.set_item("read_group", group)?;
        d.set_item("digitisation", dig)?;
        d.set_item("offset", off)?;
        d.set_item("range", range)?;
        d.set_item("sampling_rate", rate)?;
        d.set_item("num_samples", n)?;
        for (f, col) in self.header.aux.iter().zip(aux) {
            d.set_item(&f.name, col)?;
        }
        Ok(d)
    }
}

/// Streaming iterator over a SLOW5/BLOW5 file's reads.
#[pyclass(name = "Slow5ReadIterator", skip_from_py_object)]
pub struct PySlow5Iter {
    source: Source,
    codecs: Codecs,
    path: PathBuf,
    header: Arc<Slow5Header>,
    buf: VecDeque<Slow5Record>,
    done: bool,
}

impl PySlow5Iter {
    /// Ensure `buf` has records; false at end of file.
    fn fill(&mut self, py: Python<'_>) -> PyResult<bool> {
        while self.buf.is_empty() {
            if self.done {
                return Ok(false);
            }
            let (source, header, codecs, path) =
                (&mut self.source, &self.header, self.codecs, &self.path);
            let recs = py
                .detach(|| {
                    let raws = source.next_window().map_err(|e| e.with_path(path))?;
                    if raws.is_empty() {
                        return Ok(Vec::new());
                    }
                    decode_window(raws, header, codecs, path)
                })
                .map_err(to_py_err)?;
            if recs.is_empty() {
                self.done = true;
            }
            self.buf.extend(recs);
        }
        Ok(true)
    }
}

#[pymethods]
impl PySlow5Iter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<PySlow5Read> {
        if !self.fill(py)? {
            return Err(PyStopIteration::new_err(()));
        }
        let rec = self.buf.pop_front().expect("fill guarantees a record");
        Ok(PySlow5Read {
            rec,
            header: self.header.clone(),
        })
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySlow5Reader>()?;
    m.add_class::<PySlow5Read>()?;
    m.add_class::<PySlow5Iter>()?;
    m.add("Slow5Error", m.py().get_type::<Slow5Error>())?;
    Ok(())
}
