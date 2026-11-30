//! POD5 <-> SLOW5 field mapping: pure functions, no files.
//!
//! Every rule here is a row of the plan's section c (and is documented for
//! users in `docs/format/slow5.md`). The conventions followed are
//! slow5tools/pyslow5's aux fields plus blue-crab's header attributes.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::Mutex;

use escapepod_pod5::{EndReason, PoreType, ReadData, RunInfoData, Uuid};

use crate::error::{Error, Result};
use crate::header::{AuxField, AuxType, Slow5Header};
use crate::record::{AuxValue, Slow5Record};

/// `end_reason` labels, in POD5 (`EndReason`) discriminant order.
pub const END_REASON_LABELS: [&str; 10] = [
    "unknown",
    "mux_change",
    "unblock_mux_change",
    "data_service_unblock_mux_change",
    "signal_positive",
    "signal_negative",
    "api_request",
    "device_data_error",
    "analysis_config_change",
    "paused",
];

/// Names of the standard aux fields, in header order (pyslow5's order plus
/// `end_reason_forced`, an escpod addition that uses POD5's column name).
pub const STANDARD_AUX_NAMES: [&str; 17] = [
    "channel_number",
    "median_before",
    "read_number",
    "start_mux",
    "start_time",
    "end_reason",
    "tracked_scaling_shift",
    "tracked_scaling_scale",
    "predicted_scaling_shift",
    "predicted_scaling_scale",
    "num_reads_since_mux_change",
    "time_since_mux_change",
    "num_minknow_events",
    "open_pore_level",
    "expected_open_pore_level",
    "selected_read_level",
    "end_reason_forced",
];

const CH: usize = 0;
const MEDIAN: usize = 1;
const READ_NUMBER: usize = 2;
const MUX: usize = 3;
const START: usize = 4;
const END_REASON: usize = 5;
const TRACKED_SHIFT: usize = 6;
const TRACKED_SCALE: usize = 7;
const PRED_SHIFT: usize = 8;
const PRED_SCALE: usize = 9;
const READS_SINCE: usize = 10;
const TIME_SINCE: usize = 11;
const MINKNOW_EVENTS: usize = 12;
const OPEN_PORE: usize = 13;
const EXPECTED_OPEN_PORE: usize = 14;
const SELECTED_LEVEL: usize = 15;
const FORCED: usize = 16;

/// Fields whose absence is a warning (one per file and field). The others
/// default silently, with one `info!` line per file.
const CORE: [usize; 5] = [CH, MUX, READ_NUMBER, START, MEDIAN];

/// The standard aux schema as written for POD5 input.
pub fn standard_aux() -> Vec<AuxField> {
    let labels: Vec<String> = END_REASON_LABELS.iter().map(|s| s.to_string()).collect();
    let ty = |i: usize| match i {
        CH => AuxType::Str,
        MEDIAN => AuxType::F64,
        READ_NUMBER => AuxType::I32,
        MUX | FORCED => AuxType::U8,
        START | MINKNOW_EVENTS => AuxType::U64,
        END_REASON => AuxType::Enum(labels.clone()),
        READS_SINCE => AuxType::U32,
        _ => AuxType::F32,
    };
    STANDARD_AUX_NAMES
        .iter()
        .enumerate()
        .map(|(i, n)| AuxField {
            name: (*n).to_string(),
            ty: ty(i),
        })
        .collect()
}

/// Warnings collected during a conversion. The first occurrence of a message
/// is logged with `warn!`; later ones are only counted.
#[derive(Debug, Default)]
pub struct Warnings {
    seen: Mutex<BTreeMap<String, u64>>,
}

impl Warnings {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn warn(&self, msg: impl Into<String>) {
        let msg = msg.into();
        let mut m = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let n = m.entry(msg.clone()).or_insert(0);
        if *n == 0 {
            tracing::warn!("{msg}");
        }
        *n += 1;
    }

    /// Every distinct message with its count, in message order.
    pub fn into_vec(self) -> Vec<(String, u64)> {
        self.seen
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .collect()
    }
}

// ---------------------------------------------------------------------------
// timestamps
// ---------------------------------------------------------------------------

/// Milliseconds since the epoch as RFC 3339 UTC with milliseconds and `Z`.
pub fn format_ms(ms: i64) -> Result<String> {
    let dt = chrono::DateTime::from_timestamp_millis(ms)
        .ok_or_else(|| Error::Invalid(format!("timestamp {ms} ms is out of range")))?;
    Ok(dt.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string())
}

/// Parse a header timestamp to milliseconds: RFC 3339 (`T` or a space
/// separator, any fractional precision truncated to ms, `Z` or an offset),
/// then a bare integer read as seconds. `None` for anything else.
pub fn parse_ms(s: &str) -> Option<i64> {
    let s = s.trim();
    let digits = s.strip_prefix('-').unwrap_or(s);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return s.parse::<i64>().ok()?.checked_mul(1000);
    }
    let mut owned = s.to_string();
    if owned.as_bytes().get(10) == Some(&b' ') {
        owned.replace_range(10..11, "T");
    }
    chrono::DateTime::parse_from_rfc3339(&owned)
        .ok()
        .map(|d| d.timestamp_millis())
}

// ---------------------------------------------------------------------------
// run_info <-> header attributes
// ---------------------------------------------------------------------------

/// blue-crab's `context_list`: the flat header keys read back as
/// `context_tags` when a file has no `context_tags.*` attributes.
const CONTEXT_LIST: [&str; 13] = [
    "barcoding_enabled",
    "basecall_model_simplex",
    "basecall_models_modified",
    "estimate_poly_a",
    "basecall_config_filename",
    "experiment_duration_set",
    "experiment_type",
    "local_basecalling",
    "package",
    "package_version",
    "sample_frequency",
    "selected_speed_bases_per_second",
    "sequencing_kit",
];

/// Header names that carry a `RunInfoData` scalar (or the pore type).
const SCALAR_NAMES: [&str; 20] = [
    "acquisition_id",
    "run_id",
    "acquisition_start_time",
    "protocol_start_time",
    "adc_max",
    "adc_min",
    "sample_rate",
    "experiment_name",
    "flow_cell_id",
    "flow_cell_product_code",
    "protocol_name",
    "sequencer_position",
    "sequencer_position_type",
    "system_name",
    "system_type",
    "protocol_run_id",
    "sample_id",
    "sequencing_kit",
    "software",
    "pore_type",
];

/// Attribute written by this crate: the `context_tags.*` / `tracking_id.*`
/// attributes are the complete maps.
const EXACT_MARKER: &str = "escpod_exact_maps";
const CONTEXT_PREFIX: &str = "context_tags.";
const TRACKING_PREFIX: &str = "tracking_id.";

/// Digitisation of a run: `adc_max - adc_min + 1`.
pub fn digitisation_of(run: &RunInfoData) -> f64 {
    (i32::from(run.adc_max) - i32::from(run.adc_min) + 1) as f64
}

fn sanitize(key: &str, v: &str, w: &Warnings) -> String {
    if v.contains(['\t', '\n', '\r']) {
        w.warn(format!(
            "header attribute {key}: value contained TAB/LF/CR; replaced by a space"
        ));
        return v
            .chars()
            .map(|c| {
                if matches!(c, '\t' | '\n' | '\r') {
                    ' '
                } else {
                    c
                }
            })
            .collect();
    }
    if v == "." {
        w.warn(format!(
            "header attribute {key}: the value \".\" reads back as an empty string"
        ));
    }
    v.to_string()
}

/// The header attributes of one read group (one `(run, pore type)` pair).
pub fn run_attributes(
    run: &RunInfoData,
    pore: &PoreType,
    w: &Warnings,
) -> Result<BTreeMap<String, String>> {
    let mut m: BTreeMap<String, String> = BTreeMap::new();
    let put = |m: &mut BTreeMap<String, String>, k: &str, v: &str| {
        m.insert(k.to_string(), sanitize(k, v, w));
    };
    put(&mut m, "acquisition_id", &run.acquisition_id);
    put(&mut m, "run_id", &run.acquisition_id);
    put(
        &mut m,
        "acquisition_start_time",
        &format_ms(run.acquisition_start_time)?,
    );
    put(
        &mut m,
        "protocol_start_time",
        &format_ms(run.protocol_start_time)?,
    );
    put(&mut m, "adc_max", &run.adc_max.to_string());
    put(&mut m, "adc_min", &run.adc_min.to_string());
    put(&mut m, "sample_rate", &run.sample_rate.to_string());
    put(&mut m, "experiment_name", &run.experiment_name);
    put(&mut m, "flow_cell_id", &run.flow_cell_id);
    put(
        &mut m,
        "flow_cell_product_code",
        &run.flow_cell_product_code,
    );
    put(&mut m, "protocol_name", &run.protocol_name);
    put(&mut m, "sequencer_position", &run.sequencer_position);
    put(
        &mut m,
        "sequencer_position_type",
        &run.sequencer_position_type,
    );
    put(&mut m, "system_name", &run.system_name);
    put(&mut m, "system_type", &run.system_type);
    put(&mut m, "protocol_run_id", &run.protocol_run_id);
    put(&mut m, "sample_id", &run.sample_id);
    put(&mut m, "sequencing_kit", &run.sequencing_kit);
    put(&mut m, "software", &run.software);
    put(&mut m, "pore_type", pore.as_str());
    // Marks the namespaced maps below as exact, so a reader never falls back
    // to guessing context/tracking from flat names (a flat `sequencing_kit`
    // is both a scalar and a blue-crab context name).
    m.insert(EXACT_MARKER.to_string(), "1".to_string());

    // Exact namespaced copies, plus flat copies (blue-crab / f2s conventions)
    // when the flat name is still free. Context before tracking.
    let sorted = |h: &HashMap<String, String>| {
        let mut v: Vec<(String, String)> = h.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        v.sort();
        v
    };
    for (k, v) in sorted(&run.context_tags) {
        m.insert(
            format!("{CONTEXT_PREFIX}{k}"),
            sanitize(&format!("{CONTEXT_PREFIX}{k}"), &v, w),
        );
        if !m.contains_key(&k) {
            put(&mut m, &k, &v);
        }
    }
    for (k, v) in sorted(&run.tracking_id) {
        m.insert(
            format!("{TRACKING_PREFIX}{k}"),
            sanitize(&format!("{TRACKING_PREFIX}{k}"), &v, w),
        );
        if !m.contains_key(&k) {
            put(&mut m, &k, &v);
        }
    }
    Ok(m)
}

/// Build the header for POD5 input: one read group per `(run, pore type)`.
/// No groups yields one attribute-less group (slow5lib needs at least one).
pub fn header_for_pod5(groups: &[(RunInfoData, PoreType)], w: &Warnings) -> Result<Slow5Header> {
    let mut h = Slow5Header::new(groups.len().max(1));
    for (i, (run, pore)) in groups.iter().enumerate() {
        h.read_groups[i] = run_attributes(run, pore, w)?;
    }
    h.aux = standard_aux();
    Ok(h)
}

/// One run as described by a SLOW5 read group.
#[derive(Debug, Clone)]
pub struct RunSpec {
    /// Header-derived run info. `adc_*` and `sample_rate` are placeholders
    /// (0) when the header does not carry them; see [`finalize_run_info`].
    pub info: RunInfoData,
    pub pore_type: PoreType,
    /// `(adc_min, adc_max)` from the header, when present.
    pub adc: Option<(i16, i16)>,
    /// `sample_rate` from the header, when present and numeric.
    pub sample_rate: Option<f64>,
}

/// Per-read-group run descriptions from a header (precedence rules of the
/// plan's section c2).
pub fn runs_from_header(h: &Slow5Header, path: &Path, w: &Warnings) -> Result<Vec<RunSpec>> {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut out = Vec::with_capacity(h.read_groups.len());
    for (n, g) in h.read_groups.iter().enumerate() {
        // First key that is present, even when empty.
        let first = |keys: &[&str]| -> String {
            keys.iter()
                .find_map(|k| g.get(*k))
                .cloned()
                .unwrap_or_default()
        };
        // First key with a non-empty value.
        let first_nonempty = |keys: &[&str]| -> Option<String> {
            keys.iter()
                .filter_map(|k| g.get(*k))
                .find(|v| !v.is_empty())
                .cloned()
        };
        let acquisition_id = match first_nonempty(&["acquisition_id", "run_id"]) {
            Some(v) => v,
            None => {
                let id = format!("{stem}:rg{n}");
                w.warn(format!(
                    "{}: read group {n} has no acquisition_id or run_id; using {id:?}",
                    path.display()
                ));
                id
            }
        };
        let time = |keys: &[&str], what: &str| -> i64 {
            match first_nonempty(keys) {
                None => 0,
                Some(s) => parse_ms(&s).unwrap_or_else(|| {
                    w.warn(format!(
                        "{}: cannot parse {what} {s:?}; using 0",
                        path.display()
                    ));
                    0
                }),
            }
        };
        let adc = match (
            g.get("adc_min").and_then(|v| v.trim().parse::<i16>().ok()),
            g.get("adc_max").and_then(|v| v.trim().parse::<i16>().ok()),
        ) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        };
        let sample_rate = g
            .get("sample_rate")
            .and_then(|v| v.trim().parse::<f64>().ok());

        let exact = g.contains_key(EXACT_MARKER);
        let context_tags: HashMap<String, String> =
            if exact || g.keys().any(|k| k.starts_with(CONTEXT_PREFIX)) {
                g.iter()
                    .filter_map(|(k, v)| {
                        k.strip_prefix(CONTEXT_PREFIX)
                            .map(|k| (k.to_string(), v.clone()))
                    })
                    .collect()
            } else {
                CONTEXT_LIST
                    .iter()
                    .filter_map(|k| g.get(*k).map(|v| ((*k).to_string(), v.clone())))
                    .collect()
            };
        let tracking_id: HashMap<String, String> =
            if exact || g.keys().any(|k| k.starts_with(TRACKING_PREFIX)) {
                g.iter()
                    .filter_map(|(k, v)| {
                        k.strip_prefix(TRACKING_PREFIX)
                            .map(|k| (k.to_string(), v.clone()))
                    })
                    .collect()
            } else {
                let scalars: BTreeSet<&str> = SCALAR_NAMES.iter().copied().collect();
                g.iter()
                    .filter(|(k, _)| {
                        !scalars.contains(k.as_str())
                            && !context_tags.contains_key(k.as_str())
                            && !k.starts_with(CONTEXT_PREFIX)
                            && !k.starts_with(TRACKING_PREFIX)
                    })
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            };

        let info = RunInfoData {
            acquisition_id,
            acquisition_start_time: time(
                &["acquisition_start_time", "exp_start_time"],
                "acquisition_start_time",
            ),
            protocol_start_time: time(&["protocol_start_time"], "protocol_start_time"),
            adc_min: adc.map_or(0, |a| a.0),
            adc_max: adc.map_or(0, |a| a.1),
            context_tags,
            experiment_name: first(&["experiment_name"]),
            flow_cell_id: first(&["flow_cell_id"]),
            flow_cell_product_code: first(&["flow_cell_product_code"]),
            protocol_name: first(&["protocol_name", "exp_script_name"]),
            protocol_run_id: first(&["protocol_run_id"]),
            sample_id: first(&["sample_id"]),
            sample_rate: 0,
            sequencing_kit: first(&["sequencing_kit"]),
            sequencer_position: first(&["sequencer_position", "device_id"]),
            sequencer_position_type: first(&["sequencer_position_type", "device_type"]),
            software: first(&["software"]),
            system_name: first(&["system_name", "host_product_serial_number"]),
            system_type: first(&["system_type", "host_product_code"]),
            tracking_id,
        };
        let pore_type = match g.get("pore_type") {
            Some(v) => PoreType::from(v.as_str()),
            None => PoreType::from("not_set"),
        };
        out.push(RunSpec {
            info,
            pore_type,
            adc,
            sample_rate,
        });
    }
    Ok(out)
}

/// The run info to write once a run's first record has fixed its digitisation
/// and sampling rate (the records are authoritative; the header is checked).
pub fn finalize_run_info(
    spec: &RunSpec,
    digitisation: f64,
    sampling_rate: f64,
    path: &Path,
    read_id: &str,
    w: &Warnings,
) -> Result<RunInfoData> {
    let mut info = spec.info.clone();
    let here = || format!("{}: run {} (read {read_id})", path.display(), info_id(spec));
    let (mn, mx) = match spec.adc {
        Some((mn, mx)) if f64::from(i32::from(mx) - i32::from(mn) + 1) == digitisation => (mn, mx),
        header => {
            let d = digitisation;
            if d.fract() != 0.0 || !(2.0..=65536.0).contains(&d) || !(d as u32).is_multiple_of(2) {
                return Err(Error::Invalid(format!(
                    "{}: digitisation {d} cannot be turned into an ADC range",
                    here()
                )));
            }
            let half = (d as i32) / 2;
            w.warn(format!(
                "{}: {}; using ADC range {}..{}",
                path.display(),
                match header {
                    Some((a, b)) =>
                        format!("header ADC range {a}..{b} does not match digitisation {d}"),
                    None => format!("no ADC range in the header (digitisation {d})"),
                },
                -half,
                half - 1
            ));
            (-half as i16, (half - 1) as i16)
        }
    };
    info.adc_min = mn;
    info.adc_max = mx;
    let sr = sampling_rate;
    if sr.fract() != 0.0 || !(0.0..=65535.0).contains(&sr) {
        return Err(Error::Invalid(format!(
            "{}: sampling_rate {sr} is not an integer in 0..=65535",
            here()
        )));
    }
    info.sample_rate = sr as u16;
    if let Some(hs) = spec.sample_rate
        && hs != sr
    {
        w.warn(format!(
            "{}: header sample_rate {hs} disagrees with the records' {sr}; using the records'",
            path.display()
        ));
    }
    Ok(info)
}

fn info_id(spec: &RunSpec) -> &str {
    &spec.info.acquisition_id
}

// ---------------------------------------------------------------------------
// POD5 -> SLOW5 record
// ---------------------------------------------------------------------------

/// Map a POD5 read and its decoded signal to a SLOW5 record in `read_group`.
pub fn record_from_pod5(
    read: &ReadData,
    signal: Vec<i16>,
    rg: u32,
    run: &RunInfoData,
) -> Result<Slow5Record> {
    let id = read.read_id.hyphenated().to_string();
    if signal.len() as u64 != read.num_samples {
        return Err(Error::Invalid(format!(
            "read {id}: signal has {} samples but the reads table says {}",
            signal.len(),
            read.num_samples
        )));
    }
    let read_number = i32::try_from(read.read_number).map_err(|_| {
        Error::Invalid(format!(
            "read {id}: read_number {} exceeds the int32 SLOW5 field",
            read.read_number
        ))
    })?;
    let d = digitisation_of(run);
    let aux = vec![
        AuxValue::Str(read.channel.to_string().into_bytes()),
        AuxValue::F64(f64::from(read.median_before)),
        AuxValue::I32(read_number),
        AuxValue::U8(read.well),
        AuxValue::U64(read.start_sample),
        AuxValue::Enum(read.end_reason as u8),
        AuxValue::F32(read.tracked_scaling_shift),
        AuxValue::F32(read.tracked_scaling_scale),
        AuxValue::F32(read.predicted_scaling_shift),
        AuxValue::F32(read.predicted_scaling_scale),
        AuxValue::U32(read.num_reads_since_mux_change),
        AuxValue::F32(read.time_since_mux_change),
        AuxValue::U64(read.num_minknow_events),
        AuxValue::F32(read.open_pore_level),
        AuxValue::F32(read.expected_open_pore_level),
        AuxValue::F32(read.selected_read_level),
        AuxValue::U8(u8::from(read.end_reason_forced)),
    ];
    Ok(Slow5Record {
        read_id: id,
        read_group: rg,
        digitisation: d,
        offset: f64::from(read.calibration_offset),
        range: f64::from(read.calibration_scale) * d,
        sampling_rate: f64::from(run.sample_rate),
        signal,
        aux,
    })
}

// ---------------------------------------------------------------------------
// SLOW5 -> POD5 read
// ---------------------------------------------------------------------------

/// Resolves the standard aux names against a foreign header.
#[derive(Debug, Clone)]
pub struct AuxMap {
    idx: [Option<usize>; 17],
    /// Per enum index, the end reason (when `end_reason` is an enum).
    enum_reasons: Vec<EndReason>,
    end_reason_is_enum: bool,
}

impl AuxMap {
    pub fn new(h: &Slow5Header, path: &Path, w: &Warnings) -> Self {
        let mut idx = [None; 17];
        for (i, f) in h.aux.iter().enumerate() {
            match STANDARD_AUX_NAMES.iter().position(|n| *n == f.name) {
                Some(k) => idx[k] = Some(i),
                None => w.warn(format!(
                    "{}: auxiliary field {:?} is not carried to POD5 and is dropped",
                    path.display(),
                    f.name
                )),
            }
        }
        let mut enum_reasons = Vec::new();
        let mut end_reason_is_enum = false;
        if let Some(i) = idx[END_REASON] {
            match &h.aux[i].ty {
                AuxType::Enum(labels) => {
                    end_reason_is_enum = true;
                    for l in labels {
                        enum_reasons.push(match END_REASON_LABELS.iter().position(|n| n == l) {
                            Some(p) => EndReason::from(p as u8),
                            None => {
                                if l != "partial" {
                                    w.warn(format!(
                                        "{}: unrecognised end_reason label {l:?}; mapped to unknown",
                                        path.display()
                                    ));
                                }
                                EndReason::Unknown
                            }
                        });
                    }
                }
                _ => w.warn(format!(
                    "{}: end_reason is not an enum; integers are read as ONT ordinals",
                    path.display()
                )),
            }
        }
        let mut modern = Vec::new();
        for (k, slot) in idx.iter().enumerate() {
            if slot.is_some() {
                continue;
            }
            if CORE.contains(&k) {
                w.warn(format!(
                    "{}: auxiliary field {} is absent; using its default",
                    path.display(),
                    STANDARD_AUX_NAMES[k]
                ));
            } else if k != FORCED {
                modern.push(STANDARD_AUX_NAMES[k]);
            }
        }
        if !modern.is_empty() {
            tracing::info!(
                "{}: no {} fields; using defaults",
                path.display(),
                modern.join(", ")
            );
        }
        if idx[FORCED].is_none() {
            tracing::debug!(
                "{}: no end_reason_forced field; deriving it from end_reason",
                path.display()
            );
        }
        Self {
            idx,
            enum_reasons,
            end_reason_is_enum,
        }
    }
}

fn int(v: &AuxValue) -> Option<i128> {
    Some(match v {
        AuxValue::I8(x) => i128::from(*x),
        AuxValue::I16(x) => i128::from(*x),
        AuxValue::I32(x) => i128::from(*x),
        AuxValue::I64(x) => i128::from(*x),
        AuxValue::U8(x) | AuxValue::Char(x) | AuxValue::Enum(x) => i128::from(*x),
        AuxValue::U16(x) => i128::from(*x),
        AuxValue::U32(x) => i128::from(*x),
        AuxValue::U64(x) => i128::from(*x),
        _ => return None,
    })
}

fn float(v: &AuxValue) -> Option<f64> {
    match v {
        AuxValue::F32(x) => Some(f64::from(*x)),
        AuxValue::F64(x) => Some(*x),
        other => int(other).map(|i| i as f64),
    }
}

/// Map a SLOW5 record to POD5 read metadata. `pore_type`, `run_info_index`,
/// `signal_rows` and `num_samples` are left for the caller (the pore type
/// comes from the read group, the rest from the writer).
pub fn read_from_record(
    rec: &Slow5Record,
    m: &AuxMap,
    path: &Path,
    w: &Warnings,
) -> Result<ReadData> {
    let bad =
        |what: String| Error::Invalid(format!("{}: read {}: {what}", path.display(), rec.read_id));
    if rec.read_id.len() != 36 {
        return Err(Error::NotUuid {
            path: path.to_path_buf(),
            read_id: rec.read_id.clone(),
        });
    }
    let read_id = Uuid::parse_str(&rec.read_id).map_err(|_| Error::NotUuid {
        path: path.to_path_buf(),
        read_id: rec.read_id.clone(),
    })?;
    let d = rec.digitisation;
    if !(d.is_finite() && d > 0.0) {
        return Err(bad(format!("digitisation {d} is not a positive number")));
    }

    let get = |k: usize| m.idx[k].map(|i| &rec.aux[i]);
    let uint = |k: usize, name: &str| -> Result<Option<i128>> {
        match get(k) {
            None => Ok(None),
            Some(v) => int(v)
                .map(Some)
                .ok_or_else(|| bad(format!("{name} is not an integer field"))),
        }
    };
    let flt = |k: usize, name: &str| -> Result<f32> {
        match get(k) {
            None => Ok(f32::NAN),
            Some(v) => float(v)
                .map(|f| f as f32)
                .ok_or_else(|| bad(format!("{name} is not a numeric field"))),
        }
    };
    let ranged = |k: usize, name: &str| -> Result<Option<i128>> { uint(k, name) };

    let channel = match get(CH) {
        None => 0,
        Some(AuxValue::Str(b)) => {
            if b.is_empty() {
                w.warn(format!("{}: empty channel_number; using 0", path.display()));
                0
            } else {
                std::str::from_utf8(b)
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .ok_or_else(|| {
                        bad(format!(
                            "channel_number {:?} is not an unsigned integer",
                            String::from_utf8_lossy(b)
                        ))
                    })?
            }
        }
        Some(v) => {
            let i = int(v).ok_or_else(|| bad("channel_number has an unsupported type".into()))?;
            u32::try_from(i).map_err(|_| bad(format!("channel_number {i} out of range")))?
        }
    };
    let well = match ranged(MUX, "start_mux")? {
        None => 0,
        Some(i) => u8::try_from(i).map_err(|_| bad(format!("start_mux {i} out of range")))?,
    };
    let read_number = match ranged(READ_NUMBER, "read_number")? {
        None => 0,
        Some(i) => {
            if i < 0 {
                return Err(bad(format!("read_number {i} is negative")));
            }
            u32::try_from(i).map_err(|_| bad(format!("read_number {i} out of range")))?
        }
    };
    let start_sample = match ranged(START, "start_time")? {
        None => 0,
        Some(i) => u64::try_from(i).map_err(|_| bad(format!("start_time {i} out of range")))?,
    };
    let num_reads_since_mux_change = match ranged(READS_SINCE, "num_reads_since_mux_change")? {
        None => 0,
        Some(i) => u32::try_from(i)
            .map_err(|_| bad(format!("num_reads_since_mux_change {i} out of range")))?,
    };
    let num_minknow_events = match ranged(MINKNOW_EVENTS, "num_minknow_events")? {
        None => 0,
        Some(i) => {
            u64::try_from(i).map_err(|_| bad(format!("num_minknow_events {i} out of range")))?
        }
    };

    let end_reason = match get(END_REASON) {
        None => EndReason::Unknown,
        Some(AuxValue::Enum(i)) if m.end_reason_is_enum => {
            m.enum_reasons.get(*i as usize).copied().unwrap_or_default()
        }
        Some(v) => match int(v) {
            Some(i) => u8::try_from(i).map(EndReason::from).unwrap_or_default(),
            None => EndReason::Unknown,
        },
    };
    let end_reason_forced = match get(FORCED) {
        Some(v) => int(v).is_some_and(|i| i != 0),
        None => matches!(
            end_reason,
            EndReason::MuxChange
                | EndReason::UnblockMuxChange
                | EndReason::DataServiceUnblockMuxChange
        ),
    };

    Ok(ReadData {
        read_id,
        read_number,
        start_sample,
        channel,
        well,
        pore_type: PoreType::default(),
        calibration_offset: rec.offset as f32,
        calibration_scale: (rec.range / d) as f32,
        median_before: flt(MEDIAN, "median_before")?,
        end_reason,
        end_reason_forced,
        run_info_index: 0,
        num_minknow_events,
        tracked_scaling_scale: flt(TRACKED_SCALE, "tracked_scaling_scale")?,
        tracked_scaling_shift: flt(TRACKED_SHIFT, "tracked_scaling_shift")?,
        predicted_scaling_scale: flt(PRED_SCALE, "predicted_scaling_scale")?,
        predicted_scaling_shift: flt(PRED_SHIFT, "predicted_scaling_shift")?,
        num_reads_since_mux_change,
        time_since_mux_change: flt(TIME_SINCE, "time_since_mux_change")?,
        num_samples: rec.signal.len() as u64,
        open_pore_level: flt(OPEN_PORE, "open_pore_level")?,
        expected_open_pore_level: flt(EXPECTED_OPEN_PORE, "expected_open_pore_level")?,
        selected_read_level: flt(SELECTED_LEVEL, "selected_read_level")?,
        signal_rows: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    fn run(acq: &str) -> RunInfoData {
        RunInfoData {
            acquisition_id: acq.into(),
            acquisition_start_time: 1_669_033_875_335,
            protocol_start_time: 1_669_033_000_001,
            adc_min: -4096,
            adc_max: 4095,
            sample_rate: 5000,
            experiment_name: "exp".into(),
            flow_cell_id: "FC1".into(),
            flow_cell_product_code: "FLO".into(),
            protocol_name: "proto".into(),
            protocol_run_id: "prid".into(),
            sample_id: "s".into(),
            sequencing_kit: "kit".into(),
            sequencer_position: "pos".into(),
            sequencer_position_type: "ptype".into(),
            software: "sw".into(),
            system_name: "sys".into(),
            system_type: "stype".into(),
            ..Default::default()
        }
    }

    fn read() -> ReadData {
        ReadData {
            read_id: Uuid::from_u128(0x1234),
            read_number: 7,
            start_sample: 99,
            channel: 123,
            well: 2,
            calibration_offset: -3.5,
            calibration_scale: 0.0375,
            median_before: 210.5,
            end_reason: EndReason::SignalPositive,
            num_samples: 3,
            ..Default::default()
        }
    }

    #[test]
    fn calibration_exact_roundtrip() {
        let mut rng = StdRng::seed_from_u64(7);
        let ds = [
            1.0f64, 2.0, 3.0, 1000.0, 2048.0, 4096.0, 8192.0, 16384.0, 65536.0,
        ];
        let mut specials = vec![
            f32::MIN_POSITIVE,
            f32::MIN_POSITIVE / 3.0,
            1e-45,
            f32::MAX,
            0.0,
        ];
        for _ in 0..10_000 {
            specials.push(f32::from_bits(rng.random::<u32>() & 0x7fff_ffff));
            specials.push(rng.random_range(-1000.0f32..1000.0));
        }
        for &d in &ds {
            for &scale in &specials {
                if !scale.is_finite() {
                    continue;
                }
                let range = f64::from(scale) * d;
                assert_eq!(f64::from(scale), range / d);
                assert_eq!(((range / d) as f32).to_bits(), scale.to_bits());
            }
        }
        // And through the record mapping, with a real digitisation.
        let mut r = read();
        r.calibration_scale = 1e-40; // subnormal
        let rec = record_from_pod5(&r, vec![1, 2, 3], 0, &run("a")).unwrap();
        assert_eq!(rec.digitisation, 8192.0);
        let m = AuxMap::new(
            &header_for_pod5(&[], &Warnings::new()).unwrap(),
            Path::new("x"),
            &Warnings::new(),
        );
        let back = read_from_record(&rec, &m, Path::new("x"), &Warnings::new()).unwrap();
        assert_eq!(
            back.calibration_scale.to_bits(),
            r.calibration_scale.to_bits()
        );
        assert_eq!(back.calibration_offset, r.calibration_offset);
    }

    #[test]
    fn end_reason_labels_follow_pod5_order() {
        for (i, l) in END_REASON_LABELS.iter().enumerate() {
            assert_eq!(EndReason::from(i as u8).as_str(), *l);
        }
        let aux = standard_aux();
        let AuxType::Enum(labels) = &aux[END_REASON].ty else {
            panic!("end_reason must be an enum")
        };
        assert_eq!(labels.len(), 10);
        assert_eq!(labels[4], "signal_positive");
    }

    fn map_with_end_reason(ty: AuxType) -> (AuxMap, Warnings) {
        let mut h = Slow5Header::new(1);
        h.aux = vec![AuxField {
            name: "end_reason".into(),
            ty,
        }];
        let w = Warnings::new();
        (AuxMap::new(&h, Path::new("f.blow5"), &w), w)
    }

    fn rec_with(aux: Vec<AuxValue>) -> Slow5Record {
        Slow5Record {
            read_id: Uuid::from_u128(1).hyphenated().to_string(),
            read_group: 0,
            digitisation: 8192.0,
            offset: 0.0,
            range: 1.0,
            sampling_rate: 4000.0,
            signal: vec![],
            aux,
        }
    }

    #[test]
    fn end_reason_foreign_labels() {
        let labels: Vec<String> = [
            "unknown",
            "partial",
            "mux_change",
            "weird",
            "signal_negative",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let (m, w) = map_with_end_reason(AuxType::Enum(labels));
        let get = |i: u8| {
            read_from_record(&rec_with(vec![AuxValue::Enum(i)]), &m, Path::new("f"), &w)
                .unwrap()
                .end_reason
        };
        assert_eq!(get(0), EndReason::Unknown);
        assert_eq!(get(1), EndReason::Unknown); // partial
        assert_eq!(get(2), EndReason::MuxChange);
        assert_eq!(get(3), EndReason::Unknown); // unrecognised
        assert_eq!(get(4), EndReason::SignalNegative);
        assert_eq!(get(255), EndReason::Unknown);
        let warned: Vec<_> = w
            .into_vec()
            .into_iter()
            .filter(|(m, _)| m.contains("end_reason"))
            .collect();
        assert_eq!(warned.len(), 1, "only `weird` warns: {warned:?}");
        assert!(warned[0].0.contains("weird"));

        // An integer-typed field is read as an ONT ordinal, with one warning.
        let (m, w) = map_with_end_reason(AuxType::U8);
        let r = read_from_record(&rec_with(vec![AuxValue::U8(4)]), &m, Path::new("f"), &w).unwrap();
        assert_eq!(r.end_reason, EndReason::SignalPositive);
        assert_eq!(
            w.into_vec()
                .iter()
                .filter(|(m, _)| m.contains("ordinal"))
                .count(),
            1
        );
    }

    #[test]
    fn end_reason_forced_absent_uses_pod5_default() {
        let (m, w) = map_with_end_reason(AuxType::Enum(
            END_REASON_LABELS.iter().map(|s| s.to_string()).collect(),
        ));
        for i in 0..10u8 {
            let r = read_from_record(&rec_with(vec![AuxValue::Enum(i)]), &m, Path::new("f"), &w)
                .unwrap();
            let expect = matches!(i, 1..=3);
            assert_eq!(r.end_reason_forced, expect, "{}", r.end_reason);
        }
        // Present: nonzero wins over the default.
        let mut h = Slow5Header::new(1);
        h.aux = standard_aux();
        let m = AuxMap::new(&h, Path::new("f"), &w);
        let mut rec = record_from_pod5(&read(), vec![1, 2, 3], 0, &run("a")).unwrap();
        rec.aux[FORCED] = AuxValue::U8(1);
        assert!(
            read_from_record(&rec, &m, Path::new("f"), &w)
                .unwrap()
                .end_reason_forced
        );
        rec.aux[FORCED] = AuxValue::U8(0);
        rec.aux[END_REASON] = AuxValue::Enum(1);
        assert!(
            !read_from_record(&rec, &m, Path::new("f"), &w)
                .unwrap()
                .end_reason_forced
        );
    }

    #[test]
    fn run_info_header_roundtrip() {
        let w = Warnings::new();
        let mut r = run("acq-1");
        // Collisions: a context key equal to a scalar, one shared by both
        // maps, and empty values; plus a tracking key that is a context-list
        // name while no flat context copy exists.
        r.context_tags = [
            ("protocol_name", "ctx-collides-with-scalar"),
            ("shared", "ctx"),
            ("empty", ""),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        r.tracking_id = [
            ("shared", "trk"),
            ("device_id", "d"),
            ("run_id", "r"),
            ("e", ""),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let pore = PoreType::from("rna004");
        let h = header_for_pod5(&[(r.clone(), pore.clone())], &w).unwrap();
        // Through the text form, as a file would.
        let text = h.to_text().unwrap();
        let h2 = Slow5Header::parse_text(&text, h.version, 1, Path::new("x")).unwrap();
        let spec = &runs_from_header(&h2, Path::new("x"), &w).unwrap()[0];
        assert_eq!(spec.pore_type, pore);
        let i = &spec.info;
        assert_eq!(i.context_tags, r.context_tags);
        assert_eq!(i.tracking_id, r.tracking_id);
        assert_eq!(i.acquisition_id, r.acquisition_id);
        assert_eq!(i.acquisition_start_time, r.acquisition_start_time);
        assert_eq!(i.protocol_start_time, r.protocol_start_time);
        assert_eq!(spec.adc, Some((-4096, 4095)));
        assert_eq!(spec.sample_rate, Some(5000.0));
        for (a, b) in [
            (&i.experiment_name, &r.experiment_name),
            (&i.flow_cell_id, &r.flow_cell_id),
            (&i.flow_cell_product_code, &r.flow_cell_product_code),
            (&i.protocol_name, &r.protocol_name),
            (&i.protocol_run_id, &r.protocol_run_id),
            (&i.sample_id, &r.sample_id),
            (&i.sequencing_kit, &r.sequencing_kit),
            (&i.sequencer_position, &r.sequencer_position),
            (&i.sequencer_position_type, &r.sequencer_position_type),
            (&i.software, &r.software),
            (&i.system_name, &r.system_name),
            (&i.system_type, &r.system_type),
        ] {
            assert_eq!(a, b);
        }
        // Empty maps stay empty even when a context-list name is a tracking key.
        let mut r2 = run("acq-2");
        r2.tracking_id.insert("package".into(), "p".into());
        let h = header_for_pod5(&[(r2.clone(), pore.clone())], &w).unwrap();
        let spec = &runs_from_header(&h, Path::new("x"), &w).unwrap()[0];
        assert!(spec.info.context_tags.is_empty());
        assert_eq!(spec.info.tracking_id, r2.tracking_id);
    }

    fn header_of(attrs: &[(&str, &str)]) -> Slow5Header {
        let mut h = Slow5Header::new(1);
        for (k, v) in attrs {
            h.read_groups[0].insert(k.to_string(), v.to_string());
        }
        h
    }

    #[test]
    fn blue_crab_header_to_run_info() {
        let h = header_of(&[
            ("run_id", "abc"),
            ("exp_script_name", "script"),
            ("exp_start_time", "2022-11-21 12:31:15.335000+00:00"),
            ("device_id", "B"),
            ("device_type", "promethion"),
            ("host_product_serial_number", "SKU"),
            ("host_product_code", "code"),
            ("flow_cell_id", "PBG1"),
            ("sample_frequency", "4000"),
            ("sequencing_kit", "sqk-rna004"),
            ("package", "bream4"),
            ("asic_id", "A1"),
            ("sample_rate", "4000"),
            ("adc_min", "0"),
            ("adc_max", "2047"),
        ]);
        let w = Warnings::new();
        let s = &runs_from_header(&h, Path::new("bc.blow5"), &w).unwrap()[0];
        assert_eq!(s.info.acquisition_id, "abc");
        assert_eq!(s.info.protocol_name, "script");
        assert_eq!(s.info.acquisition_start_time, 1_669_033_875_335);
        assert_eq!(s.info.sequencer_position, "B");
        assert_eq!(s.info.sequencer_position_type, "promethion");
        assert_eq!(s.info.system_name, "SKU");
        assert_eq!(s.info.system_type, "code");
        assert_eq!(s.pore_type.as_str(), "not_set");
        let ctx: BTreeSet<_> = s.info.context_tags.keys().map(String::as_str).collect();
        assert_eq!(
            ctx,
            ["package", "sample_frequency", "sequencing_kit"]
                .into_iter()
                .collect()
        );
        assert_eq!(
            s.info.tracking_id.get("asic_id").map(String::as_str),
            Some("A1")
        );
        assert_eq!(
            s.info.tracking_id.get("device_id").map(String::as_str),
            Some("B")
        );
        assert!(!s.info.tracking_id.contains_key("run_id"));
        assert!(!s.info.tracking_id.contains_key("package"));
        // ADC from the header is used when it matches the digitisation.
        let i = finalize_run_info(s, 2048.0, 4000.0, Path::new("bc.blow5"), "r", &w).unwrap();
        assert_eq!((i.adc_min, i.adc_max, i.sample_rate), (0, 2047, 4000));
    }

    #[test]
    fn f2s_header_to_run_info() {
        // slow5tools f2s of an old FAST5: integer exp_start_time (seconds),
        // device_id, no adc, sample_frequency.
        let h = header_of(&[
            ("run_id", "oldrun"),
            ("exp_start_time", "1479433093"),
            ("device_id", "MN1"),
            ("sample_frequency", "4000"),
            ("exp_script_name", "s"),
        ]);
        let w = Warnings::new();
        let s = &runs_from_header(&h, Path::new("f.slow5"), &w).unwrap()[0];
        assert_eq!(s.info.acquisition_start_time, 1_479_433_093_000);
        assert_eq!(s.info.sequencer_position, "MN1");
        assert_eq!(s.adc, None);
        let i = finalize_run_info(s, 8192.0, 4000.0, Path::new("f.slow5"), "r", &w).unwrap();
        assert_eq!((i.adc_min, i.adc_max, i.sample_rate), (-4096, 4095, 4000));
        assert_eq!(
            w.into_vec().len(),
            1,
            "the synthesised ADC range warns once"
        );
        // An odd digitisation cannot be synthesised.
        let err = finalize_run_info(
            s,
            2047.0,
            4000.0,
            Path::new("f.slow5"),
            "r",
            &Warnings::new(),
        );
        assert!(err.is_err());
    }

    #[test]
    fn timestamps() {
        for (s, ms) in [
            ("2022-11-21T12:31:15.335Z", Some(1_669_033_875_335)),
            ("2022-11-21 12:31:15.335000+00:00", Some(1_669_033_875_335)),
            ("2022-11-21T13:31:15.335999+01:00", Some(1_669_033_875_335)),
            ("2022-11-21T12:31:15Z", Some(1_669_033_875_000)),
            ("1479433093", Some(1_479_433_093_000)),
            ("", None),
            ("yesterday", None),
        ] {
            assert_eq!(parse_ms(s), ms, "{s:?}");
        }
        assert_eq!(
            format_ms(1_669_033_875_335).unwrap(),
            "2022-11-21T12:31:15.335Z"
        );
        assert_eq!(format_ms(0).unwrap(), "1970-01-01T00:00:00.000Z");
        assert_eq!(parse_ms(&format_ms(-1).unwrap()), Some(-1));
    }

    #[test]
    fn read_number_overflow_is_error() {
        let mut r = read();
        r.read_number = i32::MAX as u32 + 1;
        let e = record_from_pod5(&r, vec![1, 2, 3], 0, &run("a")).unwrap_err();
        assert!(
            e.to_string().contains(&r.read_id.hyphenated().to_string()),
            "{e}"
        );

        let mut h = Slow5Header::new(1);
        h.aux = standard_aux();
        let m = AuxMap::new(&h, Path::new("f"), &Warnings::new());
        let mut rec = record_from_pod5(&read(), vec![1, 2, 3], 0, &run("a")).unwrap();
        rec.aux[READ_NUMBER] = AuxValue::I32(-1);
        assert!(read_from_record(&rec, &m, Path::new("f"), &Warnings::new()).is_err());
    }

    #[test]
    fn non_uuid_read_id_is_error_naming_file() {
        let mut h = Slow5Header::new(1);
        h.aux = standard_aux();
        let m = AuxMap::new(&h, Path::new("my_file.blow5"), &Warnings::new());
        let mut rec = record_from_pod5(&read(), vec![1, 2, 3], 0, &run("a")).unwrap();
        for bad in [
            "r1",
            "zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz",
            "12345678123412341234123456789012",
        ] {
            rec.read_id = bad.into();
            let e = read_from_record(&rec, &m, Path::new("my_file.blow5"), &Warnings::new())
                .unwrap_err();
            assert!(matches!(e, Error::NotUuid { .. }));
            assert!(e.to_string().contains("my_file.blow5"), "{e}");
        }
    }

    #[test]
    fn header_value_with_tab_is_sanitized() {
        let w = Warnings::new();
        let mut r = run("a\tb");
        r.experiment_name = "x\ny\rz".into();
        r.sample_id = ".".into();
        let h = header_for_pod5(&[(r, PoreType::from("p"))], &w).unwrap();
        assert_eq!(h.read_groups[0]["acquisition_id"], "a b");
        assert_eq!(h.read_groups[0]["experiment_name"], "x y z");
        let text = h.to_text().unwrap();
        assert!(Slow5Header::parse_text(&text, h.version, 1, Path::new("x")).is_ok());
        let warned = w.into_vec();
        assert!(warned.iter().any(|(m, _)| m.contains("experiment_name")));
        assert!(warned.iter().any(|(m, _)| m.contains("sample_id")));
    }
}
