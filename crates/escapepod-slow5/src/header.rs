//! The SLOW5/BLOW5 header model: file-format version, per-read-group
//! attributes, and the auxiliary-field schema. The header text is shared by
//! BLOW5 and ASCII SLOW5 (slow5lib `slow5.c:859-927,1736-2160`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use crate::error::{Error, Result};

/// A SLOW5 file-format version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Version {
    pub major: u8,
    pub minor: u8,
    pub patch: u8,
}

impl Version {
    /// The version written by slow5lib 1.5.0, and by us.
    pub const WRITE: Version = Version::new(0, 2, 0);
    /// The newest version accepted on read (1.0.0 is an alias of 0.2.0).
    pub const MAX_READ: Version = Version::new(1, 0, 0);

    pub const fn new(major: u8, minor: u8, patch: u8) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Type of one auxiliary field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuxType {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Char,
    Enum(Vec<String>),
    I8Array,
    I16Array,
    I32Array,
    I64Array,
    U8Array,
    U16Array,
    U32Array,
    U64Array,
    F32Array,
    F64Array,
    /// `char*`: a string.
    Str,
    EnumArray(Vec<String>),
}

const SCALARS: [(&str, AuxType); 11] = [
    ("int8_t", AuxType::I8),
    ("int16_t", AuxType::I16),
    ("int32_t", AuxType::I32),
    ("int64_t", AuxType::I64),
    ("uint8_t", AuxType::U8),
    ("uint16_t", AuxType::U16),
    ("uint32_t", AuxType::U32),
    ("uint64_t", AuxType::U64),
    ("float", AuxType::F32),
    ("double", AuxType::F64),
    ("char", AuxType::Char),
];

const ARRAYS: [(&str, AuxType); 11] = [
    ("int8_t*", AuxType::I8Array),
    ("int16_t*", AuxType::I16Array),
    ("int32_t*", AuxType::I32Array),
    ("int64_t*", AuxType::I64Array),
    ("uint8_t*", AuxType::U8Array),
    ("uint16_t*", AuxType::U16Array),
    ("uint32_t*", AuxType::U32Array),
    ("uint64_t*", AuxType::U64Array),
    ("float*", AuxType::F32Array),
    ("double*", AuxType::F64Array),
    ("char*", AuxType::Str),
];

impl AuxType {
    /// The header spelling, e.g. `uint8_t`, `char*`, `enum{a,b}`.
    pub fn type_str(&self) -> String {
        match self {
            AuxType::Enum(l) => format!("enum{{{}}}", l.join(",")),
            AuxType::EnumArray(l) => format!("enum*{{{}}}", l.join(",")),
            other => SCALARS
                .iter()
                .chain(ARRAYS.iter())
                .find(|(_, t)| t == other)
                .map(|(s, _)| (*s).to_string())
                .expect("every non-enum type is in the tables"),
        }
    }

    /// Parse a header type string.
    pub fn parse(s: &str) -> std::result::Result<Self, String> {
        if let Some((_, t)) = SCALARS.iter().chain(ARRAYS.iter()).find(|(n, _)| *n == s) {
            return Ok(t.clone());
        }
        let (array, rest) = if let Some(r) = s.strip_prefix("enum*{") {
            (true, r)
        } else if let Some(r) = s.strip_prefix("enum{") {
            (false, r)
        } else {
            return Err(format!("unknown auxiliary type {s:?}"));
        };
        let body = rest
            .strip_suffix('}')
            .ok_or_else(|| format!("unterminated enum type {s:?}"))?;
        let labels: Vec<String> = body.split(',').map(str::to_string).collect();
        validate_labels(&labels)?;
        Ok(if array {
            AuxType::EnumArray(labels)
        } else {
            AuxType::Enum(labels)
        })
    }
}

fn validate_labels(labels: &[String]) -> std::result::Result<(), String> {
    if labels.is_empty() || labels.len() > 255 {
        return Err(format!(
            "an enum needs 1..=255 labels (255 is the null value), got {}",
            labels.len()
        ));
    }
    let mut seen = BTreeSet::new();
    for l in labels {
        let mut chars = l.chars();
        let ok = match chars.next() {
            Some(c) => {
                (c.is_ascii_alphabetic() || c == '_')
                    && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
            }
            None => false,
        };
        if !ok {
            return Err(format!("enum label {l:?} is not a C identifier"));
        }
        if !seen.insert(l.as_str()) {
            return Err(format!("duplicate enum label {l:?}"));
        }
    }
    Ok(())
}

/// One auxiliary field of the schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuxField {
    pub name: String,
    pub ty: AuxType,
}

const TYPES_PREFIX: &str = "#char*\tuint32_t\tdouble\tdouble\tdouble\tdouble\tuint64_t\tint16_t*";
const NAMES_PREFIX: &str =
    "#read_id\tread_group\tdigitisation\toffset\trange\tsampling_rate\tlen_raw_signal\traw_signal";

/// The header: version, attributes per read group, and the aux schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slow5Header {
    pub version: Version,
    /// One map per read group. An attribute present in some groups only is
    /// written as `.` in the others, and reads back as an empty string.
    pub read_groups: Vec<BTreeMap<String, String>>,
    pub aux: Vec<AuxField>,
}

impl Slow5Header {
    /// A header with `n` empty read groups at the version we write.
    pub fn new(num_read_groups: usize) -> Self {
        Self {
            version: Version::WRITE,
            read_groups: vec![BTreeMap::new(); num_read_groups],
            aux: Vec::new(),
        }
    }

    /// The header text as stored in BLOW5 (no version / read-group lines).
    pub fn to_text(&self) -> Result<String> {
        let mut names_seen = BTreeSet::new();
        for f in &self.aux {
            if f.name.is_empty() || f.name.contains(['\t', '\n', '\r']) {
                return Err(Error::Invalid(format!(
                    "invalid auxiliary field name {:?}",
                    f.name
                )));
            }
            if !names_seen.insert(f.name.as_str()) {
                return Err(Error::Invalid(format!(
                    "duplicate auxiliary field name {:?}",
                    f.name
                )));
            }
            if let AuxType::Enum(l) | AuxType::EnumArray(l) = &f.ty {
                validate_labels(l)
                    .map_err(|e| Error::Invalid(format!("auxiliary field {:?}: {e}", f.name)))?;
            }
        }

        let keys: BTreeSet<&str> = self
            .read_groups
            .iter()
            .flat_map(|g| g.keys().map(String::as_str))
            .collect();

        let mut out = String::new();
        for key in keys {
            if key.is_empty() || key.contains(['\t', '\n', '\r']) {
                return Err(Error::Invalid(format!(
                    "invalid header attribute name {key:?}"
                )));
            }
            out.push('@');
            out.push_str(key);
            let mut warned_ws = false;
            let mut warned_dot = false;
            for g in &self.read_groups {
                out.push('\t');
                match g.get(key).map(String::as_str) {
                    None | Some("") => out.push('.'),
                    Some(v) if v.contains(['\t', '\n', '\r']) => {
                        if !warned_ws {
                            tracing::warn!(
                                attribute = key,
                                "header value contains TAB/LF/CR; replaced by a space"
                            );
                            warned_ws = true;
                        }
                        out.extend(v.chars().map(|c| {
                            if matches!(c, '\t' | '\n' | '\r') {
                                ' '
                            } else {
                                c
                            }
                        }));
                    }
                    Some(v) => {
                        if v == "." && !warned_dot {
                            tracing::warn!(
                                attribute = key,
                                "header value \".\" reads back as an empty string"
                            );
                            warned_dot = true;
                        }
                        out.push_str(v);
                    }
                }
            }
            out.push('\n');
        }

        out.push_str(TYPES_PREFIX);
        for f in &self.aux {
            out.push('\t');
            out.push_str(&f.ty.type_str());
        }
        out.push('\n');
        out.push_str(NAMES_PREFIX);
        for f in &self.aux {
            out.push('\t');
            out.push_str(&f.name);
        }
        out.push('\n');
        Ok(out)
    }

    /// Parse BLOW5 header text. `path` is only used in error messages.
    ///
    /// The text must be exactly the attribute lines, the types line and the
    /// names line, each LF-terminated, with nothing after.
    pub fn parse_text(
        text: &str,
        version: Version,
        num_read_groups: u32,
        path: &Path,
    ) -> Result<Self> {
        let bad = |detail: String| Error::Header {
            path: path.to_path_buf(),
            detail,
        };
        let n = num_read_groups as usize;
        if n == 0 {
            return Err(bad("zero read groups".into()));
        }
        let body = text
            .strip_suffix('\n')
            .ok_or_else(|| bad("header text does not end with a newline".into()))?;
        let mut lines = body.split('\n').peekable();

        let mut read_groups: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); n];
        let mut seen = BTreeSet::new();
        while let Some(line) = lines.peek() {
            let Some(rest) = line.strip_prefix('@') else {
                break;
            };
            let mut it = rest.split('\t');
            let name = it.next().unwrap_or_default();
            if name.is_empty() {
                return Err(bad("empty attribute name".into()));
            }
            if !seen.insert(name.to_string()) {
                return Err(bad(format!("duplicate attribute {name:?}")));
            }
            let values: Vec<&str> = it.collect();
            if values.len() != n {
                return Err(bad(format!(
                    "attribute {name:?} has {} values for {n} read groups",
                    values.len()
                )));
            }
            for (g, v) in read_groups.iter_mut().zip(values) {
                let v = if v == "." { "" } else { v };
                g.insert(name.to_string(), v.to_string());
            }
            lines.next();
        }

        let types_line = lines
            .next()
            .ok_or_else(|| bad("missing column-types line".into()))?;
        let names_line = lines
            .next()
            .ok_or_else(|| bad("missing column-names line".into()))?;
        if let Some(extra) = lines.next() {
            return Err(bad(format!("unexpected line after the header: {extra:?}")));
        }

        let type_tail = tail_fields(types_line, TYPES_PREFIX)
            .ok_or_else(|| bad("column-types line does not match the SLOW5 schema".into()))?;
        let name_tail = tail_fields(names_line, NAMES_PREFIX)
            .ok_or_else(|| bad("column-names line does not match the SLOW5 schema".into()))?;
        if type_tail.len() != name_tail.len() {
            return Err(bad(format!(
                "{} auxiliary types but {} auxiliary names",
                type_tail.len(),
                name_tail.len()
            )));
        }
        let mut aux = Vec::with_capacity(name_tail.len());
        let mut names = BTreeSet::new();
        for (t, name) in type_tail.iter().zip(&name_tail) {
            if name.is_empty() {
                return Err(bad("empty auxiliary field name".into()));
            }
            if !names.insert(*name) {
                return Err(bad(format!("duplicate auxiliary field {name:?}")));
            }
            let ty = AuxType::parse(t).map_err(|e| bad(format!("field {name:?}: {e}")))?;
            aux.push(AuxField {
                name: (*name).to_string(),
                ty,
            });
        }

        Ok(Self {
            version,
            read_groups,
            aux,
        })
    }
}

/// The tab-separated fields after a fixed `prefix`, or `None` when the line
/// does not start with it.
fn tail_fields<'a>(line: &'a str, prefix: &str) -> Option<Vec<&'a str>> {
    let rest = line.strip_prefix(prefix)?;
    if rest.is_empty() {
        return Some(Vec::new());
    }
    let rest = rest.strip_prefix('\t')?;
    Some(rest.split('\t').collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// §c1 `STANDARD_AUX` (declared with the mapping layer in a later change).
    fn standard_aux() -> Vec<AuxField> {
        let end_reason: Vec<String> = [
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
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let f = |n: &str, ty: AuxType| AuxField {
            name: n.to_string(),
            ty,
        };
        vec![
            f("channel_number", AuxType::Str),
            f("median_before", AuxType::F64),
            f("read_number", AuxType::I32),
            f("start_mux", AuxType::U8),
            f("start_time", AuxType::U64),
            f("end_reason", AuxType::Enum(end_reason)),
            f("tracked_scaling_shift", AuxType::F32),
            f("tracked_scaling_scale", AuxType::F32),
            f("predicted_scaling_shift", AuxType::F32),
            f("predicted_scaling_scale", AuxType::F32),
            f("num_reads_since_mux_change", AuxType::U32),
            f("time_since_mux_change", AuxType::F32),
            f("num_minknow_events", AuxType::U64),
            f("open_pore_level", AuxType::F32),
            f("expected_open_pore_level", AuxType::F32),
            f("selected_read_level", AuxType::F32),
            f("end_reason_forced", AuxType::U8),
        ]
    }

    fn one_group() -> Slow5Header {
        let mut h = Slow5Header::new(1);
        h.read_groups[0].insert("run_id".into(), "abc".into());
        h
    }

    #[test]
    fn pinned_header_text_lengths() {
        let text = one_group().to_text().unwrap();
        assert_eq!(text.len(), 160);
        assert!(text.starts_with("@run_id\tabc\n"));
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        assert_eq!(lines[0].len(), 12);
        assert_eq!(lines[1].len(), 62);
        assert_eq!(lines[2].len(), 86);
    }

    #[test]
    fn parse_round_trip() {
        let mut h = Slow5Header::new(2);
        h.read_groups[0].insert("run_id".into(), "a".into());
        h.read_groups[1].insert("run_id".into(), "b".into());
        h.read_groups[1].insert("only_second".into(), "x".into());
        h.aux = standard_aux();
        let text = h.to_text().unwrap();
        let back = Slow5Header::parse_text(&text, Version::WRITE, 2, Path::new("t")).unwrap();
        // The attribute missing from group 0 reads back as an empty value.
        h.read_groups[0].insert("only_second".into(), String::new());
        assert_eq!(back, h);
        assert_eq!(back.to_text().unwrap(), text);
    }

    #[test]
    fn attributes_sorted_by_bytes() {
        let mut h = Slow5Header::new(1);
        for k in ["b", "B", "a", "_x", "a_b", "aa"] {
            h.read_groups[0].insert(k.into(), "1".into());
        }
        let text = h.to_text().unwrap();
        let keys: Vec<&str> = text
            .lines()
            .take_while(|l| l.starts_with('@'))
            .map(|l| l[1..].split('\t').next().unwrap())
            .collect();
        assert_eq!(keys, ["B", "_x", "a", "a_b", "aa", "b"]);
    }

    #[test]
    fn standard_aux_lines_exact() {
        let mut h = Slow5Header::new(1);
        h.aux = standard_aux();
        let text = h.to_text().unwrap();
        let mut lines = text.lines();
        assert_eq!(
            lines.next().unwrap(),
            "#char*\tuint32_t\tdouble\tdouble\tdouble\tdouble\tuint64_t\tint16_t*\t\
             char*\tdouble\tint32_t\tuint8_t\tuint64_t\t\
             enum{unknown,mux_change,unblock_mux_change,data_service_unblock_mux_change,\
             signal_positive,signal_negative,api_request,device_data_error,\
             analysis_config_change,paused}\t\
             float\tfloat\tfloat\tfloat\tuint32_t\tfloat\tuint64_t\tfloat\tfloat\tfloat\tuint8_t"
        );
        assert_eq!(
            lines.next().unwrap(),
            "#read_id\tread_group\tdigitisation\toffset\trange\tsampling_rate\t\
             len_raw_signal\traw_signal\t\
             channel_number\tmedian_before\tread_number\tstart_mux\tstart_time\tend_reason\t\
             tracked_scaling_shift\ttracked_scaling_scale\tpredicted_scaling_shift\t\
             predicted_scaling_scale\tnum_reads_since_mux_change\ttime_since_mux_change\t\
             num_minknow_events\topen_pore_level\texpected_open_pore_level\t\
             selected_read_level\tend_reason_forced"
        );
        assert!(lines.next().is_none());
    }

    #[test]
    fn empty_and_missing_values_are_dot() {
        let mut h = Slow5Header::new(2);
        h.read_groups[0].insert("k".into(), String::new());
        h.read_groups[1].insert("other".into(), "v".into());
        let text = h.to_text().unwrap();
        assert!(text.contains("@k\t.\t.\n"), "{text:?}");
        assert!(text.contains("@other\t.\tv\n"), "{text:?}");
    }

    #[test]
    fn aux_type_strings_round_trip() {
        for (s, _) in SCALARS.iter().chain(ARRAYS.iter()) {
            assert_eq!(AuxType::parse(s).unwrap().type_str(), *s);
        }
        for s in ["enum{a}", "enum{a,b_1,_c}", "enum*{x,y}"] {
            assert_eq!(AuxType::parse(s).unwrap().type_str(), s);
        }
    }

    #[test]
    fn rejects_bad_types_and_headers() {
        for s in [
            "enum{}",
            "enum{a,a}",
            "enum{1a}",
            "enum{a b}",
            "enum{a",
            "int128_t",
            "",
        ] {
            assert!(AuxType::parse(s).is_err(), "{s:?}");
        }
        let p = Path::new("t");
        let v = Version::WRITE;
        let good = one_group().to_text().unwrap();
        assert!(Slow5Header::parse_text(&good, v, 1, p).is_ok());
        // wrong value count, duplicate attribute, trailing line, no final LF,
        // type/name count mismatch, duplicate aux name, zero groups.
        assert!(Slow5Header::parse_text(&good, v, 2, p).is_err());
        let dup_attr = good.replace("@run_id\tabc\n", "@r\ta\n@r\tb\n");
        assert!(Slow5Header::parse_text(&dup_attr, v, 1, p).is_err());
        assert!(Slow5Header::parse_text(&format!("{good}x\n"), v, 1, p).is_err());
        assert!(Slow5Header::parse_text(good.trim_end(), v, 1, p).is_err());
        let mismatch = good.replacen("int16_t*\n", "int16_t*\tfloat\n", 1);
        assert!(Slow5Header::parse_text(&mismatch, v, 1, p).is_err());
        let dup = good
            .replacen("int16_t*\n", "int16_t*\tfloat\tfloat\n", 1)
            .replacen("raw_signal\n", "raw_signal\ta\ta\n", 1);
        assert!(Slow5Header::parse_text(&dup, v, 1, p).is_err());
        assert!(Slow5Header::parse_text(&good, v, 0, p).is_err());
    }

    #[test]
    fn duplicate_aux_names_refused_on_write() {
        let mut h = Slow5Header::new(1);
        h.aux = vec![
            AuxField {
                name: "a".into(),
                ty: AuxType::U8,
            },
            AuxField {
                name: "a".into(),
                ty: AuxType::U8,
            },
        ];
        assert!(h.to_text().is_err());
    }

    #[test]
    fn whitespace_in_values_replaced() {
        let mut h = Slow5Header::new(1);
        h.read_groups[0].insert("k".into(), "a\tb\nc".into());
        assert!(h.to_text().unwrap().contains("@k\ta b c\n"));
    }
}
