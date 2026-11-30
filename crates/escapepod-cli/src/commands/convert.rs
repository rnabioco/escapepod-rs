//! `escpod convert`: POD5 <-> SLOW5/BLOW5.
//!
//! Thin wrapper over `escapepod_slow5::convert`. The direction is decided from
//! the output extension and the inputs, never from a flag; this module only
//! validates that decision, sizes the progress bar, and reports.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use clap::ValueEnum;
use escapepod_signal::pod5::{Durability, Reader};
use escapepod_slow5::codec::{RecordCompression, SignalCompression};
use escapepod_slow5::convert::{
    ConvertOptions, ConvertReport, pod5_to_slow5, slow5_to_pod5, slow5_to_slow5,
};
use tracing::{info, warn};

use crate::progress::create_progress_bar;
use crate::style;
use crate::util::{check_output_not_input, check_output_writable, collect_inputs};

#[derive(Clone, Copy, Debug, ValueEnum)]
#[value(rename_all = "kebab-case")]
pub enum RecordCodec {
    None,
    Zlib,
    Zstd,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
#[value(rename_all = "kebab-case")]
pub enum SignalCodec {
    None,
    SvbZd,
    ExZd,
}

#[derive(clap::Args)]
#[command(after_help = "\
The direction follows from the output extension (.pod5, .blow5 or .slow5) and
the inputs:
  *.pod5 inputs     -> .blow5/.slow5 output   POD5 to SLOW5
  *.blow5/*.slow5   -> .pod5 output           SLOW5 to POD5
  one .blow5/.slow5 -> .blow5/.slow5 output   re-encode with other codecs

Directories are expanded recursively to the input extensions for the direction.
Output order equals input order. The defaults are zstd + svb-zd.
slow5tools built without zstd (e.g. bioconda 1.5.0) cannot read zstd; use
`-c zlib` for a file every tool reads.

Examples:
  escpod convert run/*.pod5 -o run.blow5
  escpod convert run.blow5 -o run.pod5
  escpod convert run.pod5 -o run.blow5 -c zstd -s ex-zd --index
  escpod convert run.blow5 -o run.slow5          Re-encode as ASCII SLOW5
")]
pub struct ConvertArgs {
    /// Input files and/or directories
    #[arg(required = true, value_name = "INPUTS")]
    pub inputs: Vec<PathBuf>,

    /// Output file (.pod5, .blow5 or .slow5)
    #[arg(short, long, required = true, value_name = "FILE")]
    pub output: PathBuf,

    /// Record compression (.blow5 output only) [default: zstd]
    #[arg(short = 'c', long, value_enum, value_name = "CODEC")]
    pub record_compression: Option<RecordCodec>,

    /// Signal compression (.blow5 output only) [default: svb-zd]
    #[arg(short = 's', long, value_enum, value_name = "CODEC")]
    pub signal_compression: Option<SignalCodec>,

    /// Also write <OUTPUT>.idx (.blow5/.slow5 output only)
    #[arg(long)]
    pub index: bool,

    /// Number of threads for parallel processing (default: 16, or all available CPUs if fewer)
    #[arg(short = 't', long, visible_short_alias = 'j', value_name = "N")]
    pub threads: Option<usize>,

    /// Overwrite the output file if it already exists
    #[arg(short, long)]
    pub force: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutKind {
    Pod5,
    Blow5,
    Slow5,
}

impl OutKind {
    fn of(path: &Path) -> anyhow::Result<Self> {
        match path.extension().and_then(|e| e.to_str()) {
            Some("pod5") => Ok(Self::Pod5),
            Some("blow5") => Ok(Self::Blow5),
            Some("slow5") => Ok(Self::Slow5),
            _ => bail!(
                "Output {} must end in .pod5, .blow5 or .slow5",
                path.display()
            ),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Plan {
    Pod5ToSlow5(Vec<PathBuf>),
    Slow5ToPod5(Vec<PathBuf>),
    Slow5ToSlow5(PathBuf),
}

fn ext_is(path: &Path, exts: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| exts.contains(&e))
}

const POD5_TO_POD5: &str =
    "POD5 to POD5 is not a conversion; use `escpod merge` to combine POD5 files";
const MIXED: &str = "Inputs mix POD5 and SLOW5/BLOW5 files; convert one family at a time";

/// Decide the direction and expand the inputs.
fn plan(inputs: &[PathBuf], out: OutKind) -> anyhow::Result<Plan> {
    let slow5_ext = ["blow5", "slow5"];
    let is_slow5_file = |p: &PathBuf| p.is_file() && ext_is(p, &slow5_ext);
    let is_pod5_file = |p: &PathBuf| p.is_file() && ext_is(p, &["pod5"]);

    let any_slow5 = inputs.iter().any(is_slow5_file);
    let any_pod5 = inputs.iter().any(is_pod5_file);
    if any_slow5 && any_pod5 {
        bail!(MIXED);
    }

    if out == OutKind::Pod5 {
        if any_pod5 {
            bail!(POD5_TO_POD5);
        }
        return Ok(Plan::Slow5ToPod5(collect_inputs(
            inputs,
            &slow5_ext,
            "SLOW5/BLOW5",
        )?));
    }

    // SLOW5-family output. A directory can only mean POD5 here, so every
    // input being a SLOW5 file is what selects the re-encode.
    if any_slow5 {
        if !inputs.iter().all(is_slow5_file) {
            bail!(MIXED);
        }
        let files = collect_inputs(inputs, &slow5_ext, "SLOW5/BLOW5")?;
        if files.len() != 1 {
            bail!(
                "SLOW5 to SLOW5 re-encodes exactly one input file, got {}",
                files.len()
            );
        }
        return Ok(Plan::Slow5ToSlow5(files.into_iter().next().unwrap()));
    }
    Ok(Plan::Pod5ToSlow5(collect_inputs(
        inputs,
        &["pod5"],
        "POD5",
    )?))
}

fn record_codec(c: RecordCodec) -> RecordCompression {
    match c {
        RecordCodec::None => RecordCompression::None,
        RecordCodec::Zlib => RecordCompression::Zlib,
        RecordCodec::Zstd => RecordCompression::Zstd,
    }
}

fn signal_codec(c: SignalCodec) -> SignalCompression {
    match c {
        SignalCodec::None => SignalCompression::None,
        SignalCodec::SvbZd => SignalCompression::SvbZd,
        SignalCodec::ExZd => SignalCompression::ExZd,
    }
}

fn idx_path(output: &Path) -> PathBuf {
    let mut s = output.as_os_str().to_owned();
    s.push(".idx");
    PathBuf::from(s)
}

/// Total reads across POD5 inputs (the progress bar's length).
fn pod5_total(files: &[PathBuf]) -> anyhow::Result<u64> {
    let mut total = 0u64;
    for f in files {
        let reader = Reader::open(f).with_context(|| format!("cannot open {}", f.display()))?;
        total += reader
            .read_count()
            .with_context(|| format!("cannot count reads in {}", f.display()))?
            as u64;
    }
    Ok(total)
}

fn bytes_total(files: &[PathBuf]) -> anyhow::Result<u64> {
    let mut total = 0u64;
    for f in files {
        total += std::fs::metadata(f)
            .with_context(|| format!("cannot stat {}", f.display()))?
            .len();
    }
    Ok(total)
}

pub fn run(args: ConvertArgs, durability: Durability) -> anyhow::Result<()> {
    let out_kind = OutKind::of(&args.output)?;
    if out_kind != OutKind::Blow5
        && (args.record_compression.is_some() || args.signal_compression.is_some())
    {
        bail!("--record-compression and --signal-compression apply to .blow5 output only");
    }
    if args.index && out_kind == OutKind::Pod5 {
        bail!("--index applies to .blow5/.slow5 output only");
    }

    let plan = plan(&args.inputs, out_kind)?;
    let (inputs, what): (Vec<PathBuf>, &str) = match &plan {
        Plan::Pod5ToSlow5(f) => (f.clone(), "POD5 to SLOW5"),
        Plan::Slow5ToPod5(f) => (f.clone(), "SLOW5 to POD5"),
        Plan::Slow5ToSlow5(f) => (vec![f.clone()], "SLOW5 to SLOW5"),
    };

    check_output_writable(&args.output, args.force)?;
    check_output_not_input(&args.output, &inputs)?;
    let idx = idx_path(&args.output);
    if args.index {
        check_output_writable(&idx, args.force)?;
    }

    let opts = ConvertOptions {
        record: record_codec(args.record_compression.unwrap_or(RecordCodec::Zstd)),
        signal: signal_codec(args.signal_compression.unwrap_or(SignalCodec::SvbZd)),
        index: args.index,
        durability,
    };

    info!(
        "{} {} file(s) to {} ({what})",
        style::action("Converting"),
        style::count(inputs.len()),
        style::path(args.output.display()),
    );

    let (total, unit) = match plan {
        Plan::Pod5ToSlow5(_) => (pod5_total(&inputs)?, "Reads"),
        _ => (bytes_total(&inputs)?, "Bytes"),
    };
    let pb = create_progress_bar(total, unit)?;
    let tick = |n: u64| pb.inc(n);

    let started = std::time::Instant::now();
    let result = match &plan {
        Plan::Pod5ToSlow5(f) => pod5_to_slow5(f, &args.output, &opts, &tick),
        Plan::Slow5ToPod5(f) => slow5_to_pod5(f, &args.output, &opts, &tick),
        Plan::Slow5ToSlow5(f) => slow5_to_slow5(f, &args.output, &opts, &tick),
    };
    pb.finish_and_clear();
    let report = result?;
    summarize(
        &report,
        &args.output,
        args.index.then_some(idx.as_path()),
        started.elapsed(),
    );
    Ok(())
}

fn summarize(
    report: &ConvertReport,
    output: &Path,
    idx: Option<&Path>,
    elapsed: std::time::Duration,
) {
    info!(
        "{} {} reads into {} in {:.1}s",
        style::action("Converted"),
        style::count(report.reads_written),
        style::path(output.display()),
        elapsed.as_secs_f64(),
    );
    if let Some(idx) = idx {
        info!(
            "{} {}",
            style::action("Indexed"),
            style::path(idx.display())
        );
    }
    if report.duplicates_skipped > 0 {
        info!(
            "{} {} duplicate reads",
            style::note_label("Skipped"),
            style::warning(report.duplicates_skipped)
        );
    }
    for (msg, n) in &report.warnings {
        warn!("{msg} (x{n})");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(dir: &Path, name: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, b"x").unwrap();
        p
    }

    #[test]
    fn output_extension_is_exact() {
        assert!(OutKind::of(Path::new("a.pod5")).is_ok());
        assert!(OutKind::of(Path::new("a.blow5")).is_ok());
        assert!(OutKind::of(Path::new("a.slow5")).is_ok());
        assert!(OutKind::of(Path::new("a.blow5.gz")).is_err());
        assert!(OutKind::of(Path::new("a")).is_err());
    }

    #[test]
    fn direction_rules() {
        let d = tempfile::tempdir().unwrap();
        let p = touch(d.path(), "a.pod5");
        let b = touch(d.path(), "b.blow5");
        let s = touch(d.path(), "c.slow5");

        assert_eq!(
            plan(std::slice::from_ref(&p), OutKind::Blow5).unwrap(),
            Plan::Pod5ToSlow5(vec![p.clone()])
        );
        assert_eq!(
            plan(&[b.clone(), s.clone()], OutKind::Pod5).unwrap(),
            Plan::Slow5ToPod5(vec![b.clone(), s.clone()])
        );
        assert_eq!(
            plan(std::slice::from_ref(&b), OutKind::Slow5).unwrap(),
            Plan::Slow5ToSlow5(b.clone())
        );
        assert!(plan(&[b.clone(), s.clone()], OutKind::Blow5).is_err());
        assert!(plan(&[p.clone(), b.clone()], OutKind::Pod5).is_err());
        assert!(plan(&[p.clone(), b], OutKind::Blow5).is_err());
        assert!(plan(&[p], OutKind::Pod5).is_err());
    }

    #[test]
    fn idx_path_appends() {
        assert_eq!(
            idx_path(Path::new("x/a.blow5")),
            PathBuf::from("x/a.blow5.idx")
        );
    }
}
