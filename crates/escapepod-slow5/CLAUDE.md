# escapepod-slow5

## Purpose and layering
- SLOW5 (ASCII) / BLOW5 (binary) container I/O and the POD5 <-> SLOW5 conversion, pure Rust. Wire formats are pinned to slow5lib 1.5.0 (file format 0.2.0); the line references in each module's header are the source of truth, not the PDFs.
- Depends on `escapepod-pod5` (reader, writer, types) and nothing else in the workspace. The CLI (`escpod convert`) is a thin wrapper over `convert::{pod5_to_slow5, slow5_to_pod5, slow5_to_slow5}`.
- User-facing format and field-mapping tables: `docs/format/slow5.md`. Keep that page and `mapping.rs` in step.

## Module map
- `codec.rs` — `RecordCompression` (none / zlib / zstd) and `SignalCompression` (none / svb-zd / ex-zd). Encoders append, decoders replace; decoders are strict (trailing bytes, count/payload disagreement, absurd sizes are errors; no allocation is sized from an unchecked length). The only place the `svb` crate is called.
- `header.rs` — `Slow5Header` (per-read-group attributes, aux-field schema), `Version`; the header text shared by BLOW5 and ASCII.
- `record.rs` — in-memory `Record` and its binary body (before record compression). Sentinels (`INT*_MAX`, NaN, 255 for enums) are carried as ordinary numbers and never re-interpreted.
- `blow5.rs` — `Blow5Reader` / `Blow5Writer`. The reader is sequential and never consults the `.idx`; `next_raw_batch` (split into raw records) is separate from `decode_record` so the caller fans the CPU work out.
- `ascii.rs` — ASCII `.slow5` reader/writer.
- `idx.rs` — the `.idx` sidecar (`SLOW5IDX\1` ... `XDI5WOLS`).
- `mapping.rs` — pure functions, no files: POD5 run info <-> read group + header attributes, calibration, aux fields, end reasons.
- `convert.rs` — the three-stage streaming pipelines.
- `error.rs` — every file-related variant carries and prints the path.

## Build, test, bench this crate alone
Root CLAUDE.md "Build baseline and SLURM builds" for the `srun` form.
- `srun -p rna -c 32 --mem=32G pixi run cargo nextest run -p escapepod-slow5`
- `srun -p rna -c 32 --mem=32G pixi run cargo clippy -p escapepod-slow5 --all-targets`
- Interop against the real tools is NOT in nextest: `srun -p rna -c 4 --mem=8G pixi run -e slow5-compat test-slow5-compat` (needs a built `escpod`). Fixtures: `tests/fixtures/README.md`, regenerated with `pixi run -e slow5-compat regen-slow5-fixtures`.
- End to end against blue-crab and slow5tools: `benchmarks/benchmark_convert.sh`; numbers in `benchmarks/README.md`.

## Invariants and traps
- **Version bytes written are always 0.2.0**, in BLOW5, ASCII and the `.idx`. 1.0.0 is accepted on read as an alias of 0.2.0; 0.1.0 is read (the byte after the compression method is padding and the signal is uncompressed), never written. slow5lib 1.5.0 itself writes 0.2.0, so that is what every reader here has been tested against.
- **svb-zd shares nothing with VBZ.** BLOW5's svb-zd is zigzag deltas in streamvbyte form with a `[u32 n]` prefix, via the `svb` crate; POD5's VBZ is SVB16 + zstd in `escapepod_pod5::compression`. Different byte layout at every level, so conversion always decodes and re-encodes the signal; there is no block-level copy across the format boundary. Do not "reuse" `compression::svb16` here.
- **ex-zd** is a self-describing frame that cannot encode an empty signal; the error names the read -> `ex_zd_rejects_empty_signal_naming_read`.
- **Record zlib is RFC 1950 (zlib), one stream per record, not gzip.** zstd writes the content size in every frame (slow5lib needs it to size the buffer).
- **Truncation is an error.** The trailing `5WOLB` marker is required; a missing marker or bytes after it is "truncated", with the file name. Bad magic / unsupported version names the file.
- **Run-info dictionary order.** The POD5 `run_info` dictionary keys the reads table's `run_info` column by position, and arrow-ipc refuses a dictionary that changes between batches, so the writer takes `PredefinedDictionaries` and the run-info *table* must be registered in exactly the dictionary's order. `convert` registers every run up front, in first-appearance order across the inputs, before any read is written. Get it wrong and reads silently belong to the wrong run -> `run_info_table_order_matches_dictionary`.
- **`escpod_exact_maps`.** Files this crate writes carry this header attribute: the namespaced `context_tags.*` / `tracking_id.*` attributes are then the *complete* maps. Without it (blue-crab, slow5tools files) the reader reconstructs the maps from flat attribute names. A key present in one run only reads back as an empty entry in the others.
- **Zstd is the default; bioconda slow5tools 1.5.0 cannot read it.** The package is built without zstd ("slow5lib has not been compiled with zstd support" on any `-c zstd`) although its recipe asks for it; pyslow5 1.5.0 in the same env reads zstd. So the foreign-tool fixtures use zlib, `s5t_zstd_svbzd.blow5` comes from a zstd-capable slow5tools 1.1.0, and there is no foreign zstd+ex-zd fixture at all. `-c zlib` is the portable choice; do not change the default because of one packaging gap.
- **ASCII ambiguity refusals.** `.` means missing, so a `char` or string equal to `.`, or containing TAB/LF/CR, is refused on write rather than altered silently; an infinity is refused; NaN is written as `.` (inside an array, `nan`). Floats are written in Rust's shortest round-trip form (lossless, never an exponent) where slow5tools' `%f` keeps six decimals; our reader is lenient (`str::parse`), slow5lib's accepts only `[0-9.-]`. Header values with TAB/LF/CR are written with spaces and warn (one per attribute) -> `ascii::` tests.
- **Calibration is exact.** `range = scale * digitisation`, with digitisation `adc_max - adc_min + 1`, f32 <-> f64 both ways; a foreign offset/range is rounded to f32 going to POD5. `inconsistent_digitisation_in_run_is_error`.
- **Empty POD5 / empty SLOW5.** An empty POD5 converts to a valid empty BLOW5 (`empty_pod5_writes_valid_empty_blow5`; a POD5 written with no reads has no reads table, which is zero batches, not an error). The reverse is a limitation: the POD5 writer cannot emit a file with no signal at all, so a SLOW5 with no samples to POD5 is an error naming the file.
- **Duplicate read ids across inputs**: first kept, later skipped and counted -> `duplicate_read_ids_are_skipped_and_counted`.
- **Pipelines.** Each conversion is a 3-stage `std::thread::scope` with `sync_channel(2)` hand-offs: one thread reads the source sequentially (single stream — parallel demand paging on BeeGFS is slow, #72), the caller fans CPU work over rayon, one thread owns the writer. Windows are constants (POD5 side 4096 reads or 32 Mi samples; SLOW5 side 4096 records or 64 MiB), no env knobs. Output order equals input order; output goes through an atomic file so an error leaves nothing behind.
- **Fields with no home are dropped with one `warn!` per file and field**, never silently (`docs/format/slow5.md` lists them).
- Round trip: `pod5_slow5_pod5_is_lossless`, `rewrite_uncompressed_fixtures_byte_identical`, `reads_every_slow5tools_fixture`, `blue_crab_fixture_to_pod5`.

## Do not
- Call `svb` or `flate2`/`zstd` for BLOW5 payloads outside `codec.rs`.
- Write gzip where BLOW5 means zlib.
- Write a version other than 0.2.0, or "fix" the zstd default to suit slow5tools 1.5.0.
- Copy POD5/BLOW5 data into the worktree or `tests/`; fixtures here are eight reads (< 1 MiB) generated from `escapepod-classify`'s `trna_reads.pod5`. Larger inputs are symlinked.
- Convert on the login node; `srun -p rna`.
