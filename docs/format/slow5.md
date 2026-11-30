# SLOW5 / BLOW5 and how POD5 maps onto it

SLOW5 is the text format and BLOW5 its binary, compressed form, from the
[slow5lib](https://github.com/hasindu2008/slow5lib) project. `escapepod-slow5`
reads and writes both (file format 0.2.0, the version slow5lib 1.5.0 writes;
1.0.0 is read as an alias) and converts between them and POD5. This page
describes the file format as escapepod writes it and the field mapping used by
the conversions.

## BLOW5 layout

```
BLOW5\1  <version u8 x3>  <record compression u8>  <num read groups u32>
<signal compression u8>  (zero padding to byte 64)  <header size u32>
<header text>
<record: u64 size + body> ...
5WOLB
```

The trailing `5WOLB` marker is required; a file without it (or with bytes
after it) is reported as truncated, with the file name in the message.

Header text is one `@attribute<TAB>value-per-read-group` line per attribute,
sorted by byte order, followed by the column-types and column-names lines. An
empty or absent value is written as `.` and reads back as an empty string.

A record body holds the read id, read group, digitisation, offset, range,
sampling rate, the signal, then one value per auxiliary field in header order.
The body is consumed exactly.

### Compression

| Layer | Codecs | Notes |
|---|---|---|
| Record | `none`, `zlib`, `zstd` | `zlib` is RFC 1950, one stream per record (not gzip). `zstd` writes the content size in each frame, as slow5lib requires. |
| Signal | `none`, `svb-zd`, `ex-zd` | `svb-zd` is zigzag deltas in streamvbyte form. `ex-zd` quantises and stores exceptions separately; it cannot encode an empty signal. |

The default is `zstd` + `svb-zd`. Not every reader supports `zstd`: as observed,
the bioconda slow5tools 1.5.0 in the pixi env is built without it ("slow5lib has
not been compiled with zstd support") and cannot read default output; the pyslow5 1.5.0 in the same env does read it,
and other pyslow5 builds were not tested. `-c zlib` (slow5tools' own default) is the
portable choice.

POD5's VBZ is a different codec at every layer, so conversion always decodes
and re-encodes the signal.

### The `.idx` index

`<file>.idx` lists each read id with its byte offset and size. Conversion can
write one (`--index`); readers here walk the file sequentially and never
consult it.

## Field mapping

### Reads

| POD5 | SLOW5 | Notes |
|---|---|---|
| `read_id` | `read_id` | Lowercase hyphenated UUID. Converting to POD5 requires 36 characters that parse as a UUID. |
| run + `pore_type` | `read_group` | One read group per distinct `(acquisition_id, pore_type)`, in order of first appearance across the inputs. |
| `adc_max - adc_min + 1` | `digitisation` | |
| `calibration_offset` | `offset` | f32 to f64. |
| `calibration_scale` | `range` | `scale * digitisation`. Exact in both directions (f32 has 24 mantissa bits). |
| run `sample_rate` | `sampling_rate` | Must be an integer in 0..=65535 and constant within a run when converting to POD5. |
| signal | `raw_signal` | The decoded length must equal `num_samples`. |
| `channel` | `channel_number` (`char*`) | Decimal string; any integer type is accepted on input. |
| `well` | `start_mux` | |
| `read_number` | `read_number` (`int32_t`) | Values above `i32::MAX` are an error; negative values are an error going back. |
| `start_sample` | `start_time` | |
| `median_before` | `median_before` | |
| `end_reason` | `end_reason` (`enum`) | Labels in POD5 order: `unknown, mux_change, unblock_mux_change, data_service_unblock_mux_change, signal_positive, signal_negative, api_request, device_data_error, analysis_config_change, paused`. Matched by name on input; `partial` and unrecognised labels become `unknown` (one warning per label); an integer-typed field is read as the ONT ordinal. |
| `end_reason_forced` | `end_reason_forced` (`uint8_t`) | An escpod addition using POD5's column name. When a file lacks it, it is true for `mux_change`, `unblock_mux_change` and `data_service_unblock_mux_change`. |
| `tracked_scaling_{shift,scale}`, `predicted_scaling_{shift,scale}`, `time_since_mux_change`, `open_pore_level`, `expected_open_pore_level`, `selected_read_level` | same names (`float`) | Absent on input: NaN. |
| `num_reads_since_mux_change` | `uint32_t` | Absent: 0. |
| `num_minknow_events` | `uint64_t` | Absent: 0. |

The auxiliary fields are, in order: `channel_number`, `median_before`,
`read_number`, `start_mux`, `start_time`, `end_reason`, the four scaling
fields, `num_reads_since_mux_change`, `time_since_mux_change`,
`num_minknow_events`, `open_pore_level`, `expected_open_pore_level`,
`selected_read_level`, `end_reason_forced`. Fields a SLOW5 file lacks take the
defaults above (a warning for `channel_number`, `start_mux`, `read_number`,
`start_time` and `median_before`; one info line per file for the rest);
fields not in this list are dropped with one warning per file and field.

### Run info (per read group)

| POD5 `RunInfoData` | Header attribute written | Read back from, in order of precedence |
|---|---|---|
| `acquisition_id` | `acquisition_id` and `run_id` | `acquisition_id`, `run_id`, else `<file stem>:rg<N>` with a warning |
| `acquisition_start_time` | RFC 3339 UTC with milliseconds (`2022-11-21T12:31:15.335Z`) | `acquisition_start_time`, `exp_start_time` |
| `protocol_start_time` | same | `protocol_start_time` |
| `adc_max`, `adc_min` | same names | Used when `adc_max - adc_min + 1` equals the digitisation. Otherwise, for an even digitisation up to 65536, `(-d/2, d/2-1)` with a warning. |
| `sample_rate` | `sample_rate` | The records' `sampling_rate` is authoritative; a differing header value warns. |
| `experiment_name`, `flow_cell_id`, `flow_cell_product_code`, `protocol_run_id`, `sample_id`, `sequencing_kit`, `software` | same names | same names |
| `protocol_name`, `sequencer_position`, `sequencer_position_type`, `system_name`, `system_type` | same names | same names, else `exp_script_name`, `device_id`, `device_type`, `host_product_serial_number`, `host_product_code` |
| `context_tags` | `context_tags.<k>`, plus a flat `<k>` when that name is free | The `context_tags.*` attributes when present; otherwise blue-crab's context keys that are present |
| `tracking_id` | `tracking_id.<k>`, plus a flat `<k>` when that name is free | The `tracking_id.*` attributes when present; otherwise every remaining non-scalar header key |
| pore type | `pore_type` | `pore_type`, else `not_set` |

Files written by escapepod also carry `escpod_exact_maps`, which tells readers
the namespaced attributes are the complete maps, so no guessing from flat
names happens. Timestamps accept RFC 3339 (`T` or space separator, any
fractional precision truncated to milliseconds) or a bare integer read as
seconds.

## What does not survive a round trip

- VBZ chunk boundaries and bytes, the POD5 `file_identifier`, footer
  `software` and `pod5_version` are regenerated; samples are exact.
- `.p5s` sidecars are not carried.
- A header value containing TAB, LF or CR is written with spaces (one warning
  per attribute); the value `.` reads back as empty.
- A map key present in one run only reads back as an empty entry in the others.
- ASCII output writes NaN as `.` (it reads back as NaN with the payload lost)
  and refuses infinities.
- A foreign `offset`/`range` is rounded to f32 going to POD5.
- A POD5 cannot be written with no signal at all, so converting a SLOW5 file
  with no samples to POD5 is an error.
- Duplicate read ids across inputs: the first is kept, later ones are skipped
  and counted.
