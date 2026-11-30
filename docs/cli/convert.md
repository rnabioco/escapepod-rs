# escpod convert

Convert between POD5 and [SLOW5/BLOW5](../format/slow5.md), or re-encode a
SLOW5/BLOW5 file with different codecs.

## Usage

```bash
escpod convert <INPUT>... -o <OUTPUT>
```

The output extension must be exactly `.pod5`, `.blow5` or `.slow5`; it, together
with the inputs, decides the direction.

| Output | Inputs | Direction |
|--------|--------|-----------|
| `.blow5` / `.slow5` | POD5 files or directories (expanded to `*.pod5`) | POD5 to SLOW5 |
| `.pod5` | `.blow5` / `.slow5` files or directories (expanded to those) | SLOW5 to POD5 |
| `.blow5` / `.slow5` | exactly one `.blow5` / `.slow5` file | re-encode |

POD5 to POD5 is an error (use [`escpod merge`](merge.md)), as is mixing POD5 and
SLOW5 inputs.

## Options

| Option | Description |
|--------|-------------|
| `-o, --output <FILE>` | Output file (required) |
| `-c, --record-compression <none\|zlib\|zstd>` | Record compression, `.blow5` output only (default `zstd`) |
| `-s, --signal-compression <none\|svb-zd\|ex-zd>` | Signal compression, `.blow5` output only (default `svb-zd`) |
| `--index` | Also write `<OUTPUT>.idx` (`.blow5` / `.slow5` output only) |
| `-t, --threads <N>` | Number of threads (default: 16, capped at available CPUs) |
| `-f, --force` | Overwrite the output file if it exists |

## Behaviour

- Output order equals input order: files in argument order, reads in file order.
- Duplicate read IDs are skipped and counted; lossy mappings are reported as
  warnings with counts. Both are logged to stderr; nothing is written to stdout.
- Output is staged and renamed, so a failed run leaves no partial file. Errors
  name the input file and the read ID or byte offset.
- The defaults are zstd + svb-zd. Some readers lack zstd: as observed, the
  bioconda slow5tools 1.5.0 in this repo's pixi env is built without it and
  refuses these files (the pyslow5 1.5.0 in the same env reads them; other
  pyslow5 builds were not tested). Pass `-c zlib` (slow5tools' own default) for output every tool reads.
- A progress bar counts reads (POD5 input) or input bytes (SLOW5 input).

## Examples

```bash
escpod convert run/*.pod5 -o run.blow5
escpod convert run.blow5 -o run.pod5
escpod convert run.pod5 -o run.blow5 -c zstd -s ex-zd --index
escpod convert run.blow5 -o run.slow5      # ASCII SLOW5
```
