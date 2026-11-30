# BLOW5 foreign fixtures

Eight reads (the first eight read ids, sorted, of
`crates/escapepod-classify/tests/fixtures/trna_reads.pod5`), written by tools
other than this crate. `tests/foreign_fixtures.rs` decodes them and compares
them with `s5t_view.slow5`, an ASCII dump parsed by an independent splitter.

Regenerate with (needs the `slow5-compat` pixi environment and an `escpod`
binary; the intermediate POD5 goes to `~/scratch/slow5-fixtures`, never into
the worktree):

    S5T_ZSTD=$HOME/bin/slow5tools \
      srun -p rna -c 4 --mem=8G pixi run -e slow5-compat regen-slow5-fixtures

## Tools

| Tool | Version |
|---|---|
| blue-crab | 0.6.0 (PyPI) |
| slow5tools | 1.5.0, bioconda build `hc820af4_0` (all non-zstd files, ASCII view, `.idx`) |
| slow5tools (zstd) | 1.1.0 (`~/bin/slow5tools`, `s5t_zstd_svbzd.blow5` only) |

The bioconda slow5tools 1.5.0 binary is compiled **without zstd**: it prints
"slow5lib has not been compiled with zstd support" on any `-c zstd`, although
its recipe runs `install-zstd.sh` and `./configure --enable-localzstd`. So
`s5t_zstd_svbzd.blow5` comes from a zstd-capable 1.1.0 (the format is the same;
svb-zd and the zstd record codec have not changed since), and
`s5t_zstd_exzd.blow5` (zstd + ex-zd) is **not** committed: no available tool can
write it (1.1.0 has no ex-zd, 1.5.0 has no zstd). Rebuilding slow5tools 1.5.0
from source with zstd would close that gap.

## Files

| File | Producer | Record / signal |
|---|---|---|
| `bc_zlib_svbzd.blow5` | `blue-crab p2s eight.pod5` | zlib / svb-zd |
| `bc_zlib_svbzd.blow5.idx` | `slow5tools index` (1.5.0) | |
| `s5t_zlib_none.blow5` | `slow5tools view -c zlib -s none` (1.5.0) | zlib / none |
| `s5t_zstd_svbzd.blow5` | `slow5tools view -c zstd -s svb-zd` (1.1.0) | zstd / svb-zd |
| `s5t_none_svbzd.blow5` | `slow5tools view -c none -s svb-zd` (1.5.0) | none / svb-zd |
| `s5t_none_exzd.blow5` | `slow5tools view -c none -s ex-zd` (1.5.0) | none / ex-zd |
| `s5t_view.slow5` | `slow5tools view` (1.5.0) | ASCII |

The two `none`-record files feed the byte-identical rewrite test.

## sha256

```
49ed39a7531a51873233571d0d59378da1ec149161ffe600d55703cb5297db15  bc_zlib_svbzd.blow5
34c6ad57ace7e3f5a704e555f2ed54bf0535d5556b8dd5aa969227e0ea2c42f1  bc_zlib_svbzd.blow5.idx
c60478a0e75ddb7697c96d35d99ab43cb8bad46f2a1aef2e9935b2193efb9615  s5t_zlib_none.blow5
0d665f555e380f504c0a44bcedf901e0f46efb609d1d4291858a0eb49b10e8d0  s5t_zstd_svbzd.blow5
e38c916d6413777d3e4dd684a357094303b676737c2d9c9a409f7da8df9bad14  s5t_none_svbzd.blow5
726997b0b0f610064cd1b3967beb061685fcf7d9a742034bf53443e1ccdd9ec6  s5t_none_exzd.blow5
18f83c7d2370b1f08676501d02daae2dec695d850681586b3399b509dc818bcf  s5t_view.slow5
```
