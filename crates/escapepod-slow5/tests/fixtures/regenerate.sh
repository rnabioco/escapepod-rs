#!/usr/bin/env bash
# Regenerate the foreign BLOW5 fixtures. Run through pixi so blue-crab and
# slow5tools 1.5.0 are on PATH, from anywhere:
#
#   srun -p rna -c 4 --mem=8G pixi run -e slow5-compat regen-slow5-fixtures
#
# Environment:
#   ESCPOD   path to an escpod binary (default: ./target/release/escpod, else debug)
#   SCRATCH  working directory for the intermediate POD5 (default: ~/scratch/slow5-fixtures)
#   S5T_ZSTD a slow5tools binary that can write zstd (default: slow5tools). The
#            bioconda slow5tools 1.5.0 build is compiled WITHOUT zstd (its
#            recipe runs install-zstd.sh, but the binary still reports "slow5lib
#            has not been compiled with zstd support"), so point this at any
#            zstd-capable build, e.g. 1.1.0. 1.1.0 has no ex-zd, so
#            s5t_zstd_exzd.blow5 is only produced when S5T_ZSTD is >= 1.3.0 with
#            zstd; otherwise it is skipped and the README says so.
#
# The intermediate POD5 is never committed. It must not live in the worktree.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
src="$repo/crates/escapepod-classify/tests/fixtures/trna_reads.pod5"
scratch="${SCRATCH:-$HOME/scratch/slow5-fixtures}"
escpod="${ESCPOD:-}"
if [[ -z "$escpod" ]]; then
  for c in "$repo/target/release/escpod" "$repo/target/debug/escpod"; do
    if [[ -x "$c" ]]; then escpod="$c"; break; fi
  done
fi
[[ -x "$escpod" ]] || { echo "escpod binary not found; set ESCPOD" >&2; exit 1; }

# slow5tools 1.5.0 is required: older builds lack ex-zd, and a build without
# zstd must fail loudly rather than skip.
ver="$(slow5tools --version 2>/dev/null | head -1)"
[[ "$ver" == "slow5tools 1.5.0" ]] || { echo "need slow5tools 1.5.0, got '$ver'" >&2; exit 1; }

mkdir -p "$scratch"
cd "$scratch"
rm -f ids8.txt eight.pod5

# 1-2. First 8 read ids (sorted) of the tracked tRNA POD5, filtered out.
"$escpod" view "$src" --include read_id | tail -n +2 | LC_ALL=C sort | head -n 8 > ids8.txt
[[ "$(wc -l < ids8.txt)" -eq 8 ]] || { echo "expected 8 read ids" >&2; exit 1; }
"$escpod" filter "$src" -i ids8.txt -o eight.pod5

# 3. POD5 -> BLOW5 the way the ecosystem does it (zlib + svb-zd).
out="$here"
rm -f "$out"/*.blow5 "$out"/*.blow5.idx "$out"/*.slow5
blue-crab p2s eight.pod5 -o "$out/bc_zlib_svbzd.blow5"

# 4. Re-encode with slow5tools 1.5.0 into every codec pair we test.
b="$out/bc_zlib_svbzd.blow5"
slow5tools view "$b" -c zlib -s none    -o "$out/s5t_zlib_none.blow5"
# zstd needs a zstd-capable build (see S5T_ZSTD above). A failure is fatal for
# the svb-zd pair; ex-zd+zstd is skipped, loudly, when the tool cannot write it.
zstd_bin="${S5T_ZSTD:-slow5tools}"
"$zstd_bin" view "$b" -c zstd -s svb-zd -o "$out/s5t_zstd_svbzd.blow5"
if "$zstd_bin" view "$b" -c zstd -s ex-zd -o "$out/s5t_zstd_exzd.blow5"; then :; else
  rm -f "$out/s5t_zstd_exzd.blow5"
  echo "WARNING: no ex-zd+zstd fixture ($zstd_bin cannot write it)" >&2
fi
slow5tools view "$b" -c none -s svb-zd  -o "$out/s5t_none_svbzd.blow5"
slow5tools view "$b" -c none -s ex-zd   -o "$out/s5t_none_exzd.blow5"

# 5. ASCII view and slow5tools' own index.
slow5tools view "$b" -o "$out/s5t_view.slow5"
slow5tools index "$b"

# Size gate: every file under 1 MiB.
for f in "$out"/*.blow5 "$out"/*.blow5.idx "$out"/*.slow5; do
  sz=$(stat -c %s "$f")
  (( sz < 1048576 )) || { echo "$f is $sz bytes (>= 1 MiB)" >&2; exit 1; }
done

( cd "$out" && sha256sum *.blow5 *.blow5.idx *.slow5 )
