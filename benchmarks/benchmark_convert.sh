#!/bin/bash
# End-to-end `escpod convert` benchmark against blue-crab and slow5tools.
#
# Usage:
#   benchmarks/benchmark_convert.sh --pod5 FILE.pod5 [--bin PATH] [--tools-bin DIR]
#       [--threads N] [--reps N] [--out DIR]
#
# Arms (an arm whose tool is not installed is skipped with a message):
#
#   A  POD5 -> BLOW5   escpod zstd+svb-zd (the default), escpod zlib+svb-zd,
#                      blue-crab p2s (zlib+svb-zd, its default)
#   B  BLOW5 -> POD5   escpod, blue-crab s2p
#   C  BLOW5 zlib+svb-zd -> zlib+ex-zd   escpod, slow5tools view
#
# --tools-bin is the directory holding blue-crab and slow5tools (default: the
# `slow5-compat` pixi env, `pixi install -e slow5-compat`). slow5tools 1.5.0
# from bioconda is built WITHOUT zstd, so no slow5tools arm uses it; the escpod
# zstd arm has no foreign counterpart and is there to show what the default
# costs against zlib.
#
# The rules this script enforces, taken from benchmark_charging.sh:
#
#   1. ARMS ARE INTERLEAVED (A1 A2 A3 B1 B2 C1 C2, then again), never grouped.
#      The first touch of a POD5 pages it in off shared storage.
#   2. WALL and CPU (user+sys) are both reported, and CPU as a percentage of
#      the allocated cores. Wall alone cannot tell a slow binary from a cold
#      cache; CPU alone hides the I/O. MB/s is input bytes over wall.
#   3. Rep 1 is a WARM-UP. Compare arms within rep 2 and later.
#   4. THE INPUT IS NEVER TOUCHED OR COPIED. It is symlinked into node-local
#      scratch, and the script refuses to run if a sidecar appeared beside the
#      canonical file. The BLOW5 inputs of arms B and C are derived once from
#      it by escpod and live in node-local scratch only; every output goes to
#      node-local scratch and is deleted after its run.
#
# Beside the arms, `cat input > /dev/null` is timed COLD (before anything else
# has read the file, so it is the file system's sequential-read floor for this
# input) and again WARM. An arm that is I/O-bound should land near the cold
# figure; one near the warm figure is CPU-bound.
#
# Run it inside an allocation, e.g.
#   srun -p rna -c 32 --mem 32G -- benchmarks/benchmark_convert.sh --pod5 f.pod5

set -uo pipefail

POD5=""
BIN="./target/release/escpod"
TOOLS_BIN=".pixi/envs/slow5-compat/bin"
THREADS="${THREADS:-32}"
REPS="${REPS:-3}"
OUT="${OUT:-/tmp/escapepod_convert_benchmark}"

usage() {
    sed -n '2,42p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-1}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --pod5)       POD5="$2"; shift 2 ;;
        --bin)        BIN="$2"; shift 2 ;;
        --tools-bin)  TOOLS_BIN="$2"; shift 2 ;;
        --threads)    THREADS="$2"; shift 2 ;;
        --reps)       REPS="$2"; shift 2 ;;
        --out)        OUT="$2"; shift 2 ;;
        -h|--help)    usage 0 ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done

if [ -z "$POD5" ] || [ ! -f "$POD5" ]; then
    echo "Error: --pod5 must name an existing POD5 file" >&2
    usage
fi
if [ ! -x "$BIN" ]; then
    echo "Error: not an executable: $BIN" >&2
    exit 1
fi

BLUE_CRAB=""
SLOW5TOOLS=""
[ -x "$TOOLS_BIN/blue-crab" ] && BLUE_CRAB="$TOOLS_BIN/blue-crab"
[ -x "$TOOLS_BIN/slow5tools" ] && SLOW5TOOLS="$TOOLS_BIN/slow5tools"
[ -z "$BLUE_CRAB" ] && echo "note: blue-crab not found in $TOOLS_BIN; arms A3, B2 skipped"
[ -z "$SLOW5TOOLS" ] && echo "note: slow5tools not found in $TOOLS_BIN; arm C2 skipped"

CANON="$(readlink -f "$POD5")"
INPUT_BYTES=$(stat -c %s "$CANON")
# Sidecars beside the canonical file, snapshotted so we can assert none appear.
sidecars_before="$(ls "$CANON".* 2>/dev/null | sort | tr '\n' ' ')"

# Node-local scratch: inputs are symlinks, outputs are discarded. Logs and
# /usr/bin/time reports go to $OUT (small).
SCRATCH="${TMPDIR:-/tmp}/escpod_convert_bench.$$"
mkdir -p "$OUT" "$SCRATCH"
trap 'rm -rf "$SCRATCH"' EXIT
INPUT="$SCRATCH/input.pod5"
ln -s "$CANON" "$INPUT"

NCPU="${SLURM_CPUS_ON_NODE:-$(nproc)}"
echo "node:      $(hostname)  (cpu model: $(awk -F': ' '/model name/ {print $2; exit}' /proc/cpuinfo))"
echo "cpus:      $NCPU allocated, $THREADS threads"
echo "reps:      $REPS"
echo "input:     $CANON ($INPUT_BYTES bytes)"
echo "escpod:    $("$BIN" --version 2>&1 | head -1)  <- $BIN"
[ -n "$BLUE_CRAB" ] && echo "blue-crab: $("$BLUE_CRAB" --version 2>&1 | head -1)"
[ -n "$SLOW5TOOLS" ] && echo "slow5tools: $("$SLOW5TOOLS" --version 2>&1 | grep "^slow5tools" | head -1)"
echo

# One timed run. $1 = tag, $2 = input bytes (for MB/s), rest = command.
# Prints a result row; sets LAST_RC.
timed() {
    local tag="$1" inbytes="$2"
    shift 2
    local tm="$OUT/$tag.time" log="$OUT/$tag.log"
    /usr/bin/time -v -o "$tm" "$@" >"$log" 2>&1
    LAST_RC=$?
    local wall user sys rss secs cpu
    wall=$(awk -F': ' '/Elapsed \(wall/ {print $NF}' "$tm")
    user=$(awk -F': ' '/User time/ {print $NF}' "$tm")
    sys=$(awk -F': ' '/System time/ {print $NF}' "$tm")
    rss=$(awk -F': ' '/Maximum resident set size/ {printf "%.2f", $NF/1048576}' "$tm")
    secs=$(echo "$wall" | awk -F: '{ if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }')
    cpu=$(echo "$user + $sys" | bc)
    printf '%-26s rc=%s wall=%7.2fs cpu=%8.2fs util=%5.1f%% of %s cores  %7.1f MB/s  rss=%sG' \
        "$tag" "$LAST_RC" "$secs" "$cpu" \
        "$(echo "100 * $cpu / ($secs * $NCPU)" | bc -l)" "$NCPU" \
        "$(echo "$inbytes / 1048576 / $secs" | bc -l)" "$rss"
}

# The sequential-read floor, cold then warm.
echo "== cat floor"
timed "cat_cold" "$INPUT_BYTES" sh -c 'cat "$1" > /dev/null' _ "$INPUT"; echo
timed "cat_warm" "$INPUT_BYTES" sh -c 'cat "$1" > /dev/null' _ "$INPUT"; echo
echo

# Derive the BLOW5 inputs of arms B and C once (not timed). zlib+svb-zd is the
# default of both foreign tools, so it is what they read in the arms below.
BLOW5="$SCRATCH/in.blow5"
echo "== deriving $BLOW5 (zlib+svb-zd, escpod, not timed)"
"$BIN" convert "$INPUT" -o "$BLOW5" -c zlib -s svb-zd -t "$THREADS" >"$OUT/derive.log" 2>&1 \
    || { echo "derive failed, see $OUT/derive.log" >&2; exit 1; }
BLOW5_BYTES=$(stat -c %s "$BLOW5")
echo "   $BLOW5_BYTES bytes"
echo

for rep in $(seq 1 "$REPS"); do
    echo "== rep $rep$([ "$rep" = 1 ] && echo ' (warm-up)')"
    o="$SCRATCH/out"

    # A: POD5 -> BLOW5
    timed "A1_escpod_zstd_r$rep" "$INPUT_BYTES" "$BIN" convert "$INPUT" -o "$o.A1.blow5" -t "$THREADS"
    printf '  out=%s\n' "$(stat -c %s "$o.A1.blow5" 2>/dev/null)"; rm -f "$o.A1.blow5"
    timed "A2_escpod_zlib_r$rep" "$INPUT_BYTES" "$BIN" convert "$INPUT" -o "$o.A2.blow5" -c zlib -s svb-zd -t "$THREADS"
    printf '  out=%s\n' "$(stat -c %s "$o.A2.blow5" 2>/dev/null)"; rm -f "$o.A2.blow5"
    if [ -n "$BLUE_CRAB" ]; then
        timed "A3_bluecrab_zlib_r$rep" "$INPUT_BYTES" "$BLUE_CRAB" p2s "$INPUT" -o "$o.A3.blow5" -p 1 -t "$THREADS"
        printf '  out=%s\n' "$(stat -c %s "$o.A3.blow5" 2>/dev/null)"; rm -f "$o.A3.blow5"
    fi

    # B: BLOW5 -> POD5
    timed "B1_escpod_r$rep" "$BLOW5_BYTES" "$BIN" convert "$BLOW5" -o "$o.B1.pod5" -t "$THREADS"
    printf '  out=%s\n' "$(stat -c %s "$o.B1.pod5" 2>/dev/null)"; rm -f "$o.B1.pod5"
    if [ -n "$BLUE_CRAB" ]; then
        timed "B2_bluecrab_r$rep" "$BLOW5_BYTES" "$BLUE_CRAB" s2p "$BLOW5" -o "$o.B2.pod5" -p 1
        printf '  out=%s\n' "$(stat -c %s "$o.B2.pod5" 2>/dev/null)"; rm -f "$o.B2.pod5"
    fi

    # C: BLOW5 zlib+svb-zd -> zlib+ex-zd
    timed "C1_escpod_r$rep" "$BLOW5_BYTES" "$BIN" convert "$BLOW5" -o "$o.C1.blow5" -c zlib -s ex-zd -t "$THREADS"
    printf '  out=%s\n' "$(stat -c %s "$o.C1.blow5" 2>/dev/null)"; rm -f "$o.C1.blow5"
    if [ -n "$SLOW5TOOLS" ]; then
        timed "C2_slow5tools_r$rep" "$BLOW5_BYTES" "$SLOW5TOOLS" view "$BLOW5" -o "$o.C2.blow5" -c zlib -s ex-zd -t "$THREADS"
        printf '  out=%s\n' "$(stat -c %s "$o.C2.blow5" 2>/dev/null)"; rm -f "$o.C2.blow5"
    fi
    echo
done

sidecars_after="$(ls "$CANON".* 2>/dev/null | sort | tr '\n' ' ')"
if [ "$sidecars_before" != "$sidecars_after" ]; then
    echo "FAIL: a file appeared beside the canonical input: $sidecars_after" >&2
    exit 1
fi
echo "input untouched: no new file beside $CANON"
echo "logs and /usr/bin/time reports: $OUT"
echo "NOTE: rep 1 is a warm-up. Compare arms within rep 2+."
