#!/usr/bin/env python3
"""
SLOW5/BLOW5 interop between `escpod convert` and slow5tools / pyslow5 / blue-crab.

Converts the tracked trna_reads.pod5 to every codec combination (all with
--index) and checks, per output:
  * `slow5tools quickcheck`, `index` and `view` succeed;
  * the slow5tools .idx bytes equal ours;
  * the `view` signal equals the pod5-python values;
  * zlib/none outputs: pyslow5 `seq_reads(aux='all')` signal and fields equal
    the pod5-python values;
  * `blue-crab s2p` of the zlib+svb-zd file gives a POD5 equal to the original;
  * zstd outputs (the `escpod convert` default): the slow5tools checks are
    skipped when slow5tools is built without zstd (the bioconda 1.5.0 is);
    pyslow5 must read them and its signals must equal the pod5-python values;
  * a run with no -c/-s is byte-identical to an explicit `-c zstd -s svb-zd`.

Usage:
    cargo build --release
    pixi run -e slow5-compat test-slow5-compat
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pod5
import pyslow5

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if os.environ.get("ESCPOD_BIN"):
    ESCPOD = Path(os.environ["ESCPOD_BIN"])
else:
    ESCPOD = REPO_ROOT / "target" / "release" / "escpod"
    if not ESCPOD.exists():
        ESCPOD = REPO_ROOT / "target" / "debug" / "escpod"
if not ESCPOD.exists():
    sys.exit("ERROR: escpod binary not found. Run 'cargo build --release' first.")

SRC = REPO_ROOT / "crates/escapepod-classify/tests/fixtures/trna_reads.pod5"
# slow5tools from the pixi env is built without zstd (see
# crates/escapepod-slow5/tests/fixtures/README.md); S5T_ZSTD overrides.
S5T = os.environ.get("S5T_ZSTD") or shutil.which("slow5tools")

FAILURES = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILURES.append(msg)


def run(*args, ok=True):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if ok and r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit(f"command failed: {' '.join(map(str, args))}")
    return r


def expected_reads():
    out, sigs = {}, {}
    with pod5.Reader(SRC) as r:
        for rec in r.reads():
            sigs[str(rec.read_id)] = np.asarray(rec.signal)
            out[str(rec.read_id)] = rec
    return out, sigs


def main():
    exp, sig = expected_reads()
    tmp = Path(tempfile.mkdtemp(prefix="slow5-compat-"))
    combos = [
        ("zlib", "svb-zd", "blow5"),
        ("zlib", "ex-zd", "blow5"),
        ("zstd", "svb-zd", "blow5"),
        ("zstd", "ex-zd", "blow5"),
        ("none", "none", "blow5"),
        (None, None, "slow5"),
    ]
    try:
        for rc, sc, ext in combos:
            name = f"{rc}_{sc}.{ext}" if rc else f"ascii.{ext}"
            print(f"== {name}")
            out = tmp / name
            args = [ESCPOD, "convert", SRC, "-o", out, "--index"]
            if rc:
                args += ["-c", rc, "-s", sc]
            run(*args)
            ours = out.with_name(out.name + ".idx")
            check(ours.exists(), "escpod wrote .idx")

            if S5T:
                # Without zstd support slow5tools cannot read zstd files.
                zstd = rc == "zstd"
                r = run(S5T, "quickcheck", out, ok=False)
                if zstd and r.returncode != 0 and "zstd" in (r.stderr + r.stdout):
                    print(
                        "  skip slow5tools checks: slow5tools built without zstd "
                        "(set S5T_ZSTD to a zstd-capable build to run them)"
                    )
                else:
                    check(r.returncode == 0, "slow5tools quickcheck")
                    ref = tmp / ("ref_" + name)
                    shutil.copy(out, ref)
                    run(S5T, "index", ref)
                    check(
                        ref.with_name(ref.name + ".idx").read_bytes() == ours.read_bytes(),
                        "slow5tools .idx bytes equal ours",
                    )
                    v = run(S5T, "view", "--to", "slow5", out)
                    n = 0
                    for line in v.stdout.splitlines():
                        if line.startswith(("#", "@")) or not line:
                            continue
                        f = line.split("\t")
                        got = np.array([int(x) for x in f[7].split(",")])
                        if not np.array_equal(got, sig[f[0]]):
                            check(False, f"view signal {f[0]}")
                        n += 1
                    check(n == len(exp), f"view yields {n} reads")

            if rc == "zstd":
                # Default output codec. This env's pyslow5 reads zstd; older
                # bioconda builds do not, so a failure here is a real failure
                # of the env, not of escpod.
                try:
                    s5 = pyslow5.Open(str(out), "r")
                    reads = list(s5.seq_reads())
                    s5.close()
                except Exception as e:
                    check(False, f"pyslow5 reads zstd output: {e}")
                    continue
                check(
                    len(reads) == len(exp)
                    and all(np.array_equal(r["signal"], sig[r["read_id"]]) for r in reads),
                    f"pyslow5 zstd signal equals pod5-python values ({len(reads)} reads)",
                )
                continue

            s5 = pyslow5.Open(str(out), "r")
            seen = 0
            for r in s5.seq_reads(aux="all"):
                seen += 1
                e = exp[r["read_id"]]
                if not np.array_equal(r["signal"], sig[r["read_id"]]):
                    check(False, f"pyslow5 signal {r['read_id']}")
                if r["channel_number"] is not None and str(r["channel_number"]) != str(e.pore.channel):
                    check(False, f"channel {r['read_id']}")
                if int(r["read_number"]) != e.read_number:
                    check(False, f"read_number {r['read_id']}")
            check(seen == len(exp), f"pyslow5 yields {seen} reads")
            s5.close()

            if (rc, sc) == ("zlib", "svb-zd"):
                back = tmp / "blue_crab.pod5"
                run("blue-crab", "s2p", out, "-o", back)
                got, got_sig = {}, {}
                with pod5.Reader(back) as b:
                    for x in b.reads():
                        got[str(x.read_id)] = x
                        got_sig[str(x.read_id)] = np.asarray(x.signal)
                check(set(got) == set(exp), "blue-crab s2p: same read ids")
                for k, x in got.items():
                    e = exp[k]
                    ok = (
                        np.array_equal(got_sig[k], sig[k])
                        and x.read_number == e.read_number
                        and x.pore.channel == e.pore.channel
                        and x.pore.well == e.pore.well
                        and x.calibration.offset == e.calibration.offset
                        and x.calibration.scale == e.calibration.scale
                        and x.start_sample == e.start_sample
                    )
                    if not ok:
                        check(False, f"blue-crab s2p read {k}")
                check(True, "blue-crab s2p reads compared")
        print("== default codecs")
        dflt = tmp / "default.blow5"
        run(ESCPOD, "convert", SRC, "-o", dflt)
        check(
            dflt.read_bytes() == (tmp / "zstd_svb-zd.blow5").read_bytes(),
            "no -c/-s is byte-identical to -c zstd -s svb-zd",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if FAILURES:
        sys.exit(f"{len(FAILURES)} failure(s)")
    print("all slow5 compat checks passed")


if __name__ == "__main__":
    main()
