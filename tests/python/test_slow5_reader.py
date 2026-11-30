"""SLOW5 / BLOW5 reading from Python (`escapepod.Slow5Reader`).

Fixtures are the eight-read files in `crates/escapepod-slow5/tests/fixtures`,
written by blue-crab and slow5tools; `s5t_view.slow5` is the ASCII dump of the
same reads, so every binary file must decode to exactly its signals.
"""

import math
from pathlib import Path

import numpy as np
import pytest

import escapepod

FIX = (
    Path(__file__).resolve().parent.parent.parent
    / "crates"
    / "escapepod-slow5"
    / "tests"
    / "fixtures"
)
ASCII = FIX / "s5t_view.slow5"
BINARY = {
    "bc_zlib_svbzd.blow5": ("zlib", "svb-zd"),
    "s5t_zlib_none.blow5": ("zlib", "none"),
    "s5t_zstd_svbzd.blow5": ("zstd", "svb-zd"),
    "s5t_none_svbzd.blow5": ("none", "svb-zd"),
    "s5t_none_exzd.blow5": ("none", "ex-zd"),
}


@pytest.fixture(scope="module")
def reference():
    with escapepod.Slow5Reader(ASCII) as r:
        return {x.read_id: x for x in r}


def test_ascii_basics(reference):
    r = escapepod.Slow5Reader(ASCII)
    assert r.format == "slow5"
    assert r.record_compression == "none" and r.signal_compression == "none"
    assert r.version == "0.2.0"
    assert r.num_read_groups == 1
    assert len(reference) == 8
    assert "channel_number" in r.aux_fields
    assert r.aux_fields["channel_number"] == "char*"
    assert r.aux_fields["end_reason"].startswith("enum{unknown,")
    rg = r.read_group_attributes
    assert len(rg) == 1 and rg[0]["adc_max"] == "2047"


def test_read_fields(reference):
    read = reference["12dc6f70-381c-4267-af09-b2224d30ee50"]
    assert read.read_group == 0
    assert read.digitisation == 2048
    assert read.offset == -256
    assert read.sampling_rate == 4000
    assert read.signal.dtype == np.int16
    assert read.num_samples == len(read.signal) == 8231
    assert read.signal[:3].tolist() == [823, 630, 627]
    assert isinstance(read.channel, int)
    aux = read.aux
    assert aux["channel_number"] == str(read.channel)
    assert isinstance(aux["end_reason"], str)
    assert isinstance(aux["read_number"], int)
    assert isinstance(aux["tracked_scaling_scale"], float)
    assert read.read_group_attributes["adc_min"] == "0"


@pytest.mark.parametrize("name", sorted(BINARY))
def test_binary_matches_ascii(name, reference):
    with escapepod.Slow5Reader(FIX / name) as r:
        assert r.format == "blow5"
        assert (r.record_compression, r.signal_compression) == BINARY[name]
        reads = list(r)
    assert {x.read_id for x in reads} == set(reference)
    for x in reads:
        ref = reference[x.read_id]
        np.testing.assert_array_equal(x.signal, ref.signal)
        assert x.digitisation == ref.digitisation
        assert x.offset == ref.offset
        assert math.isclose(x.range, ref.range, rel_tol=1e-6)
        assert x.sampling_rate == ref.sampling_rate
        assert x.channel == ref.channel
        assert x.aux["end_reason"] == ref.aux["end_reason"]


def test_signal_pa_is_calibration(reference):
    read = next(iter(reference.values()))
    scale = np.float32(read.range / read.digitisation)
    want = (read.signal.astype(np.float32) + np.float32(read.offset)) * scale
    got = read.signal_pa
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-4)
    np.testing.assert_array_equal(read.calibrate_signal_array(read.signal), got)
    assert math.isclose(read.calibration_scale, float(scale), rel_tol=1e-6)


def test_iteration_is_restartable_and_independent():
    r = escapepod.Slow5Reader(FIX / "bc_zlib_svbzd.blow5")
    a, b = iter(r), iter(r)
    first = next(a)
    assert next(b).read_id == first.read_id
    assert len(list(a)) == 7
    assert len(list(r)) == 8
    with pytest.raises(StopIteration):
        next(a)


def test_to_dict_columns(reference):
    cols = escapepod.Slow5Reader(FIX / "bc_zlib_svbzd.blow5").to_dict()
    for k in (
        "read_id",
        "read_group",
        "digitisation",
        "offset",
        "range",
        "sampling_rate",
        "num_samples",
        "channel_number",
        "end_reason",
    ):
        assert len(cols[k]) == 8
    assert "signal" not in cols
    for rid, n in zip(cols["read_id"], cols["num_samples"]):
        assert n == reference[rid].num_samples
    assert escapepod.Slow5Reader(ASCII).read_ids() == list(
        escapepod.Slow5Reader(ASCII).to_dict()["read_id"]
    )


def test_to_pandas_polars():
    r = escapepod.Slow5Reader(FIX / "s5t_zlib_none.blow5")
    pd = pytest.importorskip("pandas")
    df = r.to_pandas()
    assert isinstance(df, pd.DataFrame) and len(df) == 8
    pytest.importorskip("polars")
    assert r.to_polars().height == 8


def test_windows_cross_boundaries(tmp_path):
    """More records than one decode window (2048) arrive complete and in order."""
    lines = ASCII.read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if not line.startswith(("#", "@")))
    head, rec = lines[:first], lines[first].split("\t")
    n = 5000
    body = []
    for i in range(n):
        f = list(rec)
        f[0] = f"read-{i}"
        f[6] = "3"
        f[7] = f"{i % 1000},1,2"
        body.append("\t".join(f))
    p = tmp_path / "many.slow5"
    p.write_text("\n".join(head + body) + "\n")
    reads = list(escapepod.Slow5Reader(p))
    assert [x.read_id for x in reads] == [f"read-{i}" for i in range(n)]
    assert reads[4999].signal.tolist() == [4999 % 1000, 1, 2]
    assert len(escapepod.Slow5Reader(p).to_dict()["read_id"]) == n


def test_errors(tmp_path):
    with pytest.raises(OSError):
        escapepod.Slow5Reader(tmp_path / "missing.blow5")
    src = (FIX / "bc_zlib_svbzd.blow5").read_bytes()
    cut = tmp_path / "cut.blow5"
    cut.write_bytes(src[: len(src) // 2])
    with pytest.raises(escapepod.Slow5Error, match="cut.blow5"):
        list(escapepod.Slow5Reader(cut))
    junk = tmp_path / "junk.slow5"
    junk.write_text("not a slow5 file\n")
    with pytest.raises(escapepod.Slow5Error):
        escapepod.Slow5Reader(junk)
