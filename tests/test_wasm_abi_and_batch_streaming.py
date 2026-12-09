"""Unit tests for QuakeSnail fixed-width WASM32 ABI parity and batched native streaming dispatch.

License: CC0-1.0 (Public Domain)
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import re

import numpy as np
import pytest

from quakesnail._quakesnail_native import (
    CLASSIFICATION_P_WAVE_ONSET,
    QuakeSnailArena,
    QuakeSnailCoreEngine,
    get_native_lib,
    is_native_available,
)
from quakesnail.core.streaming import StationTrace, StreamingClient, WaveformPacket


REPO_ROOT = Path(__file__).resolve().parent.parent
HEADER_PATH = REPO_ROOT / "rust" / "quakesnail_rs" / "include" / "quakesnail.h"


def test_arena_fixed_width_wasm32_abi_parity():
    """Verify QuakeSnailArena uses fixed-width u64 fields (zero pointer-width usize/size_t fields)."""
    field_map = dict(QuakeSnailArena._fields_)
    assert field_map["num_stations"] is ctypes.c_uint64
    assert field_map["ring_heads"] is (ctypes.c_uint64 * 256)
    assert field_map["num_picks"] is ctypes.c_uint64
    assert field_map["num_clusters"] is ctypes.c_uint64

    assert ctypes.sizeof(QuakeSnailArena) == 1_758_016
    assert QuakeSnailArena.num_stations.offset == 5_120
    assert QuakeSnailArena.waveforms.offset == 5_128
    assert QuakeSnailArena.ring_heads.offset == 1_577_992
    assert QuakeSnailArena.num_picks.offset == 1_623_048
    assert QuakeSnailArena.num_clusters.offset == 1_623_952

    header = HEADER_PATH.read_text(encoding="utf-8")
    arena_block = re.search(r"typedef struct .*QuakeSnailArena \{.*?\}\s*QuakeSnailArena;", header, re.S)
    assert arena_block is not None
    assert "size_t" not in arena_block.group(0), "QuakeSnailArena in quakesnail.h must not contain size_t fields"
    assert "uint64_t num_stations;" in arena_block.group(0)
    assert "uint64_t ring_heads[" in arena_block.group(0)

    lib = get_native_lib()
    if lib is not None:
        assert lib.quakesnail_get_arena_size_bytes() == 1_758_016


def test_native_batch_push_parity_with_single_sample_push():
    """Verify quakesnail_push_samples_batch matches quakesnail_push_sample sample-for-sample."""
    if not is_native_available():
        pytest.skip("Compiled quakesnail_rs native library not available")

    samples = np.full(220, 0.01, dtype=np.float32)
    # 1-sample glitch at index 115 (should be rejected)
    samples[115] = 150.0
    # Sustained P-wave onset at index 150
    samples[150:190] = 15.0

    eng_single = QuakeSnailCoreEngine(isolated_arena=True)
    eng_batch = QuakeSnailCoreEngine(isolated_arena=True)
    assert eng_single.register_station(10, 35.0, 139.0, 50.0) == 0
    assert eng_batch.register_station(10, 35.0, 139.0, 50.0) == 0

    single_picks = []
    last_single = 0
    for i, val in enumerate(samples):
        last_single, p = eng_single.push_sample(0, float(val), 0.02)
        if p is not None:
            p["arrival_time_s"] = 1000.0 + i * 0.02
            single_picks.append(p)

    last_batch, batch_picks = eng_batch.push_samples_batch(0, samples, start_time_s=1000.0, dt=0.02)

    assert last_batch == last_single
    assert len(batch_picks) == len(single_picks)
    assert len(batch_picks) >= 1
    for bp, sp in zip(batch_picks, single_picks):
        assert bp["classification"] == CLASSIFICATION_P_WAVE_ONSET
        assert bp["snr"] == pytest.approx(sp["snr"], rel=1e-6, abs=1e-6)
        assert bp["amplitude_m"] == pytest.approx(sp["amplitude_m"], rel=1e-6, abs=1e-6)
        assert bp["arrival_time_s"] == pytest.approx(sp["arrival_time_s"], abs=1e-6)

    # Also verify single-band process_station_waveform wrapper works cleanly
    eng_band = QuakeSnailCoreEngine(isolated_arena=True)
    assert eng_band.register_station(11, 35.0, 139.0, 50.0) == 0
    rc = eng_band.process_station_waveform(0, 0, samples)
    assert rc >= 0


def test_streaming_client_dispatches_batched_native_c_abi(monkeypatch):
    """Verify StreamingClient.process_packet calls batched Rust C-ABI instead of looping feed_sample."""
    if not is_native_available():
        pytest.skip("Compiled quakesnail_rs native library not available")

    client = StreamingClient(offline_mode=True)
    client.register_station("IU.MAJO", 36.54, 138.20, 422.0)

    def _forbid_python_loop(*args, **kwargs):
        raise AssertionError("StreamingClient.process_packet must not loop sample-by-sample in Python!")

    monkeypatch.setattr(client.picker, "feed_sample", _forbid_python_loop)

    # Packet 1: 120 calm priming samples + isolated 1-sample glitch at index 110 -> 0 picks
    pkt1_data = np.full(120, 0.01, dtype=np.float32)
    pkt1_data[110] = 200.0
    picks1 = client.process_packet(
        WaveformPacket(station_code="IU.MAJO", timestamp_s=100.0, samples=pkt1_data, sample_rate_hz=50.0)
    )
    assert len(picks1) == 0
    assert client.picker._native_batch_calls == 1

    # Packet 2: Sustained P-wave onset -> pick emitted via batched Rust C-ABI!
    pkt2_data = np.full(60, 0.01, dtype=np.float32)
    pkt2_data[20:45] = 14.0
    picks2 = client.process_packet(
        WaveformPacket(station_code="IU.MAJO", timestamp_s=102.4, samples=pkt2_data, sample_rate_hz=50.0)
    )
    assert len(picks2) >= 1
    assert client.picker._native_batch_calls == 2
    assert picks2[0].arrival_time_s >= 102.4

    # Verify StationTrace.append_batch + vectorized get_recent exact chronological parity
    recent_s, recent_t = client.traces["IU.MAJO"].get_recent(60)
    np.testing.assert_allclose(recent_s, pkt2_data, atol=1e-6)
    expected_t = 102.4 + np.arange(60, dtype=np.float64) * 0.02
    np.testing.assert_allclose(recent_t, expected_t, atol=1e-9)

    # Verify StationTrace wrap-around parity between append and append_batch
    tr_a = StationTrace("A", capacity=16)
    tr_b = StationTrace("B", capacity=16)
    seq = np.arange(45, dtype=np.float32)
    for i, s in enumerate(seq):
        tr_a.append(float(s), 10.0 + i * 0.1)
    tr_b.append_batch(seq[:10], 10.0, 0.1)
    tr_b.append_batch(seq[10:22], 11.0, 0.1)
    tr_b.append_batch(seq[22:], 12.2, 0.1)
    sa, ta = tr_a.get_recent(16)
    sb, tb = tr_b.get_recent(16)
    np.testing.assert_array_equal(sa, sb)
    np.testing.assert_allclose(ta, tb, atol=1e-9)
