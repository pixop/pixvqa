#!/usr/bin/env python3
"""CVVDP optional temporal failure must not invalidate a successful clip."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from pixvqa_cvvdp import adapter, temporal
from pixvqa_cvvdp.__main__ import protocol_lines
from pixvqa_cvvdp.python_api import _export_temporal_features

JOD = 9.311432838439941
D = "standard_hdr_pq"

def checked(record, out, reason):
    assert record["jod"] == JOD and record["exit_code"] == 0
    assert record["temporal_status"] == reason and "temporal" not in record
    assert json.loads(out.read_text()) == record
    lines = protocol_lines(record, None)
    assert f"pixvqa-value jod {JOD!r}" in lines
    assert f"pixvqa-value temporal_status {reason}" in lines
    assert not any(line.startswith("pixvqa-sample ") for line in lines)

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    features = root / "features"
    features.mkdir()
    out, csv = root / "out.json", root / "out.csv"
    csv.write_text(f"test,reference,cvvdp\ntest.mkv,ref.mkv,{JOD}\n")
    prepared = dict(binary="fake-cvvdp", test_path="test.mkv", ref_meta={}, test_meta={"nb_frames":"2"},
                    raw_record=None, display_model={})
    proc = subprocess.CompletedProcess(["fake-cvvdp"], 0, "valid clip", "[INFO] Running on device: cpu")
    # Exercise the actual CLI adapter's successful score + absent/broken features.
    with patch.dict(sys.modules, {"torch": None}), patch.object(adapter.subprocess, "run", return_value=proc):
        record = adapter.execute_command(prepared, ["fake-cvvdp"], csv, out, "pq", D, 2, "cpu", features)
        checked(record, out, "missing-features")
        temporal.features_path(features, "test.mkv").write_text("{}")
        with patch.object(temporal, "frame_sequence", side_effect=ValueError("broken feature grid")):
            record = adapter.execute_command(prepared, ["fake-cvvdp"], csv, out, "pq", D, 2, "cpu", features)
            checked(record, out, "temporal-derivation-failed")
        # A true scoring failure is still fatal even if a stale CSV exists.
        proc.returncode = 9
        try:
            adapter.execute_command(prepared, ["fake-cvvdp"], csv, out, "pq", D, 2, "cpu", features)
        except adapter.AdapterError:
            pass
        else:
            raise AssertionError("scoring failure accepted")
    # The mixed-input path also knows the JOD before writing features. Test
    # absent stats and exporter exceptions, then the common record finalizer.
    for stats in (None, {"some":"stats"}):
        record = dict(jod=JOD, exit_code=0, frames_evaluated=2, display=D,
                      interpretation="pq", device="cpu", performance={})
        metric = Mock()
        metric.write_features_to_json.side_effect = OSError("export failed")
        _export_temporal_features(record, metric, stats, features, "test.mkv")
        with patch.object(temporal, "frame_sequence", side_effect=AssertionError("must not use stale features")):
            record = adapter._finalize_record(record, prepared, D, "cpu", 2, out, features)
        checked(record, out, "temporal-export-failed")
print("PASS CVVDP valid JOD retained after missing, broken or unexportable temporal features")
