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
    csv_data = f"test,reference,cvvdp\ntest.mkv,ref.mkv,{JOD}\n"
    csv.write_text(csv_data)
    prepared = dict(binary="fake-cvvdp", test_path="test.mkv", ref_meta={}, test_meta={"nb_frames":"2"},
                    raw_record=None, display_model={})
    proc = subprocess.CompletedProcess(["fake-cvvdp"], 0, "valid clip", "[INFO] Running on device: cpu")
    # Exercise the actual CLI adapter's successful score + absent/broken features.
    def official_result(*args, **kwargs):
        if proc.returncode == 0:
            csv.write_text(csv_data)
        return proc

    # platform.platform() also calls subprocess.run on macOS.
    with patch.dict(sys.modules, {"torch": None}), patch.object(adapter, "subprocess", wraps=subprocess) as child_api:
        child_api.run.side_effect = official_result
        record = adapter.execute_command(prepared, ["fake-cvvdp"], csv, out, "pq", D, 2, "cpu", features)
        checked(record, out, "missing-features")
        temporal.features_path(features, "test.mkv").write_text("{}")
        with patch.object(temporal, "frame_sequence", side_effect=ValueError("broken feature grid")):
            record = adapter.execute_command(prepared, ["fake-cvvdp"], csv, out, "pq", D, 2, "cpu", features)
            checked(record, out, "temporal-derivation-failed")
        # A true scoring failure is still fatal even if a stale CSV exists.
        proc.returncode = 9
        csv.write_text(csv_data)
        try:
            adapter.execute_command(prepared, ["fake-cvvdp"], csv, out, "pq", D, 2, "cpu", features)
        except adapter.AdapterError:
            pass
        else:
            raise AssertionError("scoring failure accepted")
    # Exercise a real child process: the pinned CLI writes its scalar before
    # optional export, then a filesystem exception produces a nonzero exit.
    child = root / "fake-official-cvvdp"
    child.write_text("""#!/usr/bin/env python3
import sys
from pathlib import Path
args = sys.argv[1:]
result = Path(args[args.index("--result") + 1])
mode = args[args.index("--mode") + 1]
print("[INFO] Running on device: cpu", file=sys.stderr)
def write_features_to_json():
    raise PermissionError("feature export denied")
def score():
    if mode == "scoring-failure":
        raise RuntimeError("genuine scoring failure")
    if mode == "missing-result" or (mode == "retry-missing" and "--features" not in args):
        return
    if mode == "retry-failure" and "--features" not in args:
        raise RuntimeError("genuine retry scoring failure")
    result.write_text("test,reference,cvvdp\\ntest.mkv,ref.mkv,9.311432838439941\\n")
    print("cvvdp=9.3114 [JOD]")
    if "--features" in args:
        write_features_to_json()
score()
""")
    child.chmod(0o700)
    prepared["binary"] = str(child)
    command = [str(child), "--result", str(csv), "--device", "cpu",
               "--nframes", "2", "--features", "--output-dir", str(features)]
    with patch.dict(sys.modules, {"torch": None}):
        record = adapter.execute_command(prepared, [*command, "--mode", "success"],
                                         csv, out, "pq", D, 2, "cpu", features)
        checked(record, out, "temporal-export-failed")
        attempt = record["temporal_export_attempt"]
        assert attempt["exit_code"] != 0 and "PermissionError" in attempt["stderr"]
        assert "cvvdp=9.3114" in attempt["stdout"]
        assert record["result_csv"] != str(csv)
        assert not csv.exists()
        assert Path(record["result_csv"]).read_text() == csv_data
        expected = [str(child), "--result", record["result_csv"], "--device",
                    "cpu", "--nframes", "2", "--mode", "success"]
        assert record["command"] == expected
        # Both genuine scoring errors and zero-exit/no-result must fail even
        # with a valid stale CSV; an unsuccessful retry must also fail.
        for mode in ("scoring-failure", "missing-result", "retry-failure", "retry-missing"):
            csv.write_text(csv_data)
            try:
                adapter.execute_command(prepared, [*command, "--mode", mode],
                                        csv, out, "pq", D, 2, "cpu", features)
            except adapter.AdapterError:
                failed = json.loads(out.read_text())
                assert "jod" not in failed
                assert ("temporal_export_attempt" in failed) == mode.startswith("retry-")
                if not mode.startswith("retry-"):
                    assert not csv.exists()
            else:
                raise AssertionError(f"{mode} incorrectly accepted")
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
