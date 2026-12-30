#!/usr/bin/env python3
"""Compare streamed perceptual metrics with the pinned whole-video implementations.

Use the configured ColorVideoVDP interpreter. --chipqa additionally needs
the feature and regression interpreters in the same learned configuration.
"""
import argparse
import math
import os
from pathlib import Path
import sys
import tempfile
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
from frame_cvqa import Worker, check_device
from frame_sequence import qcs, sequence
from validate_sequence_vmaf import picture, planes, render
from pixvqa_cvvdp.temporal import frame_sequence


def fixture(count=13, depth=16):
    return [np.stack([picture(i, side, depth)[:108, :192] for i in range(count)])
            for side in ("left", "right")]


def reference(directory, pair, display, device, fps):
    """Use the unmodified high-level API on the entire sequence, including its own partitioning."""
    import pycvvdp
    import torch

    with torch.no_grad():
        metric = pycvvdp.cvvdp(display_name=display, device=torch.device(device), temp_padding="replicate", quiet=True)
        jod, stats = metric.predict(pair[1], pair[0], dim_order="FHWC", frames_per_second=fps[0] / fps[1])
        if len(pair[0]) == 1:
            return jod.item(), [jod.item()]
        path = directory / "features.json"
        metric.write_features_to_json(stats, str(path))
        series = frame_sequence(path, display, device, jod.item())
        assert series["pooled_parity"] and series["qcs_eligible"]
        return jod.item(), [s["jod_equivalent"] for s in series["samples"]]


def check(worker, directory, device, transfers, display, *, fps=(30, 1), peaks=(1000, 1000),
          count=13, override=None, same=False, depth=16):
    rgb = fixture(count, depth)
    if same:
        rgb[1] = rgb[0]
    levels = []
    effective = []
    for side, (trc, peak) in enumerate(zip(transfers, peaks)):
        gamma = 1.2 + .42 * math.log10(peak / 1000)
        levels.append(f"1:100:{peak}:{gamma}")
        x = rgb[side]
        if trc == "hlg" and display == "standard_hdr_pq":
            x = render(x, peak, gamma)
        effective.append(x)
    pooled, trace = reference(directory, effective, display, device, fps)
    if same:
        assert pooled == 10 and all(v == 10 for v in trace)
    elif count > 1:
        assert np.ptp(trace) > 0.001
        assert abs(np.mean(trace) - pooled) > 1e-6, "degenerate pooling test"
    if "hlg" in transfers and display == "standard_hdr_pq":
        wrong, _ = reference(directory, rgb, display, device, fps)
        assert abs(pooled - wrong) > .001, "HLG tag-only control did not discriminate"
    expected = trace + [pooled]
    if count > 1:
        expected.append(qcs(trace, 2, 10))
    runs = []
    for mode in ("buffer", "capture"):
        records = sequence(worker, 192, 108, count, lambda i, side: rgb[side == "right"][i].tobytes(),
                           mode=mode, fps=fps, metrics="cvvdp", transfers=transfers, levels=levels, device=device,
                           depth=depth, ranges="cvvdp:2:10", cvvdp_display=override, origin=-1000000)
        assert records[-1]["status"] == "ok", records
        meta, = (r for r in records if r["op"] == "MODEL")
        check_device(meta, device)
        assert meta["text-display"] == display
        values = [float(r["value"]) for r in records if r["op"] == "SCORE"]
        summary, = (r for r in records if r["op"] == "SUMMARY")
        assert int(summary["samples"]) == count and int(summary["worst-index"]) == np.argmin(values)
        actual = values + [float(summary["value"])]
        if count > 1:
            actual.append(float(summary["qcs"]))
        else:
            assert summary["qcs-reason"] == "need-two-samples"
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0, equal_nan=False,
                                   err_msg=f"{mode} vs whole-clip {device}")
        runs.append(actual)
    assert runs[0] == runs[1]
    delta = max(abs(a - b) for a, b in zip(expected, runs[0]))
    comparison = f"max delta vs whole-clip {device} {delta:.3g}"
    if device == "mps":
        cpu_jod, cpu_trace = reference(directory, effective, display, "cpu", fps)
        # PQ decoding differs slightly in FP32 across devices, including HLG rendered to PQ.
        limits = (2e-3, 5e-4, 3e-3) if display == "standard_hdr_pq" else (1e-4,) * 3
        assert len(cpu_trace) == count
        errors = [np.max(np.abs(np.array(runs[0][:count]) - cpu_trace)), abs(runs[0][count] - cpu_jod)]
        if count > 1:
            errors.append(abs(runs[0][-1] - qcs(cpu_trace, 2, 10)))
        for field, error, limit in zip(("trace", "JOD", "QCS"), errors, limits):
            if not error <= limit:
                raise AssertionError(f"{display} {fps} MPS vs CPU {field} delta {error} exceeds {limit}")
            comparison += f" CPU {field} delta {error:.3g}"
    print(f"PASS {device} {'/'.join(transfers)} {display} {fps[0]}/{fps[1]} {count} pairs "
          f"JOD {pooled:.6f} {comparison}", flush=True)


def check_chipqa(worker, directory, config, transfer, depth):
    from pixvqa_hdr_chipqa.adapter import extract_features
    from pixvqa_hdr_chipqa.inference import features_to_npy, predict_from_npy

    settings = tomllib.loads(config.read_text())["hdr-chipqa"]
    repo, python, inference = [config.parent / settings[key] for key in ("repository", "feature_python", "inference_python")]
    # Use a non-multiple of five. Upstream includes the last two frames
    # in the spatial average, while temporal chips use complete groups.
    count = 7
    rgb = fixture(count, depth)
    path = directory / "input.yuv"
    features = directory / f"{transfer}.z"
    array = directory / "features.npy"
    with path.open("wb") as file:
        for image in rgb[1]:
            for plane in planes(image, transfer != "bt709"):
                plane.tofile(file)
    extract_features(repo, path, features, 192, 108, bit_depth=8 if depth == 8 else 10,
                     color_space="BT709" if transfer == "bt709" else "BT2020", feature_python=str(python))
    features_to_npy(features, array, str(python))
    expected, _ = predict_from_npy(array, repo, str(inference))
    for mode in ("buffer", "capture"):
        records = sequence(worker, 192, 108, count, lambda i, s: rgb[s == "right"][i].tobytes(),
                           mode=mode, metrics="hdr-chipqa", sides="right", depth=depth, transfers=(transfer,) * 2)
        assert records[-1]["status"] == "ok", records
        result, = (r for r in records if r["op"] == "SUMMARY")
        assert result["side"] == "right" and result["samples"] == "0" and int(records[-1]["count"]) == count
        assert all(r["op"] != "SCORE" for r in records)
        assert float(result["value"]) == expected, (result, expected)
    print(f"PASS HDR-ChipQA {transfer} {count} pairs score {expected:.8f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=os.getenv("PIXVQA_LEARNED_CONFIG", ROOT / "config/learned_metrics.local.toml"))
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--chipqa", action="store_true")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(4)
    config = args.config.absolute()
    with tempfile.TemporaryDirectory() as temp, Worker(config) as worker:
        folder = Path(temp)
        # Keep the file adapter's temporary import symlinks inside this run.
        os.environ["TMPDIR"] = temp
        for trc, display in [("hlg", "standard_hdr_hlg"), ("pq", "standard_hdr_pq")]:
            for fps in ((24000, 1001), (30, 1), (60000, 1001)):
                check(worker, folder, args.device, (trc, trc), display, fps=fps)
            # Cross two private trace batches and exercise rolling history.
            check(worker, folder, args.device, (trc, trc), display, count=129)
            check(worker, folder, args.device, (trc, trc), display, count=1)
            check(worker, folder, args.device, (trc, trc), display, same=True)
        for pair in (("hlg", "pq"), ("pq", "hlg")):
            check(worker, folder, args.device, pair, "standard_hdr_pq")
        check(worker, folder, args.device, ("hlg", "hlg"), "standard_hdr_pq", peaks=(600, 1000))
        check(worker, folder, args.device, ("hlg", "hlg"), "standard_hdr_pq", override="standard_hdr_pq")
        check(worker, folder, args.device, ("bt709", "bt709"), "standard_fhd", depth=8)
        check(worker, folder, args.device, ("bt709", "bt709"), "standard_4k", override="standard_4k")
        if args.chipqa:
            for trc in ("bt709", "pq", "hlg"):
                check_chipqa(worker, folder, config, trc, 8 if trc == "bt709" else 16)


if __name__ == "__main__":
    main()
