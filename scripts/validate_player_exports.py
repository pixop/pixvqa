#!/usr/bin/env python3
"""Compare video-compare reports with the original PixVQA worker replies."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def relay():
    """Pass the original binary input pipe through, recording only replies."""
    path = os.environ["PIXVQA_REPLY_LOG"]
    worker = os.environ["PIXVQA_REAL_BIN"]
    # Flush before forwarding. A player may end the helper immediately
    # after DONE, without waiting for Python's buffered file teardown.
    with open(path, "xb") as replies:
        with subprocess.Popen([worker, "--frame-ipc-worker"], stdin=sys.stdin.buffer,
                              stdout=subprocess.PIPE) as proc:
            try:
                for line in proc.stdout:
                    replies.write(line)
                    replies.flush()
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                return proc.wait()
            finally:
                if proc.poll() is None:
                    proc.terminate()


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def read_replies(lines):
    ready = {}
    jobs = defaultdict(list)
    for line in lines:
        proto, op, *fields = line.split()
        check(proto, "FIPC/3", "reply protocol")
        record = dict(field.split("=", 1) for field in fields)
        if op == "READY":
            ready = record
        else:
            jobs[int(record["id"])].append((op, record))
    return ready, jobs


def read_report(path):
    if path.suffix == ".json":
        report = json.loads(path.read_text(encoding="utf-8"))
        check(report["schema_version"], 1, "JSON schema")
        return report
    check(path.suffix, ".csv", "file type")
    out = {"worker": {}, "job": {}, "models": {}, "inputs": {},
           "timeline": [], "samples": [], "summaries": []}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            check(row["schema_version"], "1", "CSV schema")
            kind = row["record"]
            if kind in ("pair", "sample", "summary"):
                table = {"pair": "timeline", "sample": "samples", "summary": "summaries"}[kind]
                out[table].append({k: v or None for k, v in row.items()})
            elif kind in ("job", "worker", "input", "model"):
                if kind == "input":
                    fields = out["inputs"].setdefault(row["side"], {})
                elif kind == "model":
                    fields = out["models"].setdefault(row["metric"], {})
                else:
                    fields = out[kind]
                fields[row["field"]] = row["data"] or None
    return out


def number(value):
    return None if value in ("none", "unknown", None) else float(value)


def score(row, record):
    value = record.get("value", "none")
    status = {"inf": "positive-infinity", "none": "unavailable"}.get(value, "ok")
    check(row["status"], status, "score status")
    check(number(row["value"]), None if value == "inf" else number(value), "score")
    check(number(row["raw"]), number(record.get("raw")), "raw prediction")
    reason = record.get("reason", "none")
    check(row["reason"], None if reason == "none" else reason, "reason")


def validate_mos(row, record, report, ready):
    """Match the wire reply and re-evaluate the *pooled* CVQA score."""
    for key in ("estimated_mos", "mos_height", "mos_method", "mos_version", "mos_reason"):
        actual = row.get(key)
        expected = record.get(key.replace("_", "-"))
        if expected == "none":
            expected = None
        # Older reports lack these columns entirely. A current client can
        # still explain the missing estimate when paired with an old worker.
        if (key == "mos_reason" and key in row and record["metric"] == "cvqa-hdr-nr" and
                "qcs-reason" in record and "cvqa-mos" not in ready["modes"].split(",")):
            expected = "worker-unsupported"
        if key in ("estimated_mos", "mos_height"):
            actual, expected = number(actual), number(expected)
        check(actual, expected, key)
    if "mos-height" not in record:
        return
    check(row["metric"], "cvqa-hdr-nr", "MOS metric")
    source = report["inputs"][row["side"]]
    height = int(source["height"])
    check(int(row["mos_height"]), height, "MOS source height")
    if row["status"] != "ok" or row["mos_reason"]:
        check(row["estimated_mos"], None, "unavailable MOS")
        return
    # The transfer refers to the rendered pixels, including HLG rendered to PQ.
    transfer = "pq" if source["transfer"] in ("hlg", "pq") else "sdr"
    from pixvqa_cvqahdr.mos_calibration import predict_sequence_mos
    result = predict_sequence_mos(float(row["value"]), transfer=transfer, encoded_height=height)
    check(float(row["estimated_mos"]), result.estimate, "MOS from pooled CVQA")
    check(row["mos_method"], result.method, "MOS resolution method")
    check(row["mos_version"], result.version, "MOS calibration version")


def validate(report, ready, jobs):
    job = report["job"]
    replies = jobs[int(job["job_id"])]
    worker = report["worker"]
    check(worker["protocol"], "FIPC/3." + ready["minor"], "worker protocol")
    for key in ("version", "build"):
        check(worker[key], ready[key], key)
    if not replies or replies[-1][0] != "DONE":
        raise ValueError("no terminal DONE for this job")
    done = replies[-1][1]
    count = int(done["count"])
    check(int(job["processed_pairs"]), count, "processed pairs")
    check([int(r["index"]) for op, r in replies if op == "ACK"], list(range(count)), "ACKs")
    if count:
        check(number(job["span_us"]), number(done["span-us"]), "span")
        check(len(report["timeline"]), count, "pair count")
    if done["status"] == "ok":
        short = job["coverage"] == "partial-eof" or any(
            row["qcs_status"] == "unavailable" and
            not (row["metric"] == "simplevqa" and row["qcs_reason"] == "need-two-samples" and int(row["samples"]) == 1)
            for row in report["summaries"])
        check(job["status"], "partial" if short else "complete", "status")
    elif done["status"] not in ("partial", "unavailable") or job["status"] not in ("partial", "unavailable"):
        raise ValueError(f"unexpected DONE/report status: {done['status']}/{job['status']}")

    # Match by sample identity, never reply order. VMAF may flush at END.
    def key(row):
        return row["metric"], row.get("side", "pair")

    summaries = {key(r): r for r in report["summaries"]}
    samples = {(key(r), int(r["index"])): r for r in report["samples"]}
    check(len(summaries), len(report["summaries"]), "unique summaries")
    check(len(samples), len(report["samples"]), "unique samples")
    traces = defaultdict(list)
    qcs_count = 0
    for op, r in replies:
        if op == "VMAF":
            model = report["models"]["vmaf"]
            for field in ("model", "sha256", "libvmaf", "commit", "zimg", "depth", "chroma",
                          "color-ref", "color-dist"):
                name = "id" if field == "model" else field.replace("-", "_")
                check(str(model[name]), r[field], field)
            for field in ("fps-num", "fps-den"):
                check(str(job[field.replace("-", "_")]), r[field], field)
        elif op == "CAMBI":
            model = report["models"]["cambi"]
            for field in ("libvmaf", "commit", "zimg", "depth"):
                check(str(model[field]), r[field], field)
            check((model["device"], model["range"]), ("cpu", "limited"), "CAMBI input")
            check(str(model["lower_is_better"]).lower(), "true", "CAMBI direction")
        elif op == "CVVDP":
            model = report["models"]["cvvdp"]
            for field in ("revision", "device", "fallback", "display"):
                check(model[field], r[field], field)
        elif op == "LOADED":
            model = report["models"][r["metric"]]
            if r["metric"] == "hdr-chipqa":
                for field in ("revision", "device"):
                    check(model[field], r[field], field)
                if "warm" in model:
                    check(str(model["warm"]).lower(), "true" if r["warm"] == "yes" else "false", "HDR-ChipQA reuse")
                check(model["svr_sha256"], r["checkpoint"], "SVR")
                check(model["scaler_sha256"], r["scaler"], "scaler")
                continue
            for field in ("revision", "device", "fallback"):
                check(model[field], r[field], field)
            asset = "backbone" if r["metric"] == "simplevqa" else "profile"
            for field in ("checkpoint", asset):
                check(model[field + "_sha256"], r[field], field)
        elif op in ("SCORE", "ERROR"):
            index = int(r["index"])
            row = samples.pop((key(r), index))
            score(row, r)
            pair = report["timeline"][index]
            for field in ("index", "pts_us", "left_pts_us", "right_pts_us", "left_key", "right_key"):
                check(row[field], pair[field], field)
            if "source" in r:
                check(report["inputs"][r["side"]]["transfer"], r["source"], "source transfer")
                check(row["effective_transfer"], r["effective"], "effective transfer")
            if op == "SCORE":
                value = math.inf if row["status"] == "positive-infinity" else float(row["value"])
                traces[key(r)].append((index, value))
            if job["mode"] == "frame":
                summary = summaries.pop(key(r))
                score(summary, r)
                validate_mos(summary, r, report, ready)
                check((summary["qcs"], summary["minimum"]), (None, None), "frame-only fields")
        elif op in ("SUMMARY", "POOLED", "SKIP"):
            row = summaries.pop(key(r))
            score(row, r)
            validate_mos(row, r, report, ready)
            if op == "SKIP":
                continue
            if op == "POOLED":
                if r["metric"] == "hdr-chipqa":
                    check(count, int(r["samples"]), "HDR-ChipQA input frames")
                else:
                    check(int(row["spatial_samples"]), int(r["samples"]), "spatial samples")
                check(row["kind"], "pooled-only", "pooled kind")
                check((row["qcs"], row["minimum"]), (None, None), "pooled-only fields")
                continue
            trace = traces[key(r)]
            if r["metric"] == "simplevqa":
                check(row["kind"], "window", "SimpleVQA kind")
                check(row["pooling"], "mean-fp32", "SimpleVQA pooling")
                check(int(job["simplevqa_window"]), 32, "SimpleVQA motion window")
                sampling = job["simplevqa_sampling"]
                if sampling not in ("fixed", "native"):
                    raise ValueError(f"unknown SimpleVQA schedule {sampling}")
                step = 32 if sampling == "fixed" else round(int(job["fps_num"])/int(job["fps_den"]))
                check(int(job["simplevqa_step"]), step, "SimpleVQA step")
                check(int(job["simplevqa_intervals"]), count//step, "SimpleVQA intervals")
                check(int(job["simplevqa_tail_frames"]), count%step, "SimpleVQA tail")
                check(int(row["spatial_samples"]), count//step, "SimpleVQA spatial count")
                if trace:
                    check([i for i, _ in trace], list(range(0, count//step*step, step)), "window starts")
                    mean = math.fsum(v for _, v in trace)/len(trace)
                    if not math.isclose(mean, float(row["value"]), abs_tol=2e-6):
                        raise ValueError("inconsistent SimpleVQA mean")
            check(int(row["samples"]), len(trace), "trace length")
            for field in ("samples", "excluded", "minimum", "worst-index", "qcs", "lower", "upper"):
                name = "qcs_" + field if field in ("upper", "lower") else field.replace("-", "_")
                value = None if r[field] == "inf" else number(r[field])
                check(number(row[name]), value, field)
            if trace:
                index, minimum = min(trace, key=lambda x: x[1])
                if r["metric"] == "cambi":
                    index = max(trace, key=lambda x: x[1])[0]
                    check(r["qcs-reason"], "not-applicable", "CAMBI QCS")
                    mean = math.fsum(v for _, v in trace)/len(trace)
                    if not math.isclose(mean, float(row["value"]), abs_tol=1e-10):
                        raise ValueError("inconsistent CAMBI mean")
                check(row["minimum_status"], "positive-infinity" if math.isinf(minimum) else "ok", "minimum status")
                check(index, int(row["worst_index"]), "worst index")
                check(minimum, number(r["minimum"]), "minimum value")
                check(row["worst_pts_us"], report["timeline"][index]["pts_us"], "worst PTS")
            why = r["qcs-reason"]
            expected_status = {"disabled": "disabled", "none": "ok", "not-applicable": "not-applicable"}.get(why, "unavailable")
            check(row["qcs_status"], expected_status, "QCS status")
            if expected_status == "unavailable":
                check(row["qcs_reason"], why, "QCS reason")
            if r["qcs"] != "none":
                lower, upper = float(row["qcs_lower"]), float(row["qcs_upper"])
                area = math.fsum(max(0, min(x, upper) - lower) for _, x in trace)
                expected = 100 * area / (upper - lower) / len(trace)
                if not math.isclose(float(row["qcs"]), expected, rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"{key(r)} QCS from exported samples: expected {expected}")
                qcs_count += 1
    check(len(samples), 0, "unmatched samples")
    check(len(summaries), 0, "unmatched summaries")
    return qcs_count


def validate_cvqa(report, profile):
    """Independently apply the checked four-parameter profile to exported raw values."""
    model = report["models"].get("cvqa-hdr-nr")
    if not model:
        return
    import numpy as np
    import torch

    check(hashlib.sha256(profile.read_bytes()).hexdigest(), model["profile_sha256"], "CVQA profile")
    high, low, center, width = map(float, np.load(profile, allow_pickle=False))

    def calibrated(row):
        raw = float(row["raw"])
        expected = low + (high - low) / (1 + math.exp((center - raw) / abs(width)))
        if not math.isclose(float(row["value"]), expected, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{row['side']} CVQA calibration: expected {expected}")
        return raw

    sides = defaultdict(list)
    for row in report["samples"]:
        if row["metric"] == "cvqa-hdr-nr" and row["status"] == "ok":
            sides[row["side"]].append(calibrated(row))
    for row in report["summaries"]:
        if row["metric"] == "cvqa-hdr-nr" and row["status"] == "ok":
            raw = torch.as_tensor(sides[row["side"]], dtype=torch.float32, device="cpu")
            check(calibrated(row), raw.mean().item(), "CVQA raw pool")


def main():
    if sys.argv[1:] == ["--frame-ipc-worker"]:
        return relay()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvqa-profile", type=Path, help="verify raw pooling and calibration using NR_HDR_VQA.npy")
    parser.add_argument("replies", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    with args.replies.open(encoding="ascii") as source:
        ready, jobs = read_replies(source)
    for path in args.reports:
        try:
            report = read_report(path)
            count = validate(report, ready, jobs)
            if args.cvqa_profile:
                validate_cvqa(report, args.cvqa_profile)
        except (ValueError, KeyError, TypeError, IndexError, OSError, ImportError, ArithmeticError, csv.Error) as exc:
            parser.error(f"{path}: {exc}")
        print(f"PASS {path} ({len(report['samples'])} samples, {count} QCS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
