"""SimpleVQA reference runner (standalone and PixVQA `pixvqa --metrics simplevqa` backend)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pixvqa_scheduler.admission import AdmissionError, optional_admission
from pixvqa_device import DeviceError, resolve_device as select_device

from pixvqa_video.ffmpeg_bins import FFmpegBinError, resolve_ffprobe_bin
from pixvqa_video.ffmpeg_bgr import parse_fps

from .adapter import InferenceError, SetupError, run, validate


def resolve_device(req: str) -> str:
    if req == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        torch = None
    return select_device(req, torch)


def protocol_lines(record: dict, output_json) -> list[str]:
    device = record.get("device") or "unknown"
    score = record.get("quality_score")
    temporal = str(record.get("temporal_semantics") or "pooled-video")
    lines = [
        "pixvqa-protocol 1",
        "pixvqa-value metric simplevqa",
        f"pixvqa-value quality_score {score!r}",
        f"pixvqa-value device {device!r}",
        f"pixvqa-value temporal_semantics {temporal!r}",
        f"pixvqa-value output_json {output_json if output_json else 'none'}",
        "pixvqa-end",
    ]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--test", required=True, type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    ap.add_argument("--ffprobe", default=None,
                    help="Override ffprobe path (default: pinned binary beside learned Python)")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--max-frames", type=int, default=-1,
                    help="Limit the spatial and motion samplers to this many decoded frames.")
    ap.add_argument("--fps", type=parse_fps, help="Override the sampling rate (N or N/D).")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--output-json", default="")
    ap.add_argument(
        "--transient-output",
        action="store_true",
        help="Internal: write JSON to --output-json path but do not persist naming in reports.",
    )
    ap.add_argument("--protocol", choices=("json", "lines"), default="json")
    ap.add_argument(
        "--use-worker",
        action="store_true",
        help="Opt-in: reuse a persistent CUDA worker to amortize import cost across clips.",
    )
    ap.add_argument(
        "--use-shared-gpu-worker",
        action="store_true",
        help=(
            "Opt-in prototype: one cross-process CUDA model scores video paths from "
            "multiple clients (serialized GPU queue; not pipelined)."
        ),
    )
    args = ap.parse_args(argv)
    ffprobe = args.ffprobe
    if ffprobe is None:
        try:
            ffprobe = resolve_ffprobe_bin()
        except FFmpegBinError as exc:
            print(f"pixvqa-simplevqa: {exc}", file=sys.stderr)
            return 2
    if args.use_worker or args.use_shared_gpu_worker:
        if args.fps is not None:
            ap.error("--fps requires standalone file scoring")
        # These optional CUDA clients still submit whole clips.
        if args.max_frames not in (-1, 0):
            print("pixvqa-simplevqa: --max-frames is not enforced by the upstream demo (full-clip score)",
                  file=sys.stderr)
        args.max_frames = -1
    try:
        if args.check:
            result = validate(args.repo, args.checkpoint, args.test, ffprobe=ffprobe,
                              max_frames=args.max_frames, fps=args.fps)
            result["status"] = "assets_and_imports_present"
            result["note"] = "SlowFast pretrained cache and successful inference not checked."
        else:
            dev = resolve_device(args.device)
            if args.use_worker and args.use_shared_gpu_worker:
                print(
                    "pixvqa-simplevqa: --use-worker and --use-shared-gpu-worker are mutually exclusive",
                    file=sys.stderr,
                )
                return 2
            with optional_admission(
                "simplevqa", shared_gpu=args.use_shared_gpu_worker
            ):
                result = run(
                    args.repo,
                    args.checkpoint,
                    args.test,
                    device=dev,
                    ffprobe=ffprobe,
                    timeout=args.timeout,
                    max_frames=args.max_frames,
                    fps=args.fps,
                    use_worker=args.use_worker,
                    use_shared_gpu_worker=args.use_shared_gpu_worker,
                )
        if not args.check and args.output_json and not args.transient_output:
            output = Path(args.output_json)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except AdmissionError as exc:
        print(f"pixvqa-simplevqa: admission: {exc}", file=sys.stderr)
        return 3
    except (SetupError, DeviceError) as exc:
        print(f"pixvqa-simplevqa: setup: {exc}", file=sys.stderr)
        return 2
    except (InferenceError, OSError) as exc:
        print(f"pixvqa-simplevqa: runtime: {exc}", file=sys.stderr)
        return 1
    output_json = None if args.transient_output else (args.output_json or None)
    if not args.check and args.protocol == "lines":
        if not args.output_json:
            print("pixvqa-simplevqa: --protocol lines requires --output-json", file=sys.stderr)
            return 2
        print("\n".join(protocol_lines(result, output_json)))
        return 0
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
