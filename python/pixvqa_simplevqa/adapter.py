"""Run the upstream SimpleVQA single-video demo with explicit model provenance.

No PyTorch code is vendored. The official demo is executed in a temporary,
isolated working directory to satisfy its fixed relative ckpts/ path.
CPU runs a staged overlay (no DataParallel; ``map_location`` on load) because
upstream unconditionally wraps the model in DataParallel. The CUDA path
uses a rolling-window motion sampler with FFmpeg BGR24 decoding for spatial
and motion frames. Optional ``--use-worker`` amortizes imports for batch
CUDA scoring. Deterministic inference is enabled by default.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from pixvqa_video.stream_selection import VIDEO_ENTRIES, select_video_track
from pixvqa_video.ffmpeg_bins import FFmpegBinError, resolve_ffprobe_bin
from pixvqa_video.frame_count import is_mov_container, resolve_presentation_frame_count


class SetupError(RuntimeError):
    """Missing/invalid inputs or required runtime dependencies."""


class InferenceError(RuntimeError):
    """The upstream implementation did not complete with a valid score."""


REQUIRED_IMPORTS = ("torch", "torchvision", "pytorchvideo", "cv2", "PIL", "numpy")
# Pip distribution names for metadata.version (no import of torch / cv2 required).
_RUNTIME_DIST_NAMES = (
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("pytorchvideo", "pytorchvideo"),
    ("numpy", "numpy"),
    ("opencv_python", "opencv-python"),
    ("pillow", "Pillow"),
)
MODEL_FILES = ("test_demo.py", "model/UGC_BVQA_model.py")
SCORE_RE = re.compile(r"^\s*(.+),\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$")

# Upstream test_demo.py main() loads a CUDA-saved checkpoint through DataParallel even
# when --is_gpu is absent. CPU hosts need a staged overlay (parity-reviewed; no math change).
_CPU_OVERLAY_OLD_BLOCK = """    model = UGC_BVQA_model.resnet50(pretrained=False)
    model = torch.nn.DataParallel(model)
    model = model.to(device=device)
    model.load_state_dict(torch.load('ckpts/UGC_BVQA_model.pth'))"""
_CPU_OVERLAY_NEW_BLOCK = """    model = UGC_BVQA_model.resnet50(pretrained=False)
    _ckpt = torch.load('ckpts/UGC_BVQA_model.pth', map_location=device)
    if any(_k.startswith('module.') for _k in _ckpt):
        _ckpt = {_k.replace('module.', '', 1): _v for _k, _v in _ckpt.items()}
    model.load_state_dict(_ckpt)
    model = model.to(device=device)"""
# The official demo leaves SlowFast in training mode while calling eval() only
# on the spatial regressor. Disable stochastic/training-time behavior in both.
# The staged file adapter and the frame worker run in separate interpreters.
# Both need the same deterministic FP32 policy before their first forward pass.
_SIMPLEVQA_DETERMINISM_HELPER = '''
def _pixvqa_deterministic_inference():
    import os as _os
    # Determinism is the production default. An explicit opt-out remains
    # available only for controlled performance diagnostics.
    if _os.environ.get("PIXVQA_LEARNED_DETERMINISTIC", "1").lower() in ("0", "false", "no"):
        return
    _os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import random as _random
    import numpy as _numpy
    _random.seed(0)
    _numpy.random.seed(0)
    torch.manual_seed(0)
    # Deterministic convolutions may still use TF32. Its lower precision
    # changes the pooled score when a stream splits a long regression batch.
    if torch.version.cuda is not None:
        conv = getattr(torch.backends.cudnn, "conv", None)
        if hasattr(conv, "fp32_precision") and hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            conv.fp32_precision = "ieee"
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
'''

# Optional one-process-per-file trace for locating the first differing tensor.
# Enabled only by PIXVQA_SIMPLEVQA_TRACE_DIR and has no effect on normal scoring.
_SIMPLEVQA_TRACE_HELPER = '''
def _pixvqa_trace_tensor(stage, value):
    import os as _os
    _root = _os.environ.get("PIXVQA_SIMPLEVQA_TRACE_DIR")
    if not _root:
        return
    import hashlib as _hashlib
    import json as _json
    from pathlib import Path as _Path
    import torch as _torch
    _path = _Path(_root)
    _path.mkdir(parents=True, exist_ok=True)
    _tensor = value.detach().to("cpu").contiguous()
    _arr = _tensor.numpy()
    _record = {
        "stage": stage,
        "sha256": _hashlib.sha256(_arr.tobytes()).hexdigest(),
        "shape": list(_tensor.shape),
        "dtype": str(_tensor.dtype),
        "deterministic": _torch.are_deterministic_algorithms_enabled(),
    }
    with (_path / ("simplevqa-" + str(_os.getpid()) + ".jsonl")).open("a", encoding="utf-8") as _out:
        _out.write(_json.dumps(_record, sort_keys=True) + "\\n")
'''

# OpenCV remains in the upstream script for image transforms only.
# Decoded video pixels always originate from the FFmpeg subprocess.
_SIMPLEVQA_CAPTURE_HELPER = '''
from pixvqa_video.ffmpeg_bgr import FFmpegCapture as _pixvqa_video_capture
'''

_MOTION_MODEL_TO_DEVICE = "    model_motion = model_motion.to(device)"
_MOTION_MODEL_EVAL = "    model_motion.eval()"


def _motion_eval_overlay(text: str) -> str:
    """Place the SlowFast backbone in eval mode in a staged upstream demo."""
    if text.count(_MOTION_MODEL_TO_DEVICE) != 1:
        raise SetupError("upstream SimpleVQA motion-model initialization changed")
    if _MOTION_MODEL_EVAL not in text:
        text = text.replace(
            _MOTION_MODEL_TO_DEVICE,
            _MOTION_MODEL_TO_DEVICE + "\n" + _MOTION_MODEL_EVAL,
            1,
        )
    init = "    model_motion = slowfast()"
    if text.count(init) != 1:
        raise SetupError("upstream SimpleVQA motion-model construction changed")
    if "def _pixvqa_deterministic_inference():" not in text:
        # Insert helper above the entrypoint, never inside its function body.
        anchor = "def main(config):"
        if text.count(anchor) != 1:
            raise SetupError("upstream SimpleVQA entrypoint changed")
        text = text.replace(anchor, _SIMPLEVQA_DETERMINISM_HELPER + "\n" + anchor, 1)
    text = text.replace(init, "    _pixvqa_deterministic_inference()\n" + init, 1)
    if "from pixvqa_video.ffmpeg_bgr import FFmpegCapture as _pixvqa_video_capture" not in text:
        anchor = "def main(config):"
        text = text.replace(anchor, _SIMPLEVQA_CAPTURE_HELPER + "\n" + anchor, 1)
    # Reuse the upstream sampling, resizing and color-conversion logic.
    # Only substitute the VideoCapture implementation, including both the
    # spatial and rolling-window motion decoding passes.
    text = text.replace("cv2.VideoCapture(", "_pixvqa_video_capture(")
    if "def _pixvqa_trace_tensor(" not in text:
        anchor = "def main(config):"
        text = text.replace(anchor, _SIMPLEVQA_TRACE_HELPER + "\n" + anchor, 1)
    # Only instrument the official main() path here; the persistent worker
    # executes the same main(), whereas shared-GPU uses infer_from_tensors().
    spatial = "            video_dist_spatial = video_dist_spatial.to(device)"
    motion = "                ele = pack_pathway_output(ele, device)"
    features = "                ele_slow_feature, ele_fast_feature = model_motion(ele)"
    output = "            outputs = model(video_dist_spatial, feature_motion)"
    for snippet in (spatial, motion, features, output):
        if text.count(snippet) != 1:
            raise SetupError("upstream SimpleVQA trace anchor changed: " + snippet.strip())
    text = text.replace(spatial, spatial + "\n            _pixvqa_trace_tensor('spatial_input', video_dist_spatial)", 1)
    text = text.replace(motion, motion + "\n                _pixvqa_trace_tensor('motion_slow_%d' % idx, ele[0])" + "\n                _pixvqa_trace_tensor('motion_fast_%d' % idx, ele[1])", 1)
    text = text.replace(features, features + "\n                _pixvqa_trace_tensor('slowfast_slow_%d' % idx, ele_slow_feature)" + "\n                _pixvqa_trace_tensor('slowfast_fast_%d' % idx, ele_fast_feature)", 1)
    text = text.replace(output, "            _pixvqa_trace_tensor('motion_features', feature_motion)\n" + output + "\n            _pixvqa_trace_tensor('score', outputs)", 1)
    return text


_CPU_OVERLAY_EXTRA = (
    ("with torch.no_grad():", "with torch.inference_mode():"),
    (
        "feature_motion = torch.zeros([n_clip, 2048+256])",
        "feature_motion = torch.zeros([n_clip, 2048+256], device=device)",
    ),
)

# CUDA single-decode overlay: one OpenCV pass for spatial keyframes + motion clips.
# Parity-reviewed on official 960x540/8s clip (exact FP32 score 2.9507508277893066).
_CUDA_SINGLE_DECODE_MAIN_OLD = """        video_dist_spatial, video_name = video_processing_spatial(config.dist)
        video_dist_motion, video_name = video_processing_motion(config.dist)"""
_CUDA_SINGLE_DECODE_MAIN_NEW = """        video_dist_spatial, video_name = video_processing_spatial(config.dist)
        video_dist_motion, video_name = video_processing_motion_stream(config.dist)"""
_CUDA_UNIFIED_FN_ANCHOR = "def pack_pathway_output(frames, device):"
# Rolling-window streaming decoder is the sole CUDA inference path.
_CUDA_STREAMING_MOTION_FN = '''
def video_processing_motion_stream(dist):
    """Yield upstream SlowFast windows while keeping at most 32 decoded tensors."""
    from collections import deque

    cap = cv2.VideoCapture(dist)
    video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(round(cap.get(cv2.CAP_PROP_FPS)))
    if fps <= 0:
        cap.release()
        raise ValueError("SimpleVQA: OpenCV reported an invalid frame rate")
    n_clip = int(video_length / fps)
    if n_clip < 1:
        cap.release()
        raise ValueError("SimpleVQA requires at least one full second of video")
    tf = transforms.Compose([
        transforms.Resize([224, 224]), transforms.ToTensor(),
        transforms.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]),
    ])

    class MotionWindows:
        def __len__(self):
            return max(8, n_clip)

        def __iter__(self):
            # OpenCV capture belongs to this iterator; it is closed on exhaustion
            # or generator finalization (including exceptions).
            window = deque(maxlen=32)
            decoded = 0
            next_clip = 0
            last_frame = None
            last_clip = None
            try:
                for _ in range(video_length):
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    # Keep only a single decoded-frame index, even on corrupt inputs.
                    idx = decoded
                    decoded += 1
                    last_frame = frame
                    # We need the transformed frame only if a motion window uses it.
                    first_clip = max(0, (idx - 31 + fps - 1) // fps)
                    last_including = min(n_clip - 1, idx // fps)
                    if first_clip > last_including:
                        continue
                    tensor = tf(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    window.append((idx, tensor))
                    while next_clip < n_clip and idx >= next_clip * fps + 31:
                        start = next_clip * fps
                        selected = [value for pos, value in window if start <= pos < start + 32]
                        if len(selected) != 32:
                            raise RuntimeError("SimpleVQA streaming motion window incomplete")
                        last_clip = torch.stack(selected)
                        yield last_clip
                        next_clip += 1

                if last_frame is None:
                    raise ValueError("SimpleVQA: no decoded frames")
                # Upstream pads unread frames with the final successfully decoded
                # frame and pads the last incomplete 32-frame motion window.
                tail = tf(Image.fromarray(cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)))
                while next_clip < n_clip:
                    start = next_clip * fps
                    selected = [value for pos, value in window if start <= pos < start + 32]
                    # Missing indices are contiguous after the last decoded frame.
                    first_missing = max(start, decoded)
                    if len(selected) != max(0, min(decoded, start + 32) - start):
                        raise RuntimeError("SimpleVQA streaming tail window incomplete")
                    selected.extend([tail] * (32 - len(selected)))
                    last_clip = torch.stack(selected)
                    yield last_clip
                    next_clip += 1
                for _ in range(n_clip, 8):
                    yield last_clip
            finally:
                cap.release()

    return MotionWindows(), dist
'''

# PQ / HLG and common alias strings from ffprobe color_transfer (SDR-only reference).
_HDR_TRANSFER_REJECT = frozenset({
    "smpte2084",
    "arib-std-b67",
    "pq",
    "hlg",
    "smpte428",
})
# Upstream pads motion clips to this minimum while keeping one spatial sample per second.
_UPSTREAM_CLIP_MIN = 8


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def runtime_stack_versions() -> dict[str, str | None]:
    """Best-effort versions for experiment manifests (pip metadata only; no heavy imports).

    Values are None when the distribution is not installed in the current interpreter
    (e.g. minimal CI). CUDA / compiled feature flags are not queried here.
    """
    versions: dict[str, str | None] = {
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
    }
    for key, dist in _RUNTIME_DIST_NAMES:
        try:
            versions[key] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def _resolved_ffprobe(ffprobe: str | None) -> str:
    if ffprobe is not None:
        return ffprobe
    try:
        return resolve_ffprobe_bin()
    except FFmpegBinError as exc:
        raise SetupError(str(exc)) from exc


def staged_demo_env() -> dict[str, str]:
    """Make PixVQA's decoder importable by an upstream demo staged outside the repo.

    The Python adapter itself is importable via the caller's module search path,
    which is not inherited as sys.path by a separate script in /tmp.
    """
    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[1])
    existing = env.get("PYTHONPATH", "")
    paths = [part for part in existing.split(os.pathsep) if part and part != root]
    env["PYTHONPATH"] = os.pathsep.join([root, *paths])
    return env


def _run_ffprobe(ffprobe: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    """Invoke ffprobe; OSError and failures become SetupError."""
    cmd = [ffprobe, "-v", "error", *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise SetupError(f"could not launch ffprobe ({ffprobe!r}): {exc}") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip()
        if len(tail) > 500:
            tail = tail[-500:]
        raise SetupError(f"ffprobe failed ({' '.join(cmd[:6])}…): {tail or proc.returncode}")
    return proc


def _parse_fps(stream: dict) -> float:
    rate = str(stream.get("avg_frame_rate") or "").split("/")
    if len(rate) != 2:
        raise ValueError("avg_frame_rate")
    fps = float(rate[0]) / float(rate[1])
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps")
    return fps


def _parse_duration_seconds(raw: object) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "n/a":
        return None
    try:
        d = float(s)
    except ValueError:
        return None
    if not math.isfinite(d) or d < 0:
        return None
    return d


def _parse_nb_frames(raw: object) -> int | None:
    """Frame count from stream metadata, or None if unknown / N/A."""
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().upper() == "N/A":
        return None
    try:
        n = int(raw)
    except (TypeError, ValueError):
        return None
    if n < 0:
        return None
    return n


def _format_duration_seconds(format_block: dict) -> float | None:
    """Prefer floating `format.duration` from ffprobe JSON."""
    val = format_block.get("duration")
    got = _parse_duration_seconds(val)
    if got is not None:
        return got
    tags = format_block.get("tags")
    if isinstance(tags, dict):
        for tag in ("DURATION", "duration"):
            if tag not in tags:
                continue
            s = str(tags[tag]).strip()
            if not s:
                continue
            # e.g. 0:00:01.23 or plain seconds
            if s.count(":") >= 2:
                parts = s.split(":")
                try:
                    sec = float(parts[-1])
                    total = sec + int(parts[-2]) * 60
                    if len(parts) >= 3:
                        total += int(parts[-3]) * 3600
                    if math.isfinite(total) and total >= 0:
                        return total
                except (ValueError, TypeError, IndexError):
                    pass
            else:
                got2 = _parse_duration_seconds(s)
                if got2 is not None:
                    return got2
    return None


def inspect_video(path: Path, ffprobe: str | None = None, *,
                  max_frames: int = -1, fps: float | None = None) -> dict:
    if max_frames != -1 and max_frames <= 0:
        raise SetupError("--max-frames expects a positive integer or -1")
    ffprobe = _resolved_ffprobe(ffprobe)
    path = path.expanduser().resolve()
    if not path.is_file():
        raise SetupError(f"video not found: {path}")
    suffix = path.suffix.lower()
    # Upstream reads via OpenCV; extension-only raw containers are unsupported (ambiguous transport).
    if suffix in (".yuv", ".raw"):
        raise SetupError(
            "upstream SimpleVQA demo expects compressed video with a known codec, not raw YUV/raw pixel"
        )

    stream_proc = _run_ffprobe(
        ffprobe,
        [
            "-select_streams",
            "v",
            "-show_entries",
            f"stream=index,nb_frames,avg_frame_rate,codec_name,width,height,color_transfer:{VIDEO_ENTRIES}",
            "-of",
            "json",
            str(path),
        ],
    )
    try:
        stream_root = json.loads(stream_proc.stdout)
    except json.JSONDecodeError as exc:
        raise SetupError("ffprobe stream output is not valid JSON") from exc
    if not isinstance(stream_root, dict):
        raise SetupError("ffprobe stream output JSON root is not an object")
    streams = stream_root.get("streams")
    if not isinstance(streams, list) or not streams:
        raise SetupError("video has no video stream for SimpleVQA preflight")
    if not all(isinstance(item, dict) for item in streams):
        raise SetupError("ffprobe stream record is not a JSON object")
    stream = select_video_track(streams)
    if stream is None:
        raise SetupError("video has no playback video track for SimpleVQA preflight")

    format_proc = _run_ffprobe(
        ffprobe,
        ["-show_entries", "format=duration,format_name", "-of", "json", str(path)],
    )
    try:
        fmt_root = json.loads(format_proc.stdout)
    except json.JSONDecodeError as exc:
        raise SetupError("ffprobe format output is not valid JSON") from exc
    if not isinstance(fmt_root, dict):
        raise SetupError("ffprobe format output JSON root is not an object")
    fmt_val = fmt_root.get("format")
    if fmt_val is None:
        fmt: dict = {}
    elif isinstance(fmt_val, dict):
        fmt = fmt_val
    else:
        raise SetupError("ffprobe format record is not a JSON object")
    duration_s = _format_duration_seconds(fmt)

    fps_override = fps is not None
    try:
        if fps is None:
            fps = _parse_fps(stream)
    except (KeyError, IndexError, ValueError, ZeroDivisionError, TypeError) as exc:
        raise SetupError("video metadata has no valid video stream/frame rate") from exc

    rounded_fps = max(1, int(round(fps)))
    nb_parsed = _parse_nb_frames(stream.get("nb_frames"))
    if stream.get("nb_frames") not in (None, "N/A") and nb_parsed is None:
        raise SetupError("invalid or malformed nb_frames in video stream metadata")

    advertised_frame_count = nb_parsed
    frame_count_basis = "container" if nb_parsed is not None else "duration_estimate"
    if max_frames > 0 or fps_override or is_mov_container(fmt.get("format_name")):
        if type(stream.get("index")) is not int:
            raise SetupError("ffprobe did not identify the selected video track")
        try:
            nb_parsed, frame_count_basis = resolve_presentation_frame_count(
                ffprobe, path, nb_parsed, fmt.get("format_name"), stream=str(stream["index"]),
                max_frames=max_frames,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise SetupError(f"could not establish SimpleVQA presentation-frame count: {exc}") from exc

    if max_frames > 0 or fps_override:
        # The container duration describes the full clip at its original rate.
        duration_s = nb_parsed / fps

    # Reject sub-second or invalid clips when duration is known.
    if duration_s is not None:
        if duration_s <= 0:
            raise SetupError("invalid video duration (non-positive)")
        if duration_s < 1.0:
            raise SetupError("upstream SimpleVQA requires at least one full second of video (duration < 1s)")

    if nb_parsed is not None:
        if nb_parsed < rounded_fps:
            raise SetupError("upstream SimpleVQA requires at least one full second of video (frame count too low)")
    elif duration_s is not None:
        approx_frames = duration_s * fps
        if approx_frames < float(rounded_fps):
            raise SetupError("upstream SimpleVQA requires at least one full second of video (estimated frames too low)")
    else:
        raise SetupError(
            "cannot verify video length for SimpleVQA preflight (missing nb_frames and duration)"
        )

    if nb_parsed is not None:
        spatial_samples = nb_parsed // rounded_fps
        if spatial_samples < _UPSTREAM_CLIP_MIN:
            raise SetupError(
                f"upstream SimpleVQA requires at least {_UPSTREAM_CLIP_MIN} spatial "
                f"samples (~{_UPSTREAM_CLIP_MIN}s); got {spatial_samples}"
            )
    elif duration_s is not None and duration_s < float(_UPSTREAM_CLIP_MIN):
        raise SetupError(
            f"upstream SimpleVQA requires at least {_UPSTREAM_CLIP_MIN}s of video "
            f"(motion clips pad to {_UPSTREAM_CLIP_MIN} while spatial stays at duration)"
        )

    tr_raw = stream.get("color_transfer")
    tr_norm = str(tr_raw).strip().lower() if tr_raw not in (None, "") else None
    if tr_norm in _HDR_TRANSFER_REJECT:
        raise SetupError("SimpleVQA reference backend supports SDR only; PQ/HLG rejected")
    # Missing/unknown transfer: still allow SDR workflows; HDR must not be labeled as unknown in practice.

    return {
        "codec": stream.get("codec_name"),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "fps": fps,
        "frame_count": nb_parsed,
        "container_frame_count": advertised_frame_count,
        "frame_count_basis": frame_count_basis,
        "duration_seconds": duration_s,
        "transfer": tr_raw if tr_raw is not None else "unknown",
    }


def verified_install(repo: Path) -> bool:
    from pixvqa_sources import SIMPLEVQA, verified_export
    from . import PINNED_COMMIT, SLOWFAST_NAME

    try:
        return verified_export(repo, PINNED_COMMIT, SIMPLEVQA,
                               {"ckpts/UGC_BVQA_model.pth", f"ckpts/{SLOWFAST_NAME}"})
    except (OSError, ValueError) as exc:
        raise SetupError(str(exc)) from exc


def validate(repo: Path, checkpoint: Path, video: Path, *,
             check_imports: bool = True, probe_video: bool = True,
             ffprobe: str | None = None, max_frames: int = -1, fps: float | None = None) -> dict:
    repo, checkpoint, video = (p.expanduser().resolve() for p in (repo, checkpoint, video))
    if not repo.is_dir():
        raise SetupError(f"upstream SimpleVQA checkout not found: {repo}")
    for name in MODEL_FILES:
        if not (repo / name).is_file():
            raise SetupError(f"upstream SimpleVQA missing {name}")
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise SetupError(f"SimpleVQA trained checkpoint missing/empty: {checkpoint}")
    if verified_install(repo):
        from . import PINNED_CHECKPOINT_SHA256, SLOWFAST_NAME, SLOWFAST_SHA256

        backbone = checkpoint.parent / SLOWFAST_NAME
        if digest(checkpoint) != PINNED_CHECKPOINT_SHA256:
            raise SetupError("SimpleVQA checkpoint hash mismatch")
        if not backbone.is_file() or digest(backbone) != SLOWFAST_SHA256:
            raise SetupError("SimpleVQA SlowFast backbone missing or incorrect")
    if check_imports:
        missing = [name for name in REQUIRED_IMPORTS if importlib.util.find_spec(name) is None]
        if missing:
            raise SetupError("missing required Python modules: " + ", ".join(missing))
    meta = inspect_video(video, ffprobe=ffprobe, max_frames=max_frames, fps=fps) if probe_video else {}
    tr = meta.get("transfer")
    if isinstance(tr, str) and tr.strip().lower() in _HDR_TRANSFER_REJECT:
        raise SetupError("SimpleVQA reference backend supports SDR only; PQ/HLG rejected")
    out: dict[str, object] = {
        "repo": str(repo),
        "checkpoint": str(checkpoint),
        "video": str(video),
        "input": meta,
        "runtime_stack": runtime_stack_versions(),
    }
    return out


def cpu_overlay_test_demo(src: Path) -> str:
    """Return CPU-safe test_demo.py text (no DataParallel; map_location honors device).

    Fails explicitly when upstream layout differs from the pinned block (commit 017edda).
    """
    try:
        text = src.read_text(encoding="utf-8")
    except OSError as exc:
        raise SetupError(f"could not read upstream test_demo.py: {exc}") from exc
    if _CPU_OVERLAY_OLD_BLOCK not in text:
        raise SetupError(
            "upstream test_demo.py layout changed; CPU overlay block not found "
            "(expected DataParallel + torch.load without map_location at main())"
        )
    text = text.replace(_CPU_OVERLAY_OLD_BLOCK, _CPU_OVERLAY_NEW_BLOCK, 1)
    for old, new in _CPU_OVERLAY_EXTRA:
        if old not in text:
            raise SetupError(
                f"upstream test_demo.py layout changed; expected snippet missing: {old!r}"
            )
        text = text.replace(old, new, 1)
    return _motion_eval_overlay(text)


_SHARED_GPU_MODEL_FN = '''

_MODEL_CACHE = None

def load_models_once(device):
    """Load SlowFast + ResNet regressor once; reuse for all subsequent inferences."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    _pixvqa_deterministic_inference()
    model_motion = slowfast()
    model_motion = model_motion.to(device)
    model_motion.eval()
    model = UGC_BVQA_model.resnet50(pretrained=False)
    model = torch.nn.DataParallel(model)
    model = model.to(device=device)
    model.load_state_dict(torch.load('ckpts/UGC_BVQA_model.pth'))
    model.eval()
    _MODEL_CACHE = (model_motion, model, device)
    return _MODEL_CACHE


def infer_from_tensors(spatial_cpu, motion_clips, device=None):
    """FP32 inference from CPU spatial tensor and motion clip tensors (parity with main())."""
    if device is None:
        device = torch.device('cuda')
    model_motion, model, _ = load_models_once(device)
    with torch.no_grad():
        model.eval()
        video_dist_spatial = spatial_cpu.to(device)
        video_dist_spatial = video_dist_spatial.unsqueeze(dim=0)
        n_clip = len(motion_clips)
        feature_motion = torch.zeros([n_clip, 2048 + 256])
        for idx, ele in enumerate(motion_clips):
            ele = ele.unsqueeze(dim=0)
            ele = ele.permute(0, 2, 1, 3, 4)
            ele = pack_pathway_output(ele, device)
            ele_slow_feature, ele_fast_feature = model_motion(ele)
            ele_slow_feature = ele_slow_feature.squeeze()
            ele_fast_feature = ele_fast_feature.squeeze()
            ele_feature_motion = torch.cat([ele_slow_feature, ele_fast_feature])
            ele_feature_motion = ele_feature_motion.unsqueeze(dim=0)
            feature_motion[idx] = ele_feature_motion
        feature_motion = feature_motion.unsqueeze(dim=0)
        outputs = model(video_dist_spatial, feature_motion)
        return outputs.item()


def score_video_path(dist, device=None):
    """Decode (streaming overlay) + single-model inference — used by shared GPU daemon."""
    if device is None:
        device = torch.device('cuda')
    load_models_once(device)
    video_dist_spatial, video_name = video_processing_spatial(dist)
    video_dist_motion, _ = video_processing_motion_stream(dist)
    score = infer_from_tensors(video_dist_spatial, video_dist_motion, device)
    return score, video_name
'''

_MAIN_ANCHOR = "def main(config):"


def cuda_single_decode_overlay_test_demo(src: Path) -> str:
    """Return CUDA test_demo.py with FFmpeg-backed rolling-window decoding.

    Upstream DataParallel, checkpoint, sampling, color pipeline, and tensor shapes
    are unchanged. Fails explicitly when upstream layout differs from pinned anchors.
    """
    try:
        text = src.read_text(encoding="utf-8")
    except OSError as exc:
        raise SetupError(f"could not read upstream test_demo.py: {exc}") from exc
    if _CUDA_SINGLE_DECODE_MAIN_OLD not in text:
        raise SetupError(
            "upstream test_demo.py layout changed; single-decode main() block not found "
            "(expected separate video_processing_spatial/motion calls)"
        )
    if _CUDA_UNIFIED_FN_ANCHOR not in text:
        raise SetupError(
            "upstream test_demo.py layout changed; pack_pathway_output anchor not found"
        )
    text = text.replace(_CUDA_UNIFIED_FN_ANCHOR, _CUDA_STREAMING_MOTION_FN + "\n" + _CUDA_UNIFIED_FN_ANCHOR, 1)
    text = text.replace(_CUDA_SINGLE_DECODE_MAIN_OLD, _CUDA_SINGLE_DECODE_MAIN_NEW, 1)
    return _motion_eval_overlay(text)


def cuda_shared_gpu_overlay_test_demo(src: Path) -> str:
    """Streaming CUDA overlay plus one-time model load and tensor-level inference API."""
    text = cuda_single_decode_overlay_test_demo(src)
    if "def load_models_once(" in text:
        return text
    if _MAIN_ANCHOR not in text:
        raise SetupError(
            "upstream test_demo.py layout changed; main() anchor not found for shared GPU overlay"
        )
    text = text.replace(_MAIN_ANCHOR, _SHARED_GPU_MODEL_FN + "\n" + _MAIN_ANCHOR, 1)
    return text


class FrameAssetError(SetupError):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def frame_demo(repo: Path):
    """Stage only the two verified source files. No user checkout on sys.path."""
    from .worker_process import load_staged

    from pixvqa_sources import SIMPLEVQA

    with tempfile.TemporaryDirectory(prefix="pixvqa_simplevqa_frame_") as tmp:
        root = Path(tmp)
        (root / "model").mkdir()
        (root / "model/__init__.py").touch()
        for name, expected in SIMPLEVQA.items():
            source = (repo / name).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(source).hexdigest() != expected:
                raise FrameAssetError("invalid-simplevqa-source", f"unverified SimpleVQA source {name}")
            (root / name).write_bytes(source)
        staged = root / "test_demo.py"
        staged.write_text(cuda_single_decode_overlay_test_demo(staged), encoding="utf-8")
        return load_staged(root)


def local_slowfast(builder, backbone):
    """Use the verified weights, without querying PyTorch Hub."""
    import torch

    net = builder(pretrained=False)
    weights = torch.load(backbone, map_location="cpu", weights_only=True)
    net.load_state_dict(weights["model_state"], strict=True)
    return net


def frame_models(repo: Path, checkpoint: Path):
    """Load verified weights locally, with no hub download during playback."""
    from . import PINNED_CHECKPOINT_SHA256, SLOWFAST_NAME, SLOWFAST_SHA256

    if digest(checkpoint) != PINNED_CHECKPOINT_SHA256:
        raise FrameAssetError("invalid-checkpoint", "SimpleVQA checkpoint hash mismatch")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    backbone = checkpoint.parent / SLOWFAST_NAME
    if not backbone.is_file():
        backbone = Path(torch.hub.get_dir()) / "checkpoints" / SLOWFAST_NAME
    if not backbone.is_file():
        raise FrameAssetError("missing-backbone", f"SlowFast cache missing at {backbone}")
    if digest(backbone) != SLOWFAST_SHA256:
        raise FrameAssetError("invalid-backbone", "SlowFast hash mismatch")

    demo = frame_demo(repo)
    demo._pixvqa_deterministic_inference()
    builder = demo.slowfast_r50

    def build_motion(*, pretrained):
        if not pretrained:
            raise SetupError("SimpleVQA requires a pretrained SlowFast backbone")
        return local_slowfast(builder, backbone)

    demo.slowfast_r50 = build_motion
    motion = demo.slowfast().eval()
    regressor = demo.UGC_BVQA_model.resnet50(pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    regressor.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    return demo, motion, regressor.eval()


def parse_score(text: str, expected_video: Path) -> float:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise InferenceError("upstream result must contain exactly one video score line")
    match = SCORE_RE.fullmatch(lines[0])
    if not match:
        raise InferenceError("upstream result line is not valid path,score CSV")
    try:
        score = float(match.group(2))
    except ValueError as exc:
        raise InferenceError("upstream score is not a valid number") from exc
    if not math.isfinite(score):
        raise InferenceError("upstream predicted a non-finite score")
    path_a = Path(match.group(1)).expanduser().resolve()
    path_b = expected_video.expanduser().resolve()
    if path_a != path_b:
        raise InferenceError("upstream result does not match the requested video path")
    return score


def run(repo: Path, checkpoint: Path, video: Path, *,
        device: str = "cpu", ffprobe: str | None = None,
        timeout: int = 3600, use_worker: bool = False,
        use_shared_gpu_worker: bool = False, max_frames: int = -1, fps: float | None = None) -> dict:
    if device not in ("cpu", "cuda"):
        raise SetupError("device must be cpu or cuda")
    if timeout <= 0:
        raise SetupError("timeout must be positive")
    if use_worker and use_shared_gpu_worker:
        raise SetupError("use_worker and use_shared_gpu_worker are mutually exclusive")
    info = validate(repo, checkpoint, video, ffprobe=ffprobe, max_frames=max_frames, fps=fps)
    repo, checkpoint, video = Path(info["repo"]), Path(info["checkpoint"]), Path(info["video"])
    video_in = str(video)
    if use_shared_gpu_worker:
        if device != "cuda":
            raise SetupError("shared GPU worker backend requires device=cuda")
        from .shared_gpu_client import run_via_shared_gpu_worker

        score, worker_meta = run_via_shared_gpu_worker(
            repo, checkpoint, video, timeout=timeout,
        )
        return {
            "metric": "simplevqa", "quality_score": score, "device": device,
            "checkpoint_sha256": digest(checkpoint),
            "upstream_repo": str(repo), "upstream_commit": git_revision(repo),
            "upstream_test_demo": "cuda-shared-gpu-worker",
            "video": str(video), "video_metadata": info["input"],
            "backend": "shared-gpu-worker", "decoder": "ffmpeg-bgr24",
            "shared_gpu_worker": worker_meta,
            "temporal_semantics": "pooled-video",
            "slowfast_pretrained_source": "upstream PyTorchVideo pretrained cache/download",
            "runtime_stack": info.get("runtime_stack") or runtime_stack_versions(),
        }
    if use_worker:
        if device != "cuda":
            raise SetupError("persistent worker backend requires device=cuda")
        from .worker import run_via_worker

        score = run_via_worker(
            repo, checkpoint, video,
            timeout=timeout,
        )
        return {
            "metric": "simplevqa", "quality_score": score, "device": device,
            "checkpoint_sha256": digest(checkpoint),
            "upstream_repo": str(repo), "upstream_commit": git_revision(repo),
            "upstream_test_demo": "cuda-single-decode-worker",
            "video": str(video), "video_metadata": info["input"],
            "backend": "persistent-worker", "decoder": "ffmpeg-bgr24", "temporal_semantics": "pooled-video",
            "slowfast_pretrained_source": "upstream PyTorchVideo pretrained cache/download",
            "runtime_stack": info.get("runtime_stack") or runtime_stack_versions(),
        }
    exported = verified_install(repo)
    with tempfile.TemporaryDirectory(prefix="pixvqa_simplevqa_") as tmp:
        root = Path(tmp)
        upstream_demo = repo / "test_demo.py"
        if device == "cpu":
            demo = cpu_overlay_test_demo(upstream_demo)
            upstream_test_demo = "cpu-overlay"
        else:
            demo = cuda_single_decode_overlay_test_demo(upstream_demo)
            upstream_test_demo = "cuda-streaming-motion-overlay"
        if max_frames > 0 or fps is not None:
            # Configure every capture in this staged demo, including the no-arg
            # constructor followed by open(). No process-wide OpenCV changes.
            if demo.count(_SIMPLEVQA_CAPTURE_HELPER) != 1:
                raise SetupError("SimpleVQA capture initialization changed")
            demo = demo.replace(
                _SIMPLEVQA_CAPTURE_HELPER,
                _SIMPLEVQA_CAPTURE_HELPER + "from functools import partial\n"
                f"_pixvqa_video_capture = partial(_pixvqa_video_capture, max_frames={max_frames!r}, fps={fps!r})\n",
            )
        # For files without a container count, preflight can only estimate
        # duration. Reuse the spatial decoder's exact count without another pass.
        if info["input"]["frame_count"] is None:
            length = "    video_length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))"
            if length not in demo:
                raise SetupError("SimpleVQA frame count initialization changed")
            demo = demo.replace(length, length + '\n    print("pixvqa-frames", video_length)', 1)
        try:
            if exported:
                from . import SLOWFAST_NAME

                # Avoid symlink privileges on Windows and avoid copying either
                # large checkpoint. Only stage the pinned Python source.
                (root / "model").mkdir()
                (root / "model/__init__.py").touch()
                model = "model/UGC_BVQA_model.py"
                (root / model).write_bytes((repo / model).read_bytes())
                demo = demo.replace("'ckpts/UGC_BVQA_model.pth'", repr(str(checkpoint)))
                slowfast = "slowfast_r50(pretrained=True)"
                if slowfast not in demo:
                    raise SetupError("SimpleVQA SlowFast initialization changed")
                demo = "from pixvqa_simplevqa.adapter import local_slowfast\n" + demo.replace(
                    slowfast, f"local_slowfast(slowfast_r50, {str(checkpoint.parent / SLOWFAST_NAME)!r})")
            else:
                (root / "model").symlink_to(repo / "model", target_is_directory=True)
                (root / "ckpts").mkdir()
                (root / "ckpts" / "UGC_BVQA_model.pth").symlink_to(checkpoint)
            (root / "test_demo.py").write_text(demo, encoding="utf-8")
        except OSError as exc:
            raise SetupError(f"could not stage SimpleVQA demo: {exc}") from exc
        out = root / "result.txt"
        argv = [sys.executable, str(root / "test_demo.py"),
                "--method_name", "single-scale", "--dist", video_in,
                "--output", str(out)]
        if device == "cuda":
            argv.append("--is_gpu")
        try:
            proc = subprocess.run(
                argv, cwd=root, text=True, capture_output=True, timeout=timeout,
                env=staged_demo_env(),
            )
        except subprocess.TimeoutExpired as exc:
            err = (exc.stderr or "").strip()
            if len(err) > 800:
                err = err[-800:]
            raise InferenceError(
                f"SimpleVQA upstream timed out after {timeout}s" + (f": {err}" if err else "")
            ) from exc
        except OSError as exc:
            raise SetupError(f"could not start upstream SimpleVQA process: {exc}") from exc
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()
            out_snip = (proc.stdout or "").strip()
            if len(err) > 1200:
                err = err[-1200:]
            if not err and out_snip:
                if len(out_snip) > 600:
                    out_snip = out_snip[-600:]
                err = f"(stderr empty; stdout tail) {out_snip}"
            raise InferenceError(
                f"SimpleVQA upstream failed (exit {proc.returncode}): {err or 'no error output'}")
        if info["input"]["frame_count"] is None:
            match = re.search(r"^pixvqa-frames ([1-9][0-9]*)$", proc.stdout, re.MULTILINE)
            if not match:
                raise InferenceError("SimpleVQA did not report the decoded frame count")
            info["input"]["frame_count"] = int(match[1])
            info["input"]["frame_count_basis"] = "decoded_count"
        if not out.is_file():
            raise InferenceError("SimpleVQA upstream produced no result file")
        try:
            score = parse_score(out.read_text(encoding="utf-8"), video)
        except (OSError, UnicodeError) as exc:
            raise InferenceError(f"could not read upstream result file: {exc}") from exc
    return {
        "metric": "simplevqa", "quality_score": score, "device": device,
        "checkpoint_sha256": digest(checkpoint),
        "upstream_repo": str(repo), "upstream_commit": git_revision(repo),
        "upstream_test_demo": upstream_test_demo,
        "frames_evaluated": info["input"]["frame_count"],
        "video": str(video), "video_metadata": info["input"],
        "backend": "upstream-test_demo",
        "decoder": "ffmpeg-bgr24",
        "temporal_semantics": "pooled-video",
        "slowfast_pretrained_source": "verified local weights" if exported else "upstream PyTorchVideo pretrained cache/download",
        "runtime_stack": info.get("runtime_stack") or runtime_stack_versions(),
    }


def git_revision(repo: Path) -> str | None:
    if verified_install(repo):
        from . import PINNED_COMMIT

        return PINNED_COMMIT
    proc = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else None
