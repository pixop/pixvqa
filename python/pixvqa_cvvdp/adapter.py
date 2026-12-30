"""Run the official cvvdp CLI and collect numerical and runtime metadata."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pixvqa_device import (
    DEVICE_CHOICES, DeviceError, auto_notice, device_record, peak_rss_bytes, resolve_device,
)
from pixvqa_video.stream_selection import VIDEO_ENTRIES, select_video_track
from pixvqa_video.ffmpeg_bins import resolve_ffprobe_legacy
from pixvqa_cvvdp import (
    DISPLAY_MODELS,
    PINNED_COMMIT,
    PINNED_UPSTREAM,
    PINNED_VERSION,
    PINNED_TORCH_VERSION,
    PINNED_TORCHVISION_VERSION,
    HLG_DISPLAYS,
    PQ_DISPLAYS,
    SDR_DISPLAYS,
)

def _ffprobe_bin() -> str:
    return resolve_ffprobe_legacy("PIXVQA_CVVDP_FFPROBE")


class AdapterError(RuntimeError):
    """A preflight or official-CVVDP failure."""


class PreflightError(AdapterError):
    """Inputs, display, or the cvvdp executable were rejected before scoring started."""


def frames_evaluated(test_meta: dict, nframes: int) -> int | None:
    """Frames the official run covers: --nframes caps the test stream length."""
    available = test_meta.get("nb_frames")
    available = int(available) if isinstance(available, str) and available.isdigit() else None
    if nframes > 0:
        return nframes if available is None else min(nframes, available)
    return available


def resolve_cvvdp_binary(cvvdp_bin: str | None) -> str:
    if cvvdp_bin:
        if not (os.path.isfile(cvvdp_bin) and os.access(cvvdp_bin, os.X_OK)):
            raise PreflightError(f"could not execute cvvdp ({cvvdp_bin}): not an executable file")
        return cvvdp_bin
    # The entry point installed with this interpreter matches its pycvvdp and torch.
    for name in ("cvvdp.exe", "cvvdp") if os.name == "nt" else ("cvvdp",):
        beside = Path(sys.executable).parent / name
        if beside.is_file() and os.access(beside, os.X_OK):
            return str(beside)
    binary = shutil.which("cvvdp")
    if not binary:
        raise PreflightError("cvvdp executable not found; see docs/LEARNED_METRICS.md")
    return binary


def check_device(requested: str, report_auto_fallback: bool) -> str:
    """Resolve auto here: upstream get_best_device turns an unavailable cuda into cpu."""
    if requested not in DEVICE_CHOICES:
        raise PreflightError(f"unsupported device {requested!r}; use auto, cpu, or cuda")
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except Exception as exc:
        raise PreflightError(f"CVVDP needs torch in this interpreter: {exc}") from exc
    try:
        effective = resolve_device(requested, torch)
    except DeviceError as exc:
        raise PreflightError(str(exc)) from exc
    notice = auto_notice(requested, effective)
    if notice and report_auto_fallback:
        print(f"pixvqa-cvvdp: warning: {notice}", file=sys.stderr)
    return effective


def logged_device(stderr: str) -> str | None:
    """Official run_cvvdp logs "[INFO] Running on device: X" unless --quiet."""
    found = re.findall(r"Running on device: (\S+)", stderr)
    return found[-1] if found else None


def check_temporal_runtime() -> None:
    """The frame sequence reuses pycvvdp's pooling in this interpreter."""
    try:
        import pycvvdp  # noqa: F401
        import torch  # noqa: F401
    except Exception as exc:
        raise PreflightError(f"CVVDP QCS needs pycvvdp and torch in this interpreter: {exc}") from exc


def check_mixed_api_runtime() -> None:
    """Mixed raw/compressed inputs use predict_video_source in this interpreter."""
    try:
        import pycvvdp  # noqa: F401
        import torch  # noqa: F401
    except Exception as exc:
        raise PreflightError(
            f"Mixed raw/compressed CVVDP needs pycvvdp and torch in this interpreter: {exc}"
        ) from exc


def uses_python_video_source(raw_record: dict | None, interpretation: str) -> bool:
    """Use independent input readers for mixed formats and SDR raw/raw."""
    if not raw_record:
        return False
    ref_raw = bool(raw_record.get("reference_is_raw"))
    test_raw = bool(raw_record.get("test_is_raw"))
    return (ref_raw != test_raw) or (interpretation == "sdr" and ref_raw and test_raw)


def installed_distribution(*names: str) -> dict:
    for name in names:
        try:
            distribution = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        direct_url = None
        raw_direct_url = distribution.read_text("direct_url.json")
        if raw_direct_url:
            try:
                direct_url = json.loads(raw_direct_url)
            except json.JSONDecodeError:
                direct_url = {"invalid": True}
        return {"distribution": distribution.metadata["Name"], "version": distribution.version,
                "direct_url": direct_url}
    return {"distribution": None, "version": None, "direct_url": None}


def private_runtime() -> bool:
    return Path(sys.prefix).resolve() == Path(__file__).resolve().parents[4] / "ai/env"


def runtime_metadata() -> dict:
    cvvdp = installed_distribution("cvvdp", "ColorVideoVDP")
    torch = installed_distribution("torch")
    torchvision = installed_distribution("torchvision")
    commit = None
    if isinstance(cvvdp["direct_url"], dict):
        commit = cvvdp["direct_url"].get("vcs_info", {}).get("commit_id")
    # The portable installer verifies an upstream zip rather than a VCS
    # installation, and uses the CPU (or Apple Silicon) PyTorch wheels.
    stamp = Path(sys.prefix) / "COLORVIDEOVDP_COMMIT"
    if not commit and stamp.is_file():
        commit = stamp.read_text(encoding="ascii").strip()
    torch_pin, vision_pin = PINNED_TORCH_VERSION, PINNED_TORCHVISION_VERSION
    if private_runtime():
        suffix = "" if sys.platform == "darwin" else "+cpu"
        torch_pin = torch_pin.split("+")[0] + suffix
        vision_pin = vision_pin.split("+")[0] + suffix
    version_matches = cvvdp["version"] == PINNED_VERSION
    commit_verified = commit == PINNED_COMMIT
    return {
        "cvvdp": {
            **cvvdp, "expected_version": PINNED_VERSION, "version_matches_expected": version_matches,
            "expected_commit": PINNED_COMMIT, "actual_commit": commit,
            "commit_verified": commit_verified,
            "commit_note": None if commit_verified else
            "The installed package did not provide a matching VCS commit in direct_url.json.",
        },
        "torch": {**torch, "expected_version": torch_pin,
                  "version_matches_expected": torch["version"] == torch_pin},
        "torchvision": {**torchvision, "expected_version": vision_pin,
                        "version_matches_expected": torchvision["version"] == vision_pin},
    }


def probe_video(path: str) -> dict:
    ffprobe = _ffprobe_bin()
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=codec_name,profile,width,height,pix_fmt,color_transfer,color_primaries,"
        "color_space,color_range,nb_frames,duration,r_frame_rate:" + VIDEO_ENTRIES, "-of", "json", path,
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except OSError as exc:
        raise AdapterError(f"could not execute ffprobe ({ffprobe}): {exc}") from exc
    if proc.returncode != 0:
        raise AdapterError(f"ffprobe failed for {path}: {proc.stderr.strip()}")
    try:
        streams = json.loads(proc.stdout).get("streams") or []
    except json.JSONDecodeError as exc:
        raise AdapterError(f"ffprobe returned invalid JSON for {path}") from exc
    if not streams:
        raise AdapterError(f"no video stream in {path}")
    # Upstream chooses its own track; do not score a different track silently.
    if len(streams) != 1 or select_video_track(streams) is None:
        raise AdapterError("ColorVideoVDP requires exactly one video stream (a playback track); remux the desired track first")
    s = streams[0]
    return {
        "path": path, "codec": s.get("codec_name"), "profile": s.get("profile"),
        "width": int(s["width"]), "height": int(s["height"]), "pix_fmt": s.get("pix_fmt"),
        "color_transfer": s.get("color_transfer") or "unspecified",
        "color_primaries": s.get("color_primaries") or "unspecified",
        "color_space": s.get("color_space") or "unspecified",
        "color_range": s.get("color_range") or "unspecified",
        "nb_frames": s.get("nb_frames"), "duration": s.get("duration"),
        "r_frame_rate": s.get("r_frame_rate"),
    }


def resolve_sdr_metadata(meta: dict, label: str) -> None:
    """Infer only missing SDR tags when an explicit BT.709 matrix is present.

    This is intentionally an interpretation-scoped fallback, not a claim that
    BT.709 matrix coefficients uniquely determine primaries or transfer. The
    FFmpeg decoder continues to use the original stream's matrix metadata.
    """
    if meta.get("color_space") != "bt709":
        raise AdapterError(f"{label} SDR requires a BT.709 matrix")
    if meta.get("color_range") not in ("tv", "mpeg"):
        raise AdapterError(f"{label} SDR requires explicit limited-range signaling")
    if meta.get("color_transfer") not in ("bt709", "iec61966-2-1", "unknown", "unspecified"):
        raise AdapterError(f"{label} has conflicting SDR transfer {meta['color_transfer']!r}")
    if meta.get("color_primaries") not in ("bt709", "unknown", "unspecified"):
        raise AdapterError(f"{label} has conflicting SDR primaries {meta['color_primaries']!r}")
    inferred = {}
    if meta["color_transfer"] in ("unknown", "unspecified"):
        inferred["color_transfer"] = "bt709"
    if meta["color_primaries"] in ("unknown", "unspecified"):
        inferred["color_primaries"] = "bt709"
    if inferred:
        meta["original_color_metadata"] = {
            key: meta[key] for key in ("color_space", "color_transfer", "color_primaries", "color_range")
        }
        meta.update(inferred)
        meta["inferred_sdr_metadata"] = inferred
        print(
            f"pixvqa-cvvdp: info: {label} SDR BT.709 matrix; assuming unspecified "
            f"{', '.join(inferred)} as BT.709", file=sys.stderr,
        )


def check_pair(ref: dict, test: dict, interpretation: str, nframes: int) -> None:
    if (ref["width"], ref["height"]) != (test["width"], test["height"]):
        raise AdapterError("resolution mismatch between reference and test")
    if ref["r_frame_rate"] != test["r_frame_rate"]:
        raise AdapterError("frame rate mismatch between reference and test")
    def known_count(meta: dict) -> int | None:
        raw = meta.get("nb_frames")
        return int(raw) if isinstance(raw, (str, int)) and str(raw).isdigit() else None

    ref_count, test_count = known_count(ref), known_count(test)
    # Length differences are valid: all full-reference metrics use the common prefix.
    # A requested frame cap is an upper bound, not a minimum required duration.
    for label, meta in (("reference", ref), ("test", test)):
        if meta.get("color_space") == "bt2020c":
            raise AdapterError(f"{label} is tagged bt2020c; CVVDP has no validated CL-to-NCL conversion")
        if interpretation == "pq":
            if (meta["color_transfer"] != "smpte2084" or meta["color_primaries"] != "bt2020"
                    or meta["color_space"] != "bt2020nc"
                    or meta["color_range"] not in ("tv", "mpeg")):
                raise AdapterError(
                    f"{label} is not explicitly limited-range BT.2020 NCL PQ "
                    "(smpte2084, bt2020, bt2020nc, tv); CL is unsupported"
                )
        elif interpretation == "hlg":
            if (meta["color_transfer"] != "arib-std-b67" or meta["color_primaries"] != "bt2020"
                    or meta["color_space"] != "bt2020nc" or meta["color_range"] not in ("tv", "mpeg")):
                raise AdapterError(
                    f"{label} is not explicitly limited-range BT.2020 HLG "
                    "(arib-std-b67, bt2020, bt2020nc, tv); HLG is not inferred from PQ or SDR tags"
                )
        elif interpretation == "sdr":
            resolve_sdr_metadata(meta, label)
        else:
            raise AdapterError(f"unsupported interpretation {interpretation!r}; use sdr, pq, or hlg")


def check_display(interpretation: str, display: str) -> dict:
    allowed = {"pq": PQ_DISPLAYS, "hlg": HLG_DISPLAYS}.get(interpretation, SDR_DISPLAYS)
    if display not in allowed:
        raise AdapterError(
            f"display {display!r} is not allowed for {interpretation}; allowed: {', '.join(allowed)}"
        )
    return DISPLAY_MODELS[display]


def frame_bytes_yuv420p10le(width: int, height: int) -> int:
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise AdapterError("YUV420 requires positive even width and height")
    return width * height * 3


# Sample checks read at most this many frames; file size still validates the whole clip.
_MAX_RAW_SAMPLE_FRAMES = 8


def _validate_le10_sample_bytes(chunk: bytes) -> None:
    if not chunk or len(chunk) % 2:
        raise AdapterError(
            "raw YUV is not little-endian uint16 with 10-bit codes in the low bits (0..1023)"
        )
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        samples = np.frombuffer(chunk, dtype=np.uint16)
        if np.any(samples > 1023):
            raise AdapterError(
                "raw YUV is not little-endian uint16 with 10-bit codes in the low bits (0..1023)"
            )
        return
    view = memoryview(chunk).cast("H")
    if any(sample > 1023 for sample in view):
        raise AdapterError(
            "raw YUV is not little-endian uint16 with 10-bit codes in the low bits (0..1023)"
        )


def _raw_sample_frame_indices(frames_in_file: int, nframes: int) -> list[int]:
    """Bounded preflight: first up to 8 frames and last *processed* frame.

    nframes <= 0 means the whole file; a positive cap limits the inspected
    prefix. This check is intentionally not exhaustive for long sequences.
    """
    if frames_in_file <= 0:
        return []
    processed = min(frames_in_file, nframes) if nframes > 0 else frames_in_file
    indices = list(range(min(processed, _MAX_RAW_SAMPLE_FRAMES)))
    last = processed - 1
    if last not in indices:
        indices.append(last)
    return indices


def validate_raw_yuv_sample_bytes(path: str, width: int, height: int, frame_indices: list[int]) -> None:
    frame_bytes = frame_bytes_yuv420p10le(width, height)
    with open(path, "rb") as handle:
        for index in frame_indices:
            handle.seek(index * frame_bytes)
            chunk = handle.read(frame_bytes)
            if len(chunk) != frame_bytes:
                raise AdapterError(
                    f"{path} ended early while validating frame {index} "
                    f"({len(chunk)} bytes, expected {frame_bytes})"
                )
            _validate_le10_sample_bytes(chunk)


def encode_fps(num: int, den: int) -> float:
    if num <= 0 or den <= 0:
        raise AdapterError("fps must be a positive rational")
    requested = num / den
    encoded = float(int(round(requested))) if round(requested) == requested else round(requested, 3)
    if abs(requested - encoded) > 5e-4:
        raise AdapterError(
            f"fps {num}/{den} cannot be represented by the official YUV filename (3 decimal places)"
        )
    return encoded


def fps_token(encoded: float) -> str:
    if float(encoded).is_integer():
        return str(int(encoded))
    return f"{encoded:.3f}".rstrip("0").rstrip(".")


def yuv_metadata_name(role: str, width: int, height: int, encoded_fps: float,
                      interpretation: str = "pq") -> str:
    if role not in ("reference", "test"):
        raise AdapterError(f"unsupported raw role {role!r}")
    matrix_token = "709" if interpretation == "sdr" else "2020"
    return f"{role}_{width}x{height}_10b_420_{matrix_token}_{fps_token(encoded_fps)}fps.yuv"


def strict_decode_video_props(fname: str) -> dict:
    """Parse official YUV filename tokens without accepting upstream defaults."""
    fields = os.path.splitext(os.path.basename(fname))[0].split("_")
    found: dict = {}
    resolution = re.compile(r"(\d+)x(\d+)p?(\d+)?$")
    for field in fields:
        lower = field.lower()
        match = resolution.fullmatch(field)
        if match:
            found["width"] = int(match.group(1))
            found["height"] = int(match.group(2))
            if match.group(3):
                found["fps"] = float(match.group(3))
            continue
        if lower.endswith("fps"):
            found["fps"] = float(field[:-3])
            continue
        if field in ("444", "420", "422"):
            found["chroma_ss"] = field
            continue
        if lower in ("444p", "420p", "422p", "444i", "420i", "422i"):
            found["chroma_ss"] = field[:-1]
            continue
        if field == "10" or lower in ("10b", "10bit"):
            found["bit_depth"] = 10
            continue
        if field == "8" or lower in ("8b", "8bit"):
            found["bit_depth"] = 8
            continue
        if field in ("2020", "709"):
            found["color_space"] = field
            continue
        if lower in ("bt709", "sdr"):
            found["color_space"] = "709"
            continue
        if lower in ("ct2020", "pq2020", "hdr", "pq", "hlg"):
            found["color_space"] = "2020"
            continue
    missing = [key for key in ("width", "height", "fps", "bit_depth", "color_space", "chroma_ss")
               if key not in found]
    if missing:
        raise AdapterError(
            "YUV filename is missing " + ", ".join(missing) + "; refusing upstream defaults"
        )
    return found


def load_upstream_decode_video_props():
    try:
        from pycvvdp.video_source_yuv import decode_video_props
    except ImportError:
        return None
    return decode_video_props


def props_match(decoded: dict, expected: dict) -> bool:
    try:
        return (
            int(decoded["width"]) == expected["width"]
            and int(decoded["height"]) == expected["height"]
            and int(decoded["bit_depth"]) == expected["bit_depth"]
            and str(decoded["chroma_ss"]) == expected["chroma_ss"]
            and str(decoded["color_space"]) == expected["color_space"]
            and abs(float(decoded["fps"]) - float(expected["fps"])) <= 1e-6
        )
    except (KeyError, TypeError, ValueError):
        return False


def verify_yuv_filename(path: str, expected: dict, decode_video_props=None) -> dict:
    parsed = strict_decode_video_props(path)
    if not props_match(parsed, expected):
        raise AdapterError(f"YUV filename metadata {parsed} does not match {expected}")
    decoder = load_upstream_decode_video_props() if decode_video_props is None else decode_video_props
    verified_by = "strict"
    upstream = None
    if decoder is not None:
        upstream = decoder(path)
        if not props_match(upstream, expected):
            raise AdapterError(
                f"pycvvdp decode_video_props returned {upstream}, expected {expected}"
            )
        verified_by = "strict+pycvvdp.decode_video_props"
    return {"parsed": parsed, "upstream": upstream, "verified_by": verified_by}


def validate_raw_yuv(path: str, width: int, height: int, nframes: int) -> int:
    if not os.path.isfile(path):
        raise AdapterError(f"raw YUV not found: {path}")
    frame_bytes = frame_bytes_yuv420p10le(width, height)
    size = os.path.getsize(path)
    if size <= 0 or size % frame_bytes:
        raise AdapterError(
            f"{path} is {size} bytes, not an exact positive number of "
            f"{width}x{height} YUV420p10le frames ({frame_bytes} bytes each)"
        )
    frames = size // frame_bytes
    indices = _raw_sample_frame_indices(frames, nframes)
    if indices:
        validate_raw_yuv_sample_bytes(path, width, height, indices)
    return frames


class TemporarySymlinkDir:
    def __init__(self) -> None:
        self.path = tempfile.mkdtemp(prefix="pixvqa-cvvdp-yuv-")
        self.links: list[str] = []

    def symlink(self, source: str, name: str) -> str:
        destination = os.path.join(self.path, name)
        try:
            os.symlink(os.path.abspath(source), destination)
        except OSError as symlink_error:
            # Windows refuses symlinks without Developer Mode; a hard link on
            # the same volume needs no privilege. The YUV is never copied.
            try:
                os.link(os.path.abspath(source), destination)
            except OSError as link_error:
                raise AdapterError(
                    f"could not link {source} under {self.path} (symlink: {symlink_error}; "
                    f"hard link: {link_error}); set TMPDIR/TEMP to a directory on the same volume"
                ) from link_error
        self.links.append(destination)
        return destination

    def cleanup(self) -> None:
        for link in self.links:
            if os.path.lexists(link):
                os.unlink(link)
        if os.path.isdir(self.path):
            os.rmdir(self.path)


def parse_result_csv(path: Path) -> float:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle, skipinitialspace=True))
    if len(rows) < 2:
        raise AdapterError(f"result CSV has no data row: {path}")
    # Official CVVDP 0.5.7 writes "test, reference, cvvdp". Skip the spaces
    # after commas, then strip so a padded header still matches.
    header = [cell.strip() for cell in rows[0]]
    if "cvvdp" not in header:
        raise AdapterError(f"result CSV header has no cvvdp column: {path} (header={header!r})")
    column = header.index("cvvdp")
    data = rows[1]
    if len(data) <= column:
        raise AdapterError(
            f"result CSV data row has {len(data)} column(s), expected cvvdp at index {column}: "
            f"{path} (row={data!r})"
        )
    text = data[column].strip()
    if not text:
        raise AdapterError(f"result CSV cvvdp cell is empty: {path}")
    try:
        value = float(text)
    except ValueError as exc:
        raise AdapterError(f"result CSV cvvdp value is not numeric: {text!r} in {path}") from exc
    if not math.isfinite(value):
        raise AdapterError(f"result CSV cvvdp value is not finite: {text!r} in {path}")
    return value


def raw_metadata(path: str, width: int, height: int, frames: int, num: int, den: int,
                 interpretation: str) -> dict:
    # The filename carries the YCbCr matrix (709 for SDR; 2020 for HDR).
    # The display model applies the interpretation-specific transfer.
    is_sdr = interpretation == "sdr"
    return {
        "path": path, "codec": "rawvideo", "pix_fmt": "yuv420p10le", "width": width, "height": height,
        "color_transfer": "bt709" if is_sdr else ("arib-std-b67" if interpretation == "hlg" else "smpte2084"),
        "color_primaries": "bt709" if is_sdr else "bt2020",
        "color_space": "bt709" if is_sdr else "bt2020nc",
        "color_range": "tv", "nb_frames": str(frames), "r_frame_rate": f"{num}/{den}",
        "storage": "little-endian uint16, 10-bit codes in the low 10 bits",
    }


def run(ref: str, test: str, interpretation: str, display: str, nframes: int, device: str,
        output_json: str, cvvdp_bin: str | None = None, raw_width: int | None = None,
        raw_height: int | None = None, raw_fps_num: int | None = None,
        raw_fps_den: int | None = None, decode_video_props=None, check_only: bool = False,
        temporal: bool = False, gpu_mem_gb: float | None = None, raw_ref: bool | None = None,
        raw_test: bool | None = None) -> dict:
    prepared = None
    try:
        if gpu_mem_gb is not None and gpu_mem_gb <= 0:
            raise PreflightError("--gpu-mem expects a positive number of GB")
        # Preflight is intentionally quiet: execution emits the one auto->CPU
        # notice for this backend, after both preflights have passed.
        effective = check_device(device, report_auto_fallback=not check_only)
        try:
            prepared = prepare_inputs(ref, test, interpretation, display, nframes, cvvdp_bin, raw_width,
                                      raw_height, raw_fps_num, raw_fps_den, decode_video_props,
                                      raw_ref=raw_ref, raw_test=raw_test)
        except PreflightError:
            raise
        except AdapterError as exc:
            raise PreflightError(str(exc)) from exc
        if uses_python_video_source(prepared.get("raw_record"), interpretation):
            check_mixed_api_runtime()
        if check_only:
            if temporal:
                check_temporal_runtime()
            return {"check": "ok", "frames_evaluated": prepared["effective_frames"],
                    "device": effective}
        prepared["device_requested"] = device
        prepared["gpu_mem_gb"] = gpu_mem_gb
        return execute(prepared, interpretation, display, prepared["effective_frames"],
                       effective, output_json, temporal)
    finally:
        if prepared is not None and prepared["links"] is not None:
            prepared["links"].cleanup()


def _raw_side(role: str, path: str, width: int, height: int, encoded_fps: float, num: int, den: int,
              interpretation: str, nframes: int, links: TemporarySymlinkDir, expected: dict,
              decode_video_props) -> tuple[str, dict, dict, int]:
    frames = validate_raw_yuv(path, width, height, max(nframes, 0))
    link_path = links.symlink(path, yuv_metadata_name(role, width, height, encoded_fps, interpretation))
    verified = verify_yuv_filename(link_path, expected, decode_video_props)
    meta = raw_metadata(path, width, height, frames, num, den, interpretation)
    return link_path, meta, verified, frames


def prepare_inputs(ref, test, interpretation, display, nframes, cvvdp_bin, raw_width, raw_height,
                   raw_fps_num, raw_fps_den, decode_video_props, raw_ref: bool | None = None,
                   raw_test: bool | None = None) -> dict:
    raw_values = (raw_width, raw_height, raw_fps_num, raw_fps_den)
    if any(value is not None for value in raw_values) and any(value is None for value in raw_values):
        raise PreflightError("raw YUV width, height, and fps must be supplied together")
    links = None
    raw_record = None
    try:
        if raw_width is None:
            ref_path, test_path = ref, test
            ref_meta, test_meta = probe_video(ref), probe_video(test)
        else:
            legacy_both = raw_ref is None and raw_test is None
            ref_is_raw = legacy_both if legacy_both else bool(raw_ref)
            test_is_raw = legacy_both if legacy_both else bool(raw_test)
            if not ref_is_raw and not test_is_raw:
                raise PreflightError("raw YUV geometry was supplied without marking a raw side")
            if interpretation not in ("sdr", "pq", "hlg"):
                raise PreflightError(f"unsupported raw YUV interpretation {interpretation!r}")
            encoded_fps = encode_fps(raw_fps_num, raw_fps_den)
            # Validate only the potentially scored prefix. In particular, an
            # extra raw frame may be garbage when the encoded side ends earlier.
            compressed_ref_meta = probe_video(ref) if not ref_is_raw else None
            compressed_test_meta = probe_video(test) if not test_is_raw else None
            raw_validation_limits = [nframes] if nframes > 0 else []
            for meta in (compressed_ref_meta, compressed_test_meta):
                if meta is not None:
                    count = meta.get("nb_frames")
                    if isinstance(count, (str, int)) and str(count).isdigit():
                        raw_validation_limits.append(int(count))
            # Both raw inputs have exact frame counts from their byte sizes.
            if ref_is_raw and test_is_raw:
                bytes_per_frame = frame_bytes_yuv420p10le(raw_width, raw_height)
                for raw_path in (ref, test):
                    if os.path.isfile(raw_path):
                        size = os.path.getsize(raw_path)
                        if size > 0 and size % bytes_per_frame == 0:
                            raw_validation_limits.append(size // bytes_per_frame)
            raw_validation_cap = min(raw_validation_limits) if raw_validation_limits else 0
            links = TemporarySymlinkDir()
            expected = {
                "width": raw_width, "height": raw_height, "bit_depth": 10, "chroma_ss": "420",
                "color_space": "709" if interpretation == "sdr" else "2020", "fps": encoded_fps,
            }
            if ref_is_raw:
                ref_path, ref_meta, ref_verified, ref_frames = _raw_side(
                    "reference", ref, raw_width, raw_height, encoded_fps, raw_fps_num, raw_fps_den,
                    interpretation, raw_validation_cap, links, expected, decode_video_props)
            else:
                ref_path, ref_meta = ref, compressed_ref_meta
                ref_verified = None
                ref_frames = None
            if test_is_raw:
                test_path, test_meta, test_verified, test_frames = _raw_side(
                    "test", test, raw_width, raw_height, encoded_fps, raw_fps_num, raw_fps_den,
                    interpretation, raw_validation_cap, links, expected, decode_video_props)
            else:
                test_path, test_meta = test, compressed_test_meta
                test_verified = None
                test_frames = None
            raw_record = {
                "pix_fmt": "yuv420p10le", "range": "limited",
                "matrix": "bt709" if interpretation == "sdr" else "bt2020nc",
                "transfer": interpretation, "width": raw_width, "height": raw_height,
                "fps_requested": raw_fps_num / raw_fps_den, "fps_encoded": encoded_fps,
                "storage": "little-endian uint16 with 10-bit codes in the low bits (0..1023)",
                "assumption": "Official YUVReader expands limited-range codes; full-range samples are not converted.",
                "reference_is_raw": ref_is_raw, "test_is_raw": test_is_raw,
            }
            if ref_is_raw:
                raw_record["reference_frames"] = ref_frames
                raw_record["reference_symlink"] = ref_path
                raw_record["reference_props"] = ref_verified["parsed"]
                raw_record["filename_verification"] = ref_verified["verified_by"]
            if test_is_raw:
                raw_record["test_frames"] = test_frames
                raw_record["test_symlink"] = test_path
                raw_record["test_props"] = test_verified["parsed"]
                if not ref_is_raw:
                    raw_record["filename_verification"] = test_verified["verified_by"]
        check_pair(ref_meta, test_meta, interpretation, nframes)
        counts = []
        for meta in (ref_meta, test_meta):
            count = meta.get("nb_frames")
            if isinstance(count, (str, int)) and str(count).isdigit():
                counts.append(int(count))
        effective_frames = min(([nframes] if nframes > 0 else []) + counts) if (counts or nframes > 0) else -1
        display_model = check_display(interpretation, display)
        if uses_python_video_source(raw_record, interpretation):
            if cvvdp_bin:
                raise PreflightError("--cvvdp-bin cannot be used with mixed inputs or SDR raw pairs")
            binary = None
        else:
            binary = resolve_cvvdp_binary(cvvdp_bin)
    except BaseException:
        if links is not None:
            links.cleanup()
        raise
    return {
        "links": links, "ref_path": ref_path, "test_path": test_path, "ref_meta": ref_meta,
        "test_meta": test_meta, "raw_record": raw_record, "display_model": display_model,
        "binary": binary, "effective_frames": effective_frames,
    }


def make_features_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="pixvqa-cvvdp-features-"))


def execute(prepared: dict, interpretation: str, display: str, nframes: int, device: str,
            output_json: str, temporal: bool = False) -> dict:
    out = Path(output_json)
    if uses_python_video_source(prepared.get("raw_record"), interpretation):
        from pixvqa_cvvdp.python_api import run_mixed_predict

        features_dir = make_features_dir() if temporal else None
        try:
            record = run_mixed_predict(
                prepared, interpretation, display, nframes, device, output_json,
                features_dir=features_dir,
                gpu_mem_gb=prepared.get("gpu_mem_gb"),
            )
            return _finalize_record(record, prepared, display, device, nframes, out, features_dir)
        finally:
            if features_dir is not None:
                shutil.rmtree(features_dir, ignore_errors=True)

    binary = prepared["binary"]
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out.with_suffix(".csv")
    # Bypass uv's shell launcher with an empty PATH. Isolated Python ignores
    # PYTHONUTF8, so request UTF-8 for filenames in the Windows logs and CSV.
    program = [binary]
    if private_runtime() and Path(binary).parent == Path(sys.executable).parent and Path(binary).stem == "cvvdp":
        program = [sys.executable, "-I", "-B", "-X", "utf8", "-m", "pycvvdp.run_cvvdp"]
    cmd = [
        *program, "--test", prepared["test_path"], "--ref", prepared["ref_path"], "--display", display,
        "--device", device, "--metric", "cvvdp", "--temp-padding", "replicate", "--result", str(csv_path),
    ]
    if prepared.get("gpu_mem_gb") is not None:
        cmd.extend(["--gpu-mem", repr(prepared["gpu_mem_gb"])])
    if nframes > 0:
        cmd.extend(["--nframes", str(nframes)])
    features_dir = make_features_dir() if temporal else None
    if features_dir is not None:
        cmd.extend(["--features", "--output-dir", str(features_dir)])
    try:
        return execute_command(prepared, cmd, csv_path, out, interpretation, display, nframes, device,
                               features_dir)
    finally:
        if features_dir is not None:
            shutil.rmtree(features_dir, ignore_errors=True)


def mark_temporal_unavailable(record: dict, reason: str, detail: str) -> None:
    """Temporal reporting is optional after successful clip scoring."""
    record.pop("temporal", None)
    record["temporal_status"] = reason
    record["temporal_error"] = detail
    print(f"pixvqa-cvvdp: warning: {reason}: {detail}", file=sys.stderr)


def _finalize_record(record, prepared, display, device, nframes, out, features_dir):
    if features_dir is not None and "temporal_status" not in record:
        try:
            from pixvqa_cvvdp.temporal import features_path, frame_sequence

            features = features_path(features_dir, prepared["test_path"])
            if not features.is_file():
                mark_temporal_unavailable(record, "missing-features", f"no features file {features}")
            else:
                t_temporal = time.perf_counter()
                record["temporal"] = frame_sequence(features, display, device, record["jod"])
                record["performance"]["temporal_pooling_seconds"] = time.perf_counter() - t_temporal
        except Exception as exc:
            mark_temporal_unavailable(record, "temporal-derivation-failed", str(exc))
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _feature_export_failed(proc: subprocess.CompletedProcess) -> bool:
    # The pinned CLI writes the predicted scalar before invoking this optional
    # exporter. Only an uncaught exception in that call stack permits a retry.
    # Never infer success just from a CSV or the text "Writing feature map".
    if proc.returncode <= 0 or "Traceback (most recent call last):" not in proc.stderr:
        return False
    trace = proc.stderr.rsplit("Traceback (most recent call last):", 1)[1]
    return re.search(r'^\s*File ".*", line \d+, in write_features_to_json\s*$',
                     trace, re.MULTILINE) is not None


def execute_command(prepared: dict, cmd: list, csv_path: Path, out: Path, interpretation: str,
                    display: str, nframes: int, device: str, features_dir: Path | None) -> dict:
    try:
        import torch
    except ImportError:
        torch = None
    binary = prepared["binary"]
    t0 = time.perf_counter()
    temporal_attempt = None
    try:
        # A previous invocation must never satisfy this invocation's result.
        csv_path.unlink(missing_ok=True)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if features_dir is not None and "--features" in cmd and _feature_export_failed(proc):
            temporal_attempt = {
                "command": cmd, "exit_code": proc.returncode,
                "stdout": proc.stdout, "stderr": proc.stderr,
            }
            # The first CSV may be buffered or incomplete. Obtain a fresh full-
            # precision clip result with identical scoring options, no exporter.
            retry_cmd = list(cmd)
            retry_cmd.remove("--features")
            i = retry_cmd.index("--output-dir")
            del retry_cmd[i:i+2]
            csv_path.unlink(missing_ok=True)
            fd, retry_path = tempfile.mkstemp(prefix=f"{csv_path.stem}-clip-",
                                             suffix=".csv", dir=csv_path.parent)
            os.close(fd)
            csv_path = Path(retry_path)
            csv_path.unlink()
            retry_cmd[retry_cmd.index("--result") + 1] = str(csv_path)
            cmd = retry_cmd
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except OSError as exc:
        raise AdapterError(f"could not execute cvvdp ({binary}): {exc}") from exc
    elapsed = time.perf_counter() - t0
    runtime = runtime_metadata()
    used = logged_device(proc.stderr)
    record = {
        "adapter": "pixvqa_cvvdp", "upstream": PINNED_UPSTREAM, "upstream_commit": PINNED_COMMIT,
        "upstream_version_expected": PINNED_VERSION, "runtime": runtime, "cvvdp_executable": binary,
        "command": cmd, "interpretation": interpretation, "display": display,
        "display_model": prepared["display_model"], "device": device,
        "device_requested": prepared.get("device_requested", device),
        # Upstream defines --gpu-mem as a decimal-Gigabyte cap. Null means its
        # normal free-memory heuristic was deliberately left unchanged.
        "gpu_mem_gb": prepared.get("gpu_mem_gb"),
        "device_logged_by_cvvdp": used,
        "device_info": device_record(prepared.get("device_requested", device), device, torch),
        "nframes_requested": nframes,
        "frames_evaluated": frames_evaluated(prepared["test_meta"], nframes),
        "reference": prepared["ref_meta"], "test": prepared["test_meta"],
        "exit_code": proc.returncode, "elapsed_seconds": elapsed,
        "performance": {
            "official_cli_seconds": elapsed,
            "peak_child_rss_bytes": peak_rss_bytes(children=True),
            "peak_cuda_allocated_bytes": None,
            "note": "The official CLI runs in a child process; its CUDA allocator peak is not visible here.",
        },
        "stdout": proc.stdout, "stderr": proc.stderr,
    }
    if prepared["raw_record"] is not None:
        record["raw_yuv"] = prepared["raw_record"]
    if temporal_attempt is not None:
        record["temporal_export_attempt"] = temporal_attempt
    if proc.returncode != 0:
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise AdapterError(f"cvvdp exited {proc.returncode}; see {out}")
    if used is None or used.split(":", 1)[0] != device:
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise AdapterError(f"cvvdp reported device {used!r}, not {device}; see {out}")
    if not csv_path.exists():
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise AdapterError(f"cvvdp wrote no result CSV; see {out}")
    record["result_csv"] = str(csv_path)
    try:
        record["jod"] = parse_result_csv(csv_path)
    except AdapterError:
        try:
            record["result_csv_text"] = csv_path.read_text(encoding="utf-8")
        except OSError:
            record["result_csv_text"] = None
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise
    if temporal_attempt is not None:
        mark_temporal_unavailable(record, "temporal-export-failed",
                                  "official CLI feature export failed; clip-only retry succeeded")
    return _finalize_record(record, prepared, display, device, nframes, out, features_dir)
