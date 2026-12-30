"""Install optional models in an extracted PixVQA package, without system Python."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

SHARE = Path(__file__).resolve().parent
ROOT = SHARE.parents[1]
PYTHON = SHARE / "python"
AI = ROOT / "ai"
WINDOWS = os.name == "nt"
UV = AI / ("uv.exe" if WINDOWS else "uv")
INTERPRETER = "Scripts/python.exe" if WINDOWS else "bin/python"
WORKER = ROOT / "bin" / ("pixvqa.exe" if WINDOWS else "pixvqa")
CONFIG = SHARE / "config/learned_metrics.local.toml"
sys.path.insert(0, str(PYTHON))
sys.path.insert(0, str(ROOT / "examples"))

from fipc_demo import measure
from pixvqa_learned_install.download import sha256_file
from pixvqa_learned_install.registry import ASSETS, REPOS, SIMPLEVQA_GDRIVE_ID
from pixvqa_simplevqa import SLOWFAST_NAME, SLOWFAST_SHA256, SLOWFAST_URL
from pixvqa_sources import CHIPQA, CVQA, SIMPLEVQA

# Keep optional dependencies separate. A failed PyTorch download should
# still leave HDR-ChipQA usable, and vice versa.
OPENCV = "opencv-python-headless==4.11.0.86"
PLOT = "matplotlib==3.11.2"
PACKAGES = {
    "cvqa-hdr-nr": ("torch", "torchvision", "open_clip_torch", "timm", OPENCV),
    "simplevqa": ("torch", "torchvision", "pytorchvideo", "gdown==5.2.0", OPENCV),
    "cvvdp": ("torch", "torchvision", "scipy", "ffmpeg-python", "imageio", "einops",
              "huggingface_hub", PLOT, "PyEXR==0.5.0"),
    "hdr-chipqa": ("numpy", "scipy", "pandas", OPENCV, PLOT, "scikit-image==0.25.2",
                   "scikit-video==1.1.11", "joblib==1.6.0", "numba==0.68.1"),
}
CVVDP_ZIP_SHA256 = "6a3ce7f1fe2d6ae832d429707fdb4d41a3d33056c4f464aeb74e8495aba84b8b"


def run(*args, env=None):
    subprocess.run(args, check=True, timeout=600, cwd=ROOT, env=env)


def fetch(path, expected, url=None):
    """Reuse only verified files. Publish replacements after checking the hash."""
    if path.is_file() and sha256_file(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    try:
        if url:
            run("curl.exe" if WINDOWS else "curl", "-q", "-fsSL", "--retry", "2", "--connect-timeout", "20",
                "--output", part, url)
        else:
            # gdown creates ~/.cache/gdown at import even with cookies disabled.
            home = str(AI / "cache")
            run(sys.executable, "-I", "-m", "gdown", "--no-cookies", "--quiet", SIMPLEVQA_GDRIVE_ID,
                "-O", part, env=dict(os.environ, HOME=home, USERPROFILE=home))
        if sha256_file(part) != expected:
            raise RuntimeError(f"Incorrect SHA-256 for {path.name}")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def assets(metric):
    spec = REPOS[metric]
    if metric == "cvvdp":
        archive = AI / "cvvdp.zip"
        fetch(archive, CVVDP_ZIP_SHA256, f"https://codeload.github.com/gfxdisp/ColorVideoVDP/zip/{spec.commit}")
        return archive

    repo = AI / spec.default_dir
    url = spec.url.replace("github.com", "raw.githubusercontent.com") + "/" + spec.commit
    files = {"simplevqa": SIMPLEVQA, "hdr-chipqa": CHIPQA, "cvqa-hdr-nr": CVQA}[metric]
    for name, digest in files.items():
        fetch(repo / name, digest, f"{url}/{name}")

    if metric == "simplevqa":
        fetch(repo / "ckpts" / SLOWFAST_NAME, SLOWFAST_SHA256, SLOWFAST_URL)
    else:
        keys = {
            "cvqa-hdr-nr": ("cvqa_nr_profile", "cvqa_nr_checkpoint"),
            "hdr-chipqa": ("hdr_chipqa_scaler", "hdr_chipqa_svr"),
        }
        for key in keys[metric]:
            asset = ASSETS[key]
            fetch(repo / asset.relative_path, asset.sha256, asset.url or f"{url}/{asset.relative_path}")
    (repo / ".pixvqa-revision").write_text(spec.commit, encoding="ascii")
    return repo


def dependencies(metric):
    mac = sys.platform == "darwin"
    pins = PYTHON / "requirements" / ("learned-macos.txt" if mac else "learned-cpu.txt")
    backend = [] if mac else ["--torch-backend", "cpu"]
    # Both Python environments use the DLLs installed in ai/env/Scripts.
    runtime = ["msvc-runtime==14.51.36231"] if WINDOWS else []
    run(UV, "pip", "install", "--quiet", "--python", sys.executable, *backend, "-c", pins,
        *runtime, *PACKAGES[metric])
    if metric == "hdr-chipqa":
        regression = AI / "regression"
        run(UV, "venv", "--quiet", "--managed-python", "--python", "3.10", "--relocatable",
            "--allow-existing", regression)
        run(UV, "pip", "install", "--quiet", "--python", regression / INTERPRETER, "--only-binary=:all:",
            "numpy==1.22.4", "scipy==1.10.1", "scikit-learn==1.0.2", "joblib==1.1.1", "threadpoolctl==3.8.0")


def configure():
    # Keep paths relative to share/pixvqa/config. The packaged adapters are
    # already discovered beside the worker, even with an unrelated cwd.
    config = f"""# PixVQA portable AI
[learned]
python = "../../../ai/env/{INTERPRETER}"

[cvqa-hdr-nr]
repository = "../../../ai/deps/CompressedVQA-HDR"
checkpoint = "../../../ai/deps/CompressedVQA-HDR/NR_HDR_VQA.pth"
profile = "../../../ai/deps/CompressedVQA-HDR/NR_HDR_VQA.npy"

[simplevqa]
repository = "../../../ai/deps/SimpleVQA"
checkpoint = "../../../ai/deps/SimpleVQA/ckpts/UGC_BVQA_model.pth"

[hdr-chipqa]
repository = "../../../ai/deps/hdr_chipqa"
inference_python = "../../../ai/regression/{INTERPRETER}"
"""
    if CONFIG.exists():
        if CONFIG.read_text(encoding="utf-8") != config:
            raise RuntimeError(f"Keeping your custom {CONFIG}. Run setup in a fresh PixVQA folder.")
        return
    temp = CONFIG.with_suffix(".tmp")
    temp.write_text(config, encoding="utf-8")
    temp.replace(CONFIG)


def score(metric):
    """Require a real finite pooled score via the installed binary and adapters."""
    # ColorVideoVDP already scores a two-frame sequence during initialization.
    # Exercise its separate single-image path here.
    count = {"cvqa-hdr-nr": 50, "simplevqa": 32, "cvvdp": 1, "hdr-chipqa": 5}[metric]
    # Texture in both axes avoids flat gradient windows in HDR-ChipQA.
    frame = random.Random(42).randbytes(64 * 64 * 3)
    pairs = [(frame, frame[i+1:] + frame[:i+1]) for i in range(count)]
    with redirect_stdout(io.StringIO()):
        result = measure(WORKER, pairs, 64, 64, (metric,), sides="right")
    value, = result.values()
    if not math.isfinite(value):
        raise RuntimeError(f"Invalid {metric} prediction")
    return value


def main():
    if Path(sys.prefix) != AI / "env" or not Path(sys.base_prefix).is_relative_to(AI / "python"):
        raise RuntimeError("Run the install-ai launcher from the extracted package.")
    configure()
    for key in list(os.environ):
        if key.startswith("PIXVQA_"):
            del os.environ[key]
    return install()


def install():
    failed = []
    print("Downloading verified models and installing CPU packages. This can take several minutes.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloads = {metric: pool.submit(assets, metric) for metric in PACKAGES}
        for index, metric in enumerate(PACKAGES, 1):
            start = time.monotonic()
            print(f"[{index}/{len(PACKAGES)}] Setting up {metric} ...")
            try:
                dependencies(metric)
                source = downloads[metric].result()
                if metric == "simplevqa":
                    weights = ASSETS["simplevqa_checkpoint"]
                    fetch(source / weights.relative_path, weights.sha256)
                if metric == "cvvdp":
                    # The upstream project declares two conflicting ffmpeg packages.
                    run(UV, "pip", "install", "--quiet", "--python", sys.executable, "--no-deps", source)
                    (AI / "env/COLORVIDEOVDP_COMMIT").write_text(REPOS[metric].commit, encoding="ascii")
                print(f"Checking {metric} on CPU ...")
                value = score(metric)
                print(f"{metric} ready ({time.monotonic() - start:.1f}s)")
                if os.environ.get("CI"):
                    print(f"CPU test score {metric} = {value:.9f}")
            except Exception as exc:
                print(f"{metric} unavailable: {exc}", file=sys.stderr)
                failed.append(metric)
    if failed:
        print("Run setup again to retry: " + ", ".join(failed))
    else:
        print("All four models are ready for offline use.")
    print(f'Video-compare option: --pixvqa "{WORKER}"')
    return int(bool(failed))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError) as error:
        sys.exit(f"PixVQA setup: {error}")
