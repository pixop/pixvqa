"""Exercise the same archive, launcher and real CPU predictions as a new user."""
from array import array
import hashlib
import json
import math
import re
from importlib.metadata import distributions
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from frame_cvqa import Worker
from frame_sequence import sequence

SYSTEM_PATH = os.environ["SystemRoot"] + "\\System32" if os.name == "nt" else ""


def snapshot():
    return sorted((dist.name, dist.version) for dist in distributions())


def check_windows_worker(executable):
    # Hosted runners already have the Visual C++ redistributable installed.
    # Check the imported names in the extracted executable before setup.
    imports = re.findall(rb"(?:(?:MSVCP|VCRUNTIME|CONCRT)14\w*|lib(?:gcc_s|stdc\+\+|winpthread|vmaf|zimg)[\w-]*)\.dll",
                         executable.read_bytes(), re.I)
    assert not imports, imports


def reference_vmaf(model, hdr, ramp):
    """Score independently generated limited-range 4:2:0 with the pinned CLI."""
    tools = ROOT / "deps/libvmaf-74f930d/bin"
    cli = os.environ.get("VMAF_CLI", tools / ("vmaf.exe" if os.name == "nt" else "vmaf"))
    env = os.environ.copy()
    if "VMAF_CLI_RUNTIME" in env:
        env["PATH"] = env["VMAF_CLI_RUNTIME"] + os.pathsep + env["PATH"]

    scale, dtype = (4, "H") if hdr else (1, "B")
    chroma = array(dtype, [128 * scale]).tobytes() * (1920 * 1080 // 2)

    def frames(row):
        luma = array(dtype, (16 * scale + round(219 * scale * value / 255) for value in row))
        return (luma.tobytes() * 1080 + chroma) * 2

    colors = []
    folder = Path("model")
    if hdr:
        folder /= "hdr_vmaf_v1.1.8"
        for side in ("ref", "dist"):
            colors.extend([f"--color_range_{side}", "limited", f"--color_primaries_{side}", "bt2020",
                           f"--color_trc_{side}", "pq", f"--color_matrix_{side}", "bt2020nc"])

    with tempfile.TemporaryDirectory() as tmp:
        ref, dist, result = (Path(tmp) / name for name in ("ref.yuv", "dist.yuv", "result.json"))
        ref.write_bytes(frames([128] * 1920))
        dist.write_bytes(frames(ramp))
        # A drive-letter colon would be parsed as a model option on Windows.
        command = [cli, "-r", ref, "-d", dist, "-w", "1920", "-h", "1080", "-p", "420",
                   "-b", "10" if hdr else "8", *colors, "--model", f"path={folder.as_posix()}/{model}.json",
                   "--quiet", "--json", "-o", result]
        # A flat reference produces expected singular-covariance warnings.
        process = subprocess.run(command, cwd=ROOT, env=env, stderr=subprocess.PIPE, timeout=60)
        assert process.returncode == 0, process.stderr
        return json.loads(result.read_bytes())["pooled_metrics"]["vmaf"]["mean"]


def check_native(root):
    """Run the extracted worker without Python, MSYS2 or learned models."""
    notices = ["netflix-vmaf/LICENSE", "netflix-vmaf/NOTICE", "zimg/COPYING"]
    if os.name == "nt":
        notices.extend(("crt/COPYING", "gcc/COPYING.RUNTIME", "gcc/COPYING3", "winpthreads/COPYING"))
    for name in notices:
        assert (root / "share/licenses/pixvqa" / name).stat().st_size > 0, name

    models = root / "share/pixvqa/model"
    # macOS tar archives can contain AppleDouble metadata alongside each file.
    files = [p for p in models.rglob("*.json") if not p.name.startswith("._")]
    assert len(files) == 16, files
    for path in files:
        assert path.read_bytes() == (ROOT / "model" / path.relative_to(models)).read_bytes(), path

    binary = root / "bin" / ("pixvqa.exe" if os.name == "nt" else "pixvqa")
    with Worker("none", binary=binary, PATH=SYSTEM_PATH) as worker:
        assert {"vmaf", "cambi"} <= worker.available, worker.available

        # A flat reference and a stepped gray ramp exercise both CAMBI sides
        # and VMAF's independent SDR and HDR model selection.
        # CAMBI means from the pinned CLI with its default SDR or PQ settings.
        ramp = [32 + x * 191 // 1920 for x in range(1920)]
        cases = (
            (8, "bt709", "vmaf_v1.0.16_3d0h", 13.960432),
            (16, "pq", "hdr_vmaf_v1.1.8_3d0h", 12.924039),
        )
        for depth, trc, model, cambi in cases:
            row = bytes(value for value in ramp for _ in range(3 * (depth // 8)))
            images = {"left": bytes([128]) * len(row) * 1080, "right": row * 1080}
            result = sequence(worker, 1920, 1080, 2, lambda i, side: images[side], metrics="vmaf,cambi",
                              depth=depth, transfers=(trc, trc), threads=2)
            assert result[-1]["status"] == "ok", result
            metadata = next(r for r in result if r["op"] == "MODEL" and r["metric"] == "vmaf")
            assert metadata["text-id"] == model, metadata
            scores = {(r["metric"], r["side"]): float(r["value"]) for r in result if r["op"] == "SUMMARY"}
            # HDR scores vary across builds, so compare on the same runner.
            expected = reference_vmaf(model, trc == "pq", ramp)
            assert math.isclose(scores["vmaf", "pair"], expected, abs_tol=1e-5), (scores, expected)
            assert scores["cambi", "left"] == 0, scores
            assert math.isclose(scores["cambi", "right"], cambi, abs_tol=1e-5), scores
            print("Native", model, scores)


def check_windows_python(root, python, env):
    probe = """import ctypes, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from pixvqa_frame import private_dlls
with private_dlls():
    for name in ('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        library = ctypes.WinDLL(name)
        path = ctypes.create_unicode_buffer(32768)
        assert ctypes.windll.kernel32.GetModuleFileNameW(ctypes.c_void_p(library._handle), path, len(path))
        assert Path(path.value).resolve().is_relative_to(Path(sys.argv[2])), path.value
        print('Private runtime', path.value)
"""
    subprocess.run([python, "-I", "-B", "-c", probe, root / "share/pixvqa/python", root / "ai"],
                   env=env, check=True, timeout=30)


def install(root, env, label):
    launcher, = root.glob("install-ai.*")
    start = time.monotonic()
    process = subprocess.run([launcher], env=env, stdout=subprocess.PIPE, timeout=1000)
    seconds = time.monotonic() - start
    log = process.stdout.decode("utf-8", errors="replace")
    print(log)
    message = f"{label} through CPU inference: {seconds:.1f} s (exit {process.returncode})"
    print(message)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print("- " + message, file=out)
    process.check_returncode()
    scores = {name: float(value) for name, value in re.findall(r"CPU test score (\S+) = (\S+)", log)}
    assert set(scores) == {"cvqa-hdr-nr", "simplevqa", "cvvdp", "hdr-chipqa"}
    return scores


def offline(root):
    # Exercise both private interpreters without Git or a system Python on
    # PATH. Reject network attempts in the actual adapters, even when caught.
    ai = root / "ai"
    windows = os.name == "nt"
    python = "Scripts/python.exe" if windows else "bin/python"
    env = dict(os.environ, PATH=SYSTEM_PATH)
    marker = ai / "network-attempt"
    for folder, version in (("env", "3.12"), ("regression", "3.10")):
        venv = ai / folder
        probe = "import sys; print(sys.base_prefix); print(sys.prefix); print(sys.version.split()[0])"
        base, prefix, actual = subprocess.check_output(
            [venv / python, "-I", "-c", probe], text=True, env=env).splitlines()
        assert actual.startswith(version + ".") and Path(base).is_relative_to(ai / "python")
        assert Path(prefix) == venv
        if windows:
            check_windows_python(root, venv / python, env)
        site = venv / ("Lib/site-packages" if windows else f"lib/python{version}/site-packages")
        with (site / "sitecustomize.py").open("x", encoding="utf-8") as out:
            out.write(f"""import sys
def deny(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        open({str(marker)!r}, 'w').close()
        raise RuntimeError('Offline test attempted network access')
sys.addaudithook(deny)
""")

    script = root / "share/pixvqa/install_ai.py"
    check = """import runpy, sys
api = runpy.run_path(sys.argv[1])
for metric in api['PACKAGES']:
    print('Offline', metric, api['score'](metric), flush=True)
"""
    log = subprocess.check_output([ai / "env" / python, "-I", "-B", "-c", check, script],
                                  text=True, env=env, timeout=360, stderr=subprocess.STDOUT)
    print(log)
    assert "leaked semaphore" not in log
    assert not marker.exists()
    return {name: float(value) for name, value in re.findall(r"Offline (\S+) (\S+)", log)}


def main(build):
    archive, = [p for p in build.glob("pixvqa-worker-*") if p.name.endswith((".tar.gz", ".zip"))]
    expected = Path(str(archive) + ".sha256").read_text().split()[0]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected
    before = snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        shutil.unpack_archive(archive, base)
        folder, = base.iterdir()
        root = folder.rename(base / "PixVQA Å")
        if os.name == "nt":
            check_windows_worker(root / "bin/pixvqa.exe")
        check_native(root)
        unrelated = base / "existing"
        unrelated.mkdir()
        (unrelated / "sentinel").write_text("unchanged")
        env = dict(os.environ, VIRTUAL_ENV=str(unrelated), UV_PROJECT_ENVIRONMENT=str(unrelated),
                   UV_PYTHON_INSTALL_DIR=str(unrelated), UV_CACHE_DIR=str(unrelated), CI="true")
        # A previous Python installation in a directory called ai is not ours.
        (root / "ai").mkdir()
        launcher, = root.glob("install-ai.*")
        assert subprocess.run([launcher], env=env, timeout=10).returncode != 0
        (root / "ai").rmdir()
        expected_scores = install(root, env, "Fresh installation")
        moved = root.rename(base / "Moved PixVQA")
        profile = moved / "ai/deps/CompressedVQA-HDR/NR_HDR_VQA.npy"
        original = profile.read_bytes()
        profile.write_bytes(b"damaged")
        repaired = install(moved, env, "Repair after moving")
        assert profile.read_bytes() == original
        assert list(unrelated.iterdir()) == [unrelated / "sentinel"]
        assert (unrelated / "sentinel").read_text() == "unchanged"
        assert before == snapshot()
        offline_scores = offline(moved)
        for scores in (repaired, offline_scores):
            for name, value in expected_scores.items():
                assert math.isclose(value, scores[name], abs_tol=1e-6), (name, value, scores[name])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
