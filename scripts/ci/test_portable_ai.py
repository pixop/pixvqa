"""Exercise the same archive, launcher and real CPU predictions as a new user."""
from array import array
import hashlib
import json
import math
import random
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
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "python")]
from frame_cvqa import Worker
from frame_sequence import sequence
from pixvqa_hdr_chipqa.upstream_env import child_runner_script

SYSTEM_PATH = os.environ["SystemRoot"] + "\\System32" if os.name == "nt" else ""


def snapshot():
    return sorted((dist.name, dist.version) for dist in distributions())


def check_windows_runtime(directory):
    # A hosted runner already has Visual C++ and MSYS2. Inspect real PE
    # imports and verify every non-system runtime against the build toolchain.
    runtime = os.environ.get("VMAF_CLI_RUNTIME")
    compiler = Path(runtime) if runtime else Path(shutil.which("g++")).parent
    dependencies = set()
    for binary in directory.iterdir():
        log = subprocess.check_output([compiler / "objdump.exe", "-p", binary.name], cwd=directory)
        imports = {s.decode("ascii").lower() for s in re.findall(rb"DLL Name:\s*(\S+)", log)}
        assert imports, binary
        dependencies.update(imports)
        forbidden = ("msvcp14", "vcruntime14", "concrt14", "libgcc_s", "libstdc++", "libvmaf", "libzimg", "msys-")
        assert not any(name.startswith(forbidden) for name in imports), (binary, imports)
        if binary.name == "pixvqa.exe":
            assert "libwinpthread-1.dll" not in imports, imports
        print("Imports", binary.name, sorted(imports))
    pthread = directory / "libwinpthread-1.dll"
    assert pthread.is_file() == (pthread.name in dependencies)
    if pthread.is_file():
        assert pthread.read_bytes() == (compiler / pthread.name).read_bytes()
        print("Verified UCRT64", pthread.name, hashlib.sha256(pthread.read_bytes()).hexdigest())


def run_tool(root, name, *args, timeout=90):
    binary = root / "bin" / (name + (".exe" if os.name == "nt" else ""))
    env = dict(os.environ, PATH=SYSTEM_PATH)
    result = subprocess.run([binary, *args], env=env, cwd=root.parent, capture_output=True,
                            timeout=timeout, encoding="utf-8", errors="replace")
    if result.returncode:
        print(result.stdout, result.stderr, file=sys.stderr)
        result.check_returncode()
    return result.stdout


def encode(root, raw, size, hdr=False, rate=25):
    output = raw.with_suffix(".mkv")
    trc, primaries, matrix = ("smpte2084", "bt2020", "bt2020nc") if hdr else ("bt709",) * 3
    tags = ["-color_range", "tv", "-color_trc", trc, "-colorspace", matrix, "-color_primaries", primaries]
    run_tool(root, "ffmpeg", "-v", "error", "-f", "rawvideo", "-s", size, "-pix_fmt",
             "yuv420p10le" if hdr else "yuv420p", "-r", str(rate), *tags, "-i", raw,
             "-c:v", "ffv1", *tags, output)
    stream = run_tool(root, "ffprobe", "-v", "error", "-show_streams", "-of", "json", output)
    assert json.loads(stream)["streams"][0]["color_transfer"] == trc, stream
    return output


def check_cli(root, ref, dist, hdr, expected):
    compressed = [encode(root, raw, "1920x1080", hdr) for raw in (ref, dist)]
    binary = root / "bin" / ("pixvqa.exe" if os.name == "nt" else "pixvqa")
    missing = subprocess.run([binary, "--metrics", "pq" if hdr else "sdr", "-r", compressed[0], "-t", compressed[1]],
                             env=dict(os.environ, PATH=SYSTEM_PATH), cwd=root.parent, capture_output=True, timeout=15)
    assert missing.returncode == 2 and b"install-ai." in missing.stderr, missing
    args = ["--metrics", "psnr,ssim,msssim,xpsnr,vmaf,cambi", "--device", "cpu", "--fps", "25", "-v", "0"]
    raw = run_tool(root, "pixvqa", *args, "-r", ref, "-t", dist, "-s", "1920x1080",
                   "-f", "420p:10" if hdr else "420p:8", "--hdr-transfer", "pq" if hdr else "sdr")
    decoded = run_tool(root, "pixvqa", *args, "-r", compressed[0], "-t", compressed[1])
    for name in ("PSNR", "SSIM", "MS-SSIM", "XPSNR", "VMAF", "CAMBI"):
        prefix = f"[ {name} "
        original, = (line for line in raw.splitlines() if line.startswith(prefix))
        assert original in decoded.splitlines(), (original, decoded)
    score = float(re.search(r"\[ VMAF mean:([\d.]+)", decoded)[1])
    assert math.isclose(score, expected, abs_tol=1e-5), (score, expected)
    assert "Total frames:2 " in decoded, decoded
    print("CLI raw/FFV1 parity and reference VMAF", "PQ" if hdr else "SDR", score)


def reference_vmaf(root, model, hdr, ramp):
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
        expected = json.loads(result.read_bytes())["pooled_metrics"]["vmaf"]["mean"]
        check_cli(root, ref, dist, hdr, expected)
        return expected


def check_native(root):
    """Run the extracted worker without Python, MSYS2 or learned models."""
    help_text = run_tool(root, "pixvqa", "--help")
    assert "--metrics psnr,ssim,xpsnr" in help_text and "install-ai." in help_text, help_text
    assert "decode: software" in run_tool(root, "pixvqa", "--version")
    for tool in ("ffmpeg", "ffprobe"):
        assert "version n8.1.3" in run_tool(root, tool, "-version")
    for guide in ("CLI_USAGE", "FRAME_WORKER", "LEARNED_METRICS", "METRICS_AND_FORMATS"):
        assert (root / "docs" / (guide + ".md")).is_file(), guide
    notices = ["netflix-vmaf/LICENSE", "netflix-vmaf/NOTICE", "zimg/COPYING",
               "ffmpeg/COPYING.LGPLv2.1", "ffmpeg/dav1d-COPYING"]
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
            expected = reference_vmaf(root, model, trc == "pq", ramp)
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


def check_chipqa(root, clip, record):
    """Compare all 612 features with the pinned, unaccelerated upstream extractor."""
    folder = clip.parent
    raw, features = folder / "sdr.yuv", folder / "features.z"
    run_tool(root, "ffmpeg", "-v", "error", "-i", clip, "-pix_fmt", "yuv420p", "-f", "rawvideo", raw)
    assert raw.stat().st_size == 960 * 540 * 3 // 2 * 60

    python = root / "ai/env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = dict(os.environ, PATH=SYSTEM_PATH, PYTHONNOUSERSITE="1", MPLCONFIGDIR=str(folder / "matplotlib"),
               PYTHONPATH=str(root / "share/pixvqa/python"),
               PIXVQA_HDR_CHIPQA_REPO=str(root / "ai/deps/hdr_chipqa"))
    runner = folder / "reference.py"
    runner.write_text(child_runner_script(), encoding="utf-8")
    subprocess.run([python, "-B", "-X", "utf8", runner, "--input_file", raw, "--results_file", features,
                    "--width", "960", "--height", "540", "--bit_depth", "8", "--color_space", "BT709"],
                   env=env, check=True, timeout=360)
    digest = """import hashlib, joblib, sys
values = joblib.load(sys.argv[1])["features"]
assert values.shape == (612,)
print(hashlib.sha256(values.tobytes()).hexdigest())
"""
    expected = subprocess.check_output([python, "-I", "-B", "-c", digest, features], env=env, timeout=30)
    assert record["pipeline"] == "sdr" and record["feature_dim"] == 612, record
    assert record["feature_sha256"] == expected.decode().strip(), record
    print("PASS 612 HDR-ChipQA features match upstream", record["feature_sha256"])

    # Compare complete feature vectors, not just the pooled score. The last
    # five-frame temporal block is incomplete at this boundary.
    raw = raw.rename(folder / "full.raw")
    trimmed = folder / "first12.yuv"
    with raw.open("rb") as source:
        trimmed.write_bytes(source.read(960 * 540 * 3 // 2 * 12))
    geometry = ["-s", "960x540", "-f", "420p:8", "--fps", "30"]
    for path, options in ((trimmed, geometry), (raw, [*geometry, "-n", "12"]),
                          (clip, ["--frames", "12"])):
        result = json.loads(run_tool(root, "pixvqa", "--metrics", "hdr-chipqa", "-t", path,
                                     *options, timeout=360))
        assert result["frames_evaluated"] == 12, result
        if path == trimmed:
            prefix_digest = result["feature_sha256"]
            assert prefix_digest != record["feature_sha256"]
        else:
            assert result["feature_sha256"] == prefix_digest, result
    print("PASS HDR-ChipQA raw and compressed limits match the trimmed input", prefix_digest)


def check_learned_cli(root):
    """Use only the bundled tools and score a real compressed file per model."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        # SimpleVQA needs at least eight seconds. Use lossless compression so
        # the CPU-specific encoder optimizations cannot change the inputs.
        def clip(name, count, seed, rate=25):
            path = folder / name
            generator = random.Random(seed)
            with path.open("wb") as file:
                for _ in range(count):
                    file.write(generator.randbytes(256 * 256))
                    file.write(bytes([128]) * (256 * 128))
            return encode(root, path, "256x256", rate=rate)

        ref = clip("reference Å.yuv", 6, 42)
        test = clip("distorted Å.yuv", 208, 43)
        prefix = clip("first100.yuv", 100, 43, rate=12)
        chip = folder / "SDR Å.mp4"
        shutil.copyfile(ROOT / "samples/dist_hevc.mp4", chip)
        binary = root / "bin" / ("pixvqa.exe" if os.name == "nt" else "pixvqa")
        for metric, options, reason in (
            ("simplevqa", ["-n", "95", "--fps", "12"], b"at least 8 spatial samples"),
            ("hdr-chipqa", ["-n", "4"], b"at least 5 frames"),
            ("hdr-chipqa", ["--dist-tf", "st2084"], b"PQ transfer requested"),
        ):
            failed = subprocess.run([binary, "--metrics", metric, "--device", "cpu", "-t", test, *options],
                                    env=dict(os.environ, PATH=SYSTEM_PATH), cwd=root.parent,
                                    capture_output=True, timeout=90)
            assert failed.returncode == 2 and reason in failed.stderr, failed
        print("PASS insufficient frame limits and contradictory test transfer rejected")

        for metric, args in (
            ("cvqa-hdr-nr", ["-n", "52"]),
            ("simplevqa", ["-n", "100", "--fps", "12"]),
            ("cvvdp", ["-r", ref, "-n", "6"]),
            ("hdr-chipqa", []),
        ):
            report = folder / f"{metric}.json"
            key = "cvqahdr" if metric == "cvqa-hdr-nr" else metric
            output = run_tool(root, "pixvqa", "--metrics", metric, "--device", "cpu",
                              f"--{key}-output-json", report,
                              "-t", chip if metric == "hdr-chipqa" else test, *args, timeout=360)
            record = json.loads(output)
            stored = json.loads(report.read_bytes())
            field = "jod" if metric == "cvvdp" else "quality_score"
            value = record[field]
            assert stored[field] == value, stored
            if metric == "cvvdp":
                csv = report.with_suffix(".csv").read_text(encoding="utf-8")
                assert ref.name in csv and test.name in csv, csv
                runtime = record["runtime"]
                assert runtime["cvvdp"]["commit_verified"], runtime
                assert all(runtime[name]["version_matches_expected"] for name in ("torch", "torchvision")), runtime
            if metric == "simplevqa":
                trimmed = json.loads(run_tool(root, "pixvqa", "--metrics", "simplevqa", "--device",
                                              "cpu", "-t", prefix, timeout=360))
                for result in (record, trimmed):
                    assert result["frames_evaluated"] == 100, result
                    assert result["video_metadata"]["frame_count"] == 100, result
                    assert result["video_metadata"]["fps"] == 12, result
                assert value == trimmed[field], (value, trimmed[field])
                print("PASS SimpleVQA limit and fps match the trimmed input", value)
            if metric == "hdr-chipqa":
                check_chipqa(root, chip, record)
            assert record["metric"] == metric and math.isfinite(value), record
            assert record.get("device", "cpu") == "cpu", record
            print("Offline CLI", metric, value)

        # The reference ends before the request. Both metrics must see the
        # same 100 frames, with sample times derived from the explicit rate.
        report = folder / "mixed.json"
        run_tool(root, "pixvqa", "--metrics", "xpsnr,cvqa-hdr-nr", "--device", "cpu",
                 "-r", prefix, "-t", test, "-n", "150", "--fps", "24000/1001",
                 "--cvqahdr-output-json", report, timeout=360)
        mixed = json.loads(report.read_bytes())
        assert mixed["sampling"]["opencv_frame_count"] == 100, mixed["sampling"]
        samples = mixed["temporal"]["samples"]
        assert [s["frame_index"] for s in samples] == [12, 36, 60, 84], samples
        assert math.isclose(samples[-1]["time_seconds"], 84 * 1001 / 24000), samples[-1]
        print("PASS mixed XPSNR and CVQA respect the shorter input and rational fps")


def check_catalog(root, app, learned):
    """Check the actual player command line, including Unicode executable paths."""
    suffix = ".exe" if os.name == "nt" else ""
    player = app.parents[1] / ("video-compare" + suffix)
    worker = root / "bin" / ("pixvqa" + suffix)
    help_text = subprocess.check_output([player, "--pixvqa", worker, "--metrics", "help"],
                                        encoding="utf-8", timeout=30)
    for name in ("vmaf", "cambi", "cvqa-hdr-nr", "simplevqa", "cvvdp", "hdr-chipqa"):
        entry, = (line for line in help_text.splitlines() if line.strip().startswith(name + " "))
        missing = not learned and name not in ("vmaf", "cambi")
        assert ("not configured" in entry) == missing, entry
    print("PASS video-compare --pixvqa catalog", "with AI" if learned else "before AI setup")


def player_tests(root, app, learned):
    """Use the player's real SDL shortcuts and verify CSV and JSON exports."""
    worker = root / "bin" / ("pixvqa.exe" if os.name == "nt" else "pixvqa")
    env = dict(os.environ, PIXVQA_BIN=str(worker), SDL_VIDEO_DRIVER="dummy", SDL_RENDER_DRIVER="software",
               SDL_AUDIO_DRIVER="dummy", PYTHONUTF8="1")
    folder = Path("build/player-ai" if learned else "build/player-native").resolve()
    suite = ["--case", "fixed-32"] if learned else ["--suite", "smoke"]
    try:
        subprocess.run([sys.executable, "-B", app.with_name("qualify_pixvqa.py"), app, *suite,
                        "--output", folder], env=env, check=True, timeout=600)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        for log in folder.glob("*/player.log"):
            print(log, log.read_text(encoding="utf-8", errors="replace")[-2400:])
        raise
    if not learned:
        return

    # Compare the streaming ColorVideoVDP path with an independent prediction
    # on the whole sequence. The player's test also checks HDR-ChipQA.
    python = root / "ai/env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    check = """import sys
from pathlib import Path
app = Path(sys.argv[1])
sys.path[:0] = [str(app.parent), sys.argv[2]]
from pixvqa_frame import configure_private_runtime, private_dlls
configure_private_runtime()
with private_dlls():
    import check_perceptual
    check_perceptual.torch.set_num_threads(4)
    check_perceptual.check(app, Path(sys.argv[3]), ("pq", "pq"), "cpu", chip=True)
"""
    subprocess.run([python, "-I", "-B", "-X", "utf8", "-c", check, app, root / "share/pixvqa/python", folder],
                   env=env, check=True, timeout=360)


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
    check_learned_cli(root)
    assert not marker.exists()
    return {name: float(value) for name, value in re.findall(r"Offline (\S+) (\S+)", log)}


def main(build, player=None):
    archive, = [p for p in build.glob("pixvqa-cpu-*") if p.name.endswith((".tar.gz", ".zip"))]
    expected = Path(str(archive) + ".sha256").read_text().split()[0]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected
    before = snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        shutil.unpack_archive(archive, base)
        folder, = base.iterdir()
        root = folder.rename(base / "PixVQA Å")
        if not player:
            if os.name == "nt":
                check_windows_runtime(root / "bin")
            check_native(root)
            return
        # Generate H.264 and HEVC with the player's independent FFmpeg.
        # The executable under test still loads the package's own decoder.
        binary = root / "bin" / ("pixvqa.exe" if os.name == "nt" else "pixvqa")
        for profile in ("smoke", "compressed-smoke"):
            subprocess.run([sys.executable, "-B", "-X", "utf8", ROOT / "scripts/run_qa.py",
                            "--profile", profile, "--cpu", binary], check=True, timeout=180)
        check_catalog(root, player, learned=False)
        # The playback harness reads PIXVQA_BIN with narrow std::getenv on
        # Windows. Only the real player above decodes wide command-line paths.
        playback = root.rename(base / "Native PixVQA")
        player_tests(playback, player, learned=False)
        playback.rename(root)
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
        check_catalog(moved, player, learned=True)
        player_tests(moved, player, learned=True)
        assert not (moved / "ai/network-attempt").exists()
        for scores in (repaired, offline_scores):
            for name, value in expected_scores.items():
                assert math.isclose(value, scores[name], abs_tol=1e-6), (name, value, scores[name])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]).resolve(strict=True) if len(sys.argv) > 2 else None)
