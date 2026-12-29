"""Exercise the same archive, launcher and real CPU predictions as a new user."""
import hashlib
from importlib.metadata import distributions
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


def snapshot():
    return sorted((dist.name, dist.version) for dist in distributions())


def install(root, env, label):
    launcher, = root.glob("install-ai.*")
    start = time.monotonic()
    process = subprocess.run([launcher], env=env, timeout=1000)
    seconds = time.monotonic() - start
    message = f"{label} through CPU inference: {seconds:.1f} s (exit {process.returncode})"
    print(message)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print("- " + message, file=out)
    process.check_returncode()


def offline(root):
    # Exercise both private interpreters without Git or a system Python on
    # PATH. Reject network attempts in the actual adapters, even when caught.
    ai = root / "ai"
    windows = os.name == "nt"
    python = "Scripts/python.exe" if windows else "bin/python"
    env = dict(os.environ, PATH=os.environ["SystemRoot"] + "\\System32" if windows else "")
    marker = ai / "network-attempt"
    for folder, version in (("env", "3.12"), ("regression", "3.10")):
        venv = ai / folder
        probe = "import sys; print(sys.base_prefix); print(sys.prefix); print(sys.version.split()[0])"
        base, prefix, actual = subprocess.check_output(
            [venv / python, "-I", "-c", probe], text=True, env=env).splitlines()
        assert actual.startswith(version + ".") and Path(base).is_relative_to(ai / "python")
        assert Path(prefix) == venv
        site = venv / ("Lib/site-packages" if windows else f"lib/python{version}/site-packages")
        with (site / "sitecustomize.py").open("x", encoding="utf-8") as out:
            out.write(f"""import sys
def deny(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        open({str(marker)!r}, 'w').close()
        raise RuntimeError('Offline test attempted network access')
sys.addaudithook(deny)
""")

    script = root / "share/pixvqa/python/pixvqa_learned_install/portable.py"
    check = """import runpy, sys
api = runpy.run_path(sys.argv[1])
for metric in api['PACKAGES']:
    print('Offline', metric, api['score'](metric), flush=True)
"""
    subprocess.run([ai / "env" / python, "-I", "-B", "-c", check, script], check=True, env=env, timeout=360)
    assert not marker.exists()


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
        unrelated = base / "existing"
        unrelated.mkdir()
        (unrelated / "sentinel").write_text("unchanged")
        env = dict(os.environ, VIRTUAL_ENV=str(unrelated), UV_PROJECT_ENVIRONMENT=str(unrelated),
                   UV_PYTHON_INSTALL_DIR=str(unrelated), UV_CACHE_DIR=str(unrelated), CI="true")
        install(root, env, "Fresh installation")
        moved = root.rename(base / "Moved PixVQA")
        install(moved, env, "Rerun after moving")
        assert list(unrelated.iterdir()) == [unrelated / "sentinel"]
        assert (unrelated / "sentinel").read_text() == "unchanged"
        assert before == snapshot()
        offline(moved)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
