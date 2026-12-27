"""Exercise the platform's executable locator and binary pipes from outside the install."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

from frame_cvqa import mock_config
from test_frame_simplevqa import mock_simple


def main(worker, probe):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        prefix = base / "PixVQA Å 日本"
        target = prefix / "bin"
        target.mkdir(parents=True)
        for binary in (worker, probe):
            shutil.copy2(binary, target / binary.name)
        cwd = base / "elsewhere"
        for root, contents in ((prefix / "share/pixvqa", "installed"), (cwd, "unexpected")):
            (root / "model").mkdir(parents=True)
            (root / "model/example.json").write_text(contents)
        (cwd / "config").mkdir()
        (cwd / "config/learned_metrics.local.toml").write_text("unexpected")
        subprocess.run([target / probe.name], cwd=cwd, check=True, timeout=10)
        for name in ("fipc3.golden", "fipc31.golden", "fipc32.golden", "fipc33.golden", "fipc34.golden"):
            fixture = Path(__file__).parent / "fixtures" / name
            request = b"".join((s[2:] + "\n").encode() if s[0] == ">" else bytes.fromhex(s[2:])
                               for s in fixture.read_text().splitlines() if s[0] in ">#")
            result = subprocess.run([target / worker.name, "--frame-ipc-worker"], input=request,
                                    env={**os.environ, "PIXVQA_LEARNED_CONFIG": "none"},
                                    cwd=cwd, stdout=subprocess.PIPE, check=True, timeout=10)
            final = next(s[2:] for s in fixture.read_text().splitlines() if s.startswith("< FIPC/3 DONE "))
            if not result.stdout.endswith((final + "\n").encode()):
                raise RuntimeError(result.stdout)

        # Discover both the installed script and the config, despite hostile
        # files with the same names in the media directory.
        share = prefix / "share/pixvqa"
        (share / "config").mkdir()
        (share / "python").mkdir()
        mock_config(share / "python")
        mock_simple(share / "python")
        metrics = ("cvqa-hdr-nr", "simplevqa")
        (share / "config/learned_metrics.local.toml").write_text(
            "".join(f"[{m}]\nrepository = '../python'\npython = '{sys.executable}'\n" for m in metrics),
            encoding="utf-8")
        env = {**os.environ, "PIXVQA_LEARNED_CONFIG": "", "PIXVQA_CVQAHDR_PYTHON": "",
               "PIXVQA_SIMPLEVQA_PYTHON": ""}
        request = "".join(f"FIPC/3 PRELOAD id=0 metric={m} device=cpu threads=1\n" for m in metrics)
        result = subprocess.run([target / worker.name, "--frame-ipc-worker"], input=(request + "FIPC/3 QUIT\n").encode(),
                                cwd=cwd, env=env, stdout=subprocess.PIPE, check=True, timeout=10)
        for metric in metrics:
            if f"FIPC/3 LOADED id=0 metric={metric} device=cpu ".encode() not in result.stdout:
                raise RuntimeError(result.stdout)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
