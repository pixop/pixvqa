"""Exercise the platform's executable locator and binary pipes from outside the install."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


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
        for name in ("fipc3.golden", "fipc31.golden"):
            fixture = Path(__file__).parent / "fixtures" / name
            request = b"".join((s[2:] + "\n").encode() if s[0] == ">" else bytes.fromhex(s[2:])
                               for s in fixture.read_text().splitlines() if s[0] in ">#")
            result = subprocess.run([target / worker.name, "--frame-ipc-worker"], input=request,
                                    cwd=cwd, stdout=subprocess.PIPE, check=True, timeout=10)
            if not result.stdout.endswith(b"FIPC/3 DONE id=1 count=1 span-us=40000 status=partial\n"):
                raise RuntimeError(result.stdout)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
