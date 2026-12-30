"""Verify the checksum and exercise the full CPU worker from the extracted archive."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from frame_cvqa import Worker
from frame_sequence import sequence


def verify(build, version):
    checksum, = build.glob("pixvqa-worker-*.sha256")
    archive = checksum.with_suffix("")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if checksum.read_text().split() != [digest, archive.name]:
        raise SystemExit(f"Invalid checksum for {archive.name}")

    with tempfile.TemporaryDirectory() as tmp:
        shutil.unpack_archive(archive, tmp)
        root, = Path(tmp).iterdir()
        worker = root / "bin" / ("pixvqa.exe" if sys.platform == "win32" else "pixvqa")
        banner = subprocess.check_output([worker, "--version"], text=True, timeout=10)
        if not banner.startswith(f"PixVQA {version} "):
            raise SystemExit(f"Expected version {version}, got {banner.strip()}")
        print(archive.name, banner.strip(), flush=True)
        models = root / "share/pixvqa/model"
        if len(list(models.rglob("*.json"))) != 16:
            raise SystemExit("Expected the complete SDR and HDR VMAF model set")

        with Worker("none", binary=worker) as client:
            for transfers, depth in [(("bt709", "bt709"), 8), (("hlg", "pq"), 16)]:
                black = bytes(1920 * 1080 * 3 * (depth // 8))
                records = sequence(client, 1920, 1080, 2, lambda i, side: black,
                                   transfers=transfers, depth=depth, metrics="vmaf,cambi", threads=2)
                if records[-1]["status"] != "ok":
                    raise SystemExit(f"VMAF and CAMBI failed for {transfers}: {records}")

        subprocess.run([sys.executable, "-I", root / "examples/fipc_demo.py", worker],
                       cwd=tmp, check=True, timeout=30)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
