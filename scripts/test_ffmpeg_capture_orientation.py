#!/usr/bin/env python3
"""Check that the shared learned capture preserves the coded orientation.

Use the same fixture tools and test-only host override as the FFmpeg capture
suite. No model checkpoint or GPU is required.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from test_ffmpeg_bgr_capture import FFmpegCapture, ffmpeg_bgr, host_pair, run_command


def decode_bgr(ffmpeg, path, *, coded=False):
    """Get an independent FFmpeg raw-pixel oracle for the first frame."""
    orientation = ["-noautorotate"] if coded else []
    return run_command(
        ffmpeg, ["-threads", "1", *orientation, "-i", str(path),
                 "-frames:v", "1", "-threads", "1", "-pix_fmt", "bgr24",
                 "-f", "rawvideo", "-"], capture_output=True,
    ).stdout


def main():
    encoder, probe = host_pair()
    decoder = encoder
    if os.environ.get("PIXVQA_CAPTURE_TEST_HOST") != "1":
        decoder = ffmpeg_bgr.resolve_ffmpeg_bin()
        probe = ffmpeg_bgr.resolve_ffprobe_bin()

    with tempfile.TemporaryDirectory(prefix="pixvqa-orientation-") as directory:
        root = Path(directory)
        plain = root / "plain.mp4"
        rotated = root / "display-90.mp4"
        run_command(encoder, ["-f", "lavfi", "-i", "testsrc2=s=96x48:r=2:d=1",
                              "-c:v", "libx264", "-threads", "1", str(plain)])
        # Only the display matrix changes; the encoded pictures are identical.
        run_command(encoder, ["-display_rotation", "90", "-i", str(plain),
                              "-c", "copy", str(rotated)])
        expected = decode_bgr(decoder, plain)
        assert decode_bgr(decoder, rotated, coded=True) == expected
        assert decode_bgr(decoder, rotated) != expected, "fixture did not apply display rotation"
        with patch.object(ffmpeg_bgr, "resolve_ffmpeg_bin", return_value=decoder), \
             patch.object(ffmpeg_bgr, "resolve_ffprobe_bin", return_value=probe):
            for source in (plain, rotated):
                with FFmpegCapture(source) as capture:
                    ok, image = capture.read()
                    assert ok and image.shape == (48, 96, 3)
                    assert image.tobytes() == expected, source
    print("PASS: display matrix does not scramble the shared decoder's coded pixels")


if __name__ == "__main__":
    main()
