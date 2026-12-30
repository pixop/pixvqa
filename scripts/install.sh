#!/usr/bin/env bash
# Install one PixVQA executable at PREFIX/bin/pixvqa.
# Does not copy CUDA or FFmpeg libraries. The binary finds those libraries
# through the RPATH recorded at link time.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${PREFIX:?Set PREFIX to the install directory}"
BIN="${PIXVQA_BIN:-$ROOT/build/cpu/pixvqa}"
if [[ ! -x "$BIN" ]]; then
  echo "PIXVQA_BIN=$BIN is not an executable." >&2
  exit 1
fi
install -d "$PREFIX/bin" "$PREFIX/share/pixvqa/model" "$PREFIX/share/doc/pixvqa/licenses"
rm -f "$PREFIX/bin/pixvqa-with-libs"
install -m 755 "$BIN" "$PREFIX/bin/pixvqa"
cp -a "$ROOT/model/"*.json "$PREFIX/share/pixvqa/model/"
# HDR VMAF v1.1.8 JSON files live in subdirectories. The top-level copy
# above is the SDR v1.0.16 set and does not include those directories.
for dir in hdr_vmaf_v1.1.8 hdr_vmaf_v1.1.8_hfr; do
  if [[ -d "$ROOT/model/$dir" ]]; then
    install -d "$PREFIX/share/pixvqa/model/$dir"
    cp -a "$ROOT/model/$dir/"*.json "$PREFIX/share/pixvqa/model/$dir/"
  fi
done
# Ship the optional frame adapters without installing Torch or model assets.
py="$PREFIX/share/pixvqa/python"
install -d "$py"
install -m 644 "$ROOT/python/pixvqa_device.py" "$ROOT/python/pixvqa_frame.py" "$ROOT/python/pixvqa_sources.py" "$py/"
for package in pixvqa_video pixvqa_cvqahdr pixvqa_simplevqa pixvqa_cvvdp pixvqa_hdr_chipqa; do
  install -d "$py/$package"
  install -m 644 "$ROOT/python/$package/"*.py "$py/$package/"
done
cp -a "$ROOT/README.md" "$ROOT/THIRD_PARTY_NOTICES.md" "$PREFIX/share/doc/pixvqa/"
cp -a "$ROOT/licenses/PU21_BSD.txt" "$PREFIX/share/doc/pixvqa/licenses/"
cp -a "$ROOT/third_party/netflix-vmaf/LICENSE" "$PREFIX/share/doc/pixvqa/licenses/VMAF_LICENSE"
cp -a "$ROOT/third_party/netflix-vmaf/NOTICE" "$PREFIX/share/doc/pixvqa/licenses/VMAF_NOTICE"
echo "Installed $BIN to $PREFIX/bin/pixvqa"
echo "Bundled models are in $PREFIX/share/pixvqa/model. Use --model PATH to override auto selection."
