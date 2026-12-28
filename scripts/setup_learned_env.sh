#!/usr/bin/env bash
# Create the shared learned-metrics environment (cvvdp, cvqa-hdr-nr, SimpleVQA deps)
# Select PIXVQA_LEARNED_BACKEND=cpu, cuda or macos for the platform pins.
# See docs/LEARNED_METRICS.md for defaults, WSL2/NTFS notes, and checkpoint handling.
#
#   scripts/setup_learned_env.sh ENV_DIR COLORVIDEOVDP_CHECKOUT
#
# Use a new ENV_DIR or resume an interrupted setup with --resume.
# Export the pinned ColorVideoVDP commit locally. No checkpoints are downloaded.
set -euo pipefail

_script_dir="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=learned_venv_helpers.sh
. "$_script_dir/learned_venv_helpers.sh"

resume=0
if [[ "${1:-}" == "--resume" ]]; then
  resume=1
  shift
fi
if [ $# -ne 2 ]; then
  echo "usage: $0 [--resume] ENV_DIR COLORVIDEOVDP_CHECKOUT" >&2
  exit 2
fi
env_dir=$1
cvvdp_src=$(cd "$2" && pwd)
cvvdp_commit=166f5ae95ecbd841ae727984cd237de213875399
root=$(cd "$(dirname "$0")/.." && pwd)
lock="$(learned_lockfile "$root")"
python=${PYTHON:-python3.12}
if [[ -n "${PIXVQA_LEARNED_INSTALL_OFFLINE:-}" ]]; then
  echo "Learned setup: offline mode requires a completed environment. Use the installer to reuse it." >&2
  exit 2
fi
"$python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Learned setup requires Python 3.12")'

if [ -e "$env_dir" ]; then
  if (( ! resume )); then
    echo "$0: $env_dir already exists; use --resume only for an interrupted pinned setup" >&2
    exit 2
  fi
  assert_learned_venv_isolated "$env_dir" || exit 2
else
  if (( resume )); then
    echo "$0: --resume requires an existing isolated venv at $env_dir" >&2
    exit 2
  fi
fi
if ! git -C "$cvvdp_src" cat-file -e "$cvvdp_commit^{commit}" 2>/dev/null; then
  echo "$0: $cvvdp_src does not contain ColorVideoVDP commit $cvvdp_commit" >&2
  exit 2
fi

venv_flags="$(learned_venv_create_flags "$env_dir")"
if [ -n "$venv_flags" ]; then
  echo "$0: creating venv with $venv_flags (host↔Linux mount such as 9p/drvfs; override with PIXVQA_LEARNED_VENV_USE_SYMLINKS=1); see docs/LEARNED_METRICS.md" >&2
fi
if (( ! resume )); then
  # shellcheck disable=SC2086
  "$python" -m venv $venv_flags "$env_dir"
fi
assert_learned_venv_isolated "$env_dir" || exit 2
pip_cache="$(learned_pip_cache_flag)"
pip=("$env_dir/bin/python" -m pip --disable-pip-version-check)
# Select only the two PyTorch wheels from the platform index. Resolve the
# remaining pins from the standard index with those wheels already installed.
case "${lock##*/}" in
  learned-cpu.txt) index=cpu ;;
  learned-env.txt) index=cu130 ;;
  learned-macos.txt) index="" ;;
esac
if [[ -n "$index" ]]; then
  # shellcheck disable=SC2086
  "${pip[@]}" install $pip_cache --no-deps --index-url "https://download.pytorch.org/whl/$index" \
    "$(grep '^torch==' "$lock")" "$(grep '^torchvision==' "$lock")"
fi
# shellcheck disable=SC2086
"${pip[@]}" install $pip_cache -r "$lock"
# pip's git+file:// install fetches the commit by hash, which a shallow checkout
# refuses. Export exactly that commit's tree instead; the checkout is only read.
export_dir=$(mktemp -d)
trap 'rm -rf "$export_dir"' EXIT
git -C "$cvvdp_src" archive --format=tar "$cvvdp_commit" | tar -x -C "$export_dir"
# shellcheck disable=SC2086
"${pip[@]}" install $pip_cache --no-deps "$export_dir"
# Pinned CVVDP v0.5.7 (--no-deps above) declares a conflicting `ffmpeg` PyPI
# distribution and optional plot/EXR packages. Reconcile metadata and install
# matplotlib + PyEXR so `pip check` exits 0 before any import smoke test.
bash "$_script_dir/ensure_cvvdp_dependencies.sh" \
  "$env_dir/bin/python" "$cvvdp_src" "$cvvdp_commit"
bash "$_script_dir/verify_learned_env_pins.sh" "$env_dir/bin/python" "$lock"
"$env_dir/bin/python" - <<'EOF'
import torch, pycvvdp, open_clip, timm, cv2
import pytorchvideo  # SimpleVQA SlowFast hub
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("pycvvdp", pycvvdp.__file__)
print("pytorchvideo", pytorchvideo.__file__)
EOF
printf '%s\n' "$cvvdp_commit" > "$env_dir/COLORVIDEOVDP_COMMIT"
