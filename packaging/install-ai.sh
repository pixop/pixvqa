#!/usr/bin/env bash
set -euo pipefail
cd -P "$(dirname "$0")"
echo "PixVQA - setting up a private Python runtime in $PWD/ai"

# Ignore environment overrides from an active project, including UV_SYSTEM_PYTHON.
for key in ${!UV_@} ${!PIP_@}; do unset "$key"; done
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
export UV_NO_CONFIG=1 UV_PYTHON_INSTALL_REGISTRY=0 UV_PYTHON_INSTALL_BIN=0
export UV_CACHE_DIR="$PWD/ai/cache" UV_PYTHON_INSTALL_DIR="$PWD/ai/python"

# --allow-existing repairs a moved environment. Never apply it to a
# pre-existing folder that this launcher didn't create.
if [[ ! -e ai ]]; then
  mkdir ai
  touch ai/.pixvqa-setup
elif [[ ! -f ai/.pixvqa-setup || -L ai ]]; then
  echo "Keeping the existing ai directory. Extract the worker to a new folder." >&2
  exit 1
fi
archive="ai/uv-@UV_VERSION@.tar.gz"

verify() {
  [[ -f "$archive" ]] && echo "@UV_SHA256@  $archive" | @UV_HASH@ -c - >/dev/null
}

if ! verify; then
  curl -q -fsSL --retry 3 --connect-timeout 20 --max-time 300 "https://github.com/astral-sh/uv/releases/download/@UV_VERSION@/uv-@UV_PLATFORM@.tar.gz" -o "$archive"
  verify || { echo "The uv download failed verification. Run setup again." >&2; exit 1; }
fi

tar -xzf "$archive" -C ai --strip-components=1 uv-@UV_PLATFORM@/uv
ai/uv venv --quiet --managed-python --python 3.12 --relocatable --allow-existing ai/env
exec ai/env/bin/python -I -B -u share/pixvqa/install_ai.py
