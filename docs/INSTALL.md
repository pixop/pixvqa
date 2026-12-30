# Building PixVQA

For Windows x64, Apple Silicon or Linux x86-64, see
[Build the portable CPU package](#build-the-portable-cpu-package).
The following Make targets and the [guided installer](GETTING_STARTED.md)
support Ubuntu 22.04/24.04 x86-64, including WSL2.

## Requirements

- C++17 compiler, GNU Make, Git, Python 3, Meson/Ninja, pkg-config and build tools.
- **Native CPU metrics:** no external FFmpeg dependency for raw YUV. VMAF requires the pinned libvmaf/zimg installation.
- **Compressed inputs:** FFmpeg **n8.1.3** development libraries; optional dav1d **1.5.1** for AV1 software decoding.
- **NVIDIA build:** compatible NVIDIA GPU/driver, CUDA **12.8**, codec headers and GCC **13.4** host toolchain.

Install common Ubuntu build prerequisites:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git python3 python3-numpy \
  meson ninja-build nasm pkg-config curl ca-certificates \
  perl autoconf automake libtool m4
```

The **guided installer** builds and pins dependencies automatically. For manual dependency compilation, use the maintained scripts `scripts/build_libvmaf.sh`, `scripts/build_zimg.sh`, and the dependency setup in `install_pixvqa.sh`. The manual Make targets **do not download dependencies**.

## Build

From the PixVQA repository root:

```bash
# CPU/raw YUV:
make -j"$(nproc)" cpu
./build/cpu/pixvqa --version
```

When FFmpeg n8.1.3 libraries are installed in a prefix containing `include/` and `lib/libavcodec.so`:

```bash
export FFMPEG_PREFIX=/path/to/ffmpeg-n8.1.3
export GCC_ENV=/usr
make -j"$(nproc)" swdec
./build/swdec/pixvqa --version
```

To build the NVIDIA variant, first configure `CUDA_HOME`, `GCC13`, `FFMPEG_PREFIX`, the codec headers and CUDA runtime as required by `build_cuda.sh` / `scripts/make_config.sh`:

```bash
make -j"$(nproc)" full
./build/full/pixvqa --version
```

If your dependencies are installed under the checkout's `deps/` folder, set `PIXVQA_DEPS_ROOT="$PWD/deps"` before running Make. The script-based alternatives are `bash build.sh`, `bash build_decode.sh`, and `bash build_cuda.sh` (in that order as applicable).

## Install the Selected Build

```bash
make install VARIANT=swdec PREFIX="$PWD"
./bin/pixvqa --version
```

Replace `swdec` with `cpu` or `full` as appropriate. Building alone does not update `bin/pixvqa`. Bundled model JSON files are installed with the program; VMAF chooses an appropriate model automatically when it can.

For Python-backed metrics, see [Learned Metrics](LEARNED_METRICS.md#install)
for the CPU and CUDA profiles.
For file scoring, see [CLI Usage](CLI_USAGE.md).

## Build the portable CPU package

To use an existing archive, see [Portable CPU](PORTABLE_CPU.md), including
[First launch on macOS](PORTABLE_CPU.md#first-launch-on-macos). To build
the CLI and video-compare worker as a single executable, use a clean checkout
and the toolchain for your platform in the
[packaging workflow](../.github/workflows/portable-ai.yml).
On Windows, run these steps in the MSYS2 UCRT64 shell with
`CMAKE_GENERATOR=Ninja` and `CXX=g++`. On macOS, add Homebrew libtool's
`libexec/gnubin` to PATH. Linux also requires `patchelf`.

```sh
bash scripts/build_libvmaf.sh
bash scripts/build_portable_ffmpeg.sh
cmake -S . -B build/cpu-package -DPIXVQA_PORTABLE_CPU=ON \
  -DPIXVQA_PACKAGE_VERSION="$(bash scripts/version.sh)" -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu-package --parallel
ctest --test-dir build/cpu-package --output-on-failure --no-tests=error
cmake --build build/cpu-package --target package
python3 scripts/ci/test_portable_ai.py build/cpu-package
```

The last step exercises the extracted native package with an isolated PATH.
Publish the archive and SHA-256 file from `build/cpu-package` together with
the matching sources in `deps/portable-ffmpeg/sources` and the build scripts.
Keep the source archives available for as long as the binaries are offered.
The workflow tests the same archive with video-compare and the optional AI
installer in a separate job.

To run the full CPU regression suite on macOS, install a host FFmpeg with
test encoders, generate the VVC fixture and point the suite at the extracted
binary. The fixture script builds VVenC and VVdeC for independent comparison.

```sh
bash scripts/ci/prepare_vvc_fixture.sh
export PIXVQA_VVC_FIXTURE="$PWD/reports/qa/vvc-fixture/synthetic.vvc"
export PIXVQA_VVC_REFERENCE="$PWD/reports/qa/vvc-fixture/reference.yuv"
export PIXVQA_VVC_SIZE=176x144
python3 scripts/run_qa.py --profile full --cpu /path/to/extracted/bin/pixvqa
```

### Draft releases

Push a new version tag such as `v0.3.0` or `v0.3.0-rc1` on a commit in
`main`. The [release workflow](../.github/workflows/release.yml) runs the
CPU package and video-compare checks on all three platforms. It attaches
the tested archives, matching codec sources and SHA-256 files to a draft.
A suffix such as `-rc1` marks a prerelease. Review the generated notes and
publish manually.

## Rebuilding an Existing Installation

If the guided installer has completed successfully, the ignored
`build/local-config.mk` records its resolved dependency paths. The incremental
Make targets reuse that configuration across terminal sessions, while explicit
environment variables or `make FFMPEG_PREFIX=... full` override it.

```bash
make -j"$(nproc)" full
make install VARIANT=full PREFIX="$PWD"
```

Choose `cpu` or `swdec` (and the corresponding `VARIANT`) if that was the
installed build. `make install` updates `bin/pixvqa`; `make full` alone does not.
If you installed a version before configuration persistence was introduced,
provide the dependency paths as shown above, or use a matching dependency
layout. A normal rebuild does not require running the guided installer again.

## Common Problems

- `FFMPEG_PREFIX must point at FFmpeg n8.1.3`: provide the installed development-library prefix, not just an `ffmpeg` executable.
- `libvmaf: disabled`: run `scripts/build_libvmaf.sh` and ensure its pinned installation is discoverable; otherwise VMAF is unavailable.
- CUDA/host-compiler failures: check `CUDA_HOME`, `GCC13`, NVIDIA driver visibility, and `scripts/make_config.sh`.
- A CPU-only build cannot decode MP4; choose `swdec` or `full`.

See [Installation & Builds](GETTING_STARTED.md) for the recommended guided workflow.

## Release qualification

Maintainers can run the consolidated qualification driver (overwrites `reports/release/`):

```bash
# Same Python interpreter that provides NumPy for fixture/QA scripts (not only system python3):
python3 scripts/release_check.py --profile cpu    # cpu + swdec builds, full QA profile
python3 scripts/release_check.py --profile full   # adds full/CUDA build and GPU stages
```

Equivalent Make targets invoke the same script. Use the **interpreter you intend for QA** (for example a checkout venv with NumPy installed), not an arbitrary system `python3` without dependencies.

### Prerequisites beyond a minimal `.venv`

| Requirement | Purpose |
|---|---|
| **FFmpeg with encoders** | QA and fixture scripts may *encode* synthetic media. The minimal FFmpeg CLI inside `.venv` (learned decode only) is **not** sufficient. Set `PIXVQA_TEST_FFMPEG` to an encoder-capable `ffmpeg` (or export `FFMPEG` — `release_check.py` copies it to `PIXVQA_TEST_FFMPEG` when unset). |
| **Synthetic VVC fixture** | Some full-profile codec tests need VVC. Run `bash scripts/ci/prepare_vvc_fixture.sh`, then export `PIXVQA_VVC_FIXTURE`, `PIXVQA_VVC_REFERENCE`, and `PIXVQA_VVC_SIZE` from the generated `reports/qa/vvc-fixture/fixture.env` (or set them in CI). |
| **Valgrind** | Optional stability case in the full QA profile (`scripts/qa/cases_media.py`); skipped when absent. |
| **ASan software-decoder binary** | Build with `PIXVQA_DECODE_ASAN=1` and a valid `FFMPEG_PREFIX` pointing at FFmpeg **n8.1.3** dev libraries (`bash build_decode.sh` / `make swdec`). Produces `build/swdec-asan/pixvqa` for the optional ASan QA case. |
| **GPU / CUDA** | `--profile full` expects a working `full` build and runs `scripts/qualify_gpu_release.py` and CUDA numeric tests. |

**Warning:** each `release_check.py` run recreates log and summary files under `reports/release/`; archive prior results if needed.
