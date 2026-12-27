# Optional Learned Metrics

PixVQA supports four optional Python-based video quality metrics. They are **not required** for native metrics such as PSNR, SSIM, XPSNR, VMAF, and PU21.

| Metric | Type | Supported video |
|---|---|---|
| `cvvdp` (ColorVideoVDP) | Full-reference, perceptual JOD | SDR, PQ and HLG; compressed and supported raw 10-bit YUV420 |
| `cvqa-hdr-nr` (CompressedVQA-HDR NR) | No-reference | Compressed SDR and HDR10 |
| `simplevqa` (SimpleVQA) | No-reference | Compressed SDR only |
| `hdr-chipqa` (HDR-ChipQA) | No-reference, one score per video | SDR and PQ; experimental HLG; compressed or supported raw YUV420 |

PixVQA automatically reports an estimated MOS (1–5) for supported
CompressedVQA-HDR-NR files with verified model assets, SDR or PQ transfer
and an encoded height of 1080 or 2160. The [frame worker's sequence
extension](FRAME_IPC.md#optional-cvqa-estimated-mos) can also return
explicitly marked estimates at other heights and on HLG rendered to PQ.

For complete format details, see [Metrics & Formats](METRICS_AND_FORMATS.md).
The examples on this page use file inputs. For prepared SDR pictures, the
[frame worker](FRAME_IPC.md#simplevqa) can return a SimpleVQA estimate
from 32 frames and QCS from 64. Use the same input conversion, starting
frame and sampling mode when comparing encodes.

**Learned NR production defaults (2026-11-10):** SimpleVQA and CVQA-HDR-NR
decode video exclusively through a bounded-memory FFmpeg BGR24 pipe;
OpenCV remains used for pixel resizing/color conversion only. Deterministic
PyTorch inference is enabled by default. No decoder-selection macro or
development environment variables are required. The installer provisions pinned
FFmpeg n8.1.3 `ffmpeg` and `ffprobe` into the learned `.venv/bin` directory;
learned decoding resolves those binaries directly (system `PATH` is not used).
See [Production operations](operations/LEARNED_NR_PRODUCTION.md)
and [decoder bug-fix report](dev/LEARNED_METRIC_DECODER_BUGFIX_REPORT_2026-11-10.md).


## Install

From the PixVQA checkout, after building the native executable:

```bash
bash scripts/install_learned_metrics.sh
```

Alternatively, `install_pixvqa.sh` offers optional learned-metric installation during guided setup (answer **yes** when prompted).

### CUDA and Python requirements

PixVQA separates native GPU processing from optional AI-based quality metrics:

- **Native PixVQA — CUDA Toolkit 12.8:** Required with a compatible NVIDIA driver only to build the CUDA/NVDEC-enabled `full` variant. CPU-only and software-decoding builds do not require CUDA.
- **Learned metrics — CUDA 13.0 (PyTorch wheels):** SimpleVQA, CVQA-HDR-NR and other learned metrics share **Python 3.12** with **PyTorch 2.13.0+cu130** and **torchvision 0.28.0+cu130**. CUDA 13.0 runtime components are supplied through Python packages; **you do not need to install a second system-wide CUDA 13.0 toolkit**.
- **HDR-ChipQA — Python 3.10 (regression only):** Feature extraction uses the shared Python 3.12 environment. Its pretrained scikit-learn regression model runs in a small isolated **Python 3.10 / scikit-learn 1.0.2** environment (`.venv-chipqa-inference`). No additional CUDA installation is needed.

The guided installer configures these environments when learned metrics are enabled. **Existing Python environments are preserved rather than upgraded automatically.** If their installed versions do not match the dependency lockfile, the installer explains how to create a replacement by setting `PIXVQA_LEARNED_ENV_DIR` to a new absolute path. Reuse runs `scripts/verify_learned_env_pins.sh`, which checks every pin in `learned-env.txt` except ColorVideoVDP (commit stamp is authoritative). CUDA stack wheels (`nvidia-*`, `cuda-*`, `triton`) are required only when the installed `torch` already matches the lock; older stacks that bundle those libraries inside the `torch` wheel are rejected on the `torch` / `torchvision` pins instead of false “not installed” noise.

The installer automatically:

1. Creates a repository-local Python environment (`.venv`).
2. Installs the Python dependencies.
3. Downloads or reuses the upstream metric implementations and pretrained model checkpoints, verifying the downloaded assets.
4. Builds and installs pinned FFmpeg n8.1.3 `ffmpeg` and `ffprobe` into `.venv/bin`.
5. Configures the metrics for use with `pixvqa`.

HDR-ChipQA also uses a separate `.venv-chipqa-inference` environment, created automatically. Re-running the installer reuses verified assets.

**Main packages:** PyTorch, torchvision, PyTorchVideo, NumPy, SciPy, OpenCV, scikit-image, pandas, matplotlib, and scikit-learn (in HDR-ChipQA's separate inference environment), plus metric-specific dependencies. See the [complete pinned dependency list](../python/requirements/learned-env.txt).

An internet connection is needed to obtain missing models. Normally you do **not** need to download repositories or checkpoints manually; if a download fails, the installer reports an error.

## Run

```bash
# Compressed SDR, no reference:
./bin/pixvqa --metrics simplevqa -t distorted.mp4

# Compressed SDR or HDR10, no reference:
./bin/pixvqa --metrics cvqa-hdr-nr -t distorted.mp4

# ColorVideoVDP, with a reference:
./bin/pixvqa --metrics pq,cvvdp -r reference.mp4 -t distorted.mp4

# HDR-ChipQA, with explicit selection:
./bin/pixvqa --metrics hdr-chipqa -t distorted.mp4
```

The `sdr`, `pq`, and `hlg` groups intentionally exclude **CVVDP** (potentially high GPU memory use) and **HDR-ChipQA** (potentially high system memory use). Add either explicitly (`--metrics sdr,cvvdp` or `--metrics pq,hdr-chipqa`). The legacy `all` selection includes CVVDP; see [Metric groups](CLI_USAGE.md#metric-groups).

## Playback frame counts and MP4 edit lists

CVQA-HDR-NR and SimpleVQA use the pinned FFmpeg BGR24 playback decoder, without frame-rate conversion or an OpenCV decoder fallback. MP4/MOV container `nb_frames` can include coded preroll excluded by the edit list. The shared frame-count resolver scans packet flags and counts; if discard flags or a packet-count discrepancy are present, it checks that the unrestricted coded track count matches the container and obtains the actual presented count using ffprobe with the edit list enabled. For ordinary MP4s, this is a compressed-packet scan rather than an extra video decode. Counts for unchanged local regular files are cached within each process. Both adapters plan samples from the reconciled presentation count; the original container count and count basis remain in JSON provenance. For edited media the extra exact count requires a decode-only preflight pass. Playback never disables edit lists.

A full capture validates the decoder's exit status and exact byte count on the final expected frame. Partial frames, unreconciled count discrepancies, probe errors and nonzero decoder exits fail closed rather than padding a failed decode. Explicit frame-limited reads still release early. The temporal midpoint formula is unchanged.

The shared decoder uses the coded orientation, as native metrics do. Container display rotation is not applied to the pixels being scored.

Regression: `python scripts/test_ffmpeg_bgr_capture.py` in the learned environment with an encoder-capable host FFmpeg (set `PIXVQA_TEST_FIXTURE_FFMPEG` if needed). The regular full QA suite also runs the synthetic edit-list case with its host FFmpeg pair; the hosted CPU workflow runs the decoder contracts without models.

## Concurrent jobs

For multiple PixVQA processes on one GPU, `--scheduler-admission` enables opt-in global admission for **SimpleVQA** and **CVQA-HDR-NR**. It queues learned-metric inference according to shared resource reservations and concurrency limits. It does not control NVENC jobs or guarantee that memory use stays below a hard limit. The default is off; users running a single evaluation do not need this option.

```bash
./bin/pixvqa --scheduler-admission --metrics simplevqa,cvqa-hdr-nr -t distorted.mp4
```

For existing automated job scripts, `PIXVQA_SCHEDULER_ADMISSION=1` is the equivalent environment-variable option. See [CLI Usage](CLI_USAGE.md#concurrent-learned-metric-jobs) and [Advanced scheduler configuration](dev/METRIC_SCHEDULER.md).

## SimpleVQA rate–quality limitations

SimpleVQA is a **no-reference UGC-trained prediction model**, not a distortion measure against a pristine reference. **Higher encoding bitrate is not guaranteed to produce a higher SimpleVQA score.** In a controlled RTX 5080 HEVC BarScene 1080p test at 10/15/20/25/30 Mb/s, its scores were non-monotonic. The 10 Mb/s and 30 Mb/s endpoint scores were each **bit-identical across five independent CUDA evaluations**, and the original upstream implementation reproduced the inverse 10-versus-30 Mb/s ranking on the same encoded files. Other test content, including BasketballDrive, showed increasing scores with bitrate.

This is consistent with content-dependent model sensitivity and possibly out-of-distribution generalization for high-quality, contribution-like encoding; **the training-bitrate distribution has not been verified**, so that causal hypothesis is not established. Do not use SimpleVQA as the only RD/BD-rate optimization criterion or assume score monotonicity. Numerical reproducibility and subjective-validity/monotonicity are separate evaluation questions. See [production acceptance](operations/LEARNED_NR_PRODUCTION.md) and the local experiment report `reports/bar_scene_simplevqa_5080_20261110/REPORT.md` (benchmark artifacts are not distributed).

## Performance Considerations

**CVVDP uses GPU memory (VRAM).** High resolutions and concurrent jobs may need substantial VRAM. Monitor usage with `nvidia-smi`; `--cvvdp-gpu-mem GB` supplies an optional budget but cannot guarantee that a workload fits.

**HDR-ChipQA can use substantial system RAM**, particularly with parallel jobs. Start with one job on memory-constrained systems and monitor RAM before increasing concurrency. Detailed benchmark observations belong in [Advanced Setup Reference](dev/LEARNED_METRICS_ADVANCED.md).

For environment customization, offline installation, WSL-specific details, and upstream packaging notes, see [Advanced Setup Reference](dev/LEARNED_METRICS_ADVANCED.md). For algorithm-specific behavior, see [HDR-ChipQA Reference](dev/CHIPQA_REFERENCE.md) and [SimpleVQA Reference](dev/SIMPLEVQA_REFERENCE.md).
