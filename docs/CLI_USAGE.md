# CLI Usage

Use `./bin/pixvqa` from the extracted package or an installed checkout
(`.\bin\pixvqa.exe` on Windows). Choose one or more metrics with
`--metrics` and supply the video to evaluate with `-t`. Full-reference
metrics also need an undistorted reference with `-r`.

## Examples

**Compressed video** (requires FFmpeg-enabled build):

```bash
./bin/pixvqa --metrics psnr,xpsnr,ssim,msssim \
  -r samples/ref_hevc.mp4 -t samples/dist_hevc.mp4
```

**Raw YUV** (explicit size and planar format):

```bash
./bin/pixvqa --metrics psnr,ssim,xpsnr --fps 50 \
  -r reference.yuv -t distorted.yuv -s 1920x1080 -f 420p:10
```

**PQ/HDR** (PU21 metrics):

```bash
./bin/pixvqa --metrics pu21-psnr,pu21-msssim --hdr-transfer pq \
  -r reference.yuv -t distorted.yuv -s 1920x1080 -f 420p:10
```

For raw XPSNR and automatic VMAF selection, specify `--fps` when rate is not available from compressed metadata. Raw YUV has no embedded color metadata: supply `--hdr-transfer` for HDR and for VMAF auto-selection.

### No-reference CAMBI

CAMBI is a performance-optimized implementation of Netflix's banding detector for SDR and HDR-PQ. Evaluate a single video using `-t`; no reference (`-r`) or frame-rate argument is required. By default, PixVQA automatically selects the transfer function from available video metadata.

```bash
./bin/pixvqa --metrics cambi -t samples/dist_hevc.mp4
```

Select `--cambi-eotf auto|sdr|pq` (default `auto`). SDR uses BT.1886; untagged/raw video defaults to SDR unless PQ is declared explicitly. Explicit SDR/PQ overrides of known tags produce a warning. Conflicting or unsupported transfer/range metadata, HLG, full-range input and 8-bit PQ are rejected; missing range metadata is assumed limited. CAMBI operates on native luma without tone mapping or range conversion. The minimum frame size is 216×216.

CAMBI is higher-is-worse; CAMBI-Q is its negative (higher-is-better). Frame scores and pooled mean, min/max and percentiles are reported separately from VMAF. CAMBI also reports harmonic mean; CAMBI-Q does not. SDR includes provisional severity labels (0–4); PQ severity is N/A. CAMBI does not contribute to QCS.

CPU is the default; CUDA is available for supported YUV420 inputs with `--device gpu`. Select `--decode gpu` for NVDEC on supported compressed formats. Use `--window-frames N` for windows plus the normal clip summary on finite files, or bounded live reporting on a standalone raw FIFO.

### VMAF Models

**PixVQA automatically selects the bundled VMAF JSON model** (default `--model auto`); you do not normally need `--model`. This is PixVQA's model-resolution layer; libvmaf itself still loads a specific model file. The choice uses:

- **Transfer:** SDR or PQ from explicit settings, the metric group, or unambiguous compressed-stream tags.
- **Resolution:** exactly 1920×1080 (3H) or 3840×2160 (1.5H).
- **Constant frame rate:** at most 30 fps or above 30 fps (HFR model); use `--fps` for raw input or to override conflicting/unknown rate metadata.

Auto-selection does not support HLG, other resolutions, ambiguous transfer, or unknown rate. To use another suitable model, set `--model PATH`. An explicit path **replaces** auto-selection, but PixVQA still checks model accessibility and compatibility. Bundled HDR VMAF is designed for limited-range YUV420p10 PQ with BT.2020 primaries and a non-constant-luminance matrix. PixVQA does not convert incompatible input samples.

```bash
./bin/pixvqa --metrics vmaf --hdr-transfer sdr --fps 50 \
  -r reference.yuv -t distorted.yuv -s 1920x1080 -f 420p:10

# Explicit model override:
./bin/pixvqa --metrics vmaf --model model/vmaf_v1.0.16_3d0h.json \
  -r reference.yuv -t distorted.yuv -s 1920x1080 -f 420p:8
```

### Window reporting

Use `--window-frames N` (1–3000) to report non-overlapping windows of N evaluated source frames, starting at frame 0. The last window is marked partial if shorter than N. Omitting the option preserves each metric's normal reporting. `-v 0` suppresses frame lines but not requested windows.

```bash
./bin/pixvqa --metrics psnr,ssim,vmaf -r reference.mp4 -t distorted.mp4 --window-frames 50 --qcs
./bin/pixvqa --metrics cambi -t distorted.mp4 --window-frames 50
```

- Native metrics report the arithmetic mean, min/max and p50/p95/p99 of the primary frame scores; QCS is included for eligible metrics when requested. These means do not replace the canonical clip pools (e.g. pooled-MSE PSNR). Perfect infinite scores are reported as `inf` in windows.
- PSNR, XPSNR, SSIM, MS-SSIM and PU21 windows are emitted as frames are scored. VMAF and mixed CAMBI windows are emitted after scoring, without resetting the metric context. Standalone CAMBI on regular files preserves the exact clip-wide summary and adds windows after scoring. On a raw FIFO it emits frame/window scores before EOF with bounded memory; at EOF it emits any partial window and a total frame count, not clip-wide statistics.
- CVVDP windows pool its per-frame JOD-equivalent values. CompressedVQA-HDR windows group the existing samples by their source-frame indices, independently of the model's sampling interval and inference chunks. Empty windows report `samples:0 mean:N/A`; no scores are interpolated. These learned windows are reported after the full evaluation, not new clip predictions or MOS estimates. The original clip score remains unchanged. If CVVDP temporal features cannot be exported or derived after scoring, the valid clip score is retained and window/QCS reporting is marked unavailable with a reason. A single learned metric with the window option uses the text report rather than its usual standalone JSON line.
- SimpleVQA and HDR-ChipQA report one pooled clip score only; window reporting explicitly indicates `status:unavailable reason:pooled-only` rather than inventing temporal scores.

### Optional Learned Metrics

In a portable CPU package, run the included `install-ai` launcher once.
It sets up all four models for both file scoring and video-compare.
The `sdr` and `pq` groups include CVQA-HDR-NR and need this step.
Native metrics work immediately. In an Ubuntu source checkout, use
`bash scripts/install_learned_metrics.sh`. See [Learned Metrics](LEARNED_METRICS.md).

**SDR video is not limited to SimpleVQA.** You can evaluate SDR using native metrics or other compatible learned metrics. SimpleVQA itself accepts only compressed SDR video. All supported metrics use the same `pixvqa` command.

```bash
# No-reference SDR quality:
./bin/pixvqa --metrics simplevqa -t distorted.mp4

# No-reference SDR or HDR10 quality:
./bin/pixvqa --metrics cvqa-hdr-nr -t distorted.mp4

# Full-reference ColorVideoVDP (opt-in, GPU-intensive):
./bin/pixvqa --metrics cvvdp --hdr-transfer pq -r reference.mp4 -t distorted.mp4

# HDR-ChipQA on compressed SDR or raw PQ
./bin/pixvqa --metrics hdr-chipqa -t distorted-sdr.mp4
./bin/pixvqa --metrics hdr-chipqa -t distorted-pq.yuv -s 1920x1080 -f 420p:10 --fps 30 --hdr-transfer pq
```

**Resource limits:** CVVDP can use substantial **GPU VRAM**; HDR-ChipQA can use substantial **host RAM**, especially with several jobs in parallel. See [Performance considerations](LEARNED_METRICS.md#performance-considerations).

### Frame limits and sampling

`-n N` or `--frames N` limits the input to the first N frames in presentation order. The limit counts video frames, including a partial final interval, even when a model samples only some of them. In a mixed run, the learned metrics also stop at the number of frames processed by the native metrics.

- SimpleVQA needs at least eight complete one-second intervals at the rounded frame rate. At 12 fps, `-n 100` scores the first 100 frames. At 25 fps, use at least `-n 200`.
- CVQA-HDR-NR needs at least two complete sampling intervals. It takes the midpoint of each complete interval.
- HDR-ChipQA needs at least five frames. It accepts both `.raw` and `.yuv` for planar 4:2:0 input. Use `--dist-hdr-transfer` to specify the test transfer when it differs from the shared setting.

Use `--fps N` or `--fps N/D` to override the sampling rate for CVQA-HDR-NR and SimpleVQA. It changes sample timing without dropping or duplicating frames. CVVDP reads the stream rate for compressed pairs. Its `--cvvdp-bin` override applies to compressed pairs and raw PQ or HLG pairs. Mixed inputs and SDR raw pairs require the CVVDP Python API.

Give each `--*-output-json` option a distinct file path. CVVDP also writes a CSV with the same base name. PixVQA checks for collisions with other reports and video inputs before scoring.

### Concurrent learned-metric jobs

The global scheduler covers CVQA-HDR-NR and SimpleVQA, whether run individually or together. It requires Linux. Windows and macOS run metrics without it.

For multiple independent PixVQA processes (for example, GNU Parallel jobs), the optional **global admission scheduler** coordinates the learned GPU backends and queues work when its resource reservations or concurrency caps would be exceeded. It is **off by default**. Enable it with the public CLI flag:

```bash
./bin/pixvqa --scheduler-admission --metrics simplevqa,cvqa-hdr-nr -t distorted.mp4
```

For existing batch scripts that cannot easily add a CLI flag to every invocation, the equivalent environment variable is `PIXVQA_SCHEDULER_ADMISSION=1` (inherited by subprocesses). The scheduler uses a per-user daemon, which starts automatically on first use. It does not limit the number of encoders or native PixVQA processes launched by GNU Parallel: it controls **admission of learned-metric inference** only. Reservations and defaults are not hard GPU-memory guarantees. Use `--scheduler-admission` for explicit user commands and the environment variable for automation. See [Metric resource scheduler](dev/METRIC_SCHEDULER.md) for limits, implementation and advanced settings.

## Metric Groups

A metric *group* selects several metrics in one command and sets the corresponding SDR/HDR interpretation. You can also select metrics individually or add one to a group (for example, `--metrics pq,cvvdp`).

| Group | Included metrics | Color interpretation |
|---|---|---|
| `sdr` | PSNR, XPSNR, SSIM, MS-SSIM, VMAF, CAMBI, CVQA-HDR NR | SDR |
| `pq` | SDR group's metrics + PU21-PSNR, PU21-SSIM, PU21-MS-SSIM | PQ / BT.2020, limited range |
| `hlg` | PSNR, XPSNR, SSIM, MS-SSIM, PU21-PSNR, PU21-SSIM, PU21-MS-SSIM | HLG / BT.2020, limited range |

**CVVDP and HDR-ChipQA are not part of the `sdr`, `pq`, or `hlg` groups** because they can require significant GPU VRAM or system RAM. Select them explicitly if needed. SimpleVQA can be added to `sdr`, but not to PQ/HLG groups. CAMBI is included in `sdr` (BT.1886) and `pq` (PQ), but not in `hlg` or the legacy `all` group. Conflicting CAMBI EOTF settings or transfer metadata are rejected for these groups. Use `--metrics cambi` to evaluate banding on its own.

**Note:** The legacy `all` selection is broader than these groups: it includes CVVDP but excludes HDR-ChipQA. To control resource use, prefer a specific group or an explicit metric list.

When CVVDP is added to an SDR, PQ, or HLG group, the group supplies its corresponding interpretation and default display preset (`standard_fhd`, `standard_hdr_pq`, or `standard_hdr_hlg`, respectively). Explicit CVVDP settings are checked for compatibility; they do not silently replace incompatible group settings. See `--help-hdr` for related controls.

Groups interpret samples; they do not convert video pixel values. With `--qcs`, eligible frame-based metrics produce QCS results; pooled-video metrics such as HDR-ChipQA and SimpleVQA do not. See [QCS](QCS.md) and [Metrics & Formats](METRICS_AND_FORMATS.md).

## Compatible Inputs

| Metric | Raw YUV | Compressed video | `--frames` |
|---|---|---|---|
| Native full-reference metrics | Planar 8/10-bit 4:2:0, 4:2:2, 4:4:4 | With FFmpeg build | Yes |
| `cambi` | Limited-range SDR 8/10-bit or PQ 10-bit planar 4:2:0, 4:2:2, 4:4:4 | SDR/PQ with FFmpeg build | Yes |
| `cvvdp` | 10-bit 4:2:0 with declared format/rate | Yes, including mixed pairs | Yes |
| `cvqa-hdr-nr` | No | SDR or HDR10 only | Yes |
| `simplevqa` | No | Compressed SDR only (PQ/HLG rejected) | Yes |
| `hdr-chipqa` | YUV420 8/10-bit (10-bit and `--fps` for PQ/HLG) | SDR and experimental HLG. Use raw YUV for PQ. | Yes |

Full-reference metrics compare matching frames in presentation order, stopping at the **shorter** input with a warning. Decode/I/O errors, truncated raw frames, and incompatible geometry remain errors. An NR-only invocation ignores `-r`.

For files with multiple video tracks, native metrics, CompressedVQA-HDR-NR and
SimpleVQA select the first default playback track, or the first playback track
if none is marked default. Cover art, timed thumbnails and still-image tracks
are ignored. ColorVideoVDP and HDR-ChipQA require one video stream because
their upstream readers cannot be told which track to use. Remux the desired
track into a single-video-stream file before scoring with either metric.

## Command-Line Options

Common options are listed below. For less frequently used backend, HDR, and compatibility settings, use `./bin/pixvqa --help-advanced` or `./bin/pixvqa --help-hdr`.

| Option | Purpose / default |
|---|---|
| `--metrics LIST` | Required; comma-separated metrics (`psnr,xpsnr,ssim,msssim,vmaf,cambi,pu21-psnr,pu21-ssim,pu21-msssim,cvvdp,cvqa-hdr-nr,simplevqa,hdr-chipqa`) or `all,sdr,pq,hlg`. Repeatable. |
| `-r PATH`, `-t PATH` | Reference (full-reference metrics) and required distorted video. |
| `--input auto\|raw\|compressed` | Input-type override for subsequent inputs; default `auto`. |
| `-s WxH`, `-f 420p\|422p\|444p[:8\|:10]` | Raw-video size and planar format; omitted bit depth means 10. |
| `--fps N\|N/D` | Override frame rate for XPSNR, VMAF auto-selection, raw video and [learned sampling](#frame-limits-and-sampling). |
| `-n N`, `--frames N` | Maximum evaluated frames across selected metrics; default: common available duration. |
| `-v 0..9` | Verbosity; `0` summary and requested windows, `1` per-frame plus summary (default `1`). |
| `--threads auto\|N` | Native-metric worker threads; default `auto`. |
| `--decode auto\|cpu\|gpu` | Native decoder; default `auto`. GPU requires NVDEC. |
| `--device auto\|cpu\|gpu` | Metric device preference. VMAF and HDR-ChipQA run on CPU. HDR-ChipQA alone rejects `gpu`. In a mixed run, it warns and stays on CPU. CAMBI supports explicit CUDA. |
| `--cambi-eotf auto\|sdr\|pq` | CAMBI transfer; default `auto` (metadata, otherwise SDR). |
| `--window-frames N` | Non-overlapping reporting windows of 1–3000 frames. Omitted: each metric’s usual output. |
| `--model PATH\|auto` | VMAF model; default `auto`. Explicit model overrides selection. |
| `--hdr-transfer auto\|pq\|hlg\|sdr\|linear` | Transfer interpretation; default `auto`. |
| `--hdr-primaries`, `--hdr-matrix`, `--hdr-range` | Color interpretation overrides; values in `--help-hdr`. |
| `--reference-rgb-gamut-clamp` | Opt-in reference-only R′G′B′ gamut clamp (see [REFERENCE_RGB_GAMUT_CLAMP.md](REFERENCE_RGB_GAMUT_CLAMP.md)). |
| `--reference-matrix`, `--reference-range` | Matrix/range for the clamp; required for raw YUV. |
| `--hdr-chroma-loc`, `--hdr-chroma-up`, `--hdr-peak-nits`, `--hdr-black-nits`, `--hdr-hlg-gamma` | Optional HDR/display settings; values in `--help-hdr`. |
| `--cvvdp-interpretation sdr\|pq\|hlg`, `--cvvdp-display NAME` | CVVDP interpretation/display; otherwise resolved where possible from group, options and metadata. |
| `--cvvdp-gpu-mem GB` | Optional positive CUDA memory budget (decimal GB). |
| `--learned-config PATH` | Advanced: custom learned-metric configuration; normally detected automatically. |
| `--qcs`, `--qcs-range metric=lower:upper` | Enable QCS; override metric interval (repeatable/comma-separated). See [QCS](QCS.md). |
| `--help`, `--help-advanced`, `--help-hdr`, `--version` | Help and version. |

For backend-specific settings and legacy option aliases, see `--help-advanced` and `--help-hdr`.

**Exit codes:** `0` success; `2` configuration/preflight error; `1` runtime/backend failure.
