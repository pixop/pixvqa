# Quality Consistency Score (QCS)

**Publication:** S. Sanz-Rodríguez and J. Frydensbjerg, "[Quality Consistency Score (QCS): A Survival-Based Reliability Descriptor for Video Quality Assessment](https://ieeexplore.ieee.org/document/11629873/)," *IEEE International Conference on Image Processing (ICIP)*, 2026.

Quality Consistency Score (QCS) is a metric-agnostic descriptor of **temporal quality reliability**. It measures the proportion of viewing time during which video quality meets or exceeds specified thresholds, revealing degradations that may be hidden by average quality metrics or conventional rate-distortion (RD/BD-rate) analysis.

QCS can be applied to any supported quality metric that provides frame-level or sampled quality scores. Each metric has its own configurable quality interval.

## Definition

Let $Q(t)$ represent the frame-level quality scores and $S(x)=P(Q\ge x)$ their survival function. QCS is the normalized area under the survival curve over a quality interval $[a,b]$:
$$
\mathrm{QCS}_{[a,b]} = \frac{1}{b-a}\int_a^b S(x)\,dx
$$
QCS ranges from 0% to 100% when expressed as a percentage. Scores at or below $a$ contribute 0%, scores at or above $b$ contribute 100%, and intermediate scores contribute proportionally. NaN values are excluded. +inf contributes 100% and -inf contributes 0%. A VMAF score above 100 is kept. With the default upper bound of 100 it contributes 100%.

Each frame contributes equally (constant-frame-rate assumption). QCS describes the **distribution of quality scores**, not their temporal ordering.

## Default QCS Intervals

| Metric | Interval |
|---|---|
| PSNR / XPSNR | [30, 50] dB |
| SSIM / MS-SSIM | [0.8, 1.0] |
| VMAF (SDR / HDR) | [70, 100] |
| PU21-PSNR | [30, 50] dB |
| PU21-SSIM / PU21-MS-SSIM | [0.8, 1.0] |
| `cvvdp` (per-frame JOD-equivalent) | [0, 10] |
| `cvqa-hdr-nr` (sampled frames) | [0, 10] |
| `simplevqa` (frame worker with window predictions) | [1, 5] |

The [0, 10] interval applies only to QCS threshold integration. It does not clamp or rescale the reported CVVDP JOD or NR `quality_score`, and pooled values outside [0, 10] are reported unchanged.

VMAF uses one interval for every SDR and HDR model. PU21-PSNR uses the PSNR interval because its peak is 256, about 100 cd/m², which is an 8-bit-style decibel scale. PU21-SSIM and PU21-MS-SSIM use the SSIM interval because they are similarities on that same peak.

## Interactive sequences

The [FIPC/3.4 worker](FRAME_IPC.md#fipc33-sequences) reports QCS for
regular sequences with at least two valid observations. Native scores use
comparison pairs. VMAF and XPSNR use their delayed per-pair traces after
the entire clock has been checked. CVQA-HDR-NR uses midpoint scores for
complete intervals, calibrated separately for each side. The pooled CVQA result applies
calibration after averaging raw model outputs, so it cannot substitute for
the sampled scores in QCS. A single-frame request never produces QCS.

[SimpleVQA in the frame worker](FRAME_IPC.md#simplevqa) uses each
regression prediction before the final FP32 mean. With `simple-step=32`,
32–63 frames yield one score. Two complete windows (64 frames) allow QCS.
With `simple-step=native`, eight rounded-fps intervals are required.
Both modes give equal weight to each scored window on a side.

The 1–5 bounds are provisional. When all predictions lie inside them,
QCS is 25 times the mean prediction minus 25, up to FP32 rounding.
Reordering windows preserves QCS. Check the minimum and start index
to locate dips. A narrower interval such as `ranges=simplevqa:3:4`
clips each window's contribution separately without changing its score.

## Usage

For the file CLI, enable QCS with `--qcs`. Override a default interval with `--qcs-range metric=lower:upper`. `--qcs-range` requires `--qcs`. Several intervals may be comma-separated in one option, and the option may be repeated. The two forms can be combined. Naming one metric again with a different interval is an error; the same interval is unchanged. Every selected native metric receives a QCS value, whether that metric runs on the CPU or the GPU. `cvvdp` receives one from its per-frame JOD-equivalent sequence and `cvqa-hdr-nr` from its sampled frames.
```bash
pixvqa --metrics psnr,vmaf \
  --hdr-transfer sdr --model model/vmaf_v1.0.16_3d0h.json \
  --qcs --qcs-range psnr=40:55,vmaf=30:100 \
  -r samples/ref_hevc.mp4 \
  -t samples/dist_hevc.mp4
```
Repeating the option is equivalent: `--qcs-range psnr=40:55 --qcs-range vmaf=30:100`.

QCS is computed independently for each **QCS-eligible** selected metric. The name in `--qcs-range` is the `--metrics` name, and the bounds must satisfy lower < upper. Identical PSNR is printed `999.99`, identical XPSNR is printed `inf`, and identical PU21-PSNR is printed `999.99`. All three still count in QCS. `simplevqa` and `hdr-chipqa` are pooled-video NR metrics and emit no QCS line; they may run together with eligible metrics (including metric groups) while `--qcs` applies to the rest. `--qcs` alone with only `simplevqa` or only `hdr-chipqa` selected is rejected at setup.

## Reference Implementation

The separate [Quality Consistency Score research repository](https://github.com/pixop/Quality-Consistency-Score) provides a Python reference implementation, sample score traces, and a demonstration notebook. The `--qcs` option described above is the integration in PixVQA.

