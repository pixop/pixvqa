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

The [frame worker](FRAME_IPC.md#sequence-summaries) needs at least two
valid observations at regular intervals for QCS. Native metrics use
one score per frame pair. CVQA-HDR-NR uses the calibrated midpoint score
of each complete interval, calculated separately for each side.

[ColorVideoVDP](FRAME_IPC.md#colorvideovdp) uses the JOD-equivalent
trace for QCS. HDR-ChipQA returns only a sequence score.

[SimpleVQA](FRAME_IPC.md#simplevqa) uses individual predictions before
averaging. With 32-frame windows, 64 frames are enough for QCS. The
provisional bounds are 1–5. When all predictions fall within these
bounds, QCS as a percentage equals 25 times the mean prediction minus 25.

## Usage

For the file CLI, enable QCS with `--qcs`. Native full-reference metrics
support QCS on CPU and GPU. ColorVideoVDP uses per-frame JOD-equivalent
scores and CVQA-HDR-NR uses sampled frames. The file CLI skips CAMBI,
SimpleVQA and HDR-ChipQA when computing QCS. Include at least one
eligible metric in the selection.

Override a default interval with `--qcs-range metric=lower:upper` and
`--qcs`. Use the same names as in `--metrics` and choose a lower bound
below the upper bound. Each metric can have only one distinct interval.

```bash
pixvqa --metrics psnr,vmaf \
  --hdr-transfer sdr --model model/vmaf_v1.0.16_3d0h.json \
  --qcs --qcs-range psnr=40:55,vmaf=30:100 \
  -r samples/ref_hevc.mp4 \
  -t samples/dist_hevc.mp4
```

You can also repeat the option as `--qcs-range psnr=40:55 --qcs-range vmaf=30:100`.
Identical frames give PSNR and PU21-PSNR of `999.99` and XPSNR of `inf`.
All three count towards QCS.

## Reference Implementation

The separate [Quality Consistency Score research repository](https://github.com/pixop/Quality-Consistency-Score) provides a Python reference implementation, sample score traces, and a demonstration notebook. The `--qcs` option described above is the integration in PixVQA.

