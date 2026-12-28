# Frame worker and FIPC/3.4

`pixvqa --frame-ipc-worker` keeps a single native worker alive for a local
client such as video-compare. It reads private stdin and writes only protocol
records to stdout. Diagnostics go to stderr. Run the program directly with
that sole argument. Native jobs require no Python or GPU. Selected
[optional metrics](LEARNED_METRICS.md) can launch local Python processes.
Jobs need no network listener or temporary video.

## Scope

Send aligned, full-range nonlinear RGB after filtering, range expansion and
per-input gain. Visual left is reference and visual right is test. All
paired metrics share a comparison region. Each no-reference metric uses its
own valid picture. Send only the packed rows, excluding
pitch padding, letterboxing, overlays and display effects. Start a new job
if geometry, color, levels, reference order or rendition changes.

| IDs | RGB24 | RGB48LE |
|---|---|---|
| `psnr` | Even axes, at least 2 × 2 | At least 1 × 1 |
| `ssim`, `msssim` | Even axes, at least 22 × 22 | At least 11 × 11 |
| `pu21-psnr` | Unavailable | PQ or HLG, at least 1 × 1 |
| `pu21-ssim`, `pu21-msssim` | Unavailable | PQ or HLG, at least 11 × 11 |
| `cvqa-hdr-nr` | SDR, per side | SDR or BT.2020 PQ or HLG, per side |
| `cambi` | BT.709 SDR, per side | BT.709 SDR, PQ or HLG rendered to PQ, per side, at least 216 × 216 |
| `vmaf` | SDR, exact HD or UHD | SDR, PQ or validated HLG → PQ, exact HD or UHD |
| `xpsnr` | SDR, even axes | Matching signal domains, even axes at high resolution |
| `simplevqa` | SDR sequences, per side | SDR sequences, per side |
| `cvvdp` | SDR pairs, at least 16 × 16 | Matching SDR or two HDR inputs, at least 16 × 16 |
| `hdr-chipqa` | BT.709 sequences, per side | BT.709, PQ or experimental HLG sequences, per side |

Native metrics run on CPU, including in CUDA builds. Use `auto`
or `cpu` for native jobs. VMAF, CAMBI and HDR-ChipQA always run on CPU.
Other standalone native metrics skip explicit accelerator requests. In a mixed job native metrics
use CPU and the learned backend honors the device choice. The stream
envelope carries native per-pair results without pooling. The 3.3 buffer
and capture modes add per-metric sequence scores and QCS, including
calibrated CVQA-HDR-NR samples on each side.
The [3.4 extension](#fipc34-temporal-metrics) adds [CAMBI](#cambi), VMAF, XPSNR, SimpleVQA,
[ColorVideoVDP](#colorvideovdp) and [HDR-ChipQA](#hdr-chipqa).

### Sample-domain scores

The [converter](../src/frame_metrics.cpp) reconstructs limited-range Y′CbCr
from **converted comparison pixels**. Source matrix, range and depth describe
the filtered input to the player's conversion. They are never applied again.
Pair only matching transfers and primaries. Two HLG inputs with different
display peaks may still have identical code values.

* RGB24 uses BT.709 coefficients (0.2126, 0.7152, 0.0722), 8-bit 4:2:0,
  Y′ codes 16–235 and Cb/Cr codes 16–240. Average the unquantized chroma
  over each centered 2 × 2 cell starting at the crop origin.
* RGB48LE uses BT.2020 non-constant luminance (0.2627, 0.6780, 0.0593) for
  PQ and HLG, and BT.709 for SDR. Each little-endian 16-bit R, G, B triplet
  yields one co-sited 16-bit Y′, Cb, Cr sample without subsampling. Y′ spans
  4096–60160 and Cb/Cr span 4096–61440 around 32768. Odd crops are valid.

For normalized nonlinear RGB, compute `y = Kr*r + Kg*g + Kb*b`,
`cb = (b-y)/(2*(1-Kb))` and `cr = (r-y)/(2*(1-Kr))`. Scale by
`219 * 2^(depth-8)` for luma and `224 * 2^(depth-8)` for chroma. Use exact
integer ratios, rounding each excursion once to nearest with ties away from
zero before adding black or chroma midpoint. The native kernels weight
planes by sample count. PSNR pools MSE with peak 255 or 65535. Scores
may differ from those computed on the original decoded YUV.

### Display-light scores and HLG validation

[PU21](PU21.md) supports PQ/PQ, HLG/HLG and PQ/HLG in BT.2020. A mixed
SDR/HDR pair returns `mixed-sdr-hdr-use-builtin`. The RGB path transforms
every submitted pixel once per side. It shares the file encoder, pooled RGB
MSE for PSNR (nominal peak 256), photometric luminance for SSIM/MS-SSIM and
clipping diagnostics. PU21-PSNR can be negative. The first 11 × 11 Gaussian
pass is shared when both structural scores are requested. Each worker uses
11 rows of scratch for the five moments, with a fixed row reduction order.

The [RGB48 transform](../src/hdr.cpp) follows
[ITU-R BT.2100-3, Tables 4 and 5](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.2100-3-202502-I%21%21PDF-E.pdf).
Decode PQ with ST 2084. For HLG, apply the inverse OETF to R′G′B′, then form
`Ys = 0.2627*Rs + 0.6780*Gs + 0.0593*Bs`. At ideal black return zero for
black, otherwise multiply all three scene components by the **same**
`peak * Ys^(gamma-1)`. Preserve ratios even when a component exceeds the
nominal peak. Use the submitted system gamma. The player's extended curve
outside 400–2,000 nits differs from the file CLI's default. Display exposure,
SDR white and already-applied input gain do not enter this transform.

PU21 consumes these nits directly. For PQ consumers,
`HdrRgb48::pq` applies inverse ST 2084 to each component, clips to
0–10,000 nits and rounds to the nearest full-range 16-bit code. It returns
native PQ triplets unchanged. For the learned backend, `HdrRgb48::pq8`
classifies nits directly at the equivalent PQ8 half-code boundaries with
a reference fallback near ties. [The RGB48 test](../tests/test_rgb48.cpp)
checks equivalence to rounding PQ16, including at the decision boundaries.
When PU21 and CVQA use the same HLG rectangle, the worker renders display
light once for both. With different crops it renders the NR region
independently, even when only the crop origin changes.

[Independent Decimal vectors](../tests/hlg_reference.py) pin black, near
black, both sides of the knee, white, primaries and mixed colors at ten
peaks from 1 to 10,000 nits. At an exact 75% HLG neutral, the 1,000- and
600-nit references give 203.1521 and 137.9489 nits. The nearest input code
49151 gives 203.1474 and 137.9460 nits, or PQ codes 38060 and 35435.
The [sweep](../tests/hlg_validation.hpp) checks all 65,536 grays and 4,096
unequal RGB triplets at each peak against inverse PQ half-code boundaries.
Acceptance requires monotone grays and at most one PQ code of error.
The small difference in HLG constants comes from anchoring the logarithmic
branch at white in PixVQA and at the knee in the independent oracle.
To regenerate the shared TSV, run `python3 tests/hlg_reference.py --write`.

## CVQA-HDR-NR frame estimates

Select `cvqa-hdr-nr` with `nr-sides=left`, `right` or `both` in a frame or sequence job.
In video-compare the equivalent is **M** with `--metrics nr` or, for
combined native and learned scoring, `--hdr --metrics pu21,nr`.
Neither a native-only request nor the default player requires Python.

### Setup

Use the [learned-metric installation](LEARNED_METRICS.md) or an existing
environment with matching dependencies and the [pinned NR assets](../python/pixvqa_cvqahdr/__init__.py).
Keep the upstream Git checkout available and the tracked NR code unchanged.
The worker checks the upstream revision, checkpoint and four-parameter
calibration profile before importing the model. It loads the weights
strictly with `weights_only=True` and never downloads assets during playback.

For a source checkout, a minimal `config/learned_metrics.local.toml` is

```toml
[learned]
adapter_path = "../python"

[cvqa-hdr-nr]
python = "../.venv/bin/python"
repository = "/opt/models/CompressedVQA-HDR"
checkpoint = "/opt/models/CompressedVQA-HDR/NR_HDR_VQA.pth"
profile = "/opt/models/CompressedVQA-HDR/NR_HDR_VQA.npy"
```

An installed worker looks under `PREFIX/share/pixvqa` for `config` and
`python`. Omit `adapter_path` to use the bundled adapter. The optional
`PIXVQA_LEARNED_CONFIG` selects a trusted file, and `none` disables the
learned models for this worker. `PIXVQA_CVQAHDR_PYTHON` overrides the interpreter.
Relative paths are resolved from the config file. Use an absolute path for
a virtual environment outside that tree. Only absolute PATH entries are used
for bare interpreter names. The launcher passes the script by absolute path
and ignores Python environment path overrides. The learned setup is read at
startup, so restart the worker to change model files or paths.

### Interpretation

* Each side uses its own active post-filter picture, or its own visible
  intersection on request. The model receives packed full-range RGB8.
  RGB24 passes through. For RGB48 SDR and native PQ, round each code with
  `(v + 128) / 257` using integer division. For HLG, render BT.2020 display
  light at the specified peak and gamma, then encode PQ and apply the same
  rounding. SDR white, preview changes and already-applied gain never
  change this step. No SDR tone mapping is applied to HDR inputs.
* [The shared transform](../python/pixvqa_cvqahdr/adapter.py) resizes with
  OpenCV to a short edge of 384, then applies the upstream center crop,
  tensor conversion and normalization. File input uses BGR from the
  decoder. The worker starts with RGB and omits the channel reversal.
  Comparisons to the file adapter require identical decoded model inputs.
* [The private backend](../python/pixvqa_cvqahdr/frame_ipc.py) evaluates
  one FP32 example at a time, always with batch and temporal dimensions
  of one. A `quality1` hook checks exact agreement with the one-sample
  pooled output. The official logistic is applied to this sample. Its
  value can exceed 10 and is never clipped. This **single-frame estimate**
  is a PixVQA extension. It is neither the published sequence score nor an
  estimate of subjective MOS. Only a completed CVQA sequence can carry
  the [optional estimated MOS](#optional-cvqa-estimated-mos).
  The file adapter still averages raw samples before video-level calibration
  and separately calibrates the individual samples for temporal analysis.
* The native executable hosts the coordinator in every build. The optional
  Python process checks device visibility and performs real inference before
  reporting success. `cpu` forces CPU, `auto` prefers CUDA and reports any
  fallback, and `cuda` or `gpu` require a qualified accelerator. MPS remains
  unqualified and gets `unsupported-device`. A CUDA build of the native
  executable is unnecessary. The same interpreter can run in a CPU-only
  environment with CPU PyTorch.
* A persistent model is reused across jobs. A private pipe deadline bounds
  model initialization to 90 seconds and an inference exchange to 45 seconds
  per side. After 300 seconds idle the worker releases the backend.
  `PIXVQA_FRAME_IDLE_SECONDS` accepts 1–86,400, or 0 to disable eviction.
  A hung, failed or unavailable model leaves native scoring available.
  A successful model load is a process-local check, independent of hardware
  qualification for a release.

## Wire rules

* Use binary pipes on every platform. A control record consists of ASCII
  `FIPC/3`, an uppercase opcode, then zero or more `key=value` fields,
  separated by one space and terminated with LF. No CR, leading or trailing
  whitespace, quoting, escaping or empty fields. Field order is immaterial.
  Keys contain lowercase ASCII letters, digits and hyphens. Values may use
  ASCII letters, digits and `-_.+:,`. Reject unknown, missing and repeated
  fields. Unsigned integers use decimal digits only.
* A record is at most 4,096 bytes before LF. A list has 1–32 distinct
  comma-separated names of 1–64 lowercase letters, digits or hyphens.
  Each payload has axes in 1–8,192 and at most 8,847,360 pixels per side,
  or 26,542,080 bytes for RGB24 and 53,084,160 bytes for RGB48LE. Check the
  product in 64 bits before allocation. Each job has at most 1,000,000
  pairs. Transfer at most one pair before waiting for its acknowledgement.
* The worker emits `READY` immediately. Require major 3 and
  minor 2 or later for CVQA, 3 for sequence pooling and 4 for VMAF,
  XPSNR and SimpleVQA. Check `metrics` and `modes` for later capabilities.
  The worker accepts 3.0–3.3 requests. Clients
  pinned to an earlier greeting need an update.
  Never guess a wire layout from a product version. Flush complete records,
  read exact payload lengths and handle partial pipe operations. Drain or
  inherit stderr.
* [The RGB48 fixture](../tests/fixtures/fipc31.golden) specifies exact
  bytes for a swapped HLG/PQ crop. The [3.0 fixture](../tests/fixtures/fipc3.golden)
  retains the old greeting and SDR exchange for compatibility checks.
  `> ` denotes a client record, `< `
  a worker record and `# ` raw hex without an appended newline. The version, build
  and configured model list in `READY` depend on the installation. The bytes include NUL, LF,
  CR, Ctrl-Z and 0xff to detect accidental text-mode conversions.
  [The shared header](../include/pixvqa/fipc.hpp) defines the limits,
  grammar and integer validation. Update the copy and fixture in
  video-compare together when changing the protocol.

## Picture metadata

For minor 1 or 2, append the following fields to `BEGIN` for **both** wire
formats. The [shared picture types](../include/pixvqa/fipc_frame.hpp)
define serialization and compatibility. Numbers use the C locale.

| Fields | Values |
|---|---|
| `canvas` | `width:height` of the common comparison canvas |
| `roi` | `x:y:width:height` of the paired crop, inside both active pictures. Its size must match the declared paired dimensions. |
| `left-active`, `right-active` | Independent valid content rectangles in canvas coordinates |
| `left-nr`, `right-nr` | Independent no-reference rectangles inside the active pictures. `0:0:0:0` means off screen. These describe selection only and add no pixel blocks in 3.1. |
| `left-color`, `right-color` | `primaries:source-matrix:source-range:source-depth:rgb-range:rgb-depth`. Source range is `full` or `limited` and depth is 1–32. RGB must be `full:8` for `rgb24` or `full:16` for `rgb48le`. |
| `left-levels`, `right-levels` | `applied-gain:sdr-white:hlg-peak:resolved-gamma`. Positive finite gain, white and peak in 1–10,000 cd/m², gamma above 0 and at most 10. Preserve binary floating-point settings by sending sufficient decimal digits. |

Use `left-trc` and `right-trc` to specify the actual transfer on each
side. PQ (`pq`) and HLG (`hlg`) require `bt2020` primaries and `bt2020nc`
or `rgb` matrix. The `sdr` capability covers `bt709`, `srgb`, `smpte170m`,
`gamma22` and `gamma28` transfers, with `bt709`, `bt470bg` or `smpte170m`
primaries and one of these matrices or `rgb`. The legacy 3.0 request omits
the entire extension and uses `sdr` for both transfers with `rgb24`.
Unsupported interpretations receive a reason before transfer. Invalid
numbers or impossible geometry are framing errors.

## Exchange

The model extension below specifies the extra fields for learned jobs.

1. **Discovery** — `READY` carries `minor version build formats modes
   max-side max-bytes max-frames devices metrics models loaded qcs transfer
   alignment min-psnr min-ssim min-msssim max-pixels alignment48 min48-psnr
   min48-ssim min48-msssim`. The two model fields describe
   models available to this profile and the subset loaded in memory.
   Model paths are checked without starting Python. Each minimum applies to both axes. RGB24 requires
   even axes for paired scores. RGB48LE uses alignment 1 and shares each minimum across
   sample-domain and PU21 scores with the same suffix. The build identifier
   and the scoring device are independent.
2. **Planning** — `BEGIN` supplies `id mode count metrics device threads
   width height format left right left-trc right-trc reference timebase
   fps-num fps-den fps-confidence` and the picture metadata above.
   Use increasing nonzero uint64 job IDs.
   `frame` requires count 1. Unpooled streams accept a known count or
   0 for unknown. See the 3.3 extension for buffer and capture counts. The worker never controls playback. Use `threads=0` for up to
   four logical CPUs for RGB24 or eight for RGB48LE. Specify 1–256
   explicitly to override. Use distinct source IDs and `reference=left`.
   Use `timebase=1:1000000`. Rate components are nonnegative signed 32-bit
   integers with a positive denominator. Positive rates use `exact` or
   `estimated` confidence. Use `0/1` and `unknown` for unspecified rate.
3. **Acceptance** — Each unavailable metric gets `SKIP id metric reason`.
   Reasons include `unsupported-metric`, `unsupported-device`,
   `different-sample-domains`, `requires-hdr-pair`, `requires-even-dimensions`,
   `requires-11x11` and `requires-22x22`.
   If no metrics remain, expect `DONE` with `status=unavailable` and zero
   count and span. Otherwise `ACCEPT id metrics device` lists the remaining
   native IDs in request order and the actual device. Send no pixels before it.
4. **Sample** — `FRAME id index pts duration left-pts right-pts left-key
   right-key left-bytes right-bytes` precedes two contiguous blocks, left
   then right. For native jobs send exactly `width × height × 3` bytes each for RGB24 or
   `width × height × 6` for RGB48LE. No delimiter follows the pixels.
   Keys are opaque identities. The player supplies `pts:filter-generation`.
   Index starts at zero and increments by one. PTS values are signed
   microseconds or `unknown`.
   Reserve the minimum signed 64-bit value for missing timestamps. Known
   comparison PTS values must be nondecreasing. Duration is nonnegative
   microseconds within signed 64-bit range, with 0 for unknown.
5. **Results** — Expect one `SCORE id index metric value` or `ERROR id
   index metric reason` per accepted metric, then `ACK id index`. Scores
   use a decimal point and may use exponent notation. Both PSNR metrics
   use `inf` for a perfect match.
   Every PU21 score also includes `clamp=none|left|right|both` for display
   components or luminance outside the encoder range 0.005–10,000 nits.
   A scoring error preserves other results. The acknowledgement means
   this pair has been consumed and is the progress signal. Send another
   frame only after it arrives.
6. **Completion** — `END id count` must match the positive processed count
   and any declared count. There is one terminal `DONE id count span-us
   status` per valid job. A successful status is `ok` or `partial` if any
   metric was skipped or failed. The span runs from the first PTS to the
   last PTS plus its duration, or `unknown` when required timing is absent.
7. **Cancellation** — At a frame boundary after acceptance or an ACK, send
   `CANCEL id` instead of a frame or END. Expect `DONE` with the consumed
   count and `status=cancelled`. The next job starts with fresh state.
   Never inject a command into an unfinished pixel block. If the exchange
   stalls or is interrupted mid-transfer, terminate and reap that worker
   before retrying with a new one. Send `QUIT` only while idle. It has no
   response and exits with status 0. Clean idle EOF also exits normally.

Malformed framing, EOF inside a job, inconsistent lengths, invalid order or
an incorrect ID are fatal. The worker reports the problem on stderr and exits
with status 2. A client should discard incomplete results and invalidate the
session after any protocol failure.

### FIPC/3.2 model extension

`READY` lists `cvqa-hdr-nr` under `metrics` even when the optional environment
is absent. `models=cvqa-hdr-nr` means the paths appear installed. The initial
`loaded=none` is a snapshot before Python starts. `devices=cpu` describes
native scoring. Do not infer the learned device from a native build name.

1. Optionally send `PRELOAD id=0 metric=cvqa-hdr-nr device=auto threads=0`
   before the first job. Exactly one `LOADED` or `SKIP id metric reason`
   follows. This exchange has no frame, `ACK` or `DONE`.
2. Include `cvqa-hdr-nr` in the `BEGIN` list and append
   `nr-sides=left|right|both` to the 3.1 metadata. The rectangles use
   visual sides at request time. For sequences see the 3.3 extension. Paired
   `width` and `height` may both be zero with `roi=0:0:0:0` when no
   pictures overlap. The other picture can still be scored. Each NR
   crop must fit its active picture and have an aspect ratio between
   1:32 and 32:1 to bound the intermediate resized image.
3. Before acceptance, each unavailable side gets
   `SKIP id metric side reason`. A successful binding gets exactly one
   `LOADED id metric device warm fallback revision checkpoint profile
   rss allocated reserved`, even on a warm request. `warm=yes|no`
   reports reuse. `fallback=none` indicates no fallback. The last three
   fields are process peak RSS and CUDA peak allocated and reserved
   bytes, with zero for unavailable counters. The revision is the
   upstream Git commit and the other identifiers are SHA-256 digests.
4. An extended `ACCEPT` adds `nr-sides left-region right-region`.
   Remaining paired IDs keep their order and the learned ID comes last,
   once, if at least one side qualified. `device` is the native CPU or
   `none` when no paired metric runs. In a combined job the accelerator
   request applies to the model. `nr-sides` reports the accepted subset
   or `none`. For each side, take the smallest enclosing rectangle of
   all areas required by accepted metrics on that side. The paired ROI
   contributes only when a paired metric is accepted. Exclude padding.
   Verify the exact rectangles and byte limits before sending data.
   An unused side has region `0:0:0:0` and zero payload bytes. Otherwise
   the byte count is **that side's** width × height × bytes per pixel.
5. For each accepted side expect `SCORE id index metric side kind source
   effective raw value rss allocated reserved` with `kind=single-frame`,
   or `ERROR id index metric side reason`. `source` echoes the transfer,
   `effective` is `pq` for HLG and unchanged otherwise. Both scores must
   be finite. Expect exactly one outcome per accepted side before the
   usual `ACK`. A skipped or failed side makes the job partial if other
   work was accepted. An entirely skipped job still ends with
   `DONE ... status=unavailable` and sends no pixels.
6. Typical reasons include `cvqa-not-configured`, `missing-checkpoint`,
   `profile-mismatch`, `unsupported-device`, `no-visible-content`,
   `out-of-memory`, `unsupported-operator`, `load-timeout` and
   `inference-timeout`. A missing environment never causes a synthetic
   estimate or a silent accelerator-to-CPU substitution.

The [3.2 fixture](../tests/fixtures/fipc32.golden) exercises a mixed
HLG/PQ job with the model disabled. The [backend tests](../tests/test_frame_ipc_cvqa.py)
exercise the loaded path using a test process that records RGB8 for
independent inspection. Production IPC never writes pictures to disk.

### FIPC/3.3 sequences

This extension adds chronological buffer and timed capture jobs. The
[shared schedule](../include/pixvqa/fipc_sequence.hpp) and
[byte fixture](../tests/fixtures/fipc33.golden) are identical in the player
and worker. Existing frame and unpooled stream requests retain their
layouts. The worker never reopens a source or manufactures missing frames.

1. Require `minor` at least 3, the chosen mode in `modes` and the desired QCS
   metrics in `qcs`. The 3.3 list covers the six immediate native
   metrics and CVQA-HDR-NR. Each client chooses its own duration, media clock and
   retention limits.
2. Use `mode=buffer count=N` for a known, nonzero count or
   `mode=capture count=0` for a live sequence. Include all picture
   fields, `nr-sides` (use `none` for native only), and four more fields.
   Use `qcs=on|off` and either `ranges=none` or comma-separated
   `metric:lower:upper` entries for selected metrics. Explicit ranges
   require QCS and finite, increasing bounds. Supply `tick-us` from 1 to
   1,000,000 for the comparison clock and a positive `cvqa-interval` in
   seconds. Use the filtered rational rate and actual comparison PTS.
3. Expect the 3.2 acceptance fields plus `cvqa-step`, zero unless an NR
   side was accepted. A known buffer with fewer than two complete
   intervals skips the learned metric before loading. Native results
   can still proceed. A capture discovers its count at the end.
4. Send one `FRAME` for **each** synchronized position, even on a job
   with only sparse NR samples. The step is the integer frame rate
   (ties to even) times the requested seconds, rounded half up to at
   least one frame. Midpoints have zero-based index
   `k × step + floor(step / 2)`. Use the accepted regions there.
   In a known incomplete tail and at every other position send only the
   paired crop for accepted native metrics, or zero bytes per side if
   there are none. Region changes are implicit in the schedule. A live
   tail can transfer one midpoint that never reaches inference.
5. Native results carry the current index. The worker holds at most one
   packed RGB8 midpoint per selected side and waits for the interval
   to close before inference. On the final pair of each complete interval
   expect one learned `SCORE` with `kind=sample` or `ERROR` per accepted
   side, labeled with the earlier **midpoint index**. The final `ACK`
   always names the current pair. A client can pause between exchanges
   or send `CANCEL` there and receive only a cancelled `DONE`.
6. Send `END` with the actual pair count. Expect one
   `SUMMARY id metric side samples excluded value raw reason minimum
   worst-index qcs qcs-reason lower upper` per accepted metric, in native
   order (`side=pair`) then selected visual sides. Counts refer to pairs
   or complete intervals as appropriate. The first minimum wins a tie.
   Missing numeric results use `none`. Only learned pools have a raw
   value. The final `DONE` reports pair count and comparison span through
   the end of the last pair. Metric errors and unavailable pools produce
   `partial`. Disabling QCS alone does not.

Each [sequence accumulator](../src/frame_sequence.hpp) uses the same
[QCS calculation](QCS.md) as the file CLI and requires two valid values.
Samples must be uniformly spaced. Check PTS against the origin and
rational cadence within the source tick plus microsecond rounding, and
check each duration. Missing or irregular timing suppresses QCS and
cadence-dependent pools. Valid independent measurements remain available.
PSNR pools normalized mean squared errors with perfect matches contributing
zero error. Similarities use the arithmetic mean.

CVQA works independently per side. The coordinator retains the verified
FP32 `quality1` outputs. At `END` its private same-host backend accepts
`POOL N` followed by LF and exactly N native-endian float32 values.
It applies the file adapter's torch mean followed by the pinned logistic
calibration. The coordinator checks the returned raw mean against the
trace within FP32 reduction tolerance. It reports QCS on the *individually
calibrated* midpoint scores only after successful pooling. Fewer than two
complete intervals, a missed sample, a backend error or disagreement
with the pool withholds both scores for that side. The unused tail adds
no samples. At 30 fps and 0.25 seconds, 50 pairs give indices 4, 12, 20,
28, 36 and 44 with a two-pair tail.

#### Optional CVQA estimated MOS

A worker advertising `cvqa-mos` in `READY modes` supports a companion
1–5 estimate on **pooled CVQA results only**. This token is a capability.
Keep `mode=buffer` or `mode=capture` and select `cvqa-hdr-nr`. To opt in,
add both `mos-left-height` and `mos-right-height` to `BEGIN`, in visual
order. Each is a positive source height up to 2,147,483,647 before fitting
the comparison canvas or cropping. The usual payload limits still apply.
Omitting both fields preserves the existing exchange. Never send them
on a frame, unpooled stream or job without CVQA.

The backend accepts `POOL N transfer height` with the same FP32 payload.
After verifying the model pins, it maps the calibrated sequence score once.
The effective route is SDR or PQ. Rendered HLG uses PQ. A valid pool
retains its original `raw`, `value`, sample trace and QCS. Each negotiated
CVQA `SUMMARY` adds these fields, even if QCS is off.

| Field | Meaning |
| --- | --- |
| `estimated-mos` | Finite estimated MOS in [1, 5], or `none` |
| `mos-height` | Requested height for this visual side |
| `mos-method` | `anchor` for 1080 or 2160, `interpolated` between them, `extrapolated` outside, or `none` |
| `mos-version` | Mapping identifier, including the resolution policy for extended heights, or `none` |
| `mos-reason` | `none`, the failed pool's reason, or `calibration-unavailable` for a usable score without an estimate |

The two anchor heights use the existing file calibration exactly.
Other heights use a bounded, experimental extension. The method describes
height alone. A clip with a short sample window, a visible crop, scaling,
or rendered HLG can differ from a file assessment. The estimate does
not represent a viewer study of the submitted clip. SimpleVQA keeps its
own native scale. Compare the models on matched inputs and intervals.

### FIPC/3.4 temporal metrics

The [3.4 fixture](../tests/fixtures/fipc34.golden) combines an immediate
PSNR trace with delayed XPSNR. Check capabilities before sending the
extension. Only builds with pinned libvmaf advertise `vmaf` and `cambi`
in `metrics`. Of these two, only `vmaf` appears in `qcs`.
The Python adapters have separate configured,
loaded and accepted states. A model listed in `models` still has to pass
runtime validation. The presence of `simplevqa` in `qcs` advertises the
optional [window extension](#simplevqa).

* Include `deferred=on` on a 3.4 frame or sequence request using VMAF,
  XPSNR, SimpleVQA, ColorVideoVDP or HDR-ChipQA. Omit the field for earlier
  layouts. XPSNR, SimpleVQA and HDR-ChipQA require a sequence.
  For pooled-only SimpleVQA alone
  use `qcs=off ranges=none`. Only request SimpleVQA QCS when using the
  window extension.
* During negotiation, a selected VMAF model produces one
  `VMAF id model sha256 libvmaf commit zimg fps-num fps-den depth chroma
  color-ref color-dist` record before `ACCEPT`. Match all metadata to
  the job. A rejected model produces `SKIP` and leaves other scores intact.
* A SimpleVQA request uses the existing `nr-sides` selection. Its
  `LOADED` record uses `metric=simplevqa` and `backbone` in place of
  `profile`. The same applies to an explicit `PRELOAD` before the first
  job. `ACCEPT` adds `simple-sides=none|left|right|both` when requested.
  Its `nr-sides` and `cvqa-step` describe CVQA alone. Each accepted
  SimpleVQA side sends the negotiated union of crops on **every** pair,
  even where CVQA skips a midpoint. With no per-side model due, send
  just the paired crop or zero bytes.
* Continue sending one pair per `ACK`. Immediate metrics and scheduled
  CVQA scores still precede that acknowledgement. After `END`, read all
  deferred paired results in accepted metric order. Each such metric
  sends one `SCORE` or `ERROR` per original index in ascending order.
  Match these indices to retained timing records. A bad cadence or meter
  failure invalidates that metric's entire trace. The worker withholds
  delayed scores on cancellation.
* Sequence jobs then return paired, CAMBI and CVQA `SUMMARY` records in that order.
  Without `simple-step`, expect one `POOLED id metric side samples value reason rss
  allocated reserved` per accepted SimpleVQA side, left before right.
  `samples` counts complete spatial intervals. A failed side has
  `value=none` and a reason. A successful one has `reason=none`.
  There is no per-frame SimpleVQA value, minimum, QCS or separate
  `SUMMARY`. HDR-ChipQA results follow SimpleVQA. Finish with `DONE`.

#### CAMBI

Request `cambi` only when advertised in `READY metrics`. Use the same
`nr-sides` and independent crops as CVQA in frame, buffer or capture mode.
CAMBI needs neither `deferred=on` nor a clock. Each accepted region must
be at least 216 × 216. Odd dimensions are valid.

The worker scores limited-range luma on CPU with the pinned libvmaf
extractor. BT.709 SDR uses BT.1886 at 8 bits for RGB24 or 10 for RGB48LE.
HDR uses 10-bit PQ with BT.2020 coefficients. Native PQ passes through.
HLG uses the side's peak and system gamma to render RGB to PQ before
forming luma. This conversion belongs to the worker. The [file CLI](CLI_USAGE.md#no-reference-cambi)
still requires SDR or PQ input.

* Before `ACCEPT`, expect a per-side `SKIP` for each rejection and one
  `CAMBI id libvmaf commit zimg depth` record if either side is accepted.
  `ACCEPT` adds `cambi-sides=none|left|right|both` when requested.
  Accepted CAMBI follows paired metrics and precedes CVQA in `metrics`.
* Send the negotiated region on every pair for each accepted side. Before
  `ACK`, expect `SCORE id index metric side value source effective` or
  `ERROR id index metric side reason`. The effective EOTF is `pq` or `bt1886`.
* `SUMMARY` carries the arithmetic mean and numerical minimum. More banding
  gives a higher score, so `worst-index` identifies the first **maximum**.
  `qcs-reason=not-applicable` and `qcs`, `lower` and `upper` are `none`.
  A CAMBI range is invalid. Other metrics keep their own QCS settings.

#### VMAF

The file CLI and frame worker share [automatic selection](../src/vmaf_auto.hpp).
The worker requires a positive rational rate and exact **scoring** geometry.
Defaults are 3H at 1920×1080 and 1.5H at 3840×2160. If `READY.modes`
includes `vmaf-distance`, `BEGIN` can set `vmaf-distance=auto|1.5h|3h|5h`.
3H works at both sizes. 5H requires 1080p and 1.5H requires 2160p. An
unsupported combination skips VMAF. The 2160p 3H models permit scores
up to 110. Only
`fps-num > 30 × fps-den` selects HFR. The pinned CPU backend checks the
model ID and SHA-256. It never substitutes another family, assumes a
frame rate or resizes an input. An unavailable library or model is a
metric-local failure.

| Input | Family | Planar libvmaf input |
|---|---|---|
| Matching SDR | `vmaf_v1.0.16` | Limited BT.709 4:2:0 at 8 bits for RGB24 or 10 bits for RGB48LE, both color parameters `unset` |
| BT.2020 PQ or HLG rendered to PQ | `hdr_vmaf_v1.1.8` | Limited 10-bit 4:2:0 with `limited:bt2020:pq:bt2020nc` for both sides |

For HDR each HLG side uses the original display transform described
above. PU21 consumes the original nits. VMAF encodes those nits as PQ16,
passes native PQ through unchanged and applies BT.2020 NCL coefficients.
Average unrounded chroma over each 2×2 cell before quantization. Luma
uses codes 64–940 and chroma uses 64–960. BT.2020 constant luminance,
conflicting tags and SDR/HDR pairs are ineligible. File-mode VMAF still
requires an SDR or PQ input and does not render HLG.

Each job owns a fresh `VmafMeter`. Push in chronological order and flush
once. The sequence score is the libvmaf mean. The one-pair flush for
`mode=frame` is a single-frame estimate. Motion features can change in
a longer window. The default sequence QCS range is 70 to 100.

#### ColorVideoVDP

Check `READY.metrics` for `cvvdp`. The [Python adapter](../python/pixvqa_cvvdp/frame_ipc.py)
loads the pinned ColorVideoVDP package in the configured `[cvvdp].python`
or `[learned].python` interpreter. It checks the package version and VCS
revision or the installer's `COLORVIDEOVDP_COMMIT` stamp. It accepts CPU,
CUDA and auto selection. `PRELOAD metric=cvvdp` responds with `CVVDP` at
`id=0 display=auto` or `SKIP`. Jobs receive `CVVDP id display device warm
fallback revision rss allocated reserved` before `ACCEPT`.

`BEGIN` can specify `cvvdp-display`. Default `auto` is resolved from the
two comparison pictures.

| Display | Eligibility |
|---|---|
| `standard_fhd` | Matching SDR, the SDR default |
| `standard_4k` | Matching SDR, explicit selection |
| `standard_hdr_hlg` | Default for two HLG inputs at 1,000 nits and gamma 1.2. Pass both native signals to the model's HLG display. |
| `standard_hdr_pq` | All HDR pairs. Default for PQ, mixed HLG/PQ and custom HLG levels. Render each HLG input with its own peak and gamma and encode as PQ16. |

A single pair uses the official image prediction. Video jobs use the
comparison rate, replicate padding, a rolling temporal filter and one
block of features per pair. The two float histories are limited to
8 GiB. Unknown or irregular video cadence invalidates the video score.
The `SUMMARY` value is the official video JOD. `SCORE` values use the
[frame-wise JOD equivalent](../python/pixvqa_cvvdp/temporal.py) after
band and channel pooling. They support QCS (default 0 to 10) and the
minimum. Use the pooled score for the overall comparison.

#### HDR-ChipQA

Check `READY.metrics` for `hdr-chipqa`. Use `nr-sides` and send each
accepted side's negotiated union on every pair. `LOADED` uses `scaler`
in place of `profile` and `checkpoint` identifies the SVR. `ACCEPT`
includes `chip-sides=none|left|right|both`. Expect one `POOLED` per
accepted side after the other sequence results. `samples` counts input
pictures. A single sequence regression has no trace, minimum or QCS.

The [adapter](../python/pixvqa_hdr_chipqa/frame_ipc.py) keeps a CPU extractor
and an isolated regression process for each selected side. The default idle
timeout is 300 seconds. Every job starts with empty frame history, including
after a cancellation. `LOADED warm=yes` means all accepted sides were warm.

If `READY.modes` includes `chipqa-preload`, the client can send
`PRELOAD id=0 metric=hdr-chipqa device=cpu threads=0 nr-sides=both` before
the first job. Use `left` or `right` to warm just one side. This also
compiles the temporal kernel. Expect one `LOADED` or `SKIP` response.

The two sides share a CPU budget of up to eight logical processors by
default. `threads=1` runs them serially. Each extractor uses at most eight
threads for independent whole-plane features. It assembles the features in
model order and processes five-frame windows in time order. An incomplete
tail contributes only to the spatial mean.

Use a pinned checkout and
both `[hdr-chipqa]` interpreters from the [sample configuration](../config/learned_metrics.example.toml).
The worker verifies the bundled scaler and SVR and sends only the 612 features
to the scikit-learn interpreter. The extractor needs at least
five regularly spaced pictures and even dimensions of at least 52 × 52.
It receives limited BT.709 or BT.2020 4:2:0 at 8 bits for RGB24 and 10
bits for RGB48LE. HLG retains the source transfer and is experimental.
Raw regression scores can fall outside 0–100.

#### XPSNR

Use one `XpsnrMeter` per contiguous, fixed-rate job with reference on
the left. The integer rate uses truncation. Rates below 1 fps are
ineligible. Temporal order changes from one to two at 32 integer fps.
RGB24 reuses the 8-bit 4:2:0 sample conversion. RGB48LE keeps co-sited
4:4:4 in the original nonlinear domain and quantizes to limited 10-bit
YUV for the backend's signed history. The sequence score uses the
meter's pooled distortion. Per-pair averages feed QCS at 30 to 50 dB.

#### SimpleVQA

Use the [learned installer](LEARNED_METRICS.md) and a trusted
`[simplevqa]` configuration alongside the CVQA section above. For example,

```toml
[simplevqa]
python = "/opt/pixvqa/venv/bin/python"
repository = "/opt/models/SimpleVQA"
checkpoint = "/opt/models/SimpleVQA/ckpts/UGC_BVQA_model.pth"
```

`PIXVQA_SIMPLEVQA_PYTHON` overrides that interpreter. The adapter verifies
the [pinned sources and weights](../python/pixvqa_simplevqa/__init__.py),
including `SLOWFAST_8x8_R50.pyth` under the selected interpreter's
`torch.hub.get_dir()/checkpoints`. No download takes place during inference.
Use `cpu`, `cuda` or `auto`. MPS remains unqualified.

The [stream adapter](../python/pixvqa_simplevqa/stream.py) consumes
prepared SDR RGB8 directly. A prediction combines the 448×448 spatial
input at a window start with a 32-picture SlowFast motion window.

Workers listing `simplevqa` in the `READY qcs` list support the optional
`simple-step` field for sequence requests with `deferred=on` and
`simplevqa` selected. The field requests individual regression outputs
even with `qcs=off`. Omitting the field preserves the original 3.4
request and response, including the eight-interval minimum and `POOLED`.

| Request | Window schedule |
|---|---|
| `simple-step=32` | Frames 0–31, 32–63 and so on. Requires at least 32 pairs. Discard incomplete tails. Frame count alone determines eligibility. |
| `simple-step=native` | One start per rounded-fps interval, with the original eight complete intervals required. Windows overlap below 32 fps. Above 32 fps the gap before the next start goes unused. The last window consumes any available tail, then repeats the last real picture if necessary. |

In either trace mode, `ACCEPT` also carries the resolved `simple-step`
in frames (zero if neither side was accepted). After the other summaries,
each accepted side in left-to-right order sends one
`SCORE id index metric side value` per complete interval, then a standard
`SUMMARY` extended with `rss allocated reserved`. Index is the zero-based
start. The number of records is the integer quotient of frame count and
step. Value is the FP32 regression prediction directly before averaging.
The summary uses the model's FP32 mean, `raw=none` and the earliest
minimum. A failed side reports `ERROR id index metric side reason` for
each scheduled prediction and an unavailable summary. A known short
buffer skips before loading. A short capture returns `need-32-frames`
or `need-eight-spatial-samples` at the end.

Use `ranges=simplevqa:lower:upper` to override the default 1–5 QCS
bounds. At least two valid windows and a regular comparison clock are
required. Each prediction contributes its normalized, clamped value.
With a single window the mean remains valid and the reason for the
missing QCS is `need-two-samples`. The 1–5 interval is a working
choice for comparison. Each metric has its own bounds and scale.

Fixed windows regress individually to keep predictions independent of
the buffer length. The native path retains batches of up to eight, so
device-specific inference kernels can produce small numerical differences
even at 32 fps. Both paths retain one rolling motion window per side,
pending spatial features and one FP32 output per prediction. The private
backend sends up to 64 values per bounded record. The coordinator checks
the entire trace against the FP32 pool before reporting it. A reset
discards history after completion or cancellation. The file CLI keeps
its original pooled-video behavior.

## Building and checking

The normal `make cpu`, `make swdec`, `make cuda` and `make full` binaries
all expose this entry point. `make test-cpu` covers native CLI parity,
the shared bytes, partial results, stream timing, cancellation, malformed
input and device policy. To exercise another variant, run
`PIXVQA_BIN=build/swdec/pixvqa python3 tests/test_frame_ipc.py`.

For a CPU build with CAMBI and HDR VMAF, use the [pinned libraries](INSTALL.md).
Make detects them under `deps` by default. To reuse an existing build of
the libraries from another worktree, pass their installation prefixes.

```sh
make cpu LIBVMAF_PREFIX=/path/to/libvmaf-74f930d ZIMG_PREFIX=/path/to/zimg-3.0.6
```

`tests/test_frame_cambi.py` checks an independent HLG rendering at 600
and 1,000 nits, native PQ, both SDR depths and parity with the file CLI.
It also tests visible crops, partial results and concurrent CVQA sampling.

A smaller CMake target builds just the worker. On Linux x86-64, GCC and
Clang builds use the existing SSIM and MS-SSIM kernels when both AVX2 and
FMA are available. Other CPUs use the scalar kernels. To build only the
scalar kernels, set `-DPIXVQA_FRAME_SIMD=OFF`. Use a separate install
prefix to avoid overwriting a full PixVQA installation.

```sh
cmake -S . -B build/portable -DPIXVQA_FRAME_WORKER_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/portable --config Release --parallel
ctest --test-dir build/portable -C Release --output-on-failure --no-tests=error
cmake --install build/portable --config Release --prefix "$HOME/pixvqa-worker"
```

The tests use Python 3 and the standard library. The file parity check uses
gray levels 0, 1/3, 2/3 and 1, all exactly representable in both limited
10-bit YUV and full RGB48. A separate 1921 × 1081 test changes only the
last blue component to detect hidden subsampling. The portable build checks
the installed executable and resource lookup from a different directory
with a Unicode prefix. The regular installer puts bundled models under
`PREFIX/share/pixvqa/model`. For file-mode VMAF, `--model PATH` overrides
automatic lookup. The current media directory is never a source of implicit
models or learned-adapter configuration.

To add VMAF and CAMBI to the portable target, build PixVQA's pinned
dependencies first. Configure with `-DPIXVQA_VMAF=ON` and, for external dependencies,
`-DLIBVMAF_PREFIX=/path/to/libvmaf-74f930d` and
`-DZIMG_PREFIX=/path/to/zimg-3.0.6`. The two static archives and their
PixVQA stamps must be present. The worker install includes the model
files under `share/pixvqa/model`. Use a source-tree build under
`build/<name>` or the installed layout to enable automatic discovery.
The default portable build retains XPSNR and omits VMAF and CAMBI
from `READY metrics`.

### Packaging a standalone worker

Pass `-DPIXVQA_WORKER_VERSION="$(bash scripts/version.sh)"` when configuring
a release build from Git. On a host without Bash, pass the matching version
string directly. After CTest passes, run the following command.

```sh
cmake --build build/portable --config Release --target package
```

The build directory contains a tarball (ZIP on Windows) and a SHA-256
checksum. Verify the checksum, extract into a new directory and follow the
[worker instructions](FRAME_WORKER.md). Each package includes the Python
adapters. Install [optional environments and model assets](LEARNED_METRICS.md)
separately. A `no-vmaf` package can run the native metrics other than VMAF
and CAMBI.

### Reference checks

For independent sequence verification run these commands from a checkout.
To check an extracted worker set `PIXVQA_BIN` to its absolute path and
`PIXVQA_FILE_BIN` to a matching full CPU CLI for the VMAF comparison.
The VMAF test needs NumPy, the file CLI and the pinned libvmaf CLI.
The SimpleVQA check also needs the configured model environment, the
pinned FFmpeg reader and a fixture encoder supporting FFV1.

```sh
export PIXVQA_FILE_BIN="$PWD/build/cpu/pixvqa"
export PIXVQA_BIN="${PIXVQA_BIN:-$PIXVQA_FILE_BIN}"
export VMAF_CLI="$PWD/deps/libvmaf-74f930d/bin/vmaf"
python3 scripts/validate_sequence_vmaf.py --uhd --distances
.venv/bin/python scripts/validate_sequence_perceptual.py --device cpu --chipqa
python3 scripts/validate_sequence_simplevqa.py --device cpu --fps 24 \
  --repo /opt/models/SimpleVQA --checkpoint /opt/models/SimpleVQA/ckpts/UGC_BVQA_model.pth \
  --config "$PWD/config/learned_metrics.local.toml"
```

Use the ColorVideoVDP interpreter for `validate_sequence_perceptual.py`.
It compares the streamed JOD, trace and QCS with a single whole-clip
prediction on CPU or CUDA. It covers HLG, PQ, both mixed orders, custom
HLG levels and SDR. `--chipqa` adds comparisons with the file extractor
and SVR on all three transfers.

Run `scripts/validate_sequence_chipqa.py` with the HDR-ChipQA feature
interpreter and `PIXVQA_LEARNED_CONFIG` set. It checks the bytes of all
612 features against the upstream CLI on identical YUV. Buffer and capture
scores must match upstream `testing.py` exactly. For timings with your own
clips, add `--inputs reference-hlg.mkv test-pq.mkv --height 1080 --frames 6 --runs 4`.
This decodes the first frames at 16:9 before timing, then alternates buffer
and capture jobs in one worker. `--benchmark-only` skips the upstream run.

The VMAF test independently reconstructs limited YUV and compares all
eight auto models with standalone PixVQA and libvmaf. `--distances`
adds the eight alternate viewing models. It covers HLG/HLG,
PQ/PQ and HLG/PQ in both sequence modes, including a labels-only negative
control. At eight pairs per run the 32 sequence traces matched standalone
PixVQA exactly on Linux x86-64. The CLI JSON comparisons allow 1e-5 for
rounding. The SimpleVQA test compares spatial and both SlowFast input
tensor hashes before comparing pooled scores. Runs at 12, 24 and 60 fps
covered overlapping windows and partial tails. The largest observed
absolute difference from the file adapter was below 8.35e-6 on CPU and CUDA.

To compare sampling strategies on real, limited-range BT.709 CFR
clips with declared frame counts, use the same configured frame worker
and FFmpeg tools on PATH. Supply at least eight rounded seconds. The
optional short runs are independent 32-frame and 64-frame jobs.

```sh
PIXVQA_BIN="$PWD/build/cpu/pixvqa" python3 scripts/compare_simplevqa_sampling.py \
  --config "$PWD/config/learned_metrics.local.toml" --short clip24.mp4 clip60.mp4
```

The driver uses RGB24 with the player's default bicubic scaling, full
horizontal chroma interpolation and accurate rounding. It checks decoded
RGB hashes, prediction indices, means, minima, QCS and prefix stability.
Each JSON line contains the two prediction series and the fixed-minus-native
score difference. For a file-adapter comparison use the same decoded
inputs and cadence. Different regression batch sizes, particularly a
short final batch on CUDA, can give numerical differences even when the
spatial and motion data agree.

In a 1080p SDR check on CUDA, nine scenes provided 29 scene/rate
combinations at 24, 25, 30, 32, 50 and 60 fps, each encoded with x264
at CRF 16, 24, 26 and 35. Across the 116 ten-second encodes, the mean
absolute difference between schedules was 0.025 SimpleVQA points
(maximum 0.100). Comparing the first 32 or 64 frames with
the ten-second native score gave larger mean absolute differences of
0.285 and 0.163, respectively. All 116 short runs at each
length reproduced the corresponding fixed predictions exactly. These
figures describe sampling sensitivity on this material. The clips
had no human quality ratings.

## Checking video-compare reports

Report files belong to the player. A production worker needs no export
setting, filename, file handle or new protocol feature. In video-compare
set `--metrics-options export=both` to save schema version 1 CSV and JSON.
The player retains the comparison clock, original source keys, swap,
region and color information. It joins them to `SCORE` and `ERROR` by
job, metric, visual side and original frame index. Deferred scores retain
their input index even when delivered at `END`.

For an independent check, [validate_player_exports.py](../scripts/validate_player_exports.py)
can observe the worker's stdout in a local test run. It passes the binary
input pipe straight through to PixVQA. It saves only control replies in
a new, exclusively created log. The following example uses a POSIX shell
from the PixVQA checkout, a configured worker and absolute input paths.

```sh
verifier="$PWD/scripts/validate_player_exports.py"
export PIXVQA_REAL_BIN="$PWD/build/cpu/pixvqa"
out=$(mktemp -d)
export PIXVQA_REPLY_LOG="$out/replies.fipc"
cd "$out" || exit 1
video-compare --hdr --pixvqa "$verifier" --metrics vmaf,cvqa-hdr-nr \
  --metrics-options roi=full:cvqa-interval=0.25:export=both \
  /path/to/reference-hlg.mkv /path/to/encode-pq.mkv
python3 "$verifier" replies.fipc *.csv *.json
```

Press **Ctrl+M** on a filled buffer, wait for the filenames, then press
**Alt+M** and let playback advance. Quit after both reports finish. Use
a fresh log for each worker process, including a restart after a forced
cancellation. Use the actual worker directly for normal playback.

The check reads each file independently and matches complete exchanges
through `DONE`. It checks worker and model identity, sample values and
indices, raw predictions, errors, aggregate scores, minima and QCS.
It recomputes QCS from each exported trace. A reply log cannot establish
the original media timestamps on its own. The player tests verify them
with known frame clocks.

To also check the calibration and raw FP32 pooling, use the CVQA Python
environment with NumPy and PyTorch. The verifier checks the profile
digest against `LOADED` before using it.

```sh
python3 "$verifier" --cvqa-profile /path/to/NR_HDR_VQA.npy \
  replies.fipc *.csv *.json
```

## Checking the CVQA model

`make test-cpu` and CTest exercise model negotiation, partial failures,
checksum rejection, per-side crops, timeouts for idle eviction and
binary transport without PyTorch. The model path is optional in production.

Use a Python environment with the pinned dependencies for real validation.
Set `PIXVQA_BIN` to the worker you are testing. The following test also
requires an FFmpeg encoder supporting FFV1 and the pinned PixVQA learned
FFmpeg tools for file decoding. Omit `--file` for the worker-only checks.

```sh
export PIXVQA_BIN="$PWD/build/cpu/pixvqa"
python scripts/validate_frame_cvqa.py --repo /path/to/CompressedVQA-HDR --device cpu --file
python scripts/validate_frame_cvqa.py --repo /path/to/CompressedVQA-HDR --device cuda --file
```

Pass `--rgb48le frame.rgb --size 3840 2160` to check a single packed
full-range BT.2020 HLG picture. `--benchmark 40` measures warm pairs
through the pipes. The default generated test is deterministic. The test
collects the RGB8 presented to a recording backend, compares it to an
independent float64 PQ rendering, then uses the real worker. The file
check independently decodes lossless PQ samples, compares the normalized
tensors to upstream preprocessing, and measures raw and calibrated errors
against the file adapter with one sample per chunk.

For sequence validation run the following in the same environment.

```sh
python scripts/validate_sequence_cvqa.py --repo /path/to/CompressedVQA-HDR --device cuda --file
python scripts/validate_sequence_cvqa.py --repo /path/to/CompressedVQA-HDR --device cpu --file \
  --peak 600 --frames 50 --interval 0.25 --bounds 6 7
```

The [test](../scripts/validate_sequence_cvqa.py) compares HLG buffer,
HLG capture and independently rendered PQ capture. It verifies sample
IDs, raw and calibrated predictions, raw mean, pool, worst index and
estimated MOS. It checks QCS with a separate integral of the empirical
survival curve. With `--file` the adapter independently decodes a lossless
RGB8 PQ clip and selects midpoints. Use `--size 1920 1080` or
`--size 3840 2160` to compare MOS against the file adapter too. Other
heights test that the file adapter retains its original eligibility rules. Use `--rgb48le` for a packed HLG sequence with `--size W H`,
`--frames N` and `--fps NUM DEN`. Pass `--save-clips NEW_DIRECTORY` to
create lossless 16-bit HLG and PQ player inputs. The test deliberately
alters the right image in the middle third. Its purpose is numerical
agreement and attribution. Synthetic prediction differences do not
establish perceptual accuracy.

On Linux with the stack below, the 300-pair CUDA run at 30 fps, 1,000 nits
and bounds 0 to 10 returned 61.523704% left and 64.266734% right. The
50-pair CPU run with the second command returned 9.466514% and 29.517461%.
Both agreed with the single-example file adapter to within 0.0001
percentage points. A separate 127-pair 50 fps HLG excerpt resized to
384 × 216 at 4,000 nits gave nine samples and ten unused frames with
the 0.25-second setting. Check `file_error` for the measured differences.

### Local qualification

The local Linux x86-64 check used Python 3.13.5, PyTorch 2.11.0+cu128,
torchvision 0.26.0+cu128, OpenCV 4.10.0, open_clip 3.1.0 and timm 1.0.19.
The release installer has a separate [dependency lock](../python/requirements/learned-env.txt)
that still needs qualification. Each of five pictures was checked at
three peaks on CPU and one RTX 5080. These are CUDA frame estimates with
the pinned `76bff6d5` model. The bypass column deliberately treats HLG as
PQ to test sensitivity to a missing conversion.

| HLG picture | 600 nits | 1,000 nits | 4,000 nits | Bypass |
|---|---:|---:|---:|---:|
| Generated 512 × 288 pattern | 6.402352 | 6.402800 | 6.329455 | 6.407774 |
| video-compare luminance pattern, 960 × 540 | 7.357794 | 7.408392 | 7.564309 | 7.804123 |
| Haru, 3840 × 2160, 2 s | 10.131515 | 10.132418 | 10.131835 | 10.120290 |
| UHD Spain HEVC, 3840 × 2160, 87 s | 9.390031 | 9.385887 | 9.379664 | 9.391746 |
| UHD Spain HEVC, 3840 × 2160, player capture | 9.242928 | 9.233686 | 9.214432 | 9.178501 |

The player capture was a separate frame from a 10-bit limited-range
BT.2020 HLG clip. The one-sided **M** request contained 49,766,400 bytes
of full-range RGB48LE and zero bytes for the unselected side. The player
reported 9.23368603 at 1,000 nits. The independent PQ file check for
those same comparison pixels gave 9.233686028.

Across the 30 checks the maximum RGB8 code difference, tensor difference,
raw prediction difference and calibrated difference against the reference
on the same device were all zero. The largest absolute CPU/CUDA calibrated
difference was below 0.0000025. Identical, swapped, repeated and one-sided
requests agreed exactly within each device. These tests validate the
implementation on these inputs. Adding black lines decreased the estimate
for the natural scenes but increased it for both synthetic patterns.
These observations do not establish perceptual accuracy or qualify other
hardware.
