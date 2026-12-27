# Frame worker and FIPC/3.2

`pixvqa --frame-ipc-worker` keeps a single native worker alive for a local
client such as video-compare. It reads private stdin and writes only protocol
records to stdout. Diagnostics go to stderr. Run the program directly with
that sole argument. Native jobs require no Python or GPU. Selecting CVQA-HDR-NR can launch
an optional local Python process. Neither path needs a network listener
or a temporary video.

## Scope

Send aligned, full-range nonlinear RGB after filtering, range expansion and
per-input gain. Visual left is reference and visual right is test. All
paired metrics share a comparison region. Each learned estimate uses its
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

The six native metrics run on CPU, including in CUDA builds. Use `auto`
or `cpu` for native jobs. A standalone native job skips explicit accelerator
requests. In a mixed job native metrics use CPU and the learned backend
honors the device choice. The stream envelope carries native per-pair results
without pooling. CVQA supports single-frame jobs only. VMAF and QCS
require additional capabilities.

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

Select `cvqa-hdr-nr` with `nr-sides=left`, `right` or `both` in a frame job.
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
model for this worker. `PIXVQA_CVQAHDR_PYTHON` overrides the interpreter.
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
  estimate of subjective MOS. The B08 mapping is absent from frame results.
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
* The worker emits `READY` immediately. Require major 3 and minor 2 for
  model jobs. The worker accepts native 3.0 and 3.1 requests. Clients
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
   `frame` requires count 1. `stream`, `buffer` and `capture` accept a known
   count or 0 for unknown. The latter two identify the caller's source of
   samples. The worker never controls playback. Use `threads=0` for up to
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
   visual sides at request time. Only frame mode qualifies. Paired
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

## Building and checking

The normal `make cpu`, `make swdec`, `make cuda` and `make full` binaries
all expose this entry point. `make test-cpu` covers native CLI parity,
the shared bytes, partial results, stream timing, cancellation, malformed
input and device policy. To exercise another variant, run
`PIXVQA_BIN=build/swdec/pixvqa python3 tests/test_frame_ipc.py`.

A smaller CMake target uses the same protocol and scalar kernels. It builds
only the worker, without the POSIX file CLI or x86 SIMD. Install it under
a separate prefix to avoid overwriting a full PixVQA installation.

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

## Checking the model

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
