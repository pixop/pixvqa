# Frame worker and FIPC/3.1

`pixvqa --frame-ipc-worker` keeps a single native worker alive for a local
client such as video-compare. It reads private stdin and writes only protocol
records to stdout. Diagnostics go to stderr. Run the program directly with
that sole argument. No Python installation, GPU, network listener, temporary
video or separate model process is involved in this profile.

## Scope

Send aligned, full-range nonlinear RGB after filtering, range expansion and
per-input gain. Visual left is reference and visual right is test. Both
pictures share a comparison region. Send only the packed rows, excluding
pitch padding, letterboxing, overlays and display effects. Start a new job
if geometry, color, levels, reference order or rendition changes.

| IDs | RGB24 | RGB48LE |
|---|---|---|
| `psnr` | Even axes, at least 2 × 2 | At least 1 × 1 |
| `ssim`, `msssim` | Even axes, at least 22 × 22 | At least 11 × 11 |
| `pu21-psnr` | Unavailable | PQ or HLG, at least 1 × 1 |
| `pu21-ssim`, `pu21-msssim` | Unavailable | PQ or HLG, at least 11 × 11 |

All six run on CPU, including in CUDA builds. `auto` and `cpu` can select
them. Explicit device requests are honored or skipped. The stream envelope
carries per-pair results without pooling. QCS, learned adapters, single-side
payloads, VMAF and temporal scores require additional capabilities.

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

PU21 consumes these nits directly. For a future PQ consumer,
`HdrRgb48::pq` applies inverse ST 2084 to each component, clips to
0–10,000 nits and rounds to the nearest full-range 16-bit code. It returns
native PQ triplets unchanged. This helper does not qualify a learned model.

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
* The worker emits `READY` immediately. Require major 3 and minor 1 for
  this profile. Strict 3.0 and experimental FIPC/2 clients need an update.
  Never guess a wire layout from a product version. Flush complete records,
  read exact payload lengths and handle partial pipe operations. Drain or
  inherit stderr.
* [The RGB48 fixture](../tests/fixtures/fipc31.golden) specifies exact
  bytes for a swapped HLG/PQ crop. The [3.0 fixture](../tests/fixtures/fipc3.golden)
  retains the old greeting and SDR exchange for compatibility checks.
  `> ` denotes a client record, `< `
  a worker record and `# ` raw hex without an appended newline. Only the
  product version and build in `READY` vary. The bytes include NUL, LF,
  CR, Ctrl-Z and 0xff to detect accidental text-mode conversions.
  [The shared header](../include/pixvqa/fipc.hpp) defines the limits,
  grammar and integer validation. Update the copy and fixture in
  video-compare together when changing the protocol.

## Picture metadata

For minor 1, append the following fields to `BEGIN` for **both** wire
formats. The [shared picture types](../include/pixvqa/fipc_frame.hpp)
define serialization and compatibility. Numbers use the C locale.

| Fields | Values |
|---|---|
| `canvas` | `width:height` of the common comparison canvas |
| `roi` | `x:y:width:height` of the paired payload, entirely inside both active pictures. Its size must equal the declared payload dimensions. |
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

1. **Discovery** — `READY` carries `minor version build formats modes
   max-side max-bytes max-frames devices metrics models loaded qcs transfer
   alignment min-psnr min-ssim min-msssim max-pixels alignment48 min48-psnr
   min48-ssim min48-msssim`. The two model fields describe
   models available to this profile and the subset loaded in memory.
   Both are `none` here. Each minimum applies to both axes. RGB24 requires
   even axes. RGB48LE uses alignment 1 and shares each minimum across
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
   IDs in request order and the actual device. Send no pixels before it.
4. **Sample** — `FRAME id index pts duration left-pts right-pts left-key
   right-key left-bytes right-bytes` precedes two contiguous blocks, left
   then right, exactly `width × height × 3` bytes each for RGB24 or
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
