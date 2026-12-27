# Frame worker and FIPC/3.0

`pixvqa --frame-ipc-worker` keeps a single native worker alive for a local
client such as video-compare. It reads private stdin and writes only protocol
records to stdout. Diagnostics go to stderr. Run the program directly with
that sole argument. No Python installation, GPU, network listener, temporary
video or separate model process is involved in this profile.

## Scope

The worker accepts already aligned pairs of nonlinear SDR RGB24 pictures.
Visual left is reference and visual right is test. Send the actual comparison
region, without pitch padding, overlays or display transforms. Both pictures
must share its dimensions. Send a new job after a geometry, transfer,
reference or rendition change.

| ID | Input requirements | Result |
|---|---|---|
| `psnr` | Even dimensions at least 2 × 2 | dB from sample-weighted YUV MSE, peak 255. Perfect agreement gives `inf`. |
| `ssim` | Even dimensions at least 22 × 22 | Sample-weighted YUV SSIM |
| `msssim` | Even dimensions at least 22 × 22 | Sample-weighted YUV MS-SSIM |

The [converter](../src/frame_metrics.cpp) maps full-range RGB24 to 8-bit
limited-range BT.709 YUV420. It uses luma coefficients 0.2126, 0.7152 and
0.0722, codes 16–235 for Y and 16–240 for Cb/Cr. Each centered 2 × 2 chroma
cell averages the unquantized samples. Rounding is to nearest with ties away
from zero on the offsets from 16 and 128. Native file metrics on these planes
provide the comparison oracle. A score can differ from one computed on the
decoded file before scaling, color conversion or filtering.

All three IPC metrics run on CPU, including in CUDA builds. `auto` and `cpu`
can select them. A request for another device gets a skip reason. Only the
file CLI currently has VMAF models, learned adapters and QCS. The stream
envelope carries per-pair results. It does not pool samples. Single-side NR,
HDR inputs, model inference, temporal metrics and QCS will require additional
negotiated capabilities.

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
  Each side has axes in 1–8,192 and at most 26,542,080 bytes. Check the
  product in 64 bits before allocation. Each job has at most 1,000,000
  pairs. Transfer at most one pair before waiting for its acknowledgement.
* The worker emits `READY` immediately. Require major 3 and minor 0 for
  this profile. The FIPC/2 experiment needs an upgrade. Never guess a wire
  layout from a product version. Flush complete records, read exact payload
  lengths and handle partial pipe operations. Drain or inherit stderr.
* [The shared fixture](../tests/fixtures/fipc3.golden) specifies exact
  bytes for a swapped, cropped pair. `> ` denotes a client record, `< `
  a worker record and `# ` raw hex without an appended newline. Only the
  product version and build in `READY` vary. The bytes include NUL, LF,
  CR, Ctrl-Z and 0xff to detect accidental text-mode conversions.
  [The shared header](../include/pixvqa/fipc.hpp) defines the limits,
  grammar and integer validation. Update the copy and fixture in
  video-compare together when changing the protocol.

## Exchange

1. **Discovery** — `READY` carries `minor version build formats modes
   max-side max-bytes max-frames devices metrics models loaded qcs transfer
   alignment min-psnr min-ssim min-msssim`. The two model fields describe
   models available to this profile and the subset loaded in memory.
   Both are `none` here. The minimum applies to each axis and alignment is
   two pixels. The build identifier and the scoring device are independent.
2. **Planning** — `BEGIN` supplies `id mode count metrics device threads
   width height format left right left-trc right-trc reference timebase
   fps-num fps-den fps-confidence`. Use increasing nonzero uint64 job IDs.
   `frame` requires count 1. `stream`, `buffer` and `capture` accept a known
   count or 0 for unknown. The latter two identify the caller's source of
   samples. The worker never controls playback. Use `threads=0` for up to
   four logical CPUs or 1–256 explicitly. The current picture contract is
   `rgb24`, `sdr` on both sides, distinct source IDs and `reference=left`.
   Use `timebase=1:1000000`. Rate components are nonnegative signed 32-bit
   integers with a positive denominator. Positive rates use `exact` or
   `estimated` confidence. Use `0/1` and `unknown` for unspecified rate.
3. **Acceptance** — Each unavailable metric gets `SKIP id metric reason`.
   Reasons include `unsupported-metric`, `unsupported-device`,
   `requires-sdr-rgb24`, `requires-even-dimensions` and `requires-22x22`.
   If no metrics remain, expect `DONE` with `status=unavailable` and zero
   count and span. Otherwise `ACCEPT id metrics device` lists the remaining
   IDs in request order and the actual device. Send no pixels before it.
4. **Sample** — `FRAME id index pts duration left-pts right-pts left-key
   right-key left-bytes right-bytes` precedes two contiguous blocks, left
   then right, exactly `width × height × 3` bytes each. No delimiter follows
   the pixels. Keys are opaque source identities. Index starts at zero and
   increments by one. PTS values are signed microseconds or `unknown`.
   Reserve the minimum signed 64-bit value for missing timestamps. Known
   comparison PTS values must be nondecreasing. Duration is nonnegative
   microseconds within signed 64-bit range, with 0 for unknown.
5. **Results** — Expect one `SCORE id index metric value` or `ERROR id
   index metric reason` per accepted metric, then `ACK id index`. Scores
   use a decimal point and may use exponent notation. The sole special
   value is `inf` for PSNR. A scoring error preserves other results. The
   acknowledgement means this pair has been consumed and is the progress
   signal. Send another frame only after it arrives.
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

The tests use Python 3 and the standard library. The portable build checks
the installed executable and resource lookup from a different directory
with a Unicode prefix. The regular installer puts bundled models under
`PREFIX/share/pixvqa/model`. For file-mode VMAF, `--model PATH` overrides
automatic lookup. The current media directory is never a source of implicit
models or learned-adapter configuration.
