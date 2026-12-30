# Frame worker and FIPC/3.5

An application can send decoded frames to a local PixVQA process and read
scores over two binary pipes. The application handles decoding, frame
alignment and timestamps. PixVQA handles scoring, pooling and optional
models. You can reuse one worker for successive jobs.

## Try it with Python

Run the [standalone example](../examples/fipc_demo.py) from a checkout
after [building the worker](#building-and-checking). For an extracted
archive, see the [package instructions](FRAME_WORKER.md).

```sh
python3 examples/fipc_demo.py ./build/portable/pixvqa
```

The example generates two pairs of 64 × 64 RGB frames at 25 fps using
only the standard library. The first pair matches exactly. The second
test frame is slightly brighter. PSNR arrives after each pair. XPSNR
arrives after the last pair, followed by both summaries and their
quality consistency scores (QCS).

To use your own frames, call `measure(worker, pairs, width, height)`
with the executable path and a list of `(reference, test)` pairs. Each
frame is a byte string of packed BT.709 RGB24 pixels. For other inputs,
adapt the byte count, [picture metadata](#picture-metadata), frame rate
and timestamps. For HDR, send RGB48LE and the actual PQ or HLG transfer.

To measure just one input, pass `metrics=("cambi",), sides="left"`
and use `(image, b"")` pairs with a worker built with libvmaf. The
example uses full pictures for both paired and independent metrics.
It stops at the first rejection or scoring error.

## Client lifecycle

1. Launch `pixvqa --frame-ipc-worker` with binary stdin and stdout. Keep
   diagnostics on stderr. Require `FIPC/3 READY minor=5`. The PixVQA
   product version is independent of the protocol.
2. Send `FIPC/3 DESCRIBE` once. Read the catalog through `ENDINFO`. You can
   preload selected models before the first job.
3. Send `BEGIN` and read the plan through `ACCEPT`. A job with no usable
   metrics ends immediately with `DONE`.
4. Send one `FRAME` and its requested pixels. Collect results through
   `ACK`. Repeat for every timestamp, including those without pixels.
5. Send `END` and collect the remaining results through `DONE`. Match
   scores by job, metric, side and original frame index.
6. Reuse the process with a larger job ID or send `QUIT` and wait for exit.

The [complete exchange](../tests/fixtures/fipc35.golden) runs in both
the worker and client tests. `>` marks client records, `<` worker records
and `#` hexadecimal payloads. These markers never go on the wire.

## Wire rules

* Use ASCII `FIPC/3`, an uppercase opcode and zero or more `key=value`
  fields separated by one space, followed by LF. Field order is immaterial.
  No CR, quoting, escaping, empty fields or extra whitespace. Reject
  missing, duplicate and unexpected fields.
* Keys and identifiers use lowercase ASCII letters, digits and hyphens.
  Identifiers are 1–64 characters. Values may use ASCII letters, digits
  and `-_.+:,`. Numbers use a decimal point and may use exponents.
  Unsigned integers use decimal digits only.
* A line is at most 4,096 bytes before LF. A list has 1–32 distinct
  comma-separated identifiers. Each side can carry up to 8,847,360
  pixels, with each axis at most 8,192. Use 64-bit arithmetic to check
  the byte count. Each job has at most 1,000,000 pairs.
* Flush complete records and handle partial reads and writes. Keep one
  pair in flight. Drain or inherit stderr. Set deadlines for startup,
  loading, transfers and scoring in production clients.

C++14 clients can use [wire primitives](../include/pixvqa/fipc.hpp),
[picture types](../include/pixvqa/fipc_frame.hpp) and the
[catalog reader](../include/pixvqa/fipc_catalog.hpp). All three headers
use only the standard library. The wire version is exactly FIPC/3.5.

## Discovery

`READY` carries `minor version build formats modes max-side max-bytes
max-frames max-pixels`. Enforce the advertised limits even when they are
lower than the protocol maxima. `build` identifies the executable.
Device selection happens per model.

While idle, `DESCRIBE` returns the following records without loading
weights or starting Python. Cache them for the lifetime of that process.

| Record | Fields | Meaning |
|---|---|---|
| `METRIC` | `name label brief unit decimals kind pooling delivery model flags lower upper min max` | Select by name. Use label or brief for display, `unit=none` for a unitless score, and decimals for display precision. Preserve kind and pooling as worker-defined identifiers. |
| `PRESET` | `name sdr hdr help` | Expand the ordered SDR or HDR list locally. Use HDR if either input is HDR. |
| `OPTION` | `name metric type default choices help` | A setting for one named metric. `positive` accepts a finite number above zero and uses `choices=none`. `choice` accepts one item in a comma-separated list. |
| `ENDINFO` | None | End of this catalog. |

A catalog has 1–32 metrics, up to 16 presets and up to 64 options.
Each referenced metric must have appeared already. Metric and preset
names share a namespace. Decode underscores as spaces in `help` and
`hint`. Pass selected option values as `opt-<name>=<value>` on `BEGIN`.
Omit settings to use their declared defaults.

`delivery` specifies when to read the score. `live` arrives before the
acknowledgement of each complete interval, `deferred` after `END`, and
`pooled` provides only a sequence summary. `min` and `max` bound finite
scores inclusively. `none` leaves that end unbounded. `lower` and `upper`
are default [QCS](QCS.md) bounds, both `none` when QCS is inapplicable.

| Flags | Meaning |
|---|---|
| `sdr`, `hdr` | Supported input families. The job plan decides eligibility for the actual pictures. |
| `side` | One independent result per requested side. Other metrics compare the pair. |
| `sequence` | Requires a buffer or capture. Omit from frame presets. |
| `estimate`, `featured` | Label single-frame estimates and highlight selected results in compact views. |
| `perfect`, `lower` | A perfect score can be `inf`. For lower-is-better metrics the worst sample is the maximum. |
| `raw`, `clamp`, `mos` | Expect a raw value, clamp state or estimated MOS as described below. |
| `complete` | A successful pool requires every scheduled sample. |
| `unavailable`, `unconfigured` | The build lacks a dependency or a model setup is missing. A configured model still needs runtime validation. |

### Models

`model=none` needs no model record. `native` runs on CPU.
`cpu` and `device` allow an optional `PRELOAD id=0 metric=... device=...
threads=... nr-sides=...` before the first job. Use `cpu` for CPU-only
models and the selected device otherwise. Expect one `MODEL` or a
`SKIP id metric reason`. A preload failure leaves other metrics usable.

A `MODEL` always carries `id metric device`. A preloadable model adds
`warm fallback revision rss allocated reserved`. Warm is `yes` or `no`.
Fallback is a reason or `none`. Revision is a 40-digit lowercase hex ID.
The three memory counters are bytes. Some scores and summaries update
all three together. Keep the highest observed values for the job.

Additional properties are typed by their key prefix. `text-` carries a
token, `uint-` an unsigned integer, `real-` a finite number, `bool-`
`yes` or `no` and `hash-` a 64-digit lowercase SHA-256 digest. Strip
the prefix to get the property name. Preserve unfamiliar properties.
Names must be unique after stripping the prefix. PixVQA validates
the model, its assets and metric-specific constraints.

## Starting a job

`BEGIN` always includes the following fields and the picture metadata.

| Fields | Values |
|---|---|
| `id` | Increasing, nonzero unsigned 64-bit job ID |
| `mode count` | `frame` requires 1. An unpooled `stream` accepts a count or 0 if unknown. A `buffer` has a known positive count. A `capture` starts with 0. |
| `metrics` | Ordered list of individual metric names. Expand presets and remove duplicates first. |
| `device threads` | `auto`, `cpu`, `cuda`, `gpu` or `mps`. Threads are 1–256, or 0 for automatic. |
| `left right reference` | Distinct opaque source IDs and `reference=left` |
| `timebase` | `1:1000000` |
| `fps-num fps-den fps-confidence` | Positive rational rate with `exact` or `estimated` confidence, or `0`, `1`, `unknown`. Each component fits a signed 32-bit integer. |
| `width height format` | Paired crop dimensions and `rgb24` or `rgb48le`. Use zero dimensions and an empty ROI if there is no overlap. |
| `nr-sides` | `left`, `right` or `both` if any selected metric is independent, otherwise `none` |

Only `buffer` and `capture` add these five fields.

* `qcs=on|off` and `ranges=none` or a comma-separated list of
  `metric:lower:upper` overrides. Each override requires enabled QCS, a
  selected metric with QCS support and finite increasing bounds.
* `tick-us` gives the comparison clock resolution in microseconds, 1–1,000,000.
* `left-height` and `right-height` give each source height before fitting
  or cropping, 1–2,147,483,647.

## Picture metadata

Send aligned full-range nonlinear RGB after filtering, range expansion
and per-input gain. Exclude canvas padding, overlays and display effects.
Start a new job when geometry, levels, color, order or rendition changes.
Both inputs need metadata even for a single-sided measurement.

| Fields | Values |
|---|---|
| `canvas` | `width:height` of the common comparison canvas |
| `roi` | `x:y:width:height` of the paired crop, inside both active pictures. Its size must match the declared paired dimensions. |
| `left-active`, `right-active` | Independent valid content rectangles in canvas coordinates |
| `left-nr`, `right-nr` | Independent no-reference rectangles inside the active pictures. `0:0:0:0` means no selected pixels. |
| `left-trc`, `right-trc` | Transfer of each submitted picture |
| `left-color`, `right-color` | `primaries:source-matrix:source-range:source-depth:rgb-range:rgb-depth`. Source range is `full` or `limited` and depth is 1–32. RGB must be `full:8` for `rgb24` or `full:16` for `rgb48le`. |
| `left-levels`, `right-levels` | `applied-gain:sdr-white:hlg-peak:resolved-gamma`. Positive finite gain, white and peak in 1–10,000 cd/m², gamma above 0 and at most 10. Preserve binary floating-point settings by sending sufficient decimal digits. |

Use `left-trc` and `right-trc` to specify the actual transfer on each
side. PQ (`pq`) and HLG (`hlg`) require `bt2020` primaries and `bt2020nc`
or `rgb` matrix. The `sdr` capability covers `bt709`, `srgb`, `smpte170m`,
`gamma22` and `gamma28` transfers, with `bt709`, `bt470bg` or `smpte170m`
primaries and one of these matrices or `rgb`. Unsupported interpretations
receive a reason before transfer. Invalid numbers or impossible geometry
are framing errors.

## Negotiation and pixels

Before accepting a job the worker sends one `PLAN` or `SKIP` per requested
metric and side, plus one `MODEL` per accepted metric that uses a model.
A paired metric uses `side=pair`. A metric marked `side` uses `left`,
`right` or both separately. The order of records can differ from the
request. Never send pixels until `ACCEPT`.

* `SKIP id metric side reason hint retry` excludes this result. Retain the
  reason for reports. Show a short hint when present. `retry=full` means
  the full picture might work. Otherwise `retry=none`.
* `PLAN id metric side input effective experimental sampling step offset
  minimum window` describes an accepted result. `input` names the scoring
  domain, `effective` the transfer or display domain and `experimental`
  is `yes` or `no`. Preserve `sampling` as an identifier. `step` is the
  positive number of pairs per interval. `offset` is the zero-based
  position inside it. `minimum` counts complete intervals required for
  the pool. `window` gives the motion input length in frames, or zero.
  Both sides of a metric share a schedule.
* `ACCEPT id next` begins the transfer. If every result was skipped the
  worker sends `DONE` with `status=unavailable count=0 span-us=0` instead.

`next=none|left|right|both` on `ACCEPT` and each `ACK` tells you which
**independent** crops to include on the next pair. Compute each payload
from the original source rectangles.

1. If any paired metric was accepted, start with `roi` on both sides.
   Otherwise start with empty rectangles.
2. On each side named by `next` take the smallest enclosing rectangle of
   that side's current rectangle and its `-nr` crop. Check that the crop
   was requested and accepted, lies inside the active picture and fits
   the advertised limits.
3. Send a `FRAME` header and packed left then right RGB rows without
   padding or delimiters. A pixel occupies three bytes in RGB24 and six
   in RGB48LE. An empty side occupies zero bytes.

For example, a paired job with `next=none` still sends both paired crops.
A no-reference job with `next=none` sends the timestamp record alone.
For one input, specify `nr-sides=left` and use zero bytes on the right.
Supply metadata for both inputs.

`FRAME id index pts duration left-pts right-pts left-key right-key
left-bytes right-bytes` carries the exact lengths. Start `index` at 0
and increment by one. Keys are opaque frame identifiers. PTS values
are signed 64-bit microseconds or `unknown`. Reserve the lowest signed
value for missing timestamps. Known comparison timestamps must be
nondecreasing. Duration is nonnegative, with 0 for unknown.

## Results

`SCORE id index metric side value` reports a finite number, or `inf`
for a perfect match when allowed. The `raw` flag adds a finite `raw`.
The `clamp` flag adds `clamp=none|left|right|both`. A failed sample uses
`ERROR id index metric side reason`. `ACK id index next` acknowledges the
current pair and requests the next input. Its index can differ from the
sample index.

When the last pair is acknowledged send `END id count` with the positive
processed count. It must match any declared count. Collect delayed results
and summaries through `DONE`. Do not rely on metric order.

For `N` pairs, each live or deferred trace contains `floor(N / step)`
records. Entry `i` has `index=i*step+offset`. Live results arrive on
completion of the corresponding interval. A failed deferred trace has
errors for every scheduled sample. A pooled-only metric has no trace.
The resolved plan is sufficient to check these counts. Always follow
`next` for sending pixels, including incomplete intervals in captures.

### Sequence summaries

Buffer and capture jobs return one `SUMMARY` per accepted metric and
side, after its last scheduled sample. Frame and stream jobs omit it.

| Fields | Meaning |
|---|---|
| `id metric side` | Identity from `PLAN` |
| `samples excluded` | Counts of successful and failed samples. Both are zero for pooled-only metrics. |
| `value raw reason` | Worker pool and optional raw pool, or `none`. A successful pool has `reason=none`. A failed pool can retain earlier live samples. |
| `minimum worst-index` | Minimum and index of the first worst sample. For lower-is-better metrics this index points to the maximum. Use `none` for both without valid samples. |
| `qcs qcs-reason lower upper` | Consistency percentage, reason and bounds. If unsupported, use `none not-applicable none none`. If disabled, retain the bounds and use `qcs=none qcs-reason=disabled`. |

A summary with the `mos` capability also includes the five
[estimated MOS fields](#optional-cvqa-estimated-mos). Use the reported
pool. Clients need no knowledge of the backend's reduction algorithm.

Each [sequence accumulator](../src/frame_sequence.hpp) uses the same
[QCS calculation](QCS.md) as the file CLI and requires two valid values.
Samples must be uniformly spaced. Check PTS against the origin and
rational cadence within the source tick plus microsecond rounding, and
check each duration. Missing or irregular timing suppresses QCS and
cadence-dependent pools. Valid independent measurements remain available.
PSNR pools normalized mean squared errors with perfect matches contributing
zero error. Similarities use the arithmetic mean.

### Completion and cancellation

`DONE id count span-us status` closes the job. The span runs from the
first comparison timestamp through the end of the last pair, or is
`unknown` if required timing is absent. `status=ok` indicates success.
Any skip, error or failed pool during a processed job gives `partial`.
Unavailable QCS alone does not affect the status.

At a frame boundary after acceptance or an acknowledgement a client may
send `CANCEL id` instead of a frame or `END`. Expect `DONE` with the
consumed count and `status=cancelled`. The worker clears the job history
and can keep models warm. After sending `END` drain the reply through
`DONE` before reuse. Never inject a command into an unfinished pixel
block. Terminate and reap a stalled worker before retrying. `QUIT`
while idle has no response. It and clean idle EOF exit with status 0.

Malformed framing, EOF inside a job, inconsistent lengths, invalid order
or an incorrect ID are fatal. The worker writes a diagnostic to stderr
and exits with status 2. Discard incomplete results and invalidate the
session after any protocol failure.

## Metric behavior

### CVQA-HDR-NR sequences

`opt-cvqa-interval` sets the desired spacing in seconds, default 1.
The worker rounds fps to the nearest integer with ties to even, then
rounds the product with the interval to the nearest frame, ties up, with
a minimum of one. Use the resulting `PLAN` to read midpoint indices.
The worker requests only relevant pictures via `next`. A known buffer
needs two complete intervals before model loading.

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

### Optional CVQA estimated MOS

Each accepted CVQA side uses the source height from `BEGIN` for a 1–5
estimate on pooled CVQA results. Single frames have no MOS.

A `MODEL` may carry `text-mos-note-left` or `text-mos-note-right`, for
example `720p,_provisional`. Show the note only alongside a successful
estimate for that side. Decode underscores as spaces.

After verifying the model pins, PixVQA maps the calibrated sequence score once.
The effective route is SDR or PQ. Rendered HLG uses PQ. A valid pool
retains its original `raw`, `value`, sample trace and QCS. Each negotiated
CVQA `SUMMARY` adds these fields, even if QCS is off.

| Field | Meaning |
| --- | --- |
| `estimated-mos` | Finite estimated MOS in [1, 5], or `none` |
| `mos-height` | Requested height for this side |
| `mos-method` | `anchor` for 1080 or 2160, `interpolated` between them, `extrapolated` outside, or `none` |
| `mos-version` | Mapping identifier, including the resolution policy for extended heights, or `none` |
| `mos-reason` | `none`, the failed pool's reason, or `calibration-unavailable` for a usable score without an estimate |

The two anchor heights use the existing file calibration exactly.
Other heights use a bounded, experimental extension. The method describes
height alone. A clip with a short sample window, a visible crop, scaling,
or rendered HLG can differ from a file assessment. The estimate does
not represent a viewer study of the submitted clip. SimpleVQA keeps its
own native scale. Compare the models on matched inputs and intervals.

### CAMBI

Use `nr-sides` and independent crops in any mode. CAMBI needs no clock.
Each accepted region must be at least 216 × 216. Odd dimensions are valid.

The worker scores limited-range luma on CPU with the pinned libvmaf
extractor. BT.709 SDR uses BT.1886 at 8 bits for RGB24 or 10 for RGB48LE.
HDR uses 10-bit PQ with BT.2020 coefficients. Native PQ passes through.
HLG uses the side's peak and system gamma to render RGB to PQ before
forming luma. This conversion belongs to the worker. The [file CLI](CLI_USAGE.md#no-reference-cambi)
still requires SDR or PQ input.

The effective EOTF is `pq` or `bt1886`. The sequence summary reports
the arithmetic mean and numerical minimum. More banding gives a higher
score, so `worst-index` identifies the first maximum. CAMBI has no QCS.

### VMAF

The file CLI and frame worker share [automatic selection](../src/vmaf_auto.hpp).
The worker requires a positive rational rate and exact **scoring** geometry.
Defaults are 3H at 1920×1080 and 1.5H at 3840×2160.
Use `opt-vmaf-distance=auto|1.5h|3h|5h` to select a viewing distance.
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

For HDR, each HLG side uses the [display transform](#display-light-scores-and-hlg-validation).
PU21 consumes the original nits. VMAF encodes those nits as PQ16,
passes native PQ through unchanged and applies BT.2020 NCL coefficients.
Average unrounded chroma over each 2×2 cell before quantization. Luma
uses codes 64–940 and chroma uses 64–960. BT.2020 constant luminance,
conflicting tags and SDR/HDR pairs are ineligible. File-mode VMAF still
requires an SDR or PQ input and does not render HLG.

Each job owns a fresh `VmafMeter`. Push in chronological order and flush
once. The sequence score is the libvmaf mean. The one-pair flush for
`mode=frame` is a single-frame estimate. Motion features can change in
a longer window. The default sequence QCS range is 70 to 100.

### ColorVideoVDP

The [Python adapter](../python/pixvqa_cvvdp/frame_ipc.py)
loads the pinned ColorVideoVDP package in the configured `[cvvdp].python`
or `[learned].python` interpreter. It checks the package version and VCS
revision or the installer's `COLORVIDEOVDP_COMMIT` stamp. It accepts CPU,
CUDA, auto and explicit experimental MPS selection. `MODEL` reports the
resolved display and whether either input was rendered to PQ.

The default `opt-cvvdp-display=auto` uses the two comparison pictures.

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

### HDR-ChipQA

The `MODEL` record includes scaler and SVR digests. Each side
returns a single regression in `SUMMARY`, without a trace, minimum
or QCS. Use `PRELOAD id=0 metric=hdr-chipqa device=cpu threads=0
nr-sides=both` to warm both sides and compile the temporal kernel.

The [adapter](../python/pixvqa_hdr_chipqa/frame_ipc.py) keeps a CPU extractor
and an isolated regression process for each selected side. The default idle
timeout is 300 seconds. Every job starts with empty frame history, including
after a cancellation. `warm=yes` means all accepted sides were warm.

The two sides share a CPU budget of up to eight logical processors by
default. `threads=1` runs them serially. Each extractor uses at most eight
threads for independent whole-plane features. It assembles the features in
model order and processes five-frame windows in time order. An incomplete
tail contributes only to the spatial mean.

The packaged installer verifies a source export and configures both
interpreters. For manual setup, use a pinned checkout and both
`[hdr-chipqa]` interpreters from the [sample configuration](../config/learned_metrics.example.toml).
The worker verifies the bundled scaler and SVR and sends only the 612 features
to the scikit-learn interpreter. The extractor needs at least
five regularly spaced pictures and even dimensions of at least 52 × 52.
It receives limited BT.709 or BT.2020 4:2:0 at 8 bits for RGB24 and 10
bits for RGB48LE. HLG retains the source transfer and is experimental.
Raw regression scores can fall outside 0–100.

### XPSNR

Use one `XpsnrMeter` per contiguous, fixed-rate job with reference on
the left. The integer rate uses truncation. Rates below 1 fps are
ineligible. Temporal order changes from one to two at 32 integer fps.
RGB24 reuses the 8-bit 4:2:0 sample conversion. RGB48LE keeps co-sited
4:4:4 in the original nonlinear domain and quantizes to limited 10-bit
YUV for the backend's signed history. The sequence score uses the
meter's pooled distortion. Per-pair averages feed QCS at 30 to 50 dB.

### SimpleVQA

The [packaged installer](FRAME_WORKER.md#use-with-video-compare) configures
SimpleVQA. For a manual installation, add a `[simplevqa]` section to the
worker configuration.

```toml
[simplevqa]
python = "/opt/pixvqa/venv/bin/python"
repository = "/opt/models/SimpleVQA"
checkpoint = "/opt/models/SimpleVQA/ckpts/UGC_BVQA_model.pth"
```

`PIXVQA_SIMPLEVQA_PYTHON` overrides that interpreter. The adapter verifies
the [pinned sources and weights](../python/pixvqa_simplevqa/__init__.py),
including `SLOWFAST_8x8_R50.pyth` beside the checkpoint or, if absent,
under the selected interpreter's `torch.hub.get_dir()/checkpoints`.
No download takes place during inference.
Use `cpu`, `cuda`, `auto` or explicit experimental `mps`.

The [stream adapter](../python/pixvqa_simplevqa/stream.py) consumes
prepared SDR RGB8 directly. A prediction combines the 448×448 spatial
input at a window start with a 32-picture SlowFast motion window.

The default `opt-simplevqa-step=32` returns predictions for complete
32-frame intervals. Individual predictions are available even with QCS off.

| Request | Window schedule |
|---|---|
| `opt-simplevqa-step=32` | Frames 0–31, 32–63 and so on. Requires at least 32 pairs. Discard incomplete tails. Frame count alone determines eligibility. |
| `opt-simplevqa-step=native` | One start per rounded-fps interval, with the original eight complete intervals required. Windows overlap below 32 fps. Above 32 fps the gap before the next start goes unused. The last window consumes any available tail, then repeats the last real picture if necessary. |

The resolved step in `PLAN` is in frames. After `END` each accepted
side sends one `SCORE` per complete interval followed by a `SUMMARY`
with `rss allocated reserved`. The index is the zero-based window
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

## Input conversion

### Sample-domain scores

The [converter](../src/frame_metrics.cpp) reconstructs limited-range Y′CbCr
from **converted comparison pixels**. Source matrix, range and depth describe
the input before the client converted it to RGB. The worker does not apply them again.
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
nominal peak. Use the submitted system gamma. When comparing
with the file CLI, pass the same gamma explicitly if your client uses a
different curve outside 400–2,000 nits. Display exposure, SDR white and
already-applied input gain do not enter this transform.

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
Use `mode=frame` for one estimate or [a sequence](#sequence-summaries)
for pooled results. Only learned metrics need Python.

### Setup

Use the [learned-metric installation](LEARNED_METRICS.md) or an existing
environment with matching dependencies and the [pinned NR assets](../python/pixvqa_cvqahdr/__init__.py).
The packaged worker verifies a limited source export by SHA-256. For
manual setup, keep the pinned Git checkout with the NR code unchanged.
The worker checks the upstream revision, checkpoint and four-parameter
calibration profile before importing the model. It loads the weights
strictly with `weights_only=True` and never downloads assets during scoring.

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
  fallback, and `cuda` or `gpu` require CUDA. Select experimental MPS
  explicitly with `mps`. A CUDA build of the native
  executable is unnecessary. The same interpreter can run in a CPU-only
  environment with CPU PyTorch.
* A persistent model is reused across jobs. A private pipe deadline bounds
  model initialization to 90 seconds and an inference exchange to 45 seconds
  per side. After 300 seconds idle the worker releases the backend.
  `PIXVQA_FRAME_IDLE_SECONDS` accepts 1–86,400, or 0 to disable eviction.
  A hung, failed or unavailable model leaves native scoring available.
  A successful model load is a process-local check, independent of hardware
  qualification for a release.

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

The [portable CPU packages](PORTABLE_CPU.md) include the full file CLI,
FFmpeg, VMAF and CAMBI on Linux, macOS and Windows.
See [build instructions](INSTALL.md#build-the-portable-cpu-package).
To include VMAF and CAMBI in a worker-only build,
run `bash scripts/build_libvmaf.sh` first. It also builds zimg. On macOS,
put Homebrew libtool's `libexec/gnubin` on PATH. On Windows, use an MSYS2
UCRT64 shell with GCC and configure CMake with `-G Ninja`.
Add `-DPIXVQA_VMAF=ON` to the configure command above and, for external dependencies,
`-DLIBVMAF_PREFIX=/path/to/libvmaf-74f930d` and
`-DZIMG_PREFIX=/path/to/zimg-3.0.6`. The two static archives and their
PixVQA stamps must be present. The worker install includes the model
files under `share/pixvqa/model`. Run the VMAF tests from a build
configured under `build/<name>` in the checkout so the uninstalled
worker can locate the source models. Once installed, the worker finds
them relative to its executable.
The minimal CMake build without `-DPIXVQA_VMAF=ON` retains XPSNR and
marks VMAF and CAMBI as `unavailable` in the catalog.

### Packaging a standalone worker

Pass `-DPIXVQA_WORKER_VERSION="$(bash scripts/version.sh)"` when configuring
a release build from Git. On a host without Bash, pass the matching version
string directly. After CTest passes, run the following command.

```sh
cmake --build build/portable --config Release --target package
```

The build directory contains a tarball (ZIP on Windows) and a SHA-256
checksum. Verify the checksum, extract into a new directory and follow the
[worker instructions](FRAME_WORKER.md). Each package includes the
[Python example](../examples/fipc_demo.py) and model adapters. Use the
[packaged launcher](FRAME_WORKER.md#use-with-video-compare) for optional
models. A `no-vmaf` package can run the native metrics other than VMAF and CAMBI.

### Reference checks

See [frame worker validation](dev/FRAME_WORKER_VALIDATION.md) for independent
metric comparisons, CVQA test results and checks of client exports.
