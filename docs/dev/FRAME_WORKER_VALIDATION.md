# Frame worker validation

See [building and checking](../FRAME_IPC.md#building-and-checking) for setup.

## Sequence checks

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
.venv/bin/python scripts/validate_sequence_simplevqa.py --device cpu --fps 24 \
  --repo /opt/models/SimpleVQA --checkpoint /opt/models/SimpleVQA/ckpts/UGC_BVQA_model.pth \
  --config "$PWD/config/learned_metrics.local.toml"
```

On Apple Silicon, pass `--device mps` to the CVQA, SimpleVQA or
ColorVideoVDP checks. These require the worker to report MPS without
fallback. The CVQA `--file` checks and SimpleVQA file comparison use
CPU references for MPS.
Leave `PYTORCH_ENABLE_MPS_FALLBACK` unset or set it to `0`.

Use the ColorVideoVDP interpreter for `validate_sequence_perceptual.py`.
It checks streamed JOD, trace and QCS against a whole-clip prediction
on the same device with an absolute tolerance of 0.0001. MPS also runs
an independent CPU comparison. For PQ display only, including HLG rendered
to PQ, FP32 decoding on Apple M3 showed differences up to 0.00160 per
frame, 0.000434 pooled and 0.00247 QCS points. The CPU comparison allows
0.002, 0.0005 and 0.003 respectively. Other displays retain 0.0001.
The fixtures cover HLG, PQ, both mixed orders, custom HLG levels and SDR.
`--chipqa` adds file extractor and SVR checks on all three transfers.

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

The driver uses RGB24 with bicubic scaling, full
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
# Apple Silicon, generated frames only
python scripts/validate_frame_cvqa.py --repo /path/to/CompressedVQA-HDR --device mps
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

The [test](../../scripts/validate_sequence_cvqa.py) compares HLG buffer,
HLG capture and independently rendered PQ capture. It verifies sample
IDs, raw and calibrated predictions, raw mean, pool, worst index and
estimated MOS. It checks QCS with a separate integral of the empirical
survival curve. With `--file` the adapter independently decodes a lossless
RGB8 PQ clip and selects midpoints. Use `--size 1920 1080` or
`--size 3840 2160` to compare MOS against the file adapter too. Other
heights test that the file adapter retains its original eligibility rules. Use `--rgb48le` for a packed HLG sequence with `--size W H`,
`--frames N` and `--fps NUM DEN`. Pass `--save-clips NEW_DIRECTORY` to
create lossless 16-bit HLG and PQ inputs. The test deliberately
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
The [installer dependencies](../../python/requirements/learned-env.txt) differ
from this test environment. Each of five pictures was checked at
three peaks on CPU and one RTX 5080. These are CUDA frame estimates with
the pinned `76bff6d5` model. The bypass column deliberately treats HLG as
PQ to test sensitivity to a missing conversion.

| HLG picture | 600 nits | 1,000 nits | 4,000 nits | Bypass |
|---|---:|---:|---:|---:|
| Generated 512 × 288 pattern | 6.402352 | 6.402800 | 6.329455 | 6.407774 |
| Luminance pattern, 960 × 540 | 7.357794 | 7.408392 | 7.564309 | 7.804123 |
| 4K source 1 | 10.131515 | 10.132418 | 10.131835 | 10.120290 |
| 4K source 2, frame A | 9.390031 | 9.385887 | 9.379664 | 9.391746 |
| 4K source 2, frame B | 9.242928 | 9.233686 | 9.214432 | 9.178501 |

For frame B the client converted limited-range 10-bit BT.2020 HLG to
3840 × 2160 full-range RGB48LE. It sent 49,766,400 bytes on one side
and zero on the other. The worker reported 9.23368603 at 1,000 nits.
An independent PQ file check on the same pixels gave 9.233686028.

Across the 30 checks the maximum RGB8 code difference, tensor difference,
raw prediction difference and calibrated difference against the reference
on the same device were all zero. The largest absolute CPU/CUDA calibrated
difference was below 0.0000025. Identical, swapped, repeated and one-sided
requests agreed exactly within each device. These tests validate the
implementation on these inputs. Adding black lines decreased the estimate
for the natural scenes but increased it for both synthetic patterns.
These observations do not establish perceptual accuracy or qualify other
hardware.

## Checking client exports

The [export verifier](../../scripts/validate_player_exports.py) compares
video-compare CSV and JSON reports with FIPC control replies. See the
[integration tests](https://github.com/pixop/video-compare/blob/578a1c3a9a2b66819b5648b76596ab30bff8fc3b/docs/PIXVQA_IPC.md) for the client commands.

On POSIX, set `PIXVQA_REAL_BIN` to the absolute worker path and
`PIXVQA_REPLY_LOG` to a new file for each worker process. Select the
verifier as the worker for the test. It forwards the input pipe directly
and logs only the replies. After the run, check the reports from the
PixVQA checkout.

```sh
python3 scripts/validate_player_exports.py /path/to/replies.fipc /path/to/reports/*.csv /path/to/reports/*.json
```

The verifier matches worker and model identity, indices, predictions,
errors, pooling and QCS through `DONE`. Check source timestamps against
the client clock separately. For CVQA calibration and FP32 pooling,
add `--cvqa-profile /path/to/NR_HDR_VQA.npy` and run in the CVQA
environment. The verifier checks the profile digest against `LOADED`.
