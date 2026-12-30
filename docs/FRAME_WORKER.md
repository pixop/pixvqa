# PixVQA frame worker

Run `pixvqa --frame-ipc-worker` to score decoded RGB frames from your
application over private pipes. The same executable scores video files.

## Quick start

From a Linux x86-64 checkout with a C++17 compiler, Make and Python 3, run

```sh
make cpu
python3 examples/fipc_demo.py ./build/cpu/pixvqa
```

The example uses only the Python standard library. It generates two frame
pairs in memory and prints PSNR, XPSNR and quality consistency scores (QCS).
The first pair is identical, so both frame scores are `inf`.

## Connect an application

Start `pixvqa --frame-ipc-worker` with binary stdin and stdout.
Check `READY` for `minor=5`, formats and limits. Send `FIPC/3 DESCRIBE`
and read through `ENDINFO` to list metrics, presets and their options.
Keep stderr separate for diagnostics. See the [FIPC/3.5 protocol](FRAME_IPC.md).

Native metrics run on CPU without Python. For VMAF and CAMBI, build
with the [pinned libraries](FRAME_IPC.md#building-and-checking).

## Optional models

Follow the [learned metrics guide](LEARNED_METRICS.md) to install the
Python environments and model assets. Relative paths in
`config/learned_metrics.local.toml` resolve from the configuration file.

By default, CVQA-HDR-NR, SimpleVQA and ColorVideoVDP try CUDA then CPU.
On Apple Silicon, select experimental MPS with `device=mps`. HDR-ChipQA
runs on CPU.

To use another configuration, set `PIXVQA_LEARNED_CONFIG` to its absolute
path before starting the worker. Set it to `none` to disable learned metrics.
