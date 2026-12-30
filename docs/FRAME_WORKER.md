# PixVQA frame worker

Use this worker to score decoded RGB frames from your application. It runs
locally over private pipes. For video files, use the full PixVQA CLI.

## Quick start

Extract the archive and keep `bin` and `share` together. From the extracted
directory, run the following commands.

```sh
./bin/pixvqa --version
python3 examples/fipc_demo.py ./bin/pixvqa
```

On Windows, use `py examples/fipc_demo.py .\bin\pixvqa.exe`. The example
uses only the Python standard library. It generates two frame pairs in
memory and prints PSNR, XPSNR and quality consistency scores (QCS).
The first pair is identical, so both frame scores are `inf`.

## Connect an application

Start `bin/pixvqa --frame-ipc-worker` with binary stdin and stdout.
Check `READY` for `minor=5`, formats and limits. Send `FIPC/3 DESCRIBE`
and read through `ENDINFO` to list metrics, presets and their options.
Keep stderr separate for diagnostics. See `docs/FRAME_IPC.md` in the
matching PixVQA checkout for the FIPC/3.5 protocol.

GitHub releases include all native CPU metrics, including VMAF for SDR
and HDR, and CAMBI. They run without Python. Local builds marked
`no-vmaf` omit VMAF and CAMBI.

## Optional models

Follow `docs/LEARNED_METRICS.md` in the matching PixVQA checkout to install
the Python environments and model assets. The archive includes adapters
but no learned weights. See `share/licenses/pixvqa` for notices.

Copy `share/pixvqa/config/learned_metrics.example.toml` to
`learned_metrics.local.toml` in the same directory. Set the interpreter
and asset paths. Relative paths resolve from the configuration file.
Omit `adapter_path` to use the packaged adapters. For SimpleVQA, keep
the verified SlowFast cache accessible through `TORCH_HOME`.

By default, CVQA-HDR-NR, SimpleVQA and ColorVideoVDP try CUDA then CPU.
On Apple Silicon, select experimental MPS with `device=mps`. HDR-ChipQA
runs on CPU.

To use another configuration, set `PIXVQA_LEARNED_CONFIG` to its absolute
path before starting the worker. Set it to `none` to disable learned metrics.
