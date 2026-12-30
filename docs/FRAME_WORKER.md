# PixVQA frame worker

Use this worker to score decoded RGB frames from your application. It runs
locally over private pipes. The portable CPU archive uses the same
`bin/pixvqa` executable for video files and frame analysis. A custom
worker-only build accepts only frames.

## Use with video-compare

Extract the entire archive into a writable folder. Keep the files
together. Native metrics work immediately, including VMAF and CAMBI for
SDR and HDR. The optional setup adds
CVQA-HDR-NR, SimpleVQA, ColorVideoVDP and HDR-ChipQA.

| Platform | Setup |
| --- | --- |
| Windows x64 | Double-click `install-ai.cmd` |
| macOS on Apple Silicon | Open `install-ai.command` |
| Linux x86-64 | Run `./install-ai.sh` from the extracted directory |

Allow several GB of free space and an internet connection for setup. Use
a short folder path on Windows. The launcher needs curl and tar. It
downloads a verified copy of uv, private Python runtimes, packages and
model files. You do not need to install Python, Git, CUDA or FFmpeg.
There is no need to activate an environment or change PATH.
The Windows worker links the C++ runtime statically. Setup
installs the runtime DLLs for Python extensions inside `ai`.

Setup checks each model by scoring generated frames on CPU. When it
finishes, pass the path it prints to video-compare. For example, from
the worker folder on Windows, try two SDR videos with at least 64 frames.

```bat
video-compare --pixvqa ".\bin\pixvqa.exe" -f 64 -a on --metrics nr original.mp4 encoded.mp4
```

On macOS and Linux, use `--pixvqa ./bin/pixvqa`. Once the buffer fills,
press **Ctrl+M**. The `nr` preset scores each SDR video independently with
CVQA-HDR-NR and SimpleVQA. Use `--metrics cvvdp,hdr-chipqa` to try the
other two models. All four can score offline. On Apple Silicon, experimental
MPS is available for the first three models with `--metrics-options device=mps`.
HDR-ChipQA always runs on CPU.

### Retry, move or remove

- If setup stops or a model fails, run the launcher again. It checks existing
  downloads and retries missing or damaged assets. Other models that passed
  their tests remain usable.
- If you move the folder, close the worker and rerun setup in the new
  location to repair the Python paths.
- The private runtimes, packages, caches and models live in `ai`. Setup
  also creates `share/pixvqa/config/learned_metrics.local.toml`. It leaves
  custom configurations untouched. To start over, extract a fresh copy.
- To uninstall, close the worker and delete the extracted folder.

## Test native metrics without models

If you have Python, you can run the optional protocol example from the
extracted directory.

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

Native metrics run on CPU without Python. Use `--metrics vmaf,cambi` in
video-compare with a 1920 × 1080 or 3840 × 2160 comparison area and a
known frame rate. The worker selects the VMAF model automatically.
CAMBI also works independently on areas of at least 216 × 216 pixels.
Custom builds marked `no-vmaf` omit both metrics.

## Manual model configuration

If you already ran the launcher, skip this section. Otherwise, follow
`docs/LEARNED_METRICS.md` in the matching PixVQA checkout to install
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
