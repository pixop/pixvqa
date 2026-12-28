# PixVQA frame worker

Extract the entire archive and keep `bin` and `share` together.
Run `bin/pixvqa --version` to check the installation. Add `bin` to
`PATH` or point video-compare at the executable.

```sh
video-compare --metrics psnr,ssim --pixvqa "/path/to/bin/pixvqa" left.mkv right.mkv
```

Press **M** for a pair, **Ctrl+M** for the frame buffer or **Alt+M** for
a timed capture. Native metrics need no Python or GPU. Archives marked
`no-vmaf` omit VMAF and CAMBI. This executable accepts FIPC/3.4 over
private pipes. Use the full PixVQA CLI to score video files directly.

## Optional models

Use `docs/LEARNED_METRICS.md` in the matching PixVQA source version to
provision the Python environments and model assets separately. Set
`PIXVQA_LEARNED_CONFIG` to the absolute path of your configuration file.
Omit `adapter_path` to use the packaged adapters.

For automatic discovery, copy `share/pixvqa/config/learned_metrics.example.toml`
to `learned_metrics.local.toml` beside it. Set the interpreter and asset paths
there. Relative paths resolve from that file. Keep the verified SlowFast
cache accessible through `TORCH_HOME` when using SimpleVQA.

Set `PIXVQA_LEARNED_CONFIG=none` to disable learned metrics.
See `share/licenses/pixvqa` for notices. No learned weights are bundled.
