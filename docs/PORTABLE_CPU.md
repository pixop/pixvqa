# PixVQA CPU package

Extract the entire archive into a new writable folder. Keep `bin`, `lib`
(where present) and `share` together. The same executable scores video
files and accepts decoded frames from video-compare. Native metrics are
ready immediately. You can use them offline without installing Python,
FFmpeg, GPU drivers or any models.

The GitHub packages target Windows x64, macOS 15 or later on Apple
Silicon, and Linux x86-64. The Linux build uses Ubuntu 24.04 and needs
glibc 2.38 or later and libstdc++ with GLIBCXX_3.4.30.

## First launch on macOS

The Mac package uses ad hoc signatures and has not been notarized by Apple.
Gatekeeper may block `pixvqa` and several bundled FFmpeg libraries (`.dylib`
files) one at a time. Even if you plan to use video-compare, start by running
`./bin/pixvqa --version` in Terminal from the extracted folder.

If macOS says Apple could not verify a file is free of malware, proceed only
if you trust the download and recognize the file as part of this package.

1. Click **Done** in the alert.
2. Open **System Settings → Privacy & Security** and scroll down to **Security**.
3. Check the filename, click **Open Anyway** and confirm when prompted.
4. Retry the same command. Repeat for each blocked library until the
   command prints its version.

You may see another prompt for `install-ai.command` or need to repeat
these steps after installing a new release. If macOS reports
malware or says a file is damaged, stop and follow
[Apple’s guidance](https://support.apple.com/en-us/102445).

### Optional workaround if PixVQA hangs without an approval prompt

If `./bin/pixvqa --version` hangs and **Open Anyway** never appears, press
**Control-C**. If the approval prompt appears, use the steps above instead.

> **Security warning** — This command copies PixVQA and its FFmpeg tools and
> libraries without quarantine metadata. It bypasses the usual macOS
> first-launch quarantine checks for those copies. Use it only if you trust
> the source and have verified the download. **Stop if macOS reports malware
> or a damaged file.**

For a GitHub Actions download, run `shasum -a 256` followed by the path to
the downloaded ZIP. Compare the result with the artifact digest for that
exact build. A match confirms the ZIP came through unchanged. It does not
guarantee the software is safe.

Quit any running PixVQA jobs. In Terminal, run this once from the extracted
PixVQA folder containing `bin`, `lib` and `share`.

```sh
test -x ./bin/pixvqa && test -d ./lib && mkdir pixvqa-original && mv bin lib pixvqa-original/ && /usr/bin/ditto --norsrc --noqtn pixvqa-original .
```

This saves the original `bin` and `lib` in `pixvqa-original` and uses macOS’s
built-in `ditto` to recreate them with the same file contents, executable
permissions and symbolic links, without copying quarantine metadata.
Your existing paths and AI installation stay in place. No `sudo` is needed.

Retry `./bin/pixvqa --version`. If copying failed, keep `pixvqa-original`
and extract the archive into a new folder. Running the command again stops
if the backup already exists.

### Do I need to approve ffmpeg and ffprobe?

- **video-compare** sends decoded frames to PixVQA. Neither command needs
  approval for this workflow, even when using AI metrics.
- **Native CLI metrics** such as PSNR, SSIM, VMAF and CAMBI use the FFmpeg
  libraries directly. They do not launch either command.
- **AI metrics on video files** can launch `ffprobe` to read metadata and
  `ffmpeg` to decode frames, depending on the metric and input. This also
  applies to the `sdr` and `pq` presets, which include CVQA-HDR-NR.

For file-based AI analysis, you can approve both tools before your first
run. From the extracted folder, run these commands **one at a time**.
If macOS blocks a tool or library, follow the **Open Anyway** steps above.
Wait until the first command prints its version before starting the second.

```sh
./bin/ffmpeg -version
./bin/ffprobe -version
```

## Score a video

From the extracted folder, use two videos with matching dimensions and
frame rates. On Windows, replace `./bin/pixvqa` with `.\bin\pixvqa.exe`.

```sh
./bin/pixvqa --version
./bin/pixvqa --help
./bin/pixvqa --metrics psnr,ssim,xpsnr -r original.mp4 -t encoded.mp4
./bin/pixvqa --metrics cambi -t encoded.mp4
```

For 1080p or 2160p SDR and PQ video, try `--metrics psnr,ssim,vmaf`.
PixVQA selects one of 16 bundled VMAF models using the transfer,
resolution and frame rate. The `sdr` and `pq` groups also run CVQA-HDR-NR,
so use those groups after setting up the optional models.
For raw YUV, supply the dimensions, format and frame rate explicitly.

```sh
./bin/pixvqa --metrics psnr,ssim -s 1920x1080 -f 420p:10 --fps 30 -r original.yuv -t encoded.yuv
```

This build uses software decoding and CPU metrics. Its private FFmpeg
n8.1.3 libraries, `ffmpeg` and `ffprobe` support local media, including
H.264, HEVC, AV1 with dav1d and VVC. The tools include a limited set of
encoders and muxers for scoring. Leave them in the package folder.
The CLI reference in `docs/CLI_USAGE.md` also covers options for other builds,
including CUDA and NVDEC. The optional cross-process scheduler
(`--scheduler-admission`) requires Linux. Windows and macOS run metrics
without it.

## Add AI metrics

This step is optional. Allow several GB of free space and internet access
during setup. Use a short path on Windows. The launcher uses curl and tar,
downloads a verified copy of uv, and sets up private Python runtimes,
CPU packages and model files in `ai`. It tests each model on generated
frames. Existing Python installations and your system PATH stay unchanged.

| Platform | Run once in the extracted folder |
| --- | --- |
| Windows x64 | Double-click `install-ai.cmd` |
| macOS on Apple Silicon | Open `install-ai.command` |
| Linux x86-64 | Run `./install-ai.sh` |

On macOS, see [First launch on macOS](#first-launch-on-macos) to approve
the bundled FFmpeg tools before running the CLI examples.

After setup you can run these examples offline. For SimpleVQA, choose an SDR
clip at least eight seconds long. CVQA-HDR-NR needs at least two complete
sampling intervals. Both use compressed video. ColorVideoVDP takes a
reference and a test video.

```sh
./bin/pixvqa --metrics cvqa-hdr-nr -t encoded.mp4
./bin/pixvqa --metrics simplevqa -t encoded.mp4
./bin/pixvqa --metrics cvvdp -r original.mp4 -t encoded.mp4
./bin/pixvqa --metrics hdr-chipqa -t encoded-sdr.mp4
```

For HDR-ChipQA on PQ video, use video-compare or supply raw 10-bit
4:2:0 YUV to the file CLI. For a 1920×1080, 30 fps PQ input, you can
decode it with the included FFmpeg. Raw video needs substantial disk space.

```sh
./bin/ffmpeg -i encoded-pq.mp4 -pix_fmt yuv420p10le -f rawvideo encoded-pq.yuv
./bin/pixvqa --metrics hdr-chipqa -t encoded-pq.yuv -s 1920x1080 -f 420p:10 --fps 30 --hdr-transfer pq
```

## Use with video-compare

Point video-compare to the same executable. For example, after AI setup
open two SDR videos with at least 64 frames and press **Ctrl+M** when the
buffer fills.

```sh
video-compare --pixvqa ./bin/pixvqa -f 64 -a on --metrics nr original.mp4 encoded.mp4
```

On Windows use `--pixvqa ".\bin\pixvqa.exe"`. The player starts the worker
mode automatically. See `docs/FRAME_WORKER.md` in the extracted folder
for additional examples.

## Move or remove

Close PixVQA and video-compare before moving the folder. If you installed
AI, run the launcher again at the new location to repair the Python paths.
Rerunning also retries failed model downloads. It preserves custom
`share/pixvqa/config/learned_metrics.local.toml` files. Delete the extracted
folder to uninstall.

Licenses, build flags and the FFmpeg build script are under
`share/licenses/pixvqa`. The matching FFmpeg and dav1d source archives
are in the `pixvqa-codec-sources` bundle on the release or in the same
GitHub Actions run.
