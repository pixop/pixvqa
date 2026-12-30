# Third-Party Notices

This file records the dependencies PixVQA is built and validated against.
It is an engineering inventory for legal review. It is not a certification
that a particular distribution complies with those licenses.

PixVQA's own source is under the MIT License in `LICENSE`. Copyright (c) 2026
Pixop ApS. That license does not relicense the third-party components below.
See `docs/LICENSING.md`.

## Portable CPU distribution

The `pixvqa-cpu` archive contains the full CPU CLI, the frame worker and the
VMAF models and notices listed below. It ships FFmpeg n8.1.3 as replaceable
shared libraries and includes ffmpeg and ffprobe. The FFmpeg build disables
GPL, version 3, nonfree components, network protocols and autodetection.
It includes software decoders and links the BSD-licensed dav1d 1.5.1
statically into libavcodec. The exact build script, configuration and
notices are under `share/licenses/pixvqa/ffmpeg`. The matching source
archives are in `pixvqa-codec-sources` in the same GitHub Actions run.

The package excludes CUDA, Python runtimes and learned weights. The optional
launcher downloads third-party packages and models separately.

## Standalone frame worker

The smaller `pixvqa-worker` archive ships without FFmpeg, CUDA, Python environments or learned
weights. The VMAF build includes the model files and statically links the
pinned libvmaf and zimg. Its archive includes their notices next to PixVQA's
license and the PU21 notice. The Windows UCRT64 package also includes the
MinGW-w64 runtime, GCC and winpthreads notices under `share/licenses/pixvqa`.
The sections below also cover other CLI builds.

## FFmpeg

Validated build: FFmpeg n8.1.3, libavcodec 62.28.103, configured with
`--disable-gpl` and installed to a private prefix. The license reported by
that configure is LGPL 2.1 or later.

The CPU decode binary and the GPU binary link libavformat, libavcodec, and
libavutil dynamically. LGPL obligations for a distributed binary include
providing the corresponding source, the exact configure flags, and a way for
a recipient to relink. This repository does not vendor the FFmpeg source.
For the separate NVIDIA build the license-relevant flags are `--enable-shared`, `--disable-static`,
`--disable-gpl`, `--disable-version3`, `--enable-libdav1d`,
`--enable-ffnvcodec`, `--enable-nvdec`, and `--enable-cuvid`,
with swscale, encoders, muxers, and libx264 left disabled.
Pass those prefixes with `FFMPEG_PREFIX` and `DAV1D_LIB`.
This source tree does not include the FFmpeg or libdav1d binaries.

`--enable-nvdec` and `--enable-cuvid` use the NVIDIA Video Codec SDK headers
through ffnvcodec. Those headers are not an LGPL grant to redistribute the
NVIDIA driver.

## libdav1d

Version 1.5.1. BSD-2-Clause. libavcodec links it when FFmpeg is configured
with `--enable-libdav1d`. The source installer uses a shared library. The portable
package links dav1d into libavcodec. It does not require CUDA.

## libvmaf and the VMAF Models

Netflix libvmaf commit `74f930d17de8c58e7c2ce55e2b897b0030ebd8ef`. This is
not a tagged release. The previous tag is v3.2.1, commit
`f85a853692a8c730d0270cd733c8bb30b5b93b7c`, still reproducible with
`scripts/build_libvmaf_3.2.1.sh`. The license text redistributed in this tree
is BSD-2-Clause-Patent: `third_party/netflix-vmaf/LICENSE` and
`third_party/netflix-vmaf/NOTICE`.

The experimental CUDA CAMBI port and reciprocal lookup table are derived from
that pinned libvmaf CAMBI source. Netflix copyright 2016–2020 and
BSD+Patent license apply to the derived portions; upstream is unchanged.

HDR picture conversion links zimg 3.0.6, commit
`f819b14e8f39d1282400b0d9543e8ef73c1b2bbd` (https://github.com/sekrit-twc/zimg).
zimg's own COPYING file identifies the WTFPL.

The eight SDR JSON files under `model/` are byte copies of the VMAF v1.0.16
models from v3.2.1. The eight HDR JSON files are byte copies of HDR VMAF
v1.1.8 from commit 74f930d. See `model/README.md`. The worker selects
a model for the signal, frame rate, resolution and viewing distance.
The file CLI also accepts an explicit `--model` path.

## PU21

The banding_glare formula is from Mantiuk and Azimi, PCS 2021.
DOI: https://doi.org/10.1109/PCS50896.2021.9477471
Reference code: https://github.com/gfxdisp/pu21
The reference implementation is BSD-3-Clause. The notice is
`licenses/PU21_BSD.txt`. The IEEE paper itself is not redistributed.

## CUDA and NVDEC

The GPU binary links libcudart and libcuda. Those are NVIDIA components.
This package does not copy them. A recipient needs a driver and, to rebuild,
the CUDA toolkit. `--decode gpu` without a GPU or without the full binary
is an error. It does not switch to a software decoder.

## What This Tree Does Not Add

The validated FFmpeg build uses `--disable-gpl`. GPL-only FFmpeg components
are not enabled. No proprietary video dataset is included.

## Trademark

The Pixop name and logo are not covered by the dependency licenses above.
The logo shipped with this repository is `docs/brand/pixop-vqa-logo.png`.
The MIT license does not grant unrestricted trademark or logo use.
See `docs/brand/README.md`.
