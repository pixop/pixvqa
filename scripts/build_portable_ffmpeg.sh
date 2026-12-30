#!/usr/bin/env bash
# Build the pinned software decoder and the matching tools used by the Python adapters.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
prefix="$root/deps/portable-ffmpeg"
work="$root/deps/build/portable-ffmpeg"
src="$root/deps/src"
jobs="${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)}"
source scripts/git_retry.sh

checkout() {
  local name=$1 url=$2 tag=$3 commit=$4
  if [[ ! -d "$src/$name/.git" ]]; then
    [[ ! -e "$src/$name" ]] || { echo "Existing source directory: $src/$name" >&2; exit 1; }
    pixvqa_git_clone "$tag" "$url" "$src/$name"
  fi
  if [[ $(git -C "$src/$name" rev-parse HEAD) != "$commit" ]] ||
     [[ -n $(git -C "$src/$name" status --porcelain) ]]; then
    echo "$name must be a clean checkout at $commit" >&2
    exit 1
  fi
  git -C "$src/$name" archive --prefix="$name-$tag/" --format=tar.gz "$commit" > "$prefix/sources/$name-$tag.tar.gz"
}

mkdir -p "$src" "$work" "$prefix/sources" "$prefix/licenses"
checkout dav1d https://github.com/videolan/dav1d.git 1.5.1 42b2b24fb8819f1ed3643aa9cf2a62f03868e3aa
checkout ffmpeg https://github.com/FFmpeg/FFmpeg.git n8.1.3 1041abdc962f4cc4f394aa8de9dc5236c0c3b9e7
cp "$src/dav1d/COPYING" "$prefix/licenses/dav1d-COPYING"
cp "$src/ffmpeg/COPYING.LGPLv2.1" "$src/ffmpeg/LICENSE.md" "$prefix/licenses/"

# Link the BSD-licensed AV1 decoder into libavcodec. Keep FFmpeg itself shared.
meson setup "$work/dav1d" "$src/dav1d" --prefix="$work/av1" --libdir=lib \
  --buildtype=release --default-library=static -Db_staticpic=true -Denable_tools=false -Denable_tests=false
meson compile -C "$work/dav1d" -j "$jobs"
meson install -C "$work/dav1d"
export PKG_CONFIG_PATH="$work/av1/lib/pkgconfig"
[[ $(pkg-config --modversion dav1d) == 1.5.1 ]]

platform=()
case "$(uname -s)" in
  Darwin) platform=(--install-name-dir=@rpath --extra-ldflags=-Wl,-rpath,@loader_path/../lib) ;;
  MINGW*|MSYS*) platform=(--target-os=mingw32 --extra-ldflags=-static-libgcc --disable-pthreads --enable-w32threads) ;;
  Linux) command -v patchelf ;;
  *) echo "Unsupported platform" >&2; exit 1 ;;
esac

mkdir -p "$work/ffmpeg"
(
  cd "$work/ffmpeg"
  "$src/ffmpeg/configure" --prefix="$prefix" --enable-shared --disable-static \
    --disable-gpl --disable-version3 --disable-nonfree --disable-autodetect --disable-network \
    --disable-doc --disable-debug --disable-ffplay --disable-avdevice --enable-libdav1d \
    --disable-encoders --enable-encoder=rawvideo,mpeg4,ffv1,wrapped_avframe \
    --disable-muxers --enable-muxer=rawvideo,mp4,matroska,null,yuv4mpegpipe \
    "${platform[@]}"
  make -j"$jobs"
  make install
)
if [[ $(uname -s) == Linux ]]; then
  patchelf --set-rpath '$ORIGIN/../lib' "$prefix/bin/ffmpeg" "$prefix/bin/ffprobe"
  find "$prefix/lib" -type f -name '*.so.*' -exec patchelf --set-rpath '$ORIGIN' {} +
fi
for tool in ffmpeg ffprobe; do
  "$prefix/bin/$tool" -version > "$prefix/licenses/$tool-version.txt"
  grep -F 'version n8.1.3' "$prefix/licenses/$tool-version.txt"
done
"$prefix/bin/ffmpeg" -hide_banner -decoders > "$work/decoders.txt"
for codec in h264 hevc libdav1d vvc; do
  grep -E "[[:space:]]$codec[[:space:]]" "$work/decoders.txt"
done
