#include "cli_platform.hpp"
#include "pixvqa/yuv_io.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <stdexcept>
#include <string_view>
#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace pixvqa {

namespace {

// Read exactly nbytes, or return bytes_read==0 on clean EOF before any data.
// Throws if a partial frame is observed.
size_t read_full_or_eof(FILE* fp, void* buf, size_t nbytes) {
  auto* p = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < nbytes) {
    size_t n = std::fread(p + got, 1, nbytes - got, fp);
    if (n == 0) {
      if (std::ferror(fp)) {
        throw std::runtime_error(std::string("read error: ") + std::strerror(errno));
      }
      if (got == 0) return 0;  // clean EOF
      throw std::runtime_error("short YUV frame read (truncated/corrupt stream)");
    }
    got += n;
  }
  return got;
}

}  // namespace

YuvReader::~YuvReader() { close(); }

bool YuvReader::open(const std::string& path, const VideoFormat& fmt) {
  close();
  path_ = path;
  fmt_ = fmt;
  if (fmt_.bit_depth != 8 && fmt_.bit_depth != 10) {
    throw std::runtime_error("only 8-bit and 10-bit planar little-endian is supported in this build");
  }
  if (fmt_.chroma == ChromaFormat::YUV420 &&
      (fmt_.width % 2 != 0 || fmt_.height % 2 != 0)) {
    throw std::runtime_error("4:2:0 requires even width and height");
  }
  if (fmt_.chroma == ChromaFormat::YUV422 && fmt_.width % 2 != 0) {
    throw std::runtime_error("4:2:2 requires even width");
  }
  fp_ = cli::open_input(path);
  if (!fp_) {
    throw std::runtime_error("failed to open " + path + ": " + std::strerror(errno));
  }
  setvbuf(fp_, nullptr, _IOFBF, 1 << 20);

#ifdef _WIN32
  is_fifo_ = GetFileType(reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(fp_)))) == FILE_TYPE_PIPE;
#else
  struct stat st {};
  if (fstat(fileno(fp_), &st) == 0) {
    is_fifo_ = S_ISFIFO(st.st_mode) != 0;
  }
#endif
  scratch_.resize(fmt_.frame_bytes());
  return true;
}

void YuvReader::close() {
  if (fp_) {
    std::fclose(fp_);
    fp_ = nullptr;
  }
}

bool YuvReader::read_frame(Frame& out) {
  if (!fp_) throw std::runtime_error("YuvReader not open");
  out.allocate(fmt_);
  size_t n = read_full_or_eof(fp_, scratch_.data(), scratch_.size());
  if (n == 0) return false;
  const size_t ny = fmt_.plane_samples('y');
  const size_t nu = fmt_.plane_samples('u');
  const size_t nv = fmt_.plane_samples('v');
  if (fmt_.bit_depth == 8) {
    const auto* src = scratch_.data();
    auto expand = [](uint16_t* dst, const uint8_t* s, size_t count) {
      for (size_t i = 0; i < count; ++i) dst[i] = s[i];
    };
    expand(out.y.ptr(), src, ny);
    expand(out.u.ptr(), src + ny, nu);
    expand(out.v.ptr(), src + ny + nu, nv);
    return true;
  }
  const auto* src = reinterpret_cast<const uint16_t*>(scratch_.data());
  std::memcpy(out.y.ptr(), src, ny * 2);
  std::memcpy(out.u.ptr(), src + ny, nu * 2);
  std::memcpy(out.v.ptr(), src + ny + nu, nv * 2);
  return true;
}

bool YuvReader::read_luma(void* dst, size_t stride_bytes) {
  if (!fp_) throw std::runtime_error("YuvReader not open");
  const size_t bytes_per = fmt_.bit_depth > 8 ? 2 : 1;
  const size_t row_bytes = static_cast<size_t>(fmt_.width) * bytes_per;
  if (!dst || stride_bytes < row_bytes)
    throw std::runtime_error("invalid native luma buffer");
  auto* p = static_cast<uint8_t*>(dst);
  if (stride_bytes == row_bytes) {
    if (!read_full_or_eof(fp_, p, row_bytes * fmt_.height)) return false;
  } else {
    for (int y = 0; y < fmt_.height; ++y) {
      if (!read_full_or_eof(fp_, p + static_cast<size_t>(y)*stride_bytes, row_bytes)) {
        if (y == 0) return false;
        throw std::runtime_error("short YUV frame read (truncated luma)");
      }
    }
  }
  // Read (rather than seek) every chroma byte to preserve partial-frame
  // validation, even for streams or files that change size while reading.
  size_t remaining = (fmt_.plane_samples('u') + fmt_.plane_samples('v')) * bytes_per;
  while (remaining) {
    const size_t count = std::min(remaining, static_cast<size_t>(64 << 10));
    if (!read_full_or_eof(fp_, scratch_.data(), count))
      throw std::runtime_error("short YUV frame read (truncated chroma)");
    remaining -= count;
  }
  return true;
}

bool parse_size(const std::string& s, int& w, int& h) {
  const auto x = s.find('x');
  if (x == std::string::npos) return false;
  const auto parse_dimension = [](std::string_view text, int& value) {
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0;
  };
  const std::string_view text(s);
  int width, height;
  if (!parse_dimension(text.substr(0, x), width) ||
      !parse_dimension(text.substr(x + 1), height)) return false;
  w = width;
  h = height;
  return true;
}

bool parse_format(const std::string& s, ChromaFormat& chroma, int& bit_depth) {
  const std::string_view text(s);
  const auto colon = text.find(':');
  int depth = 10;
  if (colon != std::string_view::npos) {
    const auto bits = text.substr(colon + 1);
    if (bits == "8") depth = 8;
    else if (bits != "10") return false;
  }
  auto format = text.substr(0, colon);
  // Preserve the case-insensitive planar suffix and the bare chroma shorthand.
  if (!format.empty() && (format.back() == 'p' || format.back() == 'P')) format.remove_suffix(1);
  if (format == "420") chroma = ChromaFormat::YUV420;
  else if (format == "422") chroma = ChromaFormat::YUV422;
  else if (format == "444") chroma = ChromaFormat::YUV444;
  else return false;
  bit_depth = depth;
  return true;
}

}  // namespace pixvqa
