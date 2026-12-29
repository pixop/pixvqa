#include "frame_ipc.hpp"
#include "pixvqa/fipc.hpp"
#include "pixvqa/version.hpp"

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--frame-ipc-worker") == 0) {
    return pixvqa::run_frame_worker(PIXVQA_VERSION, PIXVQA_BUILD_KIND);
  }
  if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
    std::printf("PixVQA %s (%s, %s)\n", PIXVQA_VERSION, PIXVQA_BUILD_KIND, fipc::protocol().c_str());
    return 0;
  }
  std::fprintf(stderr, "PixVQA %s (%s). This worker-only build accepts --frame-ipc-worker.\n",
               PIXVQA_VERSION, PIXVQA_BUILD_KIND);
  return 2;
}
