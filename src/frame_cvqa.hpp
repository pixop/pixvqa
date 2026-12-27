#pragma once

#include "model_pipe.hpp"
#include "pixvqa/fipc_frame.hpp"

namespace pixvqa {

// Optional learned backend. A failure is local to this metric and never
// changes the native scorer's buffers or the public pipe framing.
class FrameCvqa {
 public:
  FrameCvqa();
  bool configured() const { return setup_error_.empty(); }
  fipc::Record activate(const std::string& device, int threads);
  fipc::Record estimate(const uint8_t* src, size_t stride, const fipc::Picture& picture,
                        int threads, const std::vector<uint8_t>& rendered);
  void idle();

 private:
  struct Session {
    std::unique_ptr<ModelPipe> pipe;
    fipc::Record info;
  };
  Session cpu_, cuda_;
  Session* current_ = nullptr;
  std::string setup_error_;
  std::vector<std::string> command_;
  int idle_seconds_ = 300;
};

}  // namespace pixvqa
