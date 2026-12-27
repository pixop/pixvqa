#pragma once

#include "model_pipe.hpp"
#include "pixvqa/fipc_frame.hpp"

namespace pixvqa {

// Optional learned backends have independent warm sessions and watchdogs.
// A backend failure never changes native scorers or public pipe framing.
class FrameModel {
 public:
  bool configured() const { return setup_error_.empty(); }
  fipc::Record activate(const std::string& device, int threads);
  void idle();
  static std::vector<uint8_t> prepare(const uint8_t* src, size_t stride, const fipc::Picture& p, int threads);

 protected:
  enum class Kind { Cvqa, Simple };
  explicit FrameModel(Kind kind);
  fipc::Record exchange(const std::string& line, const uint8_t* data = nullptr, size_t size = 0, bool ack = false,
                        std::vector<float>* logits = nullptr, uint64_t mos_height = 0);
  fipc::Record send_rgb(const std::string& prefix, const uint8_t* src, size_t stride, const fipc::Picture& picture,
                        int threads, const std::vector<uint8_t>* rendered);

 private:
  struct Session {
    std::unique_ptr<ModelPipe> pipe;
    fipc::Record info;
  };
  Session cpu_, cuda_;
  Session* current_ = nullptr;
  const bool simple_;
  std::string setup_error_;
  std::vector<std::string> command_;
  int idle_seconds_ = 300;
};

class FrameCvqa final : public FrameModel {
 public:
  FrameCvqa() : FrameModel(Kind::Cvqa) {}
  fipc::Record estimate(const uint8_t* src, size_t stride, const fipc::Picture& picture, int threads,
                         const std::vector<uint8_t>& rendered) {
    return send_rgb("RGB ", src, stride, picture, threads, &rendered);
  }
  fipc::Record pool(const std::vector<float>& samples, const std::string& transfer, uint64_t mos_height);
};

class FrameSimple final : public FrameModel {
 public:
  FrameSimple() : FrameModel(Kind::Simple) {}
  fipc::Record start(const std::string& device, int threads, uint64_t step, bool fixed);
  fipc::Record append(const std::string& side, uint64_t index, const uint8_t* src, size_t stride,
                       const fipc::Picture& picture, int threads, const std::vector<uint8_t>* rendered);
  fipc::Record finish(const std::string& side, uint64_t count, std::vector<float>* logits);
};

}  // namespace pixvqa
