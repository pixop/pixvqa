#pragma once

#include "learned_config.hpp"
#include "model_pipe.hpp"
#include "pixvqa/fipc_frame.hpp"

namespace pixvqa {

enum class FrameDevice { Auto, Cpu, Cuda, Mps, Unsupported };

// Read the worker's settings once, before binding the individual backends.
struct FrameModelConfig {
  FrameModelConfig();
  LearnedConfig learned;
  std::string adapter, error;
  int idle_seconds = 300;
};

// Optional learned backends have independent warm sessions and watchdogs.
// A backend failure never changes native scorers or public pipe framing.
class FrameModel {
 public:
  enum class Kind { Cvqa, Simple, Cvvdp, Chipqa };
  bool configured() const { return setup_error_.empty(); }
  fipc::Record activate(FrameDevice device, int threads);
  void idle();
  static std::vector<uint8_t> prepare(const uint8_t* src, size_t stride, const fipc::Picture& p, int threads);

 protected:
  FrameModel(Kind kind, const FrameModelConfig& config);
  struct Payload {
    const uint8_t* data;
    size_t size;
  };
  template <class Read>
  fipc::Record exchange(const std::string& line, Payload payload, Read read);
  fipc::Record request_ack(const std::string& line, Payload payload = {});
  fipc::Record request_value(const std::string& line, Payload payload = {});
  fipc::Record request_trace(const std::string& line, std::vector<float>& scores);
  fipc::Record send_rgb(const std::string& prefix, const uint8_t* src, size_t stride, const fipc::Picture& picture,
                        int threads, const std::vector<uint8_t>* rendered);

 private:
  enum class ThreadControl { LaunchOnly, Reconfigure, PerJob };
  struct Session {
    std::unique_ptr<ModelPipe> pipe;
    fipc::Record info;
    bool auto_reuse = false;
    int threads = 0;
    ThreadControl thread_control = ThreadControl::LaunchOnly;
  };
  Session cpu_, cuda_, mps_;
  Session* current_ = nullptr;
  const Kind kind_;
  std::string setup_error_;
  std::vector<std::string> command_;
  const int idle_seconds_;
};

class FrameCvqa final : public FrameModel {
 public:
  explicit FrameCvqa(const FrameModelConfig& config) : FrameModel(Kind::Cvqa, config) {}
  fipc::Record estimate(const uint8_t* src, size_t stride, const fipc::Picture& picture, int threads,
                         const std::vector<uint8_t>& rendered) {
    return send_rgb("RGB ", src, stride, picture, threads, &rendered);
  }
  fipc::Record pool(const std::vector<float>& samples, const std::string& transfer, uint64_t mos_height);
};

class FrameSimple final : public FrameModel {
 public:
  explicit FrameSimple(const FrameModelConfig& config) : FrameModel(Kind::Simple, config) {}
  fipc::Record start(FrameDevice device, int threads, uint64_t step, bool fixed);
  fipc::Record append(const std::string& side, uint64_t index, const uint8_t* src, size_t stride,
                       const fipc::Picture& picture, int threads, const std::vector<uint8_t>* rendered);
  fipc::Record finish(const std::string& side, uint64_t count);
  fipc::Record trace(const std::string& side, uint64_t count, std::vector<float>& logits);
};

class FrameCvvdp final : public FrameModel {
 public:
  explicit FrameCvvdp(const FrameModelConfig& config) : FrameModel(Kind::Cvvdp, config) {}
  fipc::Record start(const fipc::Record& begin, FrameDevice device, const std::string& display, int depth, int threads);
  fipc::Record append(const std::vector<uint8_t>& pair) {
    return request_ack("PAIR\n", {pair.data(), pair.size()});
  }
  fipc::Record finish(std::vector<float>& scores) {
    return request_trace("FINISH " + std::to_string(scores.size()) + "\n", scores);
  }
};

class FrameChipqa final : public FrameModel {
 public:
  explicit FrameChipqa(const FrameModelConfig& config) : FrameModel(Kind::Chipqa, config) {}
  fipc::Record start(const fipc::Picture& p, int threads);
  fipc::Record append(const std::vector<uint16_t>& yuv) {
    return request_ack("YUV\n", {reinterpret_cast<const uint8_t*>(yuv.data()), yuv.size() * sizeof(uint16_t)});
  }
  fipc::Record finish(uint64_t count) { return request_value("FINISH " + std::to_string(count) + "\n"); }
};

}  // namespace pixvqa
