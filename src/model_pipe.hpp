#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace pixvqa {

// Private blocking pipes to one optional learned backend. A deadline must
// interrupt a stuck write as well as a stuck read, including on Windows.
class ModelPipe {
 public:
  explicit ModelPipe(std::vector<std::string> args, int load_seconds);
  ~ModelPipe();
  ModelPipe(const ModelPipe&) = delete;
  ModelPipe& operator=(const ModelPipe&) = delete;

  bool deadline(int seconds);  // false after timeout or idle eviction
  bool expired();
  void write(const uint8_t* bytes, size_t count);
  std::string line();

 private:
  using Clock = std::chrono::steady_clock;
  struct Process;
  std::unique_ptr<Process> process_;
  std::mutex mutex_;
  std::condition_variable changed_;
  Clock::time_point deadline_;
  bool stop_ = false, expired_ = false;
  std::thread watchdog_;
};

}  // namespace pixvqa
