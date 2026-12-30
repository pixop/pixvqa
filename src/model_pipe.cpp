#include "model_pipe.hpp"

#include "pixvqa/fipc.hpp"

#include <algorithm>
#include <cerrno>
#include <stdexcept>
#ifdef _WIN32
#include "windows_process.hpp"
#else
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char** environ;
#endif
#endif

namespace pixvqa {
namespace {

void check(bool ok) {
  if (!ok) throw std::runtime_error("cannot start learned worker");
}

#ifdef _WIN32
using win::Handle;
#else
struct Pipe {
  int fd[2] = {-1, -1};
  ~Pipe() { for (int end : fd) if (end != -1) close(end); }
  void create() {
    check(pipe(fd) == 0);
    for (int end : fd) check(end > 2 && fcntl(end, F_SETFD, FD_CLOEXEC) == 0);
  }
};

struct Actions {
  posix_spawn_file_actions_t value;
  Actions() { check(posix_spawn_file_actions_init(&value) == 0); }
  ~Actions() { posix_spawn_file_actions_destroy(&value); }
};
#endif

}  // namespace

struct ModelPipe::Process {
#ifdef _WIN32
  Handle input, output;
  win::Child child;

  void start(std::vector<std::string>& args) {
    args.push_back(std::to_string(GetCurrentProcessId()));
    SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    Handle reader, writer;
    check(CreatePipe(&reader.value, &input.value, &security, 0) &&
          CreatePipe(&output.value, &writer.value, &security, 0) &&
          SetHandleInformation(input.value, HANDLE_FLAG_INHERIT, 0) &&
          SetHandleInformation(output.value, HANDLE_FLAG_INHERIT, 0));
    // The coordinator owns the player pipes exclusively.
    for (auto id : {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE})
      check(SetHandleInformation(GetStdHandle(id), HANDLE_FLAG_INHERIT, 0));
    check(child.start(args, reader.value, writer.value, GetStdHandle(STD_ERROR_HANDLE)));
  }

  void terminate() {
    if (child.process.value) {
      TerminateJobObject(child.job.value, 1);
      WaitForSingleObject(child.process.value, 1000);
      child.process.reset();
    }
  }

  size_t transfer(bool writing, uint8_t* data, size_t count) {
    DWORD n = 0;
    const auto size = static_cast<DWORD>(std::min<size_t>(count, 65536));
    return (writing ? WriteFile(input.value, data, size, &n, nullptr)
                    : ReadFile(output.value, data, size, &n, nullptr)) ? n : 0;
  }
#else
  int input = -1, output = -1;
  pid_t child = -1;

  void start(std::vector<std::string>& args) {
    args.push_back(std::to_string(getpid()));
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    Pipe to, from;
    to.create();
    from.create();
    Actions actions;
    check(posix_spawn_file_actions_adddup2(&actions.value, to.fd[0], STDIN_FILENO) == 0 &&
          posix_spawn_file_actions_adddup2(&actions.value, from.fd[1], STDOUT_FILENO) == 0);
#ifdef __APPLE__
    char** env = *_NSGetEnviron();
#else
    char** env = environ;
#endif
    pid_t pid;
    check(posix_spawn(&pid, argv.front(), &actions.value, nullptr, argv.data(), env) == 0);
    child = pid;
    input = to.fd[1];
    output = from.fd[0];
    to.fd[1] = from.fd[0] = -1;
  }

  void terminate() {
    if (child > 0) {
      kill(child, SIGKILL);
      while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
      child = -1;
    }
  }

  size_t transfer(bool writing, uint8_t* data, size_t count) {
    ssize_t n;
    do {
      n = writing ? ::write(input, data, count) : ::read(output, data, count);
    } while (n < 0 && errno == EINTR);
    return n > 0 ? static_cast<size_t>(n) : 0;
  }
#endif

  ~Process() {
    terminate();
#ifndef _WIN32
    if (input >= 0) close(input);
    if (output >= 0) close(output);
#endif
  }
};

ModelPipe::ModelPipe(std::vector<std::string> args, int load_seconds) : process_(new Process) {
  args.push_back("--parent");
  {
    // Two HDR-ChipQA sessions may start together. Serialize creation of
    // inheritable pipe ends so that neither child inherits its sibling's.
    static std::mutex spawning;
    std::lock_guard<std::mutex> lock(spawning);
    process_->start(args);
  }
  deadline(load_seconds);
  watchdog_ = std::thread([this] {
    std::unique_lock<std::mutex> lock(mutex_);
    while (!stop_) {
      const auto when = deadline_;
      // A disarmed timer needs an untimed wait. Some standard libraries
      // convert steady deadlines to system time and overflow at max(),
      // spinning with the mutex held between model requests.
      if (when == Clock::time_point::max()) {
        changed_.wait(lock, [&] { return stop_ || deadline_ != when; });
        continue;
      }
      if (!changed_.wait_until(lock, when, [&] { return stop_ || deadline_ != when; }) &&
          Clock::now() >= deadline_) {
        expired_ = true;
        lock.unlock();
        process_->terminate();
        return;
      }
    }
  });
}

ModelPipe::~ModelPipe() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  changed_.notify_one();
  watchdog_.join();
}

bool ModelPipe::deadline(int seconds) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (expired_) return false;
  deadline_ = seconds ? Clock::now() + std::chrono::seconds(seconds) : Clock::time_point::max();
  changed_.notify_one();
  return true;
}

bool ModelPipe::expired() {
  std::lock_guard<std::mutex> lock(mutex_);
  return expired_;
}

void ModelPipe::write(const uint8_t* data, size_t count) {
  while (count) {
    const auto n = process_->transfer(true, const_cast<uint8_t*>(data), count);
    if (!n) throw std::runtime_error("learned worker closed its input");
    count -= n;
    data += n;
  }
}

std::string ModelPipe::line() {
  std::string line;
  while (line.size() <= fipc::max_line) {
    uint8_t c;
    if (process_->transfer(false, &c, 1) != 1) throw std::runtime_error("learned worker closed its output");
    if (c == '\n') return line;
    line.push_back(static_cast<char>(c));
  }
  throw std::runtime_error("oversized learned worker response");
}

}  // namespace pixvqa
