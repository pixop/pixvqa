#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#include <string>
#include <vector>

namespace pixvqa::win {

struct Handle {
  HANDLE value = nullptr;
  Handle() = default;
  explicit Handle(HANDLE handle) : value(handle) {}
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle() { reset(); }
  void reset() {
    if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
    value = nullptr;
  }
};

inline std::wstring quote(const std::string& argument) {
  std::wstring result = L"\"";
  size_t slashes = 0;
  for (auto c : std::filesystem::u8path(argument).wstring()) {
    if (c == L'\\') {
      ++slashes;
      continue;
    }
    result.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
    result += c;
    slashes = 0;
  }
  result.append(2 * slashes, L'\\');
  return result + L"\"";
}

// Keep the interpreter and its subprocesses in one job. Assign it before
// resuming so an interrupted request cannot leave a model running.
struct Child {
  Handle job, process;

  bool start(const std::vector<std::string>& args, HANDLE in, HANDLE out, HANDLE err) {
    std::wstring command;
    for (const auto& arg : args) {
      if (!command.empty()) command += L' ';
      command += quote(arg);
    }
    job.value = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job.value || !SetInformationJobObject(job.value, JobObjectExtendedLimitInformation,
                                                &limits, sizeof(limits))) return false;

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = in;
    startup.hStdOutput = out;
    startup.hStdError = err;

    const auto executable = std::filesystem::u8path(args.front());
    PROCESS_INFORMATION info{};
    if (!CreateProcessW(executable.has_parent_path() ? executable.c_str() : nullptr, command.data(),
                        nullptr, nullptr, TRUE, CREATE_SUSPENDED | CREATE_NO_WINDOW,
                        nullptr, nullptr, &startup, &info)) return false;

    process.value = info.hProcess;
    Handle thread{info.hThread};
    if (!AssignProcessToJobObject(job.value, process.value) || ResumeThread(thread.value) == DWORD(-1)) {
      TerminateProcess(process.value, 1);
      return false;
    }
    return true;
  }
};

}  // namespace pixvqa::win
