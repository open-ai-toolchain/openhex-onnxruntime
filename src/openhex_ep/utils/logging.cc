#include "openhex_ep/utils/logging.h"
#include <cstdio>
#include <mutex>

namespace openhex {
namespace {
LogLevel g_level = LogLevel::kInfo;
std::mutex g_mutex;
const char* LevelName(LogLevel level) {
  switch (level) {
    case LogLevel::kDebug: return "DEBUG";
    case LogLevel::kInfo:  return "INFO";
    case LogLevel::kWarn:  return "WARN";
    case LogLevel::kError: return "ERROR";
  }
  return "INFO";
}
}  // namespace

void SetLogLevel(LogLevel level) {
  std::lock_guard<std::mutex> lock(g_mutex);
  g_level = level;
}

void Log(LogLevel level, const std::string& message) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (level < g_level) return;
  std::fprintf(stderr, "[OpenHex][%s] %s\n", LevelName(level), message.c_str());
}

}  // namespace openhex
