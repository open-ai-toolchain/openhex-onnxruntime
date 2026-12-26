#pragma once
#include <string>

namespace openhex {

enum class LogLevel { kDebug = 0, kInfo = 1, kWarn = 2, kError = 3 };

void SetLogLevel(LogLevel level);
void Log(LogLevel level, const std::string& message);

#define OPENHEX_LOG_INFO(msg) ::openhex::Log(::openhex::LogLevel::kInfo, msg)
#define OPENHEX_LOG_WARN(msg) ::openhex::Log(::openhex::LogLevel::kWarn, msg)
#define OPENHEX_LOG_ERROR(msg) ::openhex::Log(::openhex::LogLevel::kError, msg)

}  // namespace openhex
