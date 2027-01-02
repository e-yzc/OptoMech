#pragma once
#include <stdexcept>
#include <string>

namespace optomech::tolerance::validation {
inline void check(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument("tolerancing: " + message);
}
} // namespace optomech::tolerance::validation
