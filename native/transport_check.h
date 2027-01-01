#pragma once
#include <stdexcept>

namespace om::transport {
inline void require(bool ok, const char *message) {
    if (!ok)
        throw std::invalid_argument(message);
}
} // namespace om::transport
