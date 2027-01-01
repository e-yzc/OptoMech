#pragma once

#include <cstddef>

namespace om::ordered {
// Per solve, in bytes. The dense limit applies to one model, not process RSS.
struct MemoryBudget {
    std::size_t workspace, jacobian;
};

MemoryBudget ordered_memory();
} // namespace om::ordered
