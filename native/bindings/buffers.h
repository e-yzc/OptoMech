#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <cstdint>

namespace om {
namespace nb = nanobind;
template <typename T, int... Dims>
using Array = nb::ndarray<nb::numpy, T, nb::shape<Dims...>, nb::c_contig, nb::device::cpu>;

template <typename A, typename B>
bool overlaps(const A &a, const B &b) {
    if (!a.size() || !b.size())
        return false;
    auto x = reinterpret_cast<std::uintptr_t>(a.data()), y = reinterpret_cast<std::uintptr_t>(b.data());
    return x < y ? y - x < a.nbytes() : x - y < b.nbytes();
}
}
