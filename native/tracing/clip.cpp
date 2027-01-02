// Reduce each clipping chunk in row order so power sums match kernels.clip_reduce.
#include "bindings/buffers.h"

#include <limits>
#include <stdexcept>
#include <type_traits>

namespace nb = nanobind;
namespace {
using om::Array;
using Int = std::int64_t;
using Indices = Array<const Int, -1>;

template <typename A, typename... Inputs>
void disjoint(const A &out, const Inputs &...inputs) {
    if ((om::overlaps(out, inputs) || ...))
        throw nb::value_error("Clipping outputs must be disjoint");
}

template <bool masked>
size_t clip_reduce(std::conditional_t<masked, Array<const std::uint64_t, -1>, Array<const bool, -1, -1>> clipped,
                   size_t start, Indices ent, Indices gorder,
                   Array<const double, -1> power, Indices geo, Indices best, bool prisms,
                   Array<const Int, -1, -1> solid, Array<Int, -1, -1> counts,
                   Array<double, -1, -1> weights, Array<std::int32_t, -1> first) {
    const auto n = ent.size(), rows = clipped.shape(0), surfaces = counts.shape(1);
    if (start > n || rows > n - start || gorder.size() != n || power.size() != n ||
        geo.size() != n || best.size() != n || first.size() != n ||
        surfaces > std::numeric_limits<std::int32_t>::max() || (masked ? surfaces > 64 : clipped.shape(1) != surfaces) ||
        weights.shape(0) != counts.shape(0) || weights.shape(1) != surfaces ||
        (prisms && solid.shape(1) != surfaces))
        throw nb::value_error("Invalid clipping chunk or output dimensions");
    auto aligned = [](const auto &a) {
        return reinterpret_cast<std::uintptr_t>(a.data()) % alignof(decltype(*a.data())) == 0;
    };
    if (!aligned(clipped) || !aligned(ent) || !aligned(gorder) || !aligned(power) || !aligned(geo) || !aligned(best) ||
        !aligned(solid) || !aligned(counts) || !aligned(weights) || !aligned(first))
        throw nb::value_error("Expected aligned clipping buffers");
    disjoint(counts, clipped, ent, gorder, power, geo, best, solid, weights, first);
    disjoint(weights, clipped, ent, gorder, power, geo, best, solid, first);
    disjoint(first, clipped, ent, gorder, power, geo, best, solid);

    nb::gil_scoped_release release;
    size_t kept = 0;
    for (size_t r = 0; r < rows; ++r) {
        const size_t i = start + r;
        if (gorder(i)) continue;
        const size_t e = ent(i), g = geo(i), k = best(i);
        if (e >= counts.shape(0) || (prisms && g >= solid.shape(0)))
            throw std::invalid_argument("Entry or geometry outside clipping table");
        const Int met = prisms && k < surfaces ? solid(g, k) : -1;
        auto record = [&](size_t c) {
            if (met >= 0 && solid(g, c) == met) return;
            if (counts(e, c) == std::numeric_limits<Int>::max())
                throw std::overflow_error("Clipping count cannot be incremented");
            ++counts(e, c);
            weights(e, c) += power(i);
            if (first(i) < 0) first(i) = static_cast<std::int32_t>(c);
            ++kept;
        };
        if constexpr (masked) {
            // Ascending surface order preserves the first clip, including prism exclusions.
            auto mask = clipped(r);
            if (surfaces < 64 && (mask >> surfaces))
                throw std::invalid_argument("Clipping mask outside surface table");
            for (size_t c = 0; mask; ++c, mask >>= 1)
                if (mask & 1) record(c);
        } else {
            const auto *flags = reinterpret_cast<const unsigned char *>(clipped.data());
            for (size_t c = 0; c < surfaces; ++c)
                if (flags[r * surfaces + c]) record(c);
        }
    }
    return kept;
}
}

void bind_clip(nb::module_ &m) {
    using namespace nb::literals;
    auto bind = [&](const char *name, auto fn) {
        m.def(name, fn, "clipped"_a.noconvert(), "start"_a, "ent"_a.noconvert(),
              "gorder"_a.noconvert(), "power"_a.noconvert(), "geo"_a.noconvert(), "best"_a.noconvert(),
              "prisms"_a, "solid"_a.noconvert(), "counts"_a.noconvert(), "weights"_a.noconvert(),
              "first"_a.noconvert());
    };
    bind("clip_reduce", &clip_reduce<false>);
    bind("clip_reduce_mask", &clip_reduce<true>);
}
