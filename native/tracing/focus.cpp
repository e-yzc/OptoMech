// Match each finite direct ray to its four beamlet offsets, as in kernels.focus_neighbours.
#include "bindings/buffers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace {
using Int = std::int64_t;
using Indices = om::Array<const Int, -1>;
using Key = std::array<Int, 3>;  // scene, launch, path

// Adjacent launch IDs along one path normally occupy adjacent buckets.
// Mix the page above the bucket bits separately. Sparse launches with
// power-of-two strides would otherwise collapse onto a single chain.
size_t bucket(const Key &key, size_t mask, unsigned bits) {
    const auto [scene, id, path] = key;
    const std::uint64_t h = (std::uint64_t(scene) * 0x9e3779b97f4a7c15ULL + path) * 0x9e3779b97f4a7c15ULL;
    const auto launch = std::uint64_t(id);
    const auto page = (launch >> bits) * 0x9e3779b97f4a7c15ULL;
    return ((h ^ (h >> 32)) + launch + (page ^ (page >> 32))) & mask;
}

// Return owned buffers without copying the per-bounce results into Python allocations.
template <typename T>
auto as_array(std::unique_ptr<T[]> &data, std::initializer_list<size_t> shape) {
    nb::capsule owner(data.get(), [](void *p) noexcept { delete[] static_cast<T *>(p); });
    return nb::ndarray<nb::numpy, T>(data.release(), shape, owner);
}

nb::tuple focus_neighbours(om::Array<const double, -1> t, Indices ray_id, Indices path, Indices ent,
                           Indices ent_geo, Indices ent_role, Indices gorder) {
    const size_t n = t.size(), entries = ent_geo.size();
    if (ray_id.size() != n || path.size() != n || ent.size() != n || gorder.size() != n ||
        ent_role.size() != entries)
        throw nb::value_error("Mismatched ray or entry counts");
    if (reinterpret_cast<std::uintptr_t>(t.data()) % alignof(double))
        throw nb::value_error("Expected aligned distances");
    for (const auto &a : {ray_id, path, ent, ent_geo, ent_role, gorder})
        if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(Int))
            throw nb::value_error("Expected aligned indices");

    size_t count = 0;
    std::unique_ptr<Int[]> main(new Int[n]), nbr;
    std::unique_ptr<bool[]> found;
    {
        nb::gil_scoped_release release;
        for (size_t e = 0; e < entries; ++e)
            if (ent_role(e) < 0 || ent_role(e) > 4)
                throw std::invalid_argument("Beamlet role must be in 0..4");
        for (size_t i = 0; i < n; ++i) {
            const Int e = ent(i);
            if (e < 0 || static_cast<size_t>(e) >= entries)
                throw std::invalid_argument("Ray entry outside geometry table");
            if (gorder(i) == 0 && ent_role(e) == 0 && std::isfinite(t(i)))
                main[count++] = i;
        }
        nbr.reset(new Int[4 * count]);
        found.reset(new bool[count]);
        std::fill_n(nbr.get(), 4 * count, -1);

        auto key = [&](size_t i) -> Key { return {ent_geo(ent(i)), ray_id(i), path(i)}; };
        // Chain indices into main, keeping keys in the input columns. This
        // avoids allocating a node and copying a key for every direct ray at
        // every bounce. Always compare all three fields, even on a direct hit.
        size_t buckets = 1;
        unsigned bits = 0;
        while (buckets < count) {
            buckets *= 2;
            ++bits;
        }
        std::vector<Int> heads(buckets, -1), next(count, -1);
        auto lookup = [&](size_t i) -> Int & {
            const auto target = key(i);
            Int *slot = &heads[bucket(target, buckets - 1, bits)];
            while (*slot >= 0 && key(main[*slot]) != target)
                slot = &next[*slot];
            return *slot;
        };
        bool duplicates = false;
        for (size_t j = 0; j < count; ++j) {
            Int &slot = lookup(main[j]);
            if (slot < 0)
                slot = j;
            else
                duplicates = true;
        }
        for (size_t i = 0; i < n; ++i) {
            const Int role = ent_role(ent(i));
            if (role == 0) continue;
            const Int slot = lookup(i);
            if (slot < 0) continue;
            Int &match = nbr[4 * slot + role - 1];
            if (match < 0) match = i;  // first offset of this role wins
        }
        // Duplicate direct rows share the first row's offset matches.
        for (size_t j = 0; j < count; ++j) {
            const size_t slot = duplicates ? size_t(lookup(main[j])) : j;
            found[j] = true;
            for (size_t k = 0; k < 4; ++k) {
                nbr[4*j + k] = nbr[4*slot + k];
                if (nbr[4*j + k] < 0) found[j] = false;
            }
        }
    }
    return nb::make_tuple(as_array(main, {count}), as_array(nbr, {count, 4}), as_array(found, {count}));
}
} // namespace

void bind_focus(nb::module_ &m) {
    using namespace nb::literals;
    m.def("focus_neighbours", &focus_neighbours, "t"_a.noconvert(), "ray_id"_a.noconvert(),
          "path"_a.noconvert(), "ent"_a.noconvert(), "ent_geo"_a.noconvert(), "ent_role"_a.noconvert(),
          "gorder"_a.noconvert());
}
