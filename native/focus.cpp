// Match each finite direct ray to its four beamlet offsets, as in kernels.focus_neighbours.
#include "buffers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace nb = nanobind;
namespace {
using Int = std::int64_t;
using Indices = om::Array<const Int, -1>;
using Key = std::array<Int, 3>;  // scene, launch, path

struct KeyHash {
    size_t operator()(const Key &key) const noexcept {
        size_t h = 0;
        for (Int value : key)
            h = h * 0x9e3779b97f4a7c15ULL + static_cast<size_t>(value);
        return h;
    }
};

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
        std::unordered_map<Key, size_t, KeyHash> slots;
        slots.reserve(count);
        for (size_t j = 0; j < count; ++j)
            slots[key(main[j])] = j;
        for (size_t i = 0; i < n; ++i) {
            const Int role = ent_role(ent(i));
            if (role == 0) continue;
            const auto slot = slots.find(key(i));
            if (slot == slots.end()) continue;
            Int &match = nbr[4 * slot->second + role - 1];
            if (match < 0) match = i;  // first offset of this role wins
        }
        // Rows with the same key all share the matches stored on its last direct row.
        for (size_t j = 0; j < count; ++j) {
            const size_t slot = slots.size() == count ? j : slots.at(key(main[j]));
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
