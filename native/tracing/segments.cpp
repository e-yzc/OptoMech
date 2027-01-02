// Stable body / escape / surface grouping for the segment history (kernels.segments).
#include "bindings/buffers.h"
#include "bindings/owned.h"
#include "core/physics.h"

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>

namespace nb = nanobind;
namespace {
using om::Array;
using om::Owned;
using physics::I;
using Indices = Array<const I, -1>;
using Scalar = Array<const double, -1>;
using Vector = Array<const double, -1, 3>;

using om::check_rows;

nb::tuple segments(Indices ent, Indices ray_id, Scalar wl, Indices gorder, Vector pos, Vector dirs, Scalar best_t,
                   Indices best_k, Vector new_pos, Array<const std::int8_t, -1> status, Scalar opl, Scalar n_med,
                   Scalar power, Array<const std::int32_t, -1> first_clip, bool clipping, I surfaces,
                   Array<const double, -1, 6> efield, bool pol, Array<const bool, -1> recorded, bool chief,
                   Indices chief_keys, double escape_length, I bounce, bool report, bool compact) {
    const size_t n = ent.size();
    check_rows(n, ent, ray_id, wl, gorder, pos, dirs, best_t, best_k, new_pos, status, opl, n_med, power);
    if (clipping)
        check_rows(n, first_clip);
    if (pol)
        check_rows(n, efield);
    if (chief)
        check_rows(chief_keys.size(), chief_keys);
    if (surfaces < 0)
        throw nb::value_error("Expected nonnegative surface count");

    std::array<size_t, 6> counts{};
    std::unique_ptr<std::int8_t[]> group(new std::int8_t[n]);
    {
        nb::gil_scoped_release release;
        const auto *keep = reinterpret_cast<const unsigned char *>(recorded.data());
        const I *keys = chief_keys.data();
        if (chief && chief_keys.size() && !std::is_sorted(keys, keys + chief_keys.size()))
            throw std::invalid_argument("Expected sorted chief ray keys");
        for (size_t i = 0; i < n; ++i) {
            const size_t entry = ent(i);
            if (entry >= recorded.size())
                throw std::invalid_argument("Segment entry outside recording mask");
            group[i] = -1;
            if (!keep[entry] || (report && gorder(i) != 0))
                continue;
            if (chief) {
                // Compute the wrapping int64 key without signed overflow.
                const I key = static_cast<I>((std::uint64_t(entry) << 32) + std::uint64_t(ray_id(i)));
                if (!chief_keys.size() || !std::binary_search(keys, keys + chief_keys.size(), key))
                    continue;
            }
            const I k = best_k(i);
            int g = k >= surfaces ? 0 : k < 0 ? 1 : 2;
            if (compact && gorder(i) != 0)
                g += 3;
            group[i] = g;
            ++counts[g];
        }
    }

    std::array<size_t, 6> cursor{};
    for (size_t j = 1; j < cursor.size(); ++j)
        cursor[j] = cursor[j - 1] + counts[j - 1];
    // Compact ghosts only have the first nine columns, used for drawing.
    const size_t direct = cursor[3], m = cursor[5] + counts[5];
    Owned<I> entry(m), ray(m), surf(m), step(m), body(m), order(m);
    Owned<double> start(m, 3), end(m, 3), wavelength(m), path(direct), index(direct), weight(direct);
    Owned<std::int8_t> code(direct);
    Owned<std::int32_t> clip(direct);
    Owned<double> field(pol ? direct : 0, 6);
    {
        nb::gil_scoped_release release;
        // Scatter straight into stable output positions without a separate row permutation.
        for (size_t i = 0; i < n; ++i) {
            if (group[i] < 0)
                continue;
            const size_t r = cursor[group[i]]++;
            const I k = best_k(i);
            entry[r] = ent(i);
            ray[r] = ray_id(i);
            wavelength[r] = wl(i);
            step[r] = bounce;
            order[r] = gorder(i);
            surf[r] = k >= surfaces ? -2 : k < 0 ? -1 : k;
            body[r] = k >= surfaces ? k - surfaces : -1;
            for (size_t c = 0; c < 3; ++c) {
                start[3 * r + c] = pos(i, c);
                if (k >= surfaces)
                    end[3 * r + c] = pos(i, c) + best_t(i) * dirs(i, c);
                else if (k < 0)
                    end[3 * r + c] = pos(i, c) + dirs(i, c) * escape_length;
                else
                    end[3 * r + c] = new_pos(i, c);
            }
            if (r >= direct)
                continue;
            code[r] = k >= surfaces ? physics::BLOCKED : k < 0 ? physics::ESCAPED : status(i);
            path[r] = opl(i);
            index[r] = n_med(i);
            weight[r] = power(i);
            clip[r] = clipping ? first_clip(i) : -1;
            if (pol)
                std::copy_n(efield.data() + 6 * i, 6, field.data() + 6 * r);
        }
    }
    return nb::make_tuple(entry.array(), start.array(), end.array(), ray.array(), surf.array(), wavelength.array(),
                          step.array(), body.array(), order.array(), code.array(), path.array(), index.array(),
                          weight.array(), clip.array(), field.array());
}
} // namespace

void bind_segments(nb::module_ &m) {
    using namespace nb::literals;
    m.def("segments", &segments, "ent"_a.noconvert(), "ray_id"_a.noconvert(), "wl"_a.noconvert(),
          "gorder"_a.noconvert(), "pos"_a.noconvert(), "dirs"_a.noconvert(), "best_t"_a.noconvert(),
          "best_k"_a.noconvert(), "new_pos"_a.noconvert(), "status"_a.noconvert(), "opl"_a.noconvert(),
          "n_med"_a.noconvert(), "power"_a.noconvert(), "first_clip"_a.noconvert(), "clipping"_a, "S"_a,
          "efield"_a.noconvert(), "pol"_a, "recorded"_a.noconvert(), "chief"_a, "chief_keys"_a.noconvert(),
          "escape_length"_a, "bounce"_a, "report"_a, "compact"_a);
}
