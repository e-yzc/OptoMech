// Assemble the next bounce in the same stable order as kernels.regroup.
#include "buffers.h"
#include "owned.h"
#include "physics.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace {
using om::Array;
using om::Owned;
using physics::I;
using physics::NORD_MAX;
using Index = Array<const I, -1>;
using Codes = Array<const std::int8_t, -1>;
using Mask = Array<const bool, -1>;
using Scalar = Array<const double, -1>;
using Vector = Array<const double, -1, 3>;
using Field = Array<const double, -1, 6>;
using Orders = Array<const double, -1, NORD_MAX>;

using om::check_rows;

const unsigned char *bytes(const Mask &mask) {
    return reinterpret_cast<const unsigned char *>(mask.data());
}

std::vector<size_t> child_order(Index par, Index slot, Index src, Mask made, Index best, size_t order_slots) {
    std::vector<size_t> kids;
    kids.reserve(par.size());
    const size_t n = best.size(), proposals = par.size();
    size_t highest = 0, split = 0;
    for (size_t q = 0; q < proposals; ++q) {
        if (size_t(par(q)) >= n || size_t(slot(q)) >= NORD_MAX || (src(q) >= 0 && size_t(src(q)) >= order_slots))
            throw std::invalid_argument("Invalid child parent or diffraction slot");
        if (!bytes(made)[q])
            continue;
        const I surface = best(par(q));
        if (surface < 0)
            throw std::invalid_argument("Child parent did not hit a surface");
        highest = std::max(highest, size_t(surface));
        if (src(q) < 0)
            ++split;
        kids.push_back(q);
    }
    if (kids.size() < 2)
        return kids;

    // Offspring produces two sorted runs, reflected children then diffraction orders.
    auto earlier = [&](size_t a, size_t b) { return par(a) < par(b) || (par(a) == par(b) && slot(a) < slot(b)); };
    const auto mid = kids.begin() + split;
    if (!std::is_sorted(kids.begin(), mid, earlier) || !std::is_sorted(mid, kids.end(), earlier))
        throw std::invalid_argument("Children must be in parent and slot order within each run");
    std::inplace_merge(kids.begin(), mid, kids.end(), earlier);
    auto surface = [&](size_t q) { return best(par(q)); };
    // Avoid a scratch allocation proportional to the largest index for sparse scenes.
    if (highest > 1024 + kids.size() * 4) {
        std::stable_sort(kids.begin(), kids.end(), [&](size_t a, size_t b) { return surface(a) < surface(b); });
        return kids;
    }
    std::vector<size_t> starts(highest + 2), sorted(kids.size());
    for (size_t q : kids)
        ++starts[surface(q) + 1];
    for (size_t s = 0; s <= highest; ++s)
        starts[s + 1] += starts[s];
    for (size_t q : kids)
        sorted[starts[surface(q)]++] = q;
    return sorted;
}

nb::tuple regroup(Mask keep, size_t n_keep, Index par, Index slot, Index src, Mask made, Index best_k, Codes status,
                  I via_base, bool pol, size_t E, Vector new_pos, Vector new_dir, Scalar new_power, Scalar new_opl,
                  Scalar new_n, Index new_path, Index new_last, Field new_field, Scalar wl, Index wi, Scalar n_med,
                  Index ray_id, Index ent, Index via, Index gorder, Codes pcopy, Vector child_dir,
                  Scalar child_power, Index child_path, Field child_field,
                  Array<const double, -1, NORD_MAX, 3> odir, Orders opow, Orders oopl,
                  Array<const I, -1, NORD_MAX> opath, Array<const double, -1, NORD_MAX, 6> ofield) {
    const size_t n = keep.size(), slots = opow.size();
    check_rows(n, keep, best_k, status, new_pos, new_dir, new_power, new_opl, new_n, new_path, new_last, wl, wi,
               n_med, ray_id, ent, via, gorder, child_dir, child_power, child_path);
    check_rows(par.size(), par, slot, src, made);
    check_rows(opow.shape(0), odir, opow, oopl, opath, ofield);
    if (pol)
        check_rows(n, new_field, child_field, pcopy);
    if (n_keep > n || via_base <= 0 || E > size_t(std::numeric_limits<I>::max()) / sizeof(I))
        throw nb::value_error("Invalid kept count, ghost base or entry count");

    std::vector<size_t> kids, rows;
    {
        nb::gil_scoped_release release;
        kids = child_order(par, slot, src, made, best_k, slots);
        rows.reserve(n_keep + kids.size());
        for (size_t i = 0; i < n; ++i) {
            if (bytes(keep)[i])
                rows.push_back(i);
            if (size_t(ent(i)) >= E)
                throw std::invalid_argument("Entry index out of range");
        }
        if (rows.size() != n_keep)
            throw std::invalid_argument("Kept count does not match mask");
        for (auto q : kids) {
            if (size_t(par(q)) >= n)
                throw std::invalid_argument("Invalid child parent");
            rows.push_back(par(q));
        }
    }

    const size_t total = n_keep + kids.size();
    Owned<double> pos(total, 3), dir(total, 3), wavelength(total), power(total), opl(total), medium(total),
        field(pol ? total : 0, 6);
    Owned<I> wave_index(total), ray(total), path(total), entry(total), route(total), order(total), last(total),
        per_entry(E), parent(kids.size());
    Owned<std::int8_t> copy(pol ? total : 0), child_status(kids.size());
    {
        nb::gil_scoped_release release;
        std::fill_n(per_entry.data(), E, I(0));
        // Stream one column at a time. The kept prefix is often the entire batch.
        auto gather = [&](auto &out, const auto &in, size_t count) {
            auto *dst = out.data();
            const auto *src = in.data();
            for (size_t r = 0; r < count; ++r)
                dst[r] = src[rows[r]];
        };
        auto vectors = [&](auto &out, const auto &in, size_t count, auto width) {
            auto *dst = out.data();
            const auto *src = in.data();
            for (size_t r = 0; r < count; ++r)
                std::copy_n(src + width * rows[r], width, dst + width * r);
        };
        vectors(pos, new_pos, total, 3);
        gather(wavelength, wl, total);
        gather(wave_index, wi, total);
        gather(ray, ray_id, total);
        gather(entry, ent, total);
        gather(last, new_last, total);
        gather(route, via, total);
        gather(order, gorder, total);
        vectors(dir, new_dir, n_keep, 3);
        gather(power, new_power, n_keep);
        gather(opl, new_opl, n_keep);
        gather(path, new_path, n_keep);
        gather(medium, new_n, n_keep);
        if (pol) {
            gather(copy, pcopy, total);
            vectors(field, new_field, n_keep, 6);
        }
        for (size_t r = 0; r < total; ++r) {
            if (size_t(entry[r]) >= E)
                throw std::invalid_argument("Entry index out of range");
            ++per_entry[entry[r]];
        }
        for (size_t c = 0; c < kids.size(); ++c) {
            const size_t q = kids[c], r = n_keep + c, i = rows[r];
            const I s = src(q);
            if (s >= 0 && size_t(s) >= slots)
                throw std::invalid_argument("Invalid diffraction slot");
            parent[c] = i;
            child_status[c] = s < 0 ? status(i) : physics::DIFFRACTED;
            medium[r] = n_med(i);
            if (s < 0) {
                std::copy_n(child_dir.data() + 3 * i, 3, dir.data() + 3 * r);
                power[r] = child_power(i);
                opl[r] = new_opl(i);
                path[r] = child_path(i);
                if (pol)
                    std::copy_n(child_field.data() + 6 * i, 6, field.data() + 6 * r);
            } else {
                std::copy_n(odir.data() + 3 * s, 3, dir.data() + 3 * r);
                power[r] = opow.data()[s];
                opl[r] = oopl.data()[s];
                path[r] = opath.data()[s];
                if (pol)
                    std::copy_n(ofield.data() + 6 * s, 6, field.data() + 6 * r);
            }
            if (child_status[c] == physics::GHOST) {
                constexpr I max = std::numeric_limits<I>::max();
                if (order[r] < 0 || order[r] == max)
                    throw std::invalid_argument("Invalid ghost order");
                if (order[r] < 2 && best_k(i) < via_base - 1) {
                    const I mark = best_k(i) + 1, scale = order[r] ? via_base : 1;
                    if (mark > max / scale || route[r] > max - mark * scale)
                        throw std::invalid_argument("Ghost route cannot be represented");
                    route[r] += mark * scale;
                }
                ++order[r];
            }
        }
    }
    return nb::make_tuple(pos.array(), dir.array(), wavelength.array(), wave_index.array(), power.array(),
                          opl.array(), medium.array(), ray.array(), path.array(), entry.array(), route.array(),
                          order.array(), last.array(), field.array(), copy.array(), per_entry.array(),
                          parent.array(), child_status.array());
}
} // namespace

void bind_regroup(nb::module_ &m) {
    using namespace nb::literals;
    m.def("regroup", &regroup, "keep"_a.noconvert(), "n_keep"_a, "par"_a.noconvert(), "slot"_a.noconvert(),
          "src"_a.noconvert(), "made"_a.noconvert(), "best_k"_a.noconvert(), "status"_a.noconvert(), "via_base"_a,
          "pol"_a, "E"_a, "new_pos"_a.noconvert(), "new_dir"_a.noconvert(), "new_power"_a.noconvert(),
          "new_opl"_a.noconvert(), "new_n"_a.noconvert(), "new_path"_a.noconvert(), "new_last"_a.noconvert(),
          "new_field"_a.noconvert(), "wl"_a.noconvert(), "wi"_a.noconvert(), "n_med"_a.noconvert(),
          "ray_id"_a.noconvert(), "ent"_a.noconvert(), "via"_a.noconvert(), "gorder"_a.noconvert(),
          "pcopy"_a.noconvert(), "child_dir"_a.noconvert(), "child_power"_a.noconvert(), "child_path"_a.noconvert(),
          "child_field"_a.noconvert(), "odir"_a.noconvert(), "opow"_a.noconvert(), "oopl"_a.noconvert(),
          "opath"_a.noconvert(), "ofield"_a.noconvert());
}
