// Plane crossings and trace power summaries, in trace_power.py accumulation order.
#include "bindings/owned.h"
#include "core/physics.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace {
using om::Array;
using om::check_rows;
using physics::I;
using Indices = Array<const I, -1>;
using Starts = Array<const I, -1, -1>;
using Scalars = Array<const double, -1>;
using Vectors = Array<const double, -1, 3>;
using Mask = Array<const bool, -1>;
constexpr I abs_forward = physics::DIFFRACTED + 1, abs_backward = abs_forward + 1;
constexpr I loss_positive = abs_backward + 1, loss_negative = loss_positive + 1;
constexpr I pruned = loss_negative + 1;
using Flux = Array<double, -1, -1, -1, -1, pruned + 1>;
using Planes = Array<double, -1, -1, -1, -1, 2>;

template <class Output, class... Other>
void check_inputs(const Output &out, Starts const &starts, Indices const &roles, Indices const &entry,
                  Indices const &ray, Indices const &order, Scalars const &power, const Other &...other) {
    check_rows(roles.size(), starts, roles, out);
    check_rows(entry.size(), entry, ray, order, power);
    if (out.shape(1) != starts.shape(1))
        throw nb::value_error("Expected one power column per source");
    auto overlaps = [&](const auto &...a) { return (om::overlaps(out, a) || ...); };
    if (overlaps(starts, roles, entry, ray, order, power, other...))
        throw nb::value_error("Power totals must be disjoint from inputs");
    for (size_t e = 0; e < roles.size(); ++e) {
        if (roles(e)) continue;
        if (!starts.shape(1)) throw nb::value_error("No sources for launch entry");
        const I *begin = starts.data() + e * starts.shape(1);
        if (!std::is_sorted(begin, begin + starts.shape(1)))
            throw nb::value_error("Expected sorted source starts");
    }
}

inline size_t source(const Starts &starts, size_t e, I ray) {
    const I *first = starts.data() + e * starts.shape(1);
    const I *next = std::upper_bound(first, first + starts.shape(1), ray);
    if (next == first) throw std::invalid_argument("Ray precedes first source");
    return next - first - 1;
}

inline bool launch(const Indices &roles, size_t e) {
    if (e >= roles.size()) throw std::invalid_argument("Invalid power entry");
    return roles(e) == 0;
}

void tally_planes(Array<const double, -1, 9> table, Starts starts, Indices roles, Indices entry, Indices ray,
                  Indices order, Scalars power, Vectors pos, Vectors direction, Indices hit, Scalars distance,
                  double escape_length, Planes out) {
    check_inputs(out, starts, roles, entry, ray, order, power, table, pos, direction, hit, distance);
    check_rows(entry.size(), pos, direction, hit, distance);
    check_rows(out.shape(2), table);
    nb::gil_scoped_release release;
    for (size_t i = 0; i < entry.size(); ++i) {
        const size_t e = entry(i);
        if (!launch(roles, e)) continue;
        if (size_t(order(i)) >= out.shape(3)) throw std::invalid_argument("Invalid plane ghost order");
        const double horizon = hit(i) >= 0 ? distance(i) : escape_length;
        const double dx = direction(i, 0), dy = direction(i, 1), dz = direction(i, 2);
        for (size_t j = 0; j < table.shape(0); ++j) {
            const double *p = table.data() + 9*j;
            const double px = pos(i, 0)-p[0], py = pos(i, 1)-p[1], pz = pos(i, 2)-p[2];
            const double start = px*p[3] + py*p[4] + pz*p[5];
            const double rate = dx*p[3] + dy*p[4] + dz*p[5];
            const double end = start + rate*horizon;
            if (!((start < -1e-9 && end >= -1e-9) || (start > 1e-9 && end <= 1e-9))) continue;
            const double t = -start/rate;
            const double rx = px+t*dx, ry = py+t*dy, rz = pz+t*dz;
            const double radial_sq = rx*rx + ry*ry + rz*rz;
            if (radial_sq > p[7]*p[7]) continue;
            const bool allowed = radial_sq <= p[6]*p[6] && (p[8] == 0 || p[8]*rate > 0);
            out(e, source(starts, e, ray(i)), j, order(i), allowed ? 0 : 1) += power(i);
        }
    }
}

inline void add(Flux &out, const Starts &starts, size_t e, I ray, I order, I surface, I code, double power) {
    if (size_t(order) >= out.shape(2) || surface < -1 || surface >= I(out.shape(3)) - 1 ||
        size_t(code) >= out.shape(4))
        throw std::invalid_argument("Invalid power order, destination or event code");
    out(e, source(starts, e, ray), order, surface+1, code) += power;
}

void flux_bounce(Starts starts, Indices roles, Indices geometry, Array<const double, -1, -1, 3> normal,
                 Indices entry, Indices ray, Indices order, Array<const std::int8_t, -1> status, Indices surface,
                 Indices last, Scalars power, Vectors direction, Mask keep, Scalars new_power, Indices parent,
                 Scalars child_power, Indices child_order, Mask made, Flux out) {
    check_inputs(out, starts, roles, entry, ray, order, power, geometry, normal, status, surface, last, direction,
                 keep, new_power, parent, child_power, child_order, made);
    check_rows(roles.size(), geometry);
    check_rows(normal.shape(0), normal);
    check_rows(entry.size(), status, surface, last, direction, keep, new_power);
    check_rows(parent.size(), parent, child_power, child_order, made);
    nb::gil_scoped_release release;
    const auto *kept = reinterpret_cast<const unsigned char *>(keep.data());
    const auto *created = reinterpret_cast<const unsigned char *>(made.data());
    // Every proposed child contributes to the balance. Record pruned children separately.
    std::vector<double> children(entry.size());
    for (size_t i = 0; i < parent.size(); ++i) {
        if (size_t(parent(i)) >= entry.size()) throw std::invalid_argument("Invalid child parent");
        children[parent(i)] += child_power(i);
    }
    for (size_t i = 0; i < entry.size(); ++i) {
        const size_t e = entry(i);
        if (!launch(roles, e)) continue;
        const double amount = kept[i] ? power(i) - new_power(i) - children[i] : power(i);
        if (std::abs(amount) <= std::abs(power(i))*1e-12) continue;
        I k = surface(i), code = status(i);
        if (kept[i]) {
            code = amount > 0 ? loss_positive : loss_negative;
        } else if (code == physics::ESCAPED) {
            k = last(i);
        } else if (code == physics::ABSORBED) {
            const size_t g = geometry(e);
            if (g >= normal.shape(0) || size_t(k) >= normal.shape(1))
                throw std::invalid_argument("Invalid absorber normal");
            const double facing = normal(g, k, 0)*direction(i, 0) + normal(g, k, 1)*direction(i, 1)
                                  + normal(g, k, 2)*direction(i, 2);
            if (facing > 0) code = abs_forward;
            else if (facing < 0) code = abs_backward;
        }
        add(out, starts, e, ray(i), order(i), k, code, amount);
    }
    for (size_t kid = 0; kid < parent.size(); ++kid) {
        if (created[kid] || child_power(kid) <= 0) continue;
        const size_t i = parent(kid), e = entry(i);
        if (launch(roles, e))
            add(out, starts, e, ray(i), child_order(kid), surface(i), pruned, child_power(kid));
    }
}

void flux_unresolved(Starts starts, Indices roles, Indices entry, Indices ray, Indices order, Indices last,
                     Scalars power, Flux out) {
    check_inputs(out, starts, roles, entry, ray, order, power, last);
    check_rows(entry.size(), last);
    nb::gil_scoped_release release;
    for (size_t i = 0; i < entry.size(); ++i) {
        const size_t e = entry(i);
        if (launch(roles, e)) add(out, starts, e, ray(i), order(i), last(i), pruned, power(i));
    }
}
} // namespace

void bind_trace_power(nb::module_ &m) {
    using namespace nb::literals;
    m.def("tally_planes", &tally_planes, "table"_a.noconvert(), "starts"_a.noconvert(), "roles"_a.noconvert(),
          "entry"_a.noconvert(), "ray"_a.noconvert(), "order"_a.noconvert(), "power"_a.noconvert(),
          "pos"_a.noconvert(), "direction"_a.noconvert(), "hit"_a.noconvert(), "distance"_a.noconvert(),
          "escape_length"_a, "out"_a.noconvert());
    m.def("flux_bounce", &flux_bounce, "starts"_a.noconvert(), "roles"_a.noconvert(), "geometry"_a.noconvert(),
          "normal"_a.noconvert(), "entry"_a.noconvert(), "ray"_a.noconvert(), "order"_a.noconvert(),
          "status"_a.noconvert(), "surface"_a.noconvert(), "last"_a.noconvert(), "power"_a.noconvert(),
          "direction"_a.noconvert(), "keep"_a.noconvert(), "new_power"_a.noconvert(), "parent"_a.noconvert(),
          "child_power"_a.noconvert(), "child_order"_a.noconvert(), "made"_a.noconvert(), "out"_a.noconvert());
    m.def("flux_unresolved", &flux_unresolved, "starts"_a.noconvert(), "roles"_a.noconvert(),
          "entry"_a.noconvert(), "ray"_a.noconvert(), "order"_a.noconvert(), "last"_a.noconvert(),
          "power"_a.noconvert(), "out"_a.noconvert());
}
