// Carried launch axes and reflection counts. Preserve the operation order in engine/kernels.py.
#include "buffers.h"
#include "parallel.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace nb = nanobind;
namespace {
using Int = std::int64_t;
using om::Array;
using om::overlaps;
using Axes = Array<const double, -1, 3>;
using Output = Array<double, -1, 3>;
using Flags = Array<const bool, -1>;
using Indices = Array<const Int, -1>;

template <typename A, typename... Inputs>
void check_output(const A &out, const Inputs &... inputs) {
    if ((overlaps(out, inputs) || ...))
        throw nb::value_error("Output buffers must be disjoint from inputs and each other");
}

template <typename... Arrays>
void check_rows(size_t n, const Arrays &... rows) {
    if (((rows.shape(0) != n) || ...))
        throw nb::value_error("Expected one row per ray");
    if (((reinterpret_cast<std::uintptr_t>(rows.data()) % alignof(decltype(*rows.data())) != 0) || ...))
        throw nb::value_error("Expected aligned ray buffers");
}

inline void carry_one(const double *v, const double *in, const double *dest, bool reflected, double *out) {
    double x = v[0], y = v[1], z = v[2];
    if (reflected) {
        const double mx = dest[0] - in[0], my = dest[1] - in[1], mz = dest[2] - in[2];
        const double mm = mx * mx + my * my + mz * mz;
        if (mm > 0.) {
            const double s = 2. * (x * mx + y * my + z * mz) / mm;
            x -= s * mx;
            y -= s * my;
            z -= s * mz;
        }
    } else {
        const double s = x * dest[0] + y * dest[1] + z * dest[2];
        x -= s * dest[0];
        y -= s * dest[1];
        z -= s * dest[2];
    }
    const double norm = std::sqrt(x * x + y * y + z * z);
    out[0] = norm > 0. ? x / norm : v[0];
    out[1] = norm > 0. ? y / norm : v[1];
    out[2] = norm > 0. ? z / norm : v[2];
}

// NumPy bool arrays may contain true bytes other than 1.
const unsigned char *bytes(Flags const &flags) {
    return reinterpret_cast<const unsigned char *>(flags.data());
}

void carry(Axes v, Axes in, Axes dest, Flags reflected, Output out, size_t workers) {
    const size_t n = v.shape(0);
    check_rows(n, v, in, dest, reflected, out);
    check_output(out, v, in, dest, reflected);
    if (!workers)
        throw nb::value_error("Expected a positive worker count");
    nb::gil_scoped_release release;
    om::parallel_for(n, n < 16384 ? 1 : workers, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i)
            carry_one(v.data()+3*i, in.data()+3*i, dest.data()+3*i, bytes(reflected)[i], out.data()+3*i);
    });
}

void turn(Indices counts, Axes v, Axes in, Axes dest, Array<const std::int8_t, -1> status, Indices best_k,
          Indices geo, Flags tir, Array<const Int, -1, -1, -1> si, Array<Int, -1> next, Output out, size_t workers) {
    const size_t n = v.shape(0), surfaces = si.shape(1);
    check_rows(n, counts, v, in, dest, status, best_k, geo, tir, next, out);
    check_output(out, counts, v, in, dest, status, best_k, geo, tir, si, next);
    check_output(next, counts, v, in, dest, status, best_k, geo, tir, si);
    if (!workers || !si.shape(2) || reinterpret_cast<std::uintptr_t>(si.data()) % alignof(Int))
        throw nb::value_error("Expected positive worker count and aligned surface table with a kind column");
    nb::gil_scoped_release release;
    // Check each row before use. Exceptions must stay on the calling thread.
    std::atomic<bool> bad_geo{false}, overflow{false};
    // engine.kernels status codes, packed SI column and surface kinds.
    constexpr int continues = 0, diffracted = 12, i_kind = 0, mirror = 1, phase_mirror = 10;
    om::parallel_for(n, n < 16384 ? 1 : workers, [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
            const Int g = geo.data()[i];
            if (g < 0 || static_cast<size_t>(g) >= si.shape(0)) {
                bad_geo.store(true, std::memory_order_relaxed);
                return;
            }
            const Int k = best_k.data()[i];
            bool turned = bytes(tir)[i];
            // Negative indices denote misses. Hardware indices start at surfaces.
            if (!turned && k >= 0 && static_cast<size_t>(k) < surfaces &&
                (status.data()[i] == continues || status.data()[i] == diffracted)) {
                const Int kind = si(g, k, i_kind);
                turned = kind == mirror || kind == phase_mirror;
            }
            if (turned && counts.data()[i] == std::numeric_limits<Int>::max()) {
                overflow.store(true, std::memory_order_relaxed);
                return;
            }
            next.data()[i] = counts.data()[i] + turned;
            carry_one(v.data()+3*i, in.data()+3*i, dest.data()+3*i, turned, out.data()+3*i);
        }
    });
    if (bad_geo)
        throw std::invalid_argument("Geometry index outside surface table");
    if (overflow)
        throw std::overflow_error("Reflection count cannot be incremented");
}
} // namespace

void bind_turn(nb::module_ &m) {
    using namespace nb::literals;
    m.def("carry", &carry, "v"_a.noconvert(), "d_in"_a.noconvert(), "d_out"_a.noconvert(),
          "reflected"_a.noconvert(), "out"_a.noconvert(), "workers"_a);
    m.def("turn", &turn, "n_refl"_a.noconvert(), "v"_a.noconvert(), "d_in"_a.noconvert(), "d_out"_a.noconvert(),
          "status"_a.noconvert(), "best_k"_a.noconvert(), "geo"_a.noconvert(), "tir"_a.noconvert(),
          "SI"_a.noconvert(), "out_refl"_a.noconvert(), "out"_a.noconvert(), "workers"_a);
}
