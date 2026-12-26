// The traversal order and the focus test follow wave/phases.py.
#include "buffers.h"
#include "complex_math.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace nb = nanobind;
namespace {
using om::Array;
using Int = std::int64_t;
using Complex = std::complex<double>;
using Indices = Array<const Int, -1>;
using Rays = Array<const double, -1, 3>;
using Scalars = Array<const double, -1>;

template <typename Output, typename... Inputs>
void check_buffers(const Output &out, const Inputs &... inputs) {
    if ((om::overlaps(out, inputs) || ...))
        throw nb::value_error("Phase output must be disjoint from inputs");
    auto aligned = [](const auto &a) {
        return reinterpret_cast<std::uintptr_t>(a.data()) % alignof(decltype(*a.data())) == 0;
    };
    if (!aligned(out) || !(aligned(inputs) && ...))
        throw nb::value_error("Expected aligned phase buffers");
}

void flood_signs(Indices start, Indices nbr, Array<const Complex, -1> c, Indices order,
                 Array<std::int8_t, -1> sign) {
    const size_t n = c.size();
    check_buffers(sign, start, nbr, c, order);
    if (start.size() != n + 1 || order.size() != n || sign.size() != n ||
        start(0) != 0 || start(n) != static_cast<Int>(nbr.size()))
        throw nb::value_error("Invalid beamlet graph dimensions");

    nb::gil_scoped_release release;
    for (size_t i = 0; i < n; ++i)
        if (start(i) > start(i+1) || order(i) < 0 || order(i) >= n)
            throw nb::value_error("Invalid graph offsets or root index");
    for (size_t i = 0; i < nbr.size(); ++i)
        if (nbr(i) < 0 || nbr(i) >= n)
            throw nb::value_error("Invalid beamlet neighbour index");

    std::vector<Int> queue(n);
    for (size_t i = 0; i < n; ++i)
        sign(i) = c(i) == Complex{} ? 1 : 0;
    for (size_t k = 0; k < n; ++k) {
        const Int root = order(k);
        if (sign(root)) continue;
        sign(root) = 1;
        queue[0] = root;
        size_t tail = 1;
        for (size_t head = 0; head < tail; ++head) {
            const Int i = queue[head];
            const Complex ci = c(i) * double(sign(i));
            for (Int e = start(i); e < start(i+1); ++e) {
                const Int j = nbr(e);
                if (sign(j)) continue;
                sign(j) = c(j).real() * ci.real() + c(j).imag() * ci.imag() >= 0 ? 1 : -1;
                queue[tail++] = j;
            }
        }
    }
}

void count_foci(Rays pos, Rays direc, Scalars t, Indices main, Array<const Int, -1, 4> nbr,
                Array<const bool, -1> found, Scalars curv, double eps_p, double eps_d, double feps,
                Array<Int, -1> out) {
    const size_t n = pos.shape(0), m = main.size();
    check_buffers(out, pos, direc, t, main, nbr, found, curv);
    if (direc.shape(0) != n || t.size() != n || curv.size() != n ||
        nbr.shape(0) != m || found.size() != m || out.size() != m)
        throw nb::value_error("Incorrect focus buffer dimensions");

    nb::gil_scoped_release release;
    const auto *present = reinterpret_cast<const unsigned char *>(found.data());
    for (size_t i = 0; i < m; ++i) {
        if (main(i) < 0 || main(i) >= n)
            throw nb::value_error("Invalid main ray index");
        if (!present[i]) continue;  // Missing neighbours use a -1 sentinel.
        if (eps_p == 0 || eps_d == 0)
            throw nb::value_error("Zero launch offset");
        for (int k = 0; k < 4; ++k)
            if (nbr(i,k) < 0 || nbr(i,k) >= n)
                throw nb::value_error("Invalid neighbouring ray index");
    }
    for (size_t i = 0; i < m; ++i) {
        out(i) = 0;
        if (!present[i]) continue;
        const Int s = main(i);
        const double dx = direc(s,0), dy = direc(s,1), dz = direc(s,2);
        // Construct the transverse basis a, b = d x a.
        double ax = std::abs(dx) < 0.9 ? 1. : 0., ay = 1. - ax;
        const double dot = ax * dx + ay * dy;
        ax -= dot * dx;
        ay -= dot * dy;
        double az = -dot * dz;
        const double norm = std::sqrt(ax * ax + ay * ay + az * az);
        if (norm == 0) throw nb::value_error("Degenerate transverse basis");
        ax /= norm;
        ay /= norm;
        az /= norm;
        const double bx = dy * az - dz * ay, by = dz * ax - dx * az, bz = dx * ay - dy * ax;
        double P[2][4], D[2][4];
        for (int k = 0; k < 4; ++k) {
            const Int j = nbr(i,k);
            const double e = k < 2 ? eps_p : eps_d;
            double px = (pos(j,0) - pos(s,0)) / e, py = (pos(j,1) - pos(s,1)) / e, pz = (pos(j,2) - pos(s,2)) / e;
            const double qx = (direc(j,0) - dx) / e, qy = (direc(j,1) - dy) / e, qz = (direc(j,2) - dz) / e;
            const double along = px * dx + py * dy + pz * dz;
            px -= along * dx;
            py -= along * dy;
            pz -= along * dz;
            P[0][k] = px * ax + py * ay + pz * az;
            P[1][k] = px * bx + py * by + pz * bz;
            D[0][k] = qx * ax + qy * ay + qz * az;
            D[1][k] = qx * bx + qy * by + qz * bz;
        }
        // Complex transfer matrices and eigenvalues of M^-1 N.
        Complex M[2][2], N[2][2];
        for (int r = 0; r < 2; ++r)
            for (int k = 0; k < 2; ++k) {
                M[r][k] = {P[r][k] + curv(s) * P[r][k+2], feps * P[r][k+2]};
                N[r][k] = {D[r][k] + curv(s) * D[r][k+2], feps * D[r][k+2]};
            }
        const Complex det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
        if (det == Complex{} || !std::isfinite(std::abs(det))) continue;
        const Complex k00 = om::divide(M[1][1] * N[0][0] - M[0][1] * N[1][0], det);
        const Complex k01 = om::divide(M[1][1] * N[0][1] - M[0][1] * N[1][1], det);
        const Complex k10 = om::divide(M[0][0] * N[1][0] - M[1][0] * N[0][0], det);
        const Complex k11 = om::divide(M[0][0] * N[1][1] - M[1][0] * N[0][1], det);
        const Complex tr = (k00 + k11) / 2.;
        const Complex root = std::sqrt(tr * tr - (k00 * k11 - k01 * k10));
        out(i) = (1. + t(s) * (tr + root).real() < 0) + (1. + t(s) * (tr - root).real() < 0);
    }
}
} // namespace

void bind_phases(nb::module_ &m) {
    using namespace nb::literals;
    m.def("flood_signs", &flood_signs, "start"_a.noconvert(), "nbr"_a.noconvert(), "c"_a.noconvert(),
          "order"_a.noconvert(), "sign"_a.noconvert());
    m.def("count_foci", &count_foci, "pos"_a.noconvert(), "direc"_a.noconvert(), "t"_a.noconvert(),
          "main"_a.noconvert(), "nbr"_a.noconvert(), "found"_a.noconvert(), "curv"_a.noconvert(),
          "eps_p"_a, "eps_d"_a, "feps"_a, "out"_a.noconvert());
}
