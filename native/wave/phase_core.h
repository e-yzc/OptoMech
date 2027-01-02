#pragma once
#include "core/complex_math.h"
#include <cstdint>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <vector>

namespace optomech::phase {
using Int = std::int64_t;
using Complex = std::complex<double>;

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

// Resolve phase branches on the launch-neighbour graph in stable order.
template<class Visit, class Amplitudes, class Order, class Signs>
void flood(std::size_t n, const Visit& visit, const Amplitudes& c, const Order& order, const Signs& sign) {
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
            visit(i,[&](Int j) {
                if (sign(j)) return;
                sign(j) = c(j).real() * ci.real() + c(j).imag() * ci.imag() >= 0 ? 1 : -1;
                queue[tail++] = j;
            });
        }
    }
}

template<class Start, class Neighbours, class Amplitudes, class Order, class Signs>
void flood_signs(std::size_t n, const Start& start, const Neighbours& nbr, const Amplitudes& c,
                 const Order& order, const Signs& sign) {
    flood(n,[&](Int i, const auto& add) {
        for (Int e=start(i); e<start(i+1); ++e) add(nbr(e));
    },c,order,sign);
}

// The arrival table already stores every forward edge. Only build reverse
// edges when a phase cut might change a sign. Fill them from the back to
// restore the stable row order while reusing the prefix sums as cursors.
template<class Arrival, class Amplitudes, class Order, class Signs>
void arrival_signs(std::size_t n, std::size_t k, const Arrival& arrival, const Amplitudes& c,
                   const Order& order, const Signs& sign) {
    std::vector<std::size_t> starts(n+1);
    bool cut = false;
    for (std::size_t i=0; i<n; ++i) {
        for (std::size_t slot=0; slot<k; ++slot) {
            Int j = arrival(i,slot);
            if (j < 0) continue;
            if (std::size_t(j) >= n) throw std::invalid_argument("Beamlet neighbour out of range");
            ++starts[j];
            if (!cut && !(c(j).real()*c(i).real()+c(j).imag()*c(i).imag() >= 0)) cut = true;
        }
    }
    if (!cut) {
        for (std::size_t i=0; i<n; ++i) sign(i)=1;
        return;
    }
    std::partial_sum(starts.begin(),starts.end(),starts.begin());
    auto walk = [&](auto index) {
        std::vector<decltype(index)> reverse(starts.back());
        for (std::size_t i=n; i-- > 0;)
            for (std::size_t slot=k; slot-- > 0;) {
                Int j = arrival(i,slot);
                if (j >= 0) reverse[--starts[j]]=static_cast<decltype(index)>(i);
            }
        flood(n,[&](Int i, const auto& add) {
            for (std::size_t slot=0; slot<k; ++slot) {
                Int j=arrival(i,slot);
                if (j >= 0) add(j);
            }
            for (auto e=starts[i]; e<starts[i+1]; ++e) add(reverse[e]);
        },c,order,sign);
    };
    if (n <= std::numeric_limits<std::uint32_t>::max()) walk(std::uint32_t{});
    else walk(Int{});
}

// Number of line foci on a main ray segment from its four launch differentials.
template<class Pos, class Direction, class Distance, class Neighbours, class Curvature>
Int foci(const Pos& pos, const Direction& direc, const Distance& t, Int s, const Neighbours& nbr, const Curvature& curv,
         double eps_p, double eps_d, double feps) {
    const double dx = direc(s,0), dy = direc(s,1), dz = direc(s,2);
    // Construct the transverse basis a, b = d x a.
    double ax = std::abs(dx) < 0.9 ? 1. : 0., ay = 1. - ax;
    const double dot = ax * dx + ay * dy;
    ax -= dot * dx;
    ay -= dot * dy;
    double az = -dot * dz;
    const double norm = std::sqrt(ax * ax + ay * ay + az * az);
    if (norm == 0) throw std::invalid_argument("Degenerate transverse basis");
    ax /= norm;
    ay /= norm;
    az /= norm;
    const double bx = dy * az - dz * ay, by = dz * ax - dx * az, bz = dx * ay - dy * ax;
    double P[2][4], D[2][4];
    for (int k = 0; k < 4; ++k) {
        const Int j = nbr(k);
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
    if (det == Complex{} || !std::isfinite(std::abs(det))) return 0;
    const Complex k00 = om::divide(M[1][1] * N[0][0] - M[0][1] * N[1][0], det);
    const Complex k01 = om::divide(M[1][1] * N[0][1] - M[0][1] * N[1][1], det);
    const Complex k10 = om::divide(M[0][0] * N[1][0] - M[1][0] * N[0][0], det);
    const Complex k11 = om::divide(M[0][0] * N[1][1] - M[1][0] * N[0][1], det);
    const Complex tr = (k00 + k11) / 2.;
    const Complex root = std::sqrt(tr * tr - (k00 * k11 - k01 * k10));
    return (1. + t(s) * (tr + root).real() < 0) + (1. + t(s) * (tr - root).real() < 0);
}
} // namespace optomech::phase
