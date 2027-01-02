#pragma once

#include "core/complex_math.h"
#include "wave/field_core.h"
#include <algorithm>

namespace optomech::field {
struct Gaussian {
    std::array<double, 2> q, p;
    std::array<Complex, 4> Q; // symmetric curvature, row major
    Complex c;
    double opl;
};
struct Moments {
    Complex x, y, xx, xy, yy;
};

// Expand the quadratic phase at the detector origin. The pair kernel
// computes these terms once per beamlet and reuses them for all its pairs.
inline Complex pair_terms(const double *q, const double *p, const Complex *Q, double opl, Complex *lin) {
    const Complex x = Q[0] * q[0] + Q[1] * q[1];
    const Complex y = Q[2] * q[0] + Q[3] * q[1];
    lin[0] = p[0] - x;
    lin[1] = p[1] - y;
    return opl - (p[0] * q[0] + p[1] * q[1]) + 0.5 * (q[0] * x + q[1] * y);
}

inline Complex gouy_root(Complex z) {
    constexpr double pi = 3.14159265358979323846;
    double phase = std::arg(z);
    if (phase < -pi / 2) phase += 2 * pi;
    return std::polar(std::sqrt(std::abs(z)), 0.5 * phase);
}

// Closed-form integral of E_i conj(E_j) over the plane. Use the same
// eigenvalue branches and complex division order for single modes and sums.
inline Complex expanded_overlap(const Complex *Qi, const Complex *li, Complex ti, Complex ci,
                                const Complex *Qj, const Complex *lj, Complex tj, Complex cj, double k,
                                Moments* moments = nullptr) {
    constexpr double pi = 3.14159265358979323846;
    const Complex ik(0, k);
    const Complex a = -ik * (Qi[0] - std::conj(Qj[0]));
    const Complex cc = -ik * (Qi[1] - std::conj(Qj[1]));
    const Complex d = -ik * (Qi[3] - std::conj(Qj[3]));
    const Complex v0 = ik * (li[0] - std::conj(lj[0]));
    const Complex v1 = ik * (li[1] - std::conj(lj[1]));
    const Complex e = ik * (ti - std::conj(tj));
    const Complex det = a * d - cc * cc;
    if (moments) {
        // Singular projections have no finite-width Gaussian to integrate.
        const double size = std::max({std::abs(a),std::abs(cc),std::abs(d)});
        if (!std::isfinite(std::abs(det)) || !(std::abs(det) > 1e-12*(size*size))) {
            *moments = {};
            return 0.;
        }
        // The product Gaussian has covariance S = M^-1 and mean S v.
        const Complex x = om::divide(d*v0 - cc*v1, det), y = om::divide(a*v1 - cc*v0, det);
        *moments = {x, y, x*x + om::divide(d,det), x*y - om::divide(cc,det), y*y + om::divide(a,det)};
    }
    const Complex vSv = om::divide(d * v0 * v0 - 2.0 * cc * v0 * v1 + a * v1 * v1, det);
    const Complex half = (a + d) * 0.5;
    const Complex root = om::principal_root(half * half - det);
    const Complex den = gouy_root(half + root) * gouy_root(half - root);
    return om::divide(ci * std::conj(cj) * (2 * pi), den) * std::exp(0.5 * vSv + e);
}

inline Complex overlap(const Gaussian& a, const Gaussian& b, double k, Moments* moments = nullptr) {
    Complex la[2], lb[2];
    const Complex ta = pair_terms(a.q.data(), a.p.data(), a.Q.data(), a.opl, la);
    const Complex tb = pair_terms(b.q.data(), b.p.data(), b.Q.data(), b.opl, lb);
    return expanded_overlap(a.Q.data(), la, ta, a.c, b.Q.data(), lb, tb, b.c, k, moments);
}
} // namespace optomech::field
