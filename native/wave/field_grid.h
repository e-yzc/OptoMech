#pragma once

#include "core/parallel.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>

namespace om {
namespace grid {
using C = std::complex<double>;

inline C product(C a, C b) {
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

inline C phasor(C z) {
    const double r = std::exp(-z.imag());
    return {r * std::cos(z.real()), r * std::sin(z.real())};
}

inline double norm1(C z) { return std::abs(z.real()) + std::abs(z.imag()); }

struct Rows {
    size_t width;
    double hx, hy, error = 0;
    double xmin, xmax, ymin, ymax;

    // A common increment along each row, including grids rotated to the beam axes.
    // Each row uses its actual origin. Bound both the geometric error and, below,
    // the phase error it can create for a narrow or strongly tilted beamlet.
    bool fit(const double *pts, size_t m) {
        width = size_t(std::sqrt(double(m)));
        // Short rows seldom amortize the root solve and initial phasors.
        if (width < 32 || width * width != m) return false;
        const double span = double(width - 1);
        hx = (pts[2*(width-1)] - pts[0]) / span;
        hy = (pts[2*(width-1)+1] - pts[1]) / span;
        const double vx = (pts[2*(m-width)] - pts[0]) / span;
        const double vy = (pts[2*(m-width)+1] - pts[1]) / span;
        const double step = std::max(std::abs(hx), std::abs(hy));
        const double rise = std::max(std::abs(vx), std::abs(vy));
        if (!(std::abs(hx * vy - hy * vx) > 1e-8 * step * rise)) return false;
        xmin = xmax = pts[0];
        ymin = ymax = pts[1];
        for (size_t j = 0; j < m; j += width) {
            const double v = double(j / width);
            error = std::max({error, std::abs((pts[2*j] - pts[0]) - v*vx),
                             std::abs((pts[2*j+1] - pts[1]) - v*vy)});
            for (size_t u = 0; u < width; ++u) {
                const double x = pts[2*(j+u)], y = pts[2*(j+u)+1];
                if (!(std::abs(x) <= 1e12 && std::abs(y) <= 1e12)) return false;
                xmin = std::min(xmin, x);
                xmax = std::max(xmax, x);
                ymin = std::min(ymin, y);
                ymax = std::max(ymax, y);
                error = std::max({error, std::abs((x - pts[2*j]) - double(u)*hx),
                                 std::abs((y - pts[2*j+1]) - double(u)*hy)});
            }
        }
        const double scale = std::max({-xmin, xmax, -ymin, ymax});
        return error <= 16 * std::numeric_limits<double>::epsilon() * scale &&
               error <= 1e-8 * std::min(step, rise);
    }
};
} // namespace grid

// Returns false for direct evaluation, which overwrites even partially computed outputs.
template<bool Grad>
bool field_grid(const double *q, const double *p, const double *opl, const std::complex<double> *Q,
                const std::complex<double> *c, double k, const double *pts, std::complex<double> *E,
                std::complex<double> *dE, size_t n, size_t m, size_t workers) {
    using namespace grid;
    Rows rows;
    if (!n || !(k >= 1e-12 && k <= 1e12) || !rows.fit(pts, m)) return false;
    const size_t width = rows.width;
    const double h = rows.hx, l = rows.hy;
    double scale = 0;
    for (size_t i = 0; i < n; ++i) {
        const C xx = Q[4*i], xy = Q[4*i+1], yy = Q[4*i+3];
        const double x = std::max(std::abs(rows.xmin - q[2*i]), std::abs(rows.xmax - q[2*i]));
        const double y = std::max(std::abs(rows.ymin - q[2*i+1]), std::abs(rows.ymax - q[2*i+1]));
        // Reject ill-conditioned decay ellipses. Raw magnitude caps keep even
        // intermediate products finite on inputs unrelated to optical scenes.
        if (!(x <= 1e12 && y <= 1e12 && norm1(xx) <= 1e12 && norm1(xy) <= 1e12 && norm1(yy) <= 1e12 &&
              xy == Q[4*i+2] && xx.imag() > 0 && xx.imag()*yy.imag() > 1.00000001*xy.imag()*xy.imag()))
            return false;
        // Bound the absolute terms, including gradients and cancellation in the optical path.
        const double sx = k * (std::abs(p[2*i]) + norm1(xx)*x + norm1(xy)*y);
        const double sy = k * (std::abs(p[2*i+1]) + norm1(xy)*x + norm1(yy)*y);
        const double a = 0.5*k * ((xx.imag()*h + xy.imag()*l)*h + (xy.imag()*h + yy.imag()*l)*l);
        scale += norm1(c[i]);
        // 65536 limits absolute phase roundoff to order 1e-11 radians. Keep
        // row curvature away from zero (root conditioning) and bound each
        // change in decay inside the active interval (finite phasor ratios).
        if (!(scale <= 1e8 && sx + sy <= 1e10 && (sx + sy)*rows.error <= 4e-12 &&
              k*std::abs(opl[i]) + x*sx + y*sy <= 65536 && a >= 1e-12 && a <= 4))
            return false;
    }
    // Avoid underflow before a growing ratio can bring a term back into range.
    if (scale < 1e-200) return false;
    parallel_for(width, workers, [&](size_t begin, size_t end) {
        for (size_t j = begin*width; j < end*width; j += width) {
            std::fill_n(E+j, width, C{});
            if constexpr (Grad) std::fill_n(dE+2*j, 2*width, C{});
            for (size_t i = 0; i < n; ++i) {
                const C xx = Q[4*i], xy = Q[4*i+1], yy = Q[4*i+3];
                const double px = p[2*i], py = p[2*i+1];
                const C ax = xx*h + xy*l, ay = xy*h + yy*l;
                // Along a row the exponent is i(Au²+Bu+D). Clip only beyond 96
                // e-folds, with one extra for root rounding. Omitted magnitudes
                // are below 1e8 exp(-96) for E and 1e18 exp(-96) for each dE.
                const C A = (ax*h + ay*l)*(0.5*k);
                const double x = pts[2*j]-q[2*i], y = pts[2*j+1]-q[2*i+1];
                const double a = A.imag(), b = k*(ax.imag()*x + ay.imag()*y);
                const double d = (0.5*k)*((xx.imag()*x + xy.imag()*y)*x + (xy.imag()*x + yy.imag()*y)*y);
                const double disc = b*b - 4*a*(d-97);
                if (disc < 0) continue;
                const double root = std::sqrt(disc);
                const double lo = std::max(0., (-b-root)/(2*a));
                const double hi = std::min(double(width-1), (-b+root)/(2*a));
                if (lo > hi) continue;
                const size_t last = size_t(hi);
                const C second = phasor(2.*A);
                // The ratios of consecutive phasors themselves have a fixed ratio.
                // Restart from the actual sample to bound drift in both recurrences.
                constexpr size_t block = 24;
                for (size_t start = size_t(std::ceil(lo)); start <= last; start += block) {
                    const double dx = pts[2*(j+start)]-q[2*i], dy = pts[2*(j+start)+1]-q[2*i+1];
                    const C gx = xx*dx + xy*dy, gy = xy*dx + yy*dy;
                    const C D = (opl[i] + px*dx + py*dy + 0.5*(gx*dx + gy*dy))*k;
                    const C B = ((gx+px)*h + (gy+py)*l)*k;
                    C value = product(c[i], phasor(D)), ratio = phasor(A+B);
                    const size_t stop = std::min(start+block, last+1);
                    for (size_t u = start; u < stop; ++u) {
                        E[j+u] += value;
                        if constexpr (Grad) {
                            const double t = double(u-start);
                            dE[2*(j+u)] += product(value, gx + ax*t + px);
                            dE[2*(j+u)+1] += product(value, gy + ay*t + py);
                        }
                        value = product(value, ratio);
                        ratio = product(ratio, second);
                    }
                }
            }
            if constexpr (Grad)
                for (size_t u = 2*j; u < 2*(j+width); ++u)
                    dE[u] = product(dE[u], C(0,k));
        }
    });
    // Near a dark port, phase roundoff can dominate the small residual.
    // Recompute directly when cancellation amplifies errors by 1000x or more.
    for (size_t j = 0; j < m; ++j)
        if (norm1(E[j]) > 1e-3*scale) return true;
    return false;
}
} // namespace om
