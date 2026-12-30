// Rasterize a mapped pupil in its original connectivity, never across an obstructed region.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace om::mesh {
using Complex = std::complex<double>;
struct Mesh {
    const double *x, *y;
    const uint8_t *mask;
    size_t rows, cols;
    int orientation = 0;

    // Every corner of a bilinear cell must have the same orientation. Checking only
    // the determinant at each sample would miss folds hidden by centred differences.
    double area(double a, double b, double c, double d) {
        const double det = a*d - b*c;
        if (!std::isfinite(det) || std::abs(det) <= 1e-12 * std::max(a*a + b*b, c*c + d*d))
            throw std::invalid_argument("Singular pupil map. Refine the grid or check for a caustic.");
        const int sign = det > 0 ? 1 : -1;
        if (orientation && orientation != sign)
            throw std::invalid_argument("Folded pupil map. Surface propagation requires a single-valued pupil.");
        orientation = sign;
        return det;
    }
};

inline void jacobian(Mesh m,double pitch,double* result) {
    for (size_t i = 0; i < m.rows * m.cols; ++i) {
        result[i] = 0.;
        if (!m.mask[i])
            continue;
        const size_t col = i % m.cols, row = i / m.cols;
        const size_t l = col && m.mask[i-1] ? i-1 : i;
        const size_t r = col+1 < m.cols && m.mask[i+1] ? i+1 : i;
        const size_t b = row && m.mask[i-m.cols] ? i-m.cols : i;
        const size_t t = row+1 < m.rows && m.mask[i+m.cols] ? i+m.cols : i;
        if (r == l || b == t)
            continue;
        // Compare all incident triangles including one-sided aperture boundaries.
        for (size_t h : {l, r}) {
            if (h == i)
                continue;
            const double sh = h == l ? -1. : 1.;
            for (size_t v : {b, t}) {
                if (v == i)
                    continue;
                const double sv = v == b ? -1. : 1.;
                m.area(sh*(m.x[h]-m.x[i]), sh*(m.y[h]-m.y[i]), sv*(m.x[v]-m.x[i]), sv*(m.y[v]-m.y[i]));
            }
        }
        const double area = m.area(m.x[r]-m.x[l], m.y[r]-m.y[l], m.x[t]-m.x[b], m.y[t]-m.y[b]);
        result[i] = std::abs(area) / (pitch * pitch * (r-l) * ((t-b) / m.cols));
    }
    if (!m.orientation)
        throw std::invalid_argument("No resolved pupil cells. Check aperture, alignment and sampling.");
}

inline double phase_step(Complex a, Complex b) {
    return std::arg(std::conj(a) * b);
}

inline void remap(Mesh m,const Complex* f,double origin,double pitch,size_t n,Complex* output,
                  const double* path=nullptr,const uint8_t* lit=nullptr,double half_wave=0) {
    std::vector<size_t> owner(n*n, 0);
    // The two edges from a follow the input axes. A diagonal can exceed a
    // half wave even when both individually sampled phase steps are resolved.
    auto triangle = [&](size_t a, size_t b, size_t c) {
        const double bx = m.x[b]-m.x[a], by = m.y[b]-m.y[a];
        const double cx = m.x[c]-m.x[a], cy = m.y[c]-m.y[a];
        const double det = m.area(bx, by, cx, cy);
        // Resolve the Cartesian gradient on the actual raster triangle.
        // A rotated edge can hide an aliased phase ramp on the output grid.
        if (lit && lit[a] && lit[b] && lit[c]) {
            const double db = path[b]-path[a], dc = path[c]-path[a];
            const double slope = std::max(std::abs(db*cy-by*dc),std::abs(bx*dc-db*cx));
            if (!(slope*pitch < std::abs(det)*half_wave))
                throw std::invalid_argument("Projected pupil phase exceeds Nyquist. Increase grid sampling.");
        }
        const double inv = 1 / det;
        constexpr double eps = 1e-9;
        auto lo = [&](const double *axis) {
            return std::max(0., std::ceil((std::min({axis[a], axis[b], axis[c]}) - origin) / pitch - eps));
        };
        auto hi = [&](const double *axis) {
            return std::min(double(n-1), std::floor((std::max({axis[a], axis[b], axis[c]}) - origin) / pitch + eps));
        };
        double x0 = lo(m.x), x1 = hi(m.x), y0 = lo(m.y), y1 = hi(m.y);
        if (x0 > x1 || y0 > y1)
            return;
        for (size_t j = size_t(y0); j <= size_t(y1); ++j) {
            const double dy = (origin - m.y[a]) + pitch * j;
            for (size_t i = size_t(x0); i <= size_t(x1); ++i) {
                const double dx = (origin - m.x[a]) + pitch * i;
                const double u = (cy*dx - cx*dy) * inv, v = (bx*dy - by*dx) * inv, w = 1-u-v;
                if (u < -eps || v < -eps || w < -eps)
                    continue;
                const size_t k = j*n + i;
                // Shared edges and vertices have the same lowest contributing vertex.
                const size_t none = m.rows * m.cols;
                const size_t label = 1 + std::min({w > eps ? a : none, u > eps ? b : none, v > eps ? c : none});
                if (owner[k]) {
                    if (owner[k] != label)
                        throw std::invalid_argument("Overlapping pupil sheets cannot share a single field map.");
                    continue;
                }
                owner[k] = label;
                const double amplitude = w*std::abs(f[a]) + u*std::abs(f[b]) + v*std::abs(f[c]);
                const double phase = std::arg(f[a]) + u*phase_step(f[a], f[b]) + v*phase_step(f[a], f[c]);
                output[k] = std::polar(std::max(0., amplitude), phase);
            }
        }
    };
    for (size_t row = 0; row+1 < m.rows; ++row) {
        for (size_t col = 0; col+1 < m.cols; ++col) {
            const size_t a = row*m.cols + col, b = a+1, d = a+m.cols, c = d+1;
            if (m.mask[b] && m.mask[d]) {
                if (m.mask[a])
                    triangle(a,b,d);
                if (m.mask[c])
                    triangle(c,d,b);
            } else if (m.mask[a] && m.mask[c]) {
                if (m.mask[b])
                    triangle(b,c,a);
                if (m.mask[d])
                    triangle(d,a,c);
            }
        }
    }
    if (!m.orientation)
        throw std::invalid_argument("No valid pupil triangles to remap.");
}
}
