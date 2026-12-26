#pragma once

#include <cmath>
#include <complex>

namespace om {
using Complex = std::complex<double>;

// Smith's complex division, as in the reference. Rounding in the exponent
// matters when translated beamlets have large linear and constant terms.
inline Complex divide(Complex x, Complex y) {
    const double a = x.real(), b = x.imag(), c = y.real(), d = y.imag();
    if (std::abs(c) >= std::abs(d)) {
        const double r = d / c, den = c + d * r;
        return {(a + b * r) / den, (b - a * r) / den};
    }
    const double r = c / d, den = c * r + d;
    return {(a * r + b) / den, (b * r - a) / den};
}

// Algorithm 312. Avoid a polar round trip near the negative real axis.
inline Complex principal_root(Complex z) {
    const double x = z.real(), y = z.imag();
    if (x == 0 && y == 0) return {0, y};
    const double t = std::sqrt((std::abs(x) + std::hypot(x, y)) * 0.5);
    if (!std::isfinite(t)) return std::sqrt(z);
    if (x >= 0) return {t, y / (2 * t)};
    return {std::abs(y) / (2 * t), std::copysign(t, y)};
}
}
