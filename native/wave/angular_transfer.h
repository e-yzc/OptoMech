#pragma once

#include "core/parallel.h"

#include <cmath>
#include <complex>
#include <vector>

namespace optomech {
struct AngularEnergy {
    double high = 0, wrapped = 0, evanescent = 0;
};

// Apply the Helmholtz propagator to an unshifted square FFT in place. Each
// absolute frequency has a single transfer factor for all four sign pairs.
// DC and the even-size Nyquist bin are their own reflections on each axis.
inline AngularEnergy angular_transfer(std::complex<double>* spectrum, std::size_t size,
                                      double phase, double wavelength_over_pitch,
                                      double distance, double width, std::size_t workers) {
    const auto half = size / 2 + 1;
    const auto carrier = std::polar(1., phase);
    const double bin = 1. / size, nyquist = .5 * wavelength_over_pitch;
    std::vector<double> frequency(half);
    for (std::size_t i = 0; i < half; ++i)
        frequency[i] = (i * bin) * wavelength_over_pitch;

    // Each job owns complete pairs of rows. Reduce in a fixed order even
    // when different numbers of workers evaluate the same propagation.
    std::vector<AngularEnergy> rows(half);
    om::parallel_for(half, std::min(workers, 1 + size * size / 16384), [&](auto begin, auto end) {
        for (auto y = begin; y < end; ++y) {
            const double v = frequency[y];
            auto* row = spectrum + y * size;
            auto* mirror = y && 2 * y != size ? spectrum + (size - y) * size : nullptr;
            AngularEnergy energy;
            for (std::size_t x = 0; x < half; ++x) {
                const double u = frequency[x], r2 = u * u + v * v;
                const double w = std::sqrt(std::max(0., 1 - r2));
                const double biggest = std::max(u, v);
                const bool near_field = r2 > 1;
                const bool high = biggest > .9 * nyquist;
                // A phase step over pi per bin shifts the beam beyond half the padded width.
                const bool wrap = !near_field && 2 * distance * biggest > width * w;
                // Rationalize w - 1 to retain tiny diffraction phases on long paths.
                // Preserve the FFT backend's complex division order (scale by the reciprocal).
                const auto factor = near_field ? std::complex<double>(std::exp(-phase * std::sqrt(r2 - 1)))
                                               : carrier * std::polar(1., -phase * r2 * (1. / (1 + w)));
                double weight = 0;
                auto apply = [&](std::complex<double>& value) {
                    if (high || wrap || near_field) weight += std::norm(value);
                    value *= factor;
                };
                apply(row[x]);
                if (mirror) apply(mirror[x]);
                if (x && 2 * x != size) {
                    apply(row[size - x]);
                    if (mirror) apply(mirror[size - x]);
                }
                if (high) energy.high += weight;
                if (wrap) energy.wrapped += weight;
                if (near_field) energy.evanescent += weight;
            }
            rows[y] = energy;
        }
    });
    AngularEnergy total;
    for (auto row : rows) {
        total.high += row.high;
        total.wrapped += row.wrapped;
        total.evanescent += row.evanescent;
    }
    return total;
}
} // namespace optomech
