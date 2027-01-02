#pragma once

#include "core/parallel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <type_traits>
#include <vector>

namespace optomech {
struct FresnelSampling {
    double radius_sq = 0;
    bool aliased = false;
};

// Inspect the incident phase step plus the unwrapped quadratic phase on each
// illuminated edge. Wrapping the sum first would hide an undersampled chirp.
template <class T>
FresnelSampling fresnel_sampling(const T* field, const double* x, const double* phase,
                                 std::size_t n, std::size_t workers) {
    workers = std::min(workers, 1 + n * n / 16384);
    std::vector<double> peak(n);
    om::parallel_for(n, workers, [&](auto begin, auto end) {
        double maximum = 0;
        for (auto i = begin * n; i < end * n; ++i)
            maximum = std::max(maximum, std::abs(field[i]));
        peak[begin] = maximum;
    });
    const double threshold = .01 * *std::max_element(peak.begin(), peak.end());
    std::vector<FresnelSampling> parts(n);
    om::parallel_for(n, workers, [&](auto begin, auto end) {
        // Only the previous row of the illumination mask is needed.
        std::array<bool, 2048> above{};
        if (begin)
            for (std::size_t j = 0; j < n; ++j)
                above[j] = std::abs(field[(begin - 1) * n + j]) > threshold;
        FresnelSampling part;
        for (auto i = begin; i < end; ++i) {
            const T* row = field + i*n;
            bool left = false;
            for (std::size_t j = 0; j < n; ++j) {
                const bool bright = std::abs(row[j]) > threshold;
                if (bright) {
                    part.radius_sq = std::max(part.radius_sq, x[i]*x[i] + x[j]*x[j]);
                    auto exceeds = [&](T previous, double step) {
                        constexpr double pi = 3.14159265358979323846;
                        if constexpr (std::is_same_v<T, double>)
                            return std::abs((row[j]*previous < 0 ? pi : 0.) + step) >= pi;
                        else
                            return std::abs(std::arg(row[j] * std::conj(previous)) + step) >= pi;
                    };
                    if (!part.aliased)
                        part.aliased = (left && exceeds(row[j-1], phase[j] - phase[j-1])) ||
                                       (above[j] && exceeds((row-n)[j], phase[i] - phase[i-1]));
                }
                above[j] = left = bright;
            }
        }
        parts[begin] = part;
    });
    FresnelSampling result;
    for (const auto& part : parts) {
        result.radius_sq = std::max(result.radius_sq, part.radius_sq);
        result.aliased |= part.aliased;
    }
    return result;
}
} // namespace optomech
