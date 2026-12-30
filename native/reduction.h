#pragma once
#include <cstddef>

namespace optomech::reduction {
// Compensated streaming sum when no contiguous column is retained.
class Accumulator {
    double total = 0, correction = 0;
public:
    void add(double x) {
        double next = x - correction;
        double updated = total + next;
        correction = (updated - total) - next;
        total = updated;
    }
    double value() const { return total; }
};

// Retain the pairwise reduction order of the original contiguous float64 measurements.
template<class T = double, class F> T sum(std::size_t start, std::size_t n, const F& value) {
    if (n > 128) {
        auto half = (n / 2) & ~std::size_t(7);
        // Evaluate leaves in launch order for streamed, tiled inputs.
        auto left = sum<T>(start, half, value);
        return left + sum<T>(start + half, n - half, value);
    }
    T acc[8]{};
    std::size_t i = 0;
    for (; i+8 <= n; i += 8)
        for (int j = 0; j < 8; ++j) acc[j] += value(start + i + j);
    T out = ((acc[0]+acc[1]) + (acc[2]+acc[3])) + ((acc[4]+acc[5]) + (acc[6]+acc[7]));
    for (; i < n; ++i) out += value(start+i);
    return out;
}
inline double dot(const double* a,const double* b,std::size_t n) {
    return sum(0,n,[&](auto i){return a[i]*b[i];});
}
} // namespace optomech::reduction
