#pragma once

#include <cmath>

namespace om::ad {
// One forward direction. Seed parameters outside the ray loop, then feed
// the resulting per-wavelength derivatives to the grouped ray tangents.
struct Dual {
    double value, derivative;
    constexpr Dual(double v,double d=0) : value(v),derivative(d) {}

    friend constexpr Dual operator+(Dual x,Dual y) {
        return {x.value+y.value,x.derivative+y.derivative};
    }
    friend constexpr Dual operator-(Dual x,Dual y) {
        return {x.value-y.value,x.derivative-y.derivative};
    }
    friend constexpr Dual operator*(Dual x,Dual y) {
        return {x.value*y.value,x.derivative*y.value+x.value*y.derivative};
    }
    friend constexpr Dual operator/(Dual x,Dual y) {
        const double q=x.value/y.value;
        return {q,(x.derivative-q*y.derivative)/y.value};
    }
    friend Dual sqrt(Dual x) {
        const double root=std::sqrt(x.value);
        return {root,x.derivative/(2*root)};
    }
};
} // namespace om::ad
