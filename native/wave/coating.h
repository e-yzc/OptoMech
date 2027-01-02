#pragma once
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace optomech {
// Edge and band knots for the packed angular response. At a step use
// two short ramps meeting at the mean of the limiting values.
using Samples = std::pair<std::vector<double>,std::vector<double>>;
inline Samples coating_samples(double start, double end, double a, double b, double width) {
    Samples samples;
    auto edge = [&](double nm, double lo, double hi) {
        double d = width > 0 ? width/2 : nm*1e-9;
        samples.first.push_back(nm-d);
        samples.second.push_back(lo);
        if (!width) {
            samples.first.push_back(nm);
            samples.second.push_back(.5*(lo+hi));
        }
        samples.first.push_back(nm+d);
        samples.second.push_back(hi);
    };
    if (end) edge(start,b,a);
    edge(end ? end : start,a,b);
    return samples;
}

inline std::array<double,2> coating_shift(double index, double angle_deg) {
    const double s = std::sin(angle_deg * (3.14159265358979323846/180));
    const double n2 = index*index;
    return {1/n2, std::sqrt(1-s*s/n2)};
}
}
