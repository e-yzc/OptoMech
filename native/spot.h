#pragma once
#include <cstddef>
#include <optional>

namespace optomech {
struct Spot {
    double power = 0, x = 0, y = 0, rms = 0, radius = 0, divergence = 0, tilt_x = 0, tilt_y = 0, mean_opl = 0;
    std::optional<bool> collimated;
    std::optional<double> shift, focused_radius;
};

// Only positive-power crossings enter the beam statistics. Direction is contiguous XYZ.
Spot measure_spot(std::size_t n, const double* x, const double* y, const double* direction,
                  const double* power, const double* opl);
}
