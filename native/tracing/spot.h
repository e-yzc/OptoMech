#pragma once
#include <array>
#include <cstddef>
#include <optional>

namespace optomech {
struct Spot {
    double power = 0, x = 0, y = 0, rms = 0, radius = 0, divergence = 0, tilt_x = 0, tilt_y = 0, mean_opl = 0;
    std::optional<bool> collimated;
    std::optional<double> shift, focused_radius;
};

// Position-only targets avoid tracing statistics that require direction and path data.
Spot measure_position(std::size_t n, const double* x, const double* y, const double* power, bool radii);

// Shared directional moments for reports and optimization.
struct Direction {
    std::array<double,3> mean{};
    double sx = 0, sy = 0;
    bool forward = false, backward = false;
};
Direction measure_direction(std::size_t n, const double* d, const double* w, double power, bool slopes);

// Only positive-power crossings enter the beam statistics. Direction is contiguous XYZ.
Spot measure_spot(std::size_t n, const double* x, const double* y, const double* direction,
                  const double* power, const double* opl);
}
