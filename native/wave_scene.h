#pragma once
#include "scene.h"

namespace optomech {
using om::transport::max_ghost_order;
void trace_settings(Scene& scene, const Value& root);
void launch_wave(Scene& scene);

// One direct plane or the overlap of unobstructed, folded Gaussian paths.
// A superposition need not have a single Gaussian waist.
struct GaussianPlane {
    double radius, curvature, rayleigh, waist, port_power;
    std::optional<double> visibility;
    std::size_t paths = 1;
};
GaussianPlane gaussian_plane(const Scene& scene, const om::transport::Result& result);
}
