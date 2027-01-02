#pragma once
#include "scene/scene.h"

namespace optomech {
using Complex = std::complex<double>;

// Local transverse axes, rotated into the plane perpendicular to this launch.
std::pair<Vec, Vec> launch_basis(const Vec& direction, const Frame& frame, bool reciprocal);
std::array<double, 4> pbs_shares(double transmission_ratio, double reflection_ratio);
std::pair<double, double> phase_components(double deg);
Jones detector_jones(const std::array<Complex, 3>& local_field, const Vec& direction);
Jones detector_jones(const om::transport::Hit& hit, const om::transport::Packed& packed);
Vec ray_stokes(const Jones& jones);
Vec stokes(const std::vector<const om::transport::Hit*>& rows, const om::transport::Packed& packed);
Vec detector_stokes(std::size_t count, const double* power, const Complex* jones);
struct Ellipse {
    double degree;
    std::optional<double> angle_deg, ellipticity;
};
Ellipse polarization_ellipse(const Vec& stokes);
std::optional<Jones> source_polarization(const Value& spec);
// Only illuminated paths of a common source at one detector interfere.
struct Arrival {
    std::optional<physics::I> first;
    bool multiple = false;
    void add(physics::I path, double power) {
        if (power <= 0) return;
        if (!first) first = path;
        else if (*first != path) multiple = true;
    }
};
void polarize_launch(Scene& scene, const std::vector<bool>& selected = {});
}
