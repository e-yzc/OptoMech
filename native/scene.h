#pragma once

#include "mechanics.h"
#include "transport.h"
#include "value.h"

#include <complex>
#include <limits>
#include <optional>
#include <utility>

namespace optomech {
class Records;
using Vec = om::transport::Vec;
using Frame = std::array<Vec, 3>;
using Jones = std::array<std::complex<double>, 2>;

struct Source {
    std::string name, type;
    Vec position, axis;
    Value body;
    double wavelength_nm = 0;
    std::size_t first_ray = 0, count = 0;
    double waist_diameter = 0, waist_position = 0, power = 1;
    bool wave = false;
    std::optional<Jones> polarization;
};

struct Element {
    std::string name, type, part;
    Vec position, axis;
    Value mount;
    double diameter = 0, thickness = 0, cube_side = 0;
    double curvature_front = 0, curvature_back = 0;
    double base_deg = std::numeric_limits<double>::quiet_NaN();
};

struct Scene {
    std::string name;
    std::vector<Source> sources;
    std::vector<Element> elements;
    Value table, mount_defaults;
    std::vector<om::transport::Ray> rays;
    om::transport::Packed packed;
    std::vector<Assembly> assemblies;
    std::size_t rays_launched = 0;
    bool wave = false, polarized = false;
    int ghost_order = 0;
    double min_child_power = 0;
};

Vec unit(const Vec& v);
Vec cross(const Vec& a, const Vec& b);
Vec world_vector(const Frame& frame, const Vec& local);
Frame frame_from_axis(const Vec& axis);
double sag(double curvature, double radius);
std::pair<double, std::vector<double>> lens_vertices(const std::vector<double>& thicknesses);
std::array<double, 2> sunflower(std::size_t i, std::size_t n);
Scene build_scene(const Value& root, Records& records);

} // namespace optomech
