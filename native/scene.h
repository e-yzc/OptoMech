#pragma once

#include "mechanics.h"
#include "transport.h"
#include "value.h"

#include <limits>
#include <utility>

namespace optomech {
class Records;
using Vec = om::transport::Vec;
using Frame = std::array<Vec, 3>;

struct Source {
    std::string name, type;
    Vec position, axis;
    Value body;
    double wavelength_nm = 0;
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
};

Vec unit(const Vec& v);
Frame frame_from_axis(const Vec& axis);
double sag(double curvature, double radius);
std::pair<double, std::vector<double>> lens_vertices(const std::vector<double>& thicknesses);
std::array<double, 2> sunflower(std::size_t i, std::size_t n);
Scene build_scene(const Value& root, Records& records);

} // namespace optomech
