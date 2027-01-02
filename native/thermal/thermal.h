#pragma once
#include "scene/scene.h"
#include "mechanics/barrel.h"

namespace optomech::thermal {
enum class Expansion { linear, nist, cp_titanium };
struct Model {
    std::string name, source;
    double low, high, cte=0, dn=0;
    bool schott=false;
    Expansion expansion=Expansion::linear;
    const char* expansion_name() const;
    double scale(double reference, double temperature) const;
    double shift(double reference,double temperature,double wavelength_nm,double index) const;
};
Model material(const std::string& name,const Value& custom,bool optical);
void expand(Profile& profile,double scale);

struct Component {
    double scale=1, gap=1;
    bool front_pitch=false;
    std::vector<double> dn;
};
struct Motion {
    std::vector<std::size_t> rows,bodies;
    Vec offset;
    double body_scale=1;
};
// Paths are topologically ordered. A child starts at the parent's rear
// vertex, so an as-built change to the parent can move the entire chain.
struct Path {
    std::string name,root,seat;
    std::vector<std::size_t> rows;
    std::optional<std::size_t> parent,lens;
    std::optional<Shoulder> shoulder;
    Vec axis{},offset{};
    double mount_scale=1, thickness=0, gap=0, scaled_gap=0;
};
struct Condition {
    std::string name;
    double kelvin;
    std::vector<Component> components;
    std::vector<Motion> motions;
    std::vector<Path> paths;
    BarrelScale barrel;
    std::string report;
};
} // namespace optomech::thermal
