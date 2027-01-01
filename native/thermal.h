#pragma once
#include "scene.h"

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
};
struct Condition {
    std::string name;
    double kelvin;
    std::vector<Component> components;
    std::vector<Motion> motions;
    std::string report;
};
} // namespace optomech::thermal
