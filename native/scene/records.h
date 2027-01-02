#pragma once
#include "scene/value.h"
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace optomech {
// Both loaders supply validated records. The Python adapter sees mutable installations,
// while the standalone build embeds the very same records at build time.
using Lookup = std::function<std::string(const std::string&)>;
class Records {
    Lookup lookup_part, lookup_material;
    std::map<std::string, Value> parts;
    std::map<std::pair<std::string,double>,double> indices;
public:
    // Optional inventory for proposing alternatives to an unreachable stack.
    const char* const* support_parts = nullptr;
    std::size_t support_count = 0;
    Records(Lookup part, Lookup material) : lookup_part(std::move(part)), lookup_material(std::move(material)) {}
    const Value& part(const std::string& name);
    double index(const std::string& material, double wavelength_nm);
};

void check_formula(int formula, std::size_t count);
double dispersion(int formula, const std::vector<double>& coefficients, double wavelength_um);
}
