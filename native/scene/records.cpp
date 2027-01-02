#include "scene/records.h"
#include <cmath>
#include <stdexcept>

namespace optomech {
const Value& Records::part(const std::string& name) {
    auto found = parts.find(name);
    if (found != parts.end()) return found->second;
    return parts.emplace(name, parse_yaml(lookup_part(name))).first->second;
}

double Records::index(const std::string& material, double wavelength_nm) {
    if (!std::isfinite(wavelength_nm)) throw std::invalid_argument("Non-finite wavelength");
    const auto key=std::make_pair(material,wavelength_nm);
    if (auto it=indices.find(key);it!=indices.end()) return it->second;
    auto raw = lookup_material(material);
    if (raw.empty()) return 1;  // Air or vacuum.
    auto m = parse_yaml(raw);
    double w = wavelength_nm / 1000;
    const auto& range = m.get("range_um").list();
    if (range.size() != 2 || !(range[0].number() <= w && w <= range[1].number()))
        throw std::invalid_argument("wavelength outside range for " + material);
    std::vector<double> coefficients;
    for (const auto& v : m.get("coefficients").list()) coefficients.push_back(v.number());
    int formula = static_cast<int>(m.get("formula").number());
    check_formula(formula, coefficients.size());
    double n = dispersion(formula, coefficients, w);
    if (!(n > 0 && std::isfinite(n))) throw std::invalid_argument("invalid index for " + material);
    // Limit the retained table even in sessions that sweep wavelengths.
    if (indices.size()<4096) indices.emplace(key,n);
    return n;
}
}
