#pragma once
#include "sequential/prescription.h"
#include "tracing/geometric.h"
#include <limits>
#include <locale>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace optomech::prescription_format {
inline void check(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument(message);
}

inline std::ostringstream json_stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    return out;
}

inline void write_constraint(std::ostringstream& out,const Prescription& p,std::optional<double> value={}) {
    const auto& c=*p.focal_constraint;
    const auto& lens=p.lenses[c.lens];
    out << R"(,"focal_constraint":{"measure":)" << quote(c.measure) << R"(,"target":)" << c.target
        << R"(,"wavelength_nm":)" << c.wavelength << R"(,"of":)" << quote(lens.name)
        << R"(,"vary":)" << quote(c.attr) << R"(,"bounds":[)" << c.lower << ',' << c.upper << ']';
    if (value) out << R"(,"value":)" << *value << R"(,"error_mm":)" << *value-c.target
                   << R"(,"radius_mm":)" << (c.attr=="r1" ? lens.r1 : lens.r2);
    out << '}';
}
} // namespace optomech::prescription_format
