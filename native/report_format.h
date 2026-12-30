#pragma once
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace optomech::report_format {
using std::string;
inline void supported(bool condition) {
    if (!condition) throw std::invalid_argument("This scene requires the complete trace driver");
}

inline std::ostringstream stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha;
    return out;
}

inline double reported_value(const string& decimal) {
    std::istringstream number(decimal);
    number.imbue(std::locale::classic());
    double value;
    supported(bool(number>>value));
    return value;
}

// Use the same decimal precision as Python round(), with a separate policy
// below 1e-3 so a dim detector is distinguishable from an unlit one.
inline string rounded(double x, int places=6) {
    supported(std::isfinite(x));
    auto out = stream();
    out << std::fixed << std::setprecision(places) << x;
    return out.str();
}
inline string power(double x) {
    if (std::abs(x) >= 1e-3) return rounded(x);
    supported(std::isfinite(x));
    auto out = stream();
    out << std::setprecision(6) << x;
    return out.str();
}

}
