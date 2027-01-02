#pragma once
#include "core/physics.h"

namespace optomech::phase {
inline std::array<double,2> ramp(double period_mm, double angle_deg) {
    const double angle = angle_deg*(physics::TwoPi/360);
    return {physics::TwoPi*std::cos(angle)/period_mm, physics::TwoPi*std::sin(angle)/period_mm};
}

inline double acoustic_period(double velocity_m_s, double rf_mhz) {
    if (!(rf_mhz > 0)) throw std::invalid_argument("RF frequency must be positive");
    return velocity_m_s / (rf_mhz*1e3);
}

inline double littrow_tangent(double order, double wavelength_nm, double period_mm) {
    const double sine = std::abs(order)*(wavelength_nm*1e-6)/period_mm/2;
    if (!(sine < 1)) throw std::invalid_argument("no Littrow angle for this order");
    return std::copysign(std::tan(std::asin(sine)), order);
}

// A ray entering the flat face normally is deviated at the conical exit.
inline double cone_deflection(double cone_deg, double index) {
    const double cone = cone_deg*(physics::TwoPi/360);
    const double sine = index*std::sin(cone);
    if (!(cone_deg > 0 && cone_deg < 90 && sine < 1))
        throw std::invalid_argument("invalid axicon cone or internal reflection");
    return (std::asin(sine)-cone)*(360/physics::TwoPi);
}

inline double axicon_slope(double angle_deg, double design_nm) {
    return -physics::TwoPi*std::sin(angle_deg*(physics::TwoPi/360))/(design_nm*1e-6);
}
}
