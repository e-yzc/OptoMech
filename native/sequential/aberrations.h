#pragma once
#include "sequential/ordered_merit.h"

namespace om::ordered {
using Distance = std::optional<double>;
struct FieldData {
    Distance height, distortion, bfl, tangent, sagittal;
};

// Chief ray and two small fans in the meridional and sagittal planes.
// Project to an *axial* focus shift from the paraxial back focal plane.
inline FieldData field_data(const std::vector<Face>& faces, double launch, double pupil,
                            std::array<double,2> angles) {
    if (faces.size()<3 || !(pupil>0)) throw std::invalid_argument("Expected a prescription and pupil");
    const Illumination beam(angles,launch-faces.front().vertex);
    const double slope=std::hypot(beam.dx,beam.dy)/beam.dz;
    const double a=slope ? beam.dx/(slope*beam.dz) : 1., b=slope ? beam.dy/(slope*beam.dz) : 0.;
    auto ray=[&](double u,double v) {
        auto r=beam.start(u,v,1.);
        double z=launch;
        for (std::size_t i=0;i<faces.size() && r.status==detected;++i)
            r=advance(faces[i],i,i+1==faces.size(),z,r);
        return r;
    };
    FieldData data;
    const auto chief=ray(0,0);
    if (chief.status==detected) data.height=a*chief.x+b*chief.y;
    double bfl,efl;
    try { std::tie(bfl,efl)=focal_lengths(faces); }
    catch (const std::invalid_argument&) { return data; } // afocal
    if (!std::isfinite(bfl) || !std::isfinite(efl)) return data;
    data.bfl=bfl;
    if (!data.height) return data;
    if (std::abs(slope*efl)>1e-12) data.distortion=100*(*data.height/(slope*efl)-1.);
    auto focus=[&](double x,double y)->Distance {
        auto shift=[&](double h)->Distance {
            const auto plus=ray(x*h,y*h), minus=ray(-x*h,-y*h);
            if (plus.status!=detected || minus.status!=detected || plus.dz<=0 || minus.dz<=0) return {};
            const double dh=x*(plus.x-minus.x)+y*(plus.y-minus.y);
            const double dt=x*(plus.dx/plus.dz-minus.dx/minus.dz)+y*(plus.dy/plus.dz-minus.dy/minus.dz);
            if (std::abs(dt)<1e-12) return {};
            return -dh/dt;
        };
        // Richardson extrapolation removes the leading finite-height term.
        // Withhold the estimate if the two spacings disagree materially.
        const double h=.0005*pupil;
        const auto coarse=shift(h), fine=shift(h/2);
        if (!coarse || !fine || std::abs(*fine-*coarse)>1e-5*std::max(1.,std::abs(bfl))) return {};
        return faces.back().vertex-faces[faces.size()-2].vertex-bfl+*fine+(*fine-*coarse)/3;
    };
    data.tangent=focus(a,b);
    data.sagittal=focus(-b,a);
    return data;
}

using Aberrations = std::map<std::string,Distance>;
inline Aberrations aberrations(const FieldData& d,const FieldData& ref) {
    auto difference=[](Distance x,Distance y)->Distance {return x && y ? Distance(*x-*y) : Distance{};};
    Aberrations result{{"chief_height_mm",d.height},{"distortion_percent",d.distortion},
            {"back_focal_length_mm",d.bfl},{"tangential_curvature_mm",d.tangent},
            {"sagittal_curvature_mm",d.sagittal},{"lateral_color_mm",difference(d.height,ref.height)},
            {"longitudinal_color_mm",difference(d.bfl,ref.bfl)}};
    for (auto& entry : result)
        if (entry.second && !std::isfinite(*entry.second)) entry.second.reset();
    return result;
}
}
