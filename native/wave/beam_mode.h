#pragma once
#include "wave/beam_path.h"
#include "wave/field_overlap.h"

namespace optomech::field {
using Modes = std::array<Complex,6>;

// Integrate the detector field against the fundamental mode and, when
// requested, the five first- and second-order Hermite-Gauss modes.
inline Modes mode_terms(const Gaussian& ray, double w, double k, bool higher) {
    const Complex q(0,2/(k*w*w));
    const Gaussian fibre{{},{},{q,0.,0.,q},1.,0};
    Moments m;
    const Complex c = overlap(ray,fibre,k,&m);
    if (!higher) return {c};
    const double u = 4/(w*w);
    return {c,c*(2.*m.x/w),c*(2.*m.y/w),c*((u*m.xx-1.)/std::sqrt(2.)),
            c*(u*m.xy),c*((u*m.yy-1.)/std::sqrt(2.))};
}

// Normalized LP01 projection at a detector. Sum amplitudes within each
// coherent copy and Jones component, powers across copies and components.
inline std::optional<double> coupling(const Beam& beam, const Port& port, double w, bool polarized) {
    if (!(w > 0)) return std::nullopt;
    if (!(port.carried > 0) || beam.rows.empty()) return 0.;
    if (!(port.mode_power > 0)) return std::nullopt;
    constexpr double pi = 3.14159265358979323846;
    // On a cut pupil split over multiple paths check the retained
    // projection through second order, including non-guided modes.
    const bool check = beam.edge && port.paths > 1;
    std::map<int,std::array<Modes,2>> sums;
    double origin = beam.rows.front().row->hit->opl;
    for (const auto& b : beam.rows) origin = std::min(origin,b.row->hit->opl);
    for (const auto& b : beam.rows) {
        const auto& h = *b.row->hit;
        const Gaussian ray{{h.x,h.y},{h.dir[0],h.dir[1]},b.Q,b.c,h.opl-origin};
        auto modes = mode_terms(ray,w,beam.k,check);
        auto& copy = sums[polarized ? h.copy : 0];
        for (int i=0; i<(polarized ? 2 : 1); ++i) {
            const Complex a = polarized ? b.row->pol[i] : 1.;
            for (int j=0; j<(check ? 6 : 1); ++j) copy[i][j] += a*modes[j];
        }
    }
    double guided=0, projected=0;
    for (const auto& entry : sums)
        for (const auto& modes : entry.second) {
            guided += std::norm(modes[0]);
            for (auto a : modes) projected += std::norm(a);
        }
    const double scale=2/(pi*w*w);
    guided *= scale;
    projected *= scale;
    if (!std::isfinite(projected) || (check && projected > port.mode_power*(1+1e-9)))
        return std::nullopt;
    return (guided/port.mode_power)*(port.carried/(port.carried+beam.missing));
}
}
