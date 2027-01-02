#pragma once
#include "scene/scene.h"
#include "wave/field_core.h"

namespace optomech::field {
using Hit = om::transport::Hit;
struct Crossing {
    const Hit* hit = nullptr;
    std::array<double,16> J{};  // row-major, xy px py
    bool valid = false;
    Jones pol{}; // normalized; zeros for scalar
    double launch_power = 0; // physical ray power before copy division
    physics::I piece = 0; // path without copy
    int reflections = 0, splits = 0;
    int foci = 0;
    std::array<double,2> frame{};
};
struct Beamlet {
    const Crossing* row = nullptr;
    std::array<Complex,4> Q{};
    Complex c{};
};
struct Beam {
    std::vector<Beamlet> rows;
    double width = 0, k = 0;
    bool edge = false;
    double missing = 0;
    double spread_error = 0, tilt_error = 0;
    std::vector<Complex> launch_c; // all samples before transfer
    std::vector<std::array<Complex,4>> launch_Q;
};
struct Port {
    double power = 0;
    std::size_t paths = 0;
    std::optional<double> visibility;
    std::vector<double> path_powers;
    double edge_share = 0, field_power = 0, delay = 0, path_spread = 0;
    double mode_power = 0;
    std::array<double,3> dark{}; // field in the brightest path and the orthogonal remainder
    double carried = 0; // coherent port, excluding untraced power
};
using Crossings = std::vector<Crossing>;
// One vector per source/detector. All rows reference the same original result.
using Groups = std::map<std::pair<std::string,std::string>, Crossings>; // source, detector
Groups differentials(const Scene&, const om::transport::Result&, std::size_t workers);
Beam attach(const Launch&, const Source&, const Crossings&);
Port integrate(const Launch&, const Source&, const Beam&, std::size_t workers, bool need_mode=false);
}
