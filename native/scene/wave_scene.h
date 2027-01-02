#pragma once
#include "scene/scene.h"
#include "wave/beam_moments.h"

namespace optomech {
using om::transport::max_ghost_order;
void trace_settings(Scene& scene, const Value& root);
void launch_wave(Scene& scene);

struct Wave {
    std::map<std::pair<physics::I,int>,std::array<double,16>> chief_J;
    double radius = 0, curvature = 0, rayleigh = 0, waist = 0, port_power = 0;
    std::optional<double> visibility, coupling;
    std::size_t paths = 1, beamlets = 0;
    std::optional<field::iso::Summary> moments;
    double rays_per_radian=0,delay=0,degree=0,path_spread=0,coherence_mm=0;
    bool both=false, line=false;
    double coherent_power = 0, missing = 0, edge_share = 0, spread = 0, tilt = 0;
};
using SourceWaves = std::map<std::string, Wave>;
using WaveMap = std::map<std::string, SourceWaves>;
WaveMap detector_fields(const Scene&, const om::transport::Result&, std::size_t workers, bool measure=false);
}
