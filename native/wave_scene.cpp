#include "differentials.h"
#include "wave_scene.h"
#include "polarization.h"
#include "field_core.h"
#include "beam_mode.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace optomech {
void trace_settings(Scene& scene, const Value& root) {
    if (root.has("fresnel") && !root.get("fresnel").is_null()) {
        const auto& spec = root.get("fresnel");
        spec.keys({"ghost_order"});
        if (spec.has("ghost_order") && !spec.get("ghost_order").is_null()) {
            const auto& order = spec.get("ghost_order");
            double n = order.number();
            if (order.scalar.find_first_of(".eE") != std::string::npos ||
                n < 0 || n > max_ghost_order || std::floor(n) != n)
                throw std::invalid_argument("ghost_order must be an integer from 0 to 8");
            scene.ghost_order = static_cast<int>(n);
        }
    }
    if (root.has("children") && !root.get("children").is_null()) {
        const auto& spec = root.get("children");
        spec.keys({"min_power"});
        if (spec.has("min_power") && !spec.get("min_power").is_null()) {
            scene.min_child_power = spec.get("min_power").number();
            if (scene.min_child_power < 0 || scene.min_child_power >= 1)
                throw std::invalid_argument("children.min_power must be in [0,1)");
        }
    }
}

// Only the packed interfaces determine whether a Gaussian is launched in
// position or angle. The two commands use the same samples as the wave solver.
void launch_wave(Scene& scene) {
    for (auto& s : scene.sources) {
        if (!s.wave) continue;
        auto& launch = s.launch;
        launch = field::launch(s.count, s.wavelength_nm, s.waist_diameter, s.waist_position,
            field::first_optic(s, scene.packed), s.type == "gaussian");
        field::launch_rays(s, scene.rays.data() + s.first_ray, 0);
    }
}

namespace {
double aperture_fraction(const double* f, double w) {
    const double r = f[physics::APRAD] / w;
    const double scale = std::sqrt(2.) / w;
    return f[physics::AP0] > 0
        ? std::erf(f[physics::AP0] * scale) * std::erf(f[physics::AP1] * scale)
        : -std::expm1(-2 * r * r);
}

// Only the centred, normal, unobstructed free-space case has an exact
// finite-aperture integral. All other paths use the same sampled field.
bool direct_plane(const Scene& scene, const om::transport::Result& result, WaveMap& waves) {
    if (scene.sources.size() != 1 || scene.elements.size() != 1 || !scene.packed.bf.empty()) return false;
    const auto& s = scene.sources.front();
    const auto& e = scene.elements.front();
    if (s.type != "gaussian" || e.type != "detector" || !e.mode_radii.empty() ||
        scene.packed.si[physics::I_SHAPE] > 0) return false;
    for (const auto& h : result.hits) {
        if (h.id != 0) continue;
        const double waist = s.waist_position - (h.opl - scene.rays.front().opl);
        const auto beam = field::gaussian_beam(s.wavelength_nm, s.waist_diameter, waist);
        if (std::hypot(h.x, h.y) > 1e-10*beam[3] || std::hypot(h.dir[0], h.dir[1]) > 1e-13 ||
            h.dir[2] <= 0) return false;
        auto& w = waves[e.name][s.name];
        w.radius = beam[3];
        w.curvature = beam[4];
        w.rayleigh = beam[2];
        w.waist = waist;
        w.port_power = s.power * aperture_fraction(scene.packed.sf.data(), w.radius);
        return true;
    }
    return false;
}
}

WaveMap detector_fields(const Scene& scene, const om::transport::Result& result, std::size_t workers) {
    WaveMap waves;
    if (direct_plane(scene, result, waves)) return waves;
    std::map<std::string, const Source*> sources;
    std::map<std::string, const Element*> detectors;
    for (const auto& s : scene.sources) sources.emplace(s.name, &s);
    for (const auto& e : scene.elements) detectors.emplace(e.name, &e);
    for (const auto& [key, rows] : field::differentials(scene, result, workers)) {
        const auto& s = *sources.at(key.first);
        auto beam = field::attach(s.launch, s, rows);
        auto port = field::integrate(s.launch, s, beam, workers);
        auto& w = waves[key.second][key.first];
        w.paths = port.paths;
        w.beamlets = beam.rows.size();
        w.port_power = port.power;
        w.visibility = port.visibility;
        w.missing = beam.missing;
        w.edge_share = port.edge_share;
        w.spread = beam.spread_error;
        w.tilt = beam.tilt_error;
        const auto& modes = detectors.at(key.second)->mode_radii;
        if (!modes.empty()) {
            const bool polarized = std::any_of(rows.begin(), rows.end(),
                [](const auto& row) { return row.pol != Jones{}; });
            w.coupling = field::coupling(beam, port, modes.at(s.wavelength_nm), polarized);
            w.coherent_power = port.carried + beam.missing;
            if (w.coupling && !(*w.coupling >= 0 && *w.coupling <= 1 + 1e-9)) w.coupling.reset();
        }
    }
    return waves;
}
}
