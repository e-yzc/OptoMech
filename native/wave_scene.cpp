#include "wave_scene.h"
#include "polarization.h"
#include "field_core.h"
#include "field_overlap.h"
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
    for (const auto& s : scene.sources) {
        if (!s.wave) continue;
        const auto frame = frame_from_axis(s.axis);
        auto launch = field::launch(s.count, s.wavelength_nm, s.waist_diameter, s.waist_position,
            field::first_optic(s, scene.packed), s.type == "gaussian");
        for (std::size_t j = 0; j < s.count; ++j) {
            auto& ray = scene.rays.at(s.first_ray + j);
            auto transform = [&](const std::vector<double>& xyz) {
                return world_vector(frame, {xyz[3*j], xyz[3*j+1], xyz[3*j+2]});
            };
            ray.pos = transform(launch.pos);
            for (int a = 0; a < 3; ++a) ray.pos[a] += s.position[a];
            ray.dir = transform(launch.dir);
            ray.power = s.power * launch.weight[j];
            ray.opl = launch.opl[j];
        }
    }
}

namespace {
constexpr auto unsupported = "unsupported detector field: use optomech trace for the beamlet report "
                             "or --no-field for rays alone";
constexpr double pi = 3.14159265358979323846;

double aperture_fraction(const double* f, double w) {
    const double r = f[physics::APRAD] / w;
    const double scale = std::sqrt(2.) / w;
    return f[physics::AP0] > 0
        ? std::erf(f[physics::AP0] * scale) * std::erf(f[physics::AP1] * scale)
        : -std::expm1(-2 * r * r);
}

struct Path {
    physics::I key = 0;
    const om::transport::Hit* chief = nullptr;
    std::vector<bool> seen;
    double power = 0;
};
}

// A plane mirror turns the beam frame without changing its complex curvature.
// Every intact path is therefore one Gaussian. Only use its full-plane
// overlap when every launch sample arrives and the detector contains it.
GaussianPlane gaussian_plane(const Scene& scene, const om::transport::Result& result) {
    if (scene.sources.size() != 1 || scene.sources[0].type != "gaussian")
        throw std::invalid_argument(unsupported);
    const auto& s = scene.sources[0];
    const auto& packed = scene.packed;
    std::size_t detector = packed.names.size();
    for (std::size_t i = 0; i < packed.names.size(); ++i) {
        auto kind = packed.si[i * physics::NI + physics::I_KIND];
        if (kind == physics::KIND_DETECTOR && detector == packed.names.size())
            detector = i;
        else if (kind != physics::KIND_SPLIT &&
                 !(kind == physics::KIND_MIRROR && packed.sf[i*physics::NF+physics::C] == 0))
            throw std::invalid_argument(unsupported);
    }
    if (detector == packed.names.size()) throw std::invalid_argument(unsupported);
    auto* aperture = packed.sf.data() + detector*physics::NF;
    const bool direct = packed.names.size() == 1 && packed.bf.empty();
    if (!direct) {
        if (result.blocked || scene.min_child_power > 0) throw std::invalid_argument(unsupported);
        for (std::size_t i = 0; i < packed.names.size(); ++i)
            if (result.surface_stopped[i] || result.surface_clipped[i] ||
                result.surface_from_behind[i] || packed.si[i*physics::NI+physics::I_SP])
                throw std::invalid_argument(unsupported);
    }

    std::array<std::vector<Path>,2> copies;
    for (const auto& h : result.hits) {
        auto& paths = copies.at(h.copy);
        auto match = std::find_if(paths.begin(), paths.end(), [&](const Path& p) { return p.key == h.path; });
        auto& path = match == paths.end() ? paths.emplace_back() : *match;
        path.key = h.path;
        if (paths.size() > 2) throw std::invalid_argument(unsupported);
        if (path.seen.empty()) path.seen.resize(s.count);
        if (path.seen.at(h.id)) throw std::invalid_argument(unsupported);
        path.seen[h.id] = true;
        if (h.id == 0) path.chief = &h;
        path.power += h.power;
    }
    GaussianPlane out{};
    out.paths = copies[0].size();
    if (!out.paths || (scene.polarized && !s.polarization && copies[1].size() != out.paths))
        throw std::invalid_argument(unsupported);
    const double k = 2*pi / (s.wavelength_nm*1e-6);
    Complex interference{};
    for (const auto& paths : copies) {
        if (paths.empty()) continue;
        std::array<field::Gaussian,2> beams{};
        std::array<Jones,2> polarization{};
        for (std::size_t i = 0; i < paths.size(); ++i) {
            const auto& path = paths[i];
            if (!path.chief || (!direct && std::find(path.seen.begin(), path.seen.end(), false) != path.seen.end()))
                throw std::invalid_argument(unsupported);
            const auto& h = *path.chief;
            const double length = h.opl - scene.rays[0].opl;
            const double waist = s.waist_position - length;
            const auto beam = field::gaussian_beam(s.wavelength_nm, s.waist_diameter, waist);
            const double w = beam[3], zr = beam[2];
            if (std::hypot(h.x, h.y) > 1e-10*w || std::hypot(h.dir[0], h.dir[1]) > 1e-13 || h.dir[2] <= 0)
                throw std::invalid_argument(unsupported);
            const double fraction = aperture_fraction(aperture, w);
            if (!direct && fraction < 1 - 1e-12) throw std::invalid_argument(unsupported);
            if (direct) return {w, beam[4], zr, waist, s.power * fraction, {}, 1};
            if (paths.size() == 1) {
                out.radius = w;
                out.curvature = beam[4];
                out.rayleigh = zr;
                out.waist = waist;
            }
            const Complex q(beam[4], 2/(k*w*w));
            const auto amp = std::polar(std::sqrt(2*path.power/pi)/w, std::atan2(waist,zr));
            beams[i] = {{0,0}, {0,0}, {q,0.,0.,q}, amp, length};
            polarization[i] = detector_jones(h, packed);
            out.port_power += path.power;
        }
        // The two launch copies are mutually incoherent. Within each copy
        // Jones vectors already include the phase of every reflection.
        if (paths.size() == 2) {
            if (!scene.polarized) throw std::invalid_argument(unsupported);
            beams[1].opl -= beams[0].opl;
            beams[0].opl = 0;
            const auto& a = polarization[0];
            const auto& b = polarization[1];
            interference += field::overlap(beams[0], beams[1], k) *
                            (a[0]*std::conj(b[0]) + a[1]*std::conj(b[1]));
        }
    }
    if (!std::isfinite(std::abs(interference)) || !(out.port_power > 0))
        throw std::invalid_argument(unsupported);
    if (out.paths == 2) {
        out.visibility = std::min(1., 2*std::abs(interference)/out.port_power);
        out.port_power = std::max(0., out.port_power + 2*interference.real());
    }
    return out;
}
}
