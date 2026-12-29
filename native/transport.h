#pragma once

#include "physics.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace om::transport {
using physics::I;
using Vec = std::array<double, 3>;

struct Ray {
    std::string source;
    Vec pos, dir;
    double power;
    double wavelength_nm = 0, opl = 0;
    I wi = 0;
    double medium = 1;
};

// Owning single-scene tables. Each surface occupies one row except for the
// spectral samples (8 channels) and index table (one row per wavelength).
struct Packed {
    std::vector<double> sf, sa, sp, bf, ntab, ss;
    std::vector<I> si;
    I n_asph = 1, n_poly = 1, body_stride = physics::NB, n_spectrum = 1;
    std::vector<std::string> names, body_names, body_roles, body_parts;
};

struct Hit {
    std::string source, detector;
    std::size_t id;
    double x, y, power, opl;
    Vec dir;
    double wavelength_nm;
    I path, surface;
};

enum class Recording { None, Chief, Report, All };

struct Params {
    I max_bounces = 64, max_rays = 5000000;
    double min_child_power = 0;
    double escape_length = 100;
    Recording recording = Recording::None;
    std::size_t workers = 1;
    bool cull = true;
};

struct Segments {
    std::vector<Vec> start, end;
    std::vector<I> ray, surface, bounce, blocker;
    std::vector<double> wavelength_nm, opl, index, power;
    std::vector<std::int8_t> status;
    std::vector<std::int32_t> clipped;
};

struct Result {
    std::vector<Hit> hits;
    I escaped = 0, blocked = 0, total_internal_reflections = 0, stopped_at_bounce_limit = 0;
    bool ray_limit = false;
    std::vector<I> body_hits, surface_hits, surface_clipped, surface_wrong_medium,
        surface_stopped, surface_from_behind;
    std::vector<double> body_power, hit_power, clipped_power, stopped_power, from_behind_power;
    std::vector<I> escape_ray, escape_last, chief_body, chief_ray;
    std::vector<double> escape_power;
    Segments segments;
};

Result trace(const std::vector<Ray> &rays, const Packed &packed, const Params &params = {});

// Non-owning views for callers that already have packed numeric columns.
// No Python objects are touched while the scheduler runs.
struct Tables {
    physics::View<const double, 2> sf;
    physics::View<const I, 2> si;
    physics::View<const double, 2> sa;
    physics::View<const double, 3> sp;
    physics::View<const double, 2> bf;
    physics::View<const double, 3> ntab;
    physics::View<const double, 2> ss;
    physics::View<const double, 2> xf{};
    physics::View<const I, 2> xi{};
    physics::View<const I, 1> xo{};
};

struct State {
    Vec pos, dir;
    double power, medium, opl, wavelength_nm;
    I id, wi, path = 0, last = -1;
    bool chief = false;
};

Result propagate(std::vector<State> live, const Tables &tables, const Params &params);
} // namespace om::transport
