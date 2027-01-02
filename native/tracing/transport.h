#pragma once

#include "core/physics.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <vector>
#include <map>

namespace om::transport {
using physics::I;
using Vec = std::array<double, 3>;
inline constexpr int max_ghost_order = 8;
inline constexpr I multiplier = 1000003, modulus = 2147483647, copy_seed = 1234567891;
using Branches = std::map<std::pair<I,I>, bool>;

struct Ray {
    std::string source;
    Vec pos, dir;
    double power;
    double wavelength_nm = 0, opl = 0;
    I wi = 0;
    double medium = 1;
    physics::RayField field{};
    std::int8_t copy = 0;
    I id = -1; // The two incoherent polarization copies share a launch id.
};

// Owning single-scene tables. Each surface occupies one row except for the
// spectral samples (8 channels) and index table (one row per wavelength).
struct Packed {
    std::vector<double> sf, sa, sp, bf, ntab, ss;
    std::vector<I> si;
    I n_asph = 1, n_poly = 1, body_stride = physics::NB, n_spectrum = 1;
    std::vector<std::string> names, body_names, body_roles, body_parts;
    std::vector<std::int8_t> monitor_direction; // -1 backward, +1 forward, 0 both
};

struct Hit {
    std::string source, detector;
    std::size_t id;
    double x, y, power, opl;
    Vec dir;
    double wavelength_nm;
    I path, surface;
    physics::RayField field{}; // Incident field in world coordinates.
    std::int8_t copy = 0;
    I order = 0, via = 0;
    I optical_path = 0; // without copy seed and passive monitor crossings
};

// The consumer borrows each hit on the dispatch thread. Surface and global
// launch indices identify the detector and source without copying their names.
struct HitSink {
    virtual void add(const Hit &hit) = 0;
    virtual ~HitSink() = default;
};

// Bin lookup is read-only and may run on a packet worker. Pixel and
// excluded-power accumulation must stay on the caller in launch order.
struct BinnedSink : HitSink {
    virtual std::size_t locate(I face, std::size_t id, double nm, double dz, double x, double y) const = 0;
    virtual void accumulate(std::size_t bin, double power) = 0;
};

template <typename F>
void for_launch_batches(std::size_t rows, std::size_t batch_size, F &&visit) {
    for (std::size_t first = 0; first < rows;) {
        const auto stop = batch_size && batch_size < rows - first ? first + batch_size : rows;
        visit(first, stop);
        first = stop;
    }
}

// Launch partitions share one active-ray ceiling per bounce and one ghost
// budget. Reject truncation rather than return a partition-dependent image.
struct BatchBudget {
    std::vector<I> active;
    I ghosts = 0;
    void record(std::size_t bounce, I count, I ghost_count, I max_rays, I ghost_budget);
};

enum class Recording { None, Chief, Report, All };

// Optional output for one scalar detection per launch. The adapter owns
// the buffers. Only publish them after the entire route has succeeded.
struct DetectorColumns {
    I *surface, *ray, *path;
    double *record, *opl, *power, *wavelength;

    void store(std::size_t i, const Hit &hit) const {
        surface[i] = hit.surface;
        ray[i] = I(hit.id);
        path[i] = hit.path;
        record[5*i] = hit.x;
        record[5*i+1] = hit.y;
        for (int j = 0; j < 3; ++j) record[5*i+2+j] = hit.dir[j];
        opl[i] = hit.opl;
        power[i] = hit.power;
        wavelength[i] = hit.wavelength_nm;
    }
};

struct Params {
    I max_bounces = 64, max_rays = 5000000;
    double min_child_power = 0;
    double escape_length = 100;
    Recording recording = Recording::None;
    std::size_t workers = 1;
    bool cull = true;
    I ghost_order = 0, ghost_budget = 1000000;
    bool polarized = false;
    bool wave_history = false;
    bool report_tallies = false;
    const I* solid = nullptr; // surfaces of one prism share a solid index
    const Branches* decisions = nullptr;
    HitSink* sink = nullptr;
    BatchBudget* budget = nullptr;
    std::function<DetectorColumns*(std::size_t)> allocate_columns{};
};

// All four offset traces match the light by launch id and incoming optical path.
struct WaveStep {
    Vec pos, dir;
    double distance;
    I id, path, next;
    std::size_t first_child;
    std::uint8_t children = 0;
    bool reflected, recorded, continues, split;
    I surface = -1;
};

struct Segments {
    std::vector<Vec> start, end;
    std::vector<I> ray, surface, bounce, blocker;
    std::vector<double> wavelength_nm, opl, index, power;
    std::vector<std::int8_t> status;
    std::vector<std::int32_t> clipped;
    std::vector<std::array<double, 6>> field;
    std::vector<I> order;
};

struct Result {
    bool wrote_columns = false;
    std::vector<WaveStep> wave_steps;
    std::vector<I> wave_children;
    Branches decisions;
    std::vector<Hit> hits;
    I escaped = 0, blocked = 0, total_internal_reflections = 0, stopped_at_bounce_limit = 0;
    bool ray_limit = false;
    std::vector<I> body_hits, surface_hits, surface_clipped, surface_wrong_medium,
        surface_stopped, surface_from_behind;
    std::vector<double> body_power, hit_power, clipped_power, stopped_power, from_behind_power;
    std::vector<I> escape_ray, escape_last, chief_body, chief_ray;
    std::vector<double> escape_power;
    Segments segments;
    std::vector<Hit> ghost_hits;
    Segments ghost_segments;
    std::vector<double> pol_met, pol_passed;
    // (surface, order slot, wavelength) -> (count, incident power in that order)
    std::map<std::tuple<I,I,double>,std::pair<I,double>> evanescent;
    std::vector<I> through;
    std::vector<double> through_power;
    bool ghost_budget_exceeded = false;
    I ghost_dropped = 0, light_at_drop = 0;
};

Result trace(const std::vector<Ray> &rays, const Packed &packed, const Params &params = {},
             const std::vector<bool>* selected_ids = nullptr);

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
    const std::int8_t* monitor_direction = nullptr;
};

Tables packed_tables(const Packed&);

// Depth-first BVH for nearest_indexed. Reuse the topology across pose changes,
// but recompute every box from the current geometry on every call.
struct SceneIndex {
    static constexpr I min_objects = 16, leaf_size = 4;
    std::vector<double> bounds;
    std::vector<I> nodes, order;

    void build(physics::View<const double, 2> sf, physics::View<const double, 2> bf,
               I minimum = min_objects, I leaf = leaf_size);

  private:
    I previous_leaf = 0;
};

struct State {
    Vec pos, dir;
    double power, medium, opl, wavelength_nm;
    I id, wi, path = 0, last = -1;
    bool chief = false;
    std::int8_t order = 0;
    std::int32_t via = 0;
    std::int32_t path_bias = 0; // copy seed and passive monitor contributions
};

struct Polarization {
    physics::RayField field;
    std::int8_t copy;
    I visited = 0;
};

Result propagate(std::vector<State> live, const Tables &tables, const Params &params,
                 std::vector<Polarization> polarization = {});
} // namespace om::transport
