#pragma once

#include "mechanics/mechanics.h"
#include "wave/field_core.h"
#include "tracing/transport.h"
#include "scene/value.h"

#include <complex>
#include <limits>
#include <optional>
#include <utility>

namespace optomech {
class Records;
using Vec = om::transport::Vec;
using Frame = std::array<Vec, 3>;
using Jones = std::array<std::complex<double>, 2>;

struct Source {
    std::string name, type;
    Vec position, axis;
    Value body;
    double wavelength_nm = 0;
    std::size_t first_ray = 0, count = 0;
    physics::I wavelength_index = 0;
    double waist_diameter = 0, waist_position = 0, power = 1;
    bool wave = false, monitor_only = false, reciprocal_basis = false;
    std::optional<Jones> polarization;
    field::Launch launch;
    double coherence_mm = 0;
    bool lorentzian = false;
};

struct Profile {
    double conic = 0;
    std::vector<double> terms;
    static Profile parse(const Value& spec, const std::string& suffix);
    bool spherical() const { return conic==0 && terms.empty(); }
    double bound(double curvature, double radius) const;
    double height(double curvature, double radius) const;
    std::array<double,2> span(double curvature, double inner, double outer,
                              std::optional<double> sweep = {}) const;
};

struct FiberFacet {
    Vec position, outward, launch, normal;
    double diameter_scale, transmission;
};

struct Objective {
    double shoulder, nose, thread_length, diameter, focus, wd;
    std::optional<double> seat;
};

struct Element {
    std::optional<Objective> objective;
    std::string name, type, part, fiber, cable, glass;
    std::optional<FiberFacet> facet;
    std::vector<mech::Body> cable_bodies;
    Vec position, axis;
    Value mount;
    std::vector<mech::XY> prism_outline;
    std::vector<Vec> prism_corners;
    Frame prism_frame{};
    std::size_t faces = 0, edges = 0;
    double sensor_half_height = 0;
    mech::XY lens_half_size{};
    Frame lens_frame{};
    double diameter = 0, thickness = 0, cube_side = 0;
    Profile front, back;
    bool cylinder = false, lens_flipped = false;
    std::map<double, double> mode_radii; // wavelength in nm to radius in mm
    double curvature_front = 0, curvature_back = 0;
    double base_deg = std::numeric_limits<double>::quiet_NaN();
};

struct Scene {
    std::string name;
    std::vector<Source> sources;
    std::vector<Element> elements;
    // A launching adapter has a real support stack but no intercepting detector surface.
    std::vector<Element> launch_plates;
    std::vector<const Element*> bench_elements() const {
        std::vector<const Element*> all;
        all.reserve(elements.size() + launch_plates.size());
        for (const auto& el : elements) all.push_back(&el);
        for (const auto& el : launch_plates) all.push_back(&el);
        return all;
    }
    std::vector<std::pair<std::string, mech::Body>> obstacles;
    Value table, mount_defaults, cages;
    std::vector<om::transport::Ray> rays;
    om::transport::Packed packed;
    std::vector<Assembly> assemblies;
    std::vector<mech::Body> hardware;
    std::optional<mech::Table> board;
    std::map<std::string, std::pair<mech::XY, mech::XY>> cage_anchors;
    std::vector<std::string> support_notes;
    std::size_t rays_launched = 0;
    bool wave = false, polarized = false;
    bool has_thermal = false;
    int ghost_order = 0;
    double min_child_power = 0;
};

Vec unit(const Vec& v);
Vec cross(const Vec& a, const Vec& b);
Vec world_vector(const Frame& frame, const Vec& local);
Frame frame_from_axis(const Vec& axis);
std::pair<double, std::vector<double>> lens_vertices(const std::vector<double>& thicknesses);
std::array<double, 2> sunflower(std::size_t i, std::size_t n);
void pupil_columns(const Vec& origin, const Frame& frame, bool point, double size,
                   std::size_t first, std::size_t stop, std::size_t total,
                   const double* preview, double* positions, double* directions);
// Deferred scenes support unpolarized collimated and point launches only.
// The caller fills a bounded span of the original pupil before transport.
// Inventory validates the scene without sampling pupils or tracing fields.
enum class LaunchMode { Full, Batched, Inventory };
Scene build_scene(const Value& root, Records& records, LaunchMode mode = LaunchMode::Full);
void emit_pupil(const Source& source, std::size_t first, std::size_t stop,
                std::vector<om::transport::Ray>& rays);

} // namespace optomech
