#include "scene/scene.h"
#include "mechanics/glass_geometry.h"
#include "wave/phase_geometry.h"
#include "wave/coating.h"
#include "scene/records.h"
#include "wave/polarization.h"
#include "scene/wave_scene.h"
#include "tracing/interaction.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace optomech {
Vec cross(const Vec& a, const Vec& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}

namespace {
using namespace physics;
using std::string;

void require(bool condition, const string& message) {
    if (!condition) throw std::invalid_argument(message);
}

Vec offset(Vec point, const Vec& direction, double distance) {
    for (int j = 0; j < 3; ++j) point[j] += distance * direction[j];
    return point;
}
}

Vec world_vector(const Frame& frame, const Vec& local) {
    Vec result{};
    for (int i = 0; i < 3; ++i) result = offset(result, frame[i], local[i]);
    return result;
}

namespace {
constexpr double pi = 3.14159265358979323846;

// Match the compensated sum used by Python 3.12 and later. All terms are nonnegative.
struct Sum {
    double value = 0, residual = 0;

    void add(double x) {
        const double next = value + x;
        residual += value >= x ? (value - next) + x : (x - next) + value;
        value = next;
    }

    double total() const { return value + residual; }
};

double dimension(double x) {
    require(std::abs(x) <= 1e9, "scene number exceeds 1e9");
    return x;
}

double positive(const Value& node) { return dimension(node.number(true)); }

Vec axis_of(const Value& spec) {
    const bool angles = spec.has("yaw_deg") || spec.has("pitch_deg");
    require(spec.has("axis") != angles, "give either axis or yaw_deg/pitch_deg");
    if (spec.has("axis")) return unit(spec.get("axis").vec());
    const double yaw = dimension(spec.num("yaw_deg", 0)) * (pi / 180);
    const double pitch = dimension(spec.num("pitch_deg", 0)) * (pi / 180);
    return {std::cos(pitch)*std::cos(yaw), std::cos(pitch)*std::sin(yaw), std::sin(pitch)};
}

double power(const Value& node) {
    return node.has("power") ? positive(node.get("power")) : 1;
}

void mounting(Scene& scene, Element& e, const Value& spec) {
    if (spec.has("mount")) {
        e.mount = spec.get("mount");
        require(e.mount.is_map(), "expected a mount mapping");
        e.mount.fields.insert(scene.mount_defaults.fields.begin(), scene.mount_defaults.fields.end());
    }
    if (spec.has("base_deg")) {
        e.base_deg = std::fmod(dimension(spec.get("base_deg").number()), 360.);
        if (e.base_deg < 0) e.base_deg += 360;
    }
}

#include "scene/fiber_scene.h"

void launch(Scene& scene, Records& records, const Value& spec, I wi, LaunchMode mode) {
    const bool defer=mode==LaunchMode::Batched, inventory=mode==LaunchMode::Inventory;
    Source source{};
    source.name = spec.get("name").text();
    source.type = spec.get("type").text();
    source.position = spec.get("position").vec();
    source.axis = axis_of(spec);
    source.wavelength_nm = positive(spec.get("wavelength_nm"));
    source.first_ray = scene.rays_launched;
    source.wavelength_index = wi;
    if (defer)
        require((source.type == "collimated" || source.type == "point") && !spec.has("polarization"),
                "batched image needs scalar geometric sources");
    if (spec.has("polarization")) {
        source.polarization = source_polarization(spec.get("polarization"));
        scene.polarized = true;
    }
    if (spec.has("body")) source.body = spec.get("body");
    const bool fiber = spec.has("part");
    double flux = power(spec);
    if (fiber) {
        require(source.type == "gaussian" && spec.has("fiber_end") && spec.has("fiber"),
                "a fibre source requires gaussian, fiber and fiber_end");
        spec.keys({"name", "type", "part", "fiber", "fiber_end", "position", "axis", "yaw_deg", "pitch_deg",
                   "wavelength_nm", "mount", "base_deg", "cable", "linewidth_nm", "linewidth_mhz", "line_shape",
                   "rays", "power", "polarization"});
        Element plate{};
        plate.name = source.name;
        plate.type = "detector"; // mechanical proxy only, never enters the optical surface list
        plate.part = spec.get("part").text();
        plate.position = source.position;
        plate.axis = reverse(source.axis);
        mounting(scene,plate,spec);
        fiber_adapter(plate,spec,records);
        source.waist_diameter = 2*adapter_radius(plate,records,source.wavelength_nm);
        source.position = plate.facet->position;
        source.axis = plate.facet->launch;
        flux *= plate.facet->transmission;
        scene.launch_plates.push_back(std::move(plate));
    }
    auto frame = frame_from_axis(source.axis);
    source.power = flux;
    auto emit = [&](Vec pos, Vec dir, double weight) {
        scene.rays.push_back({source.name, pos, dir, weight, source.wavelength_nm, 0, wi});
    };
    constexpr std::size_t max_rays = 5000000;
    if (source.type == "rays") {
        spec.keys({"name", "type", "position", "axis", "yaw_deg", "pitch_deg", "wavelength_nm",
                   "launch", "power", "body", "polarization"});
        const auto& launches = spec.get("launch").list();
        require(!launches.empty() && launches.size() <= 1000000, "expected 1 to 1000000 explicit rays");
        const auto first = scene.rays.size();
        require(first + launches.size() <= max_rays, "too many rays");
        Sum weights;
        for (const auto& row : launches) {
            row.keys({"direction", "offset", "power"});
            const auto local = row.has("offset") ? row.get("offset").vec() : Vec{};
            auto pos = offset(source.position, world_vector(frame, local), 1);
            double weight = power(row);
            weights.add(weight);
            emit(pos, world_vector(frame, unit(row.get("direction").vec())), weight);
        }
        for (auto i = first; i < scene.rays.size(); ++i)
            scene.rays[i].power = flux * (scene.rays[i].power / weights.total());
        source.count=launches.size();
    } else if (source.type == "collimated" || source.type == "gaussian" || source.type == "point") {
        const bool gaussian = source.type == "gaussian", point = source.type == "point";
        if (gaussian) {
            if (!fiber) spec.keys({"name", "type", "position", "axis", "yaw_deg", "pitch_deg", "wavelength_nm",
                       "waist_diameter", "waist_position", "linewidth_nm", "linewidth_mhz", "line_shape", "rays", "power", "body",
                       "polarization", "polarization_basis"});
            const auto basis = spec.str("polarization_basis", "projected_x");
            require(basis == "projected_x" || basis == "lp01", "polarization_basis must be projected_x or lp01");
            source.reciprocal_basis = fiber || basis == "lp01";
            source.waist_position = dimension(spec.num("waist_position", 0));
        } else if (point) {
            spec.keys({"name","type","position","axis","yaw_deg","pitch_deg","wavelength_nm",
                       "half_angle_deg","rays","power","body","polarization"});
        } else {
            spec.keys({"name", "type", "position", "axis", "yaw_deg", "pitch_deg", "wavelength_nm",
                       "diameter", "diffraction", "linewidth_nm", "linewidth_mhz", "line_shape", "rays", "power", "body", "polarization"});
        }
        const double diameter = fiber ? source.waist_diameter : positive(spec.get(gaussian ? "waist_diameter" : point ? "half_angle_deg" : "diameter"));
        source.waist_diameter = diameter;
        source.wave = gaussian || (spec.has("diffraction") && spec.get("diffraction").boolean());
        scene.wave |= source.wave;
        if (spec.has("linewidth_nm") || spec.has("linewidth_mhz") || spec.has("line_shape")) {
            require(source.wave && (spec.has("linewidth_nm") != spec.has("linewidth_mhz")),
                    "specify one linewidth on a wave source");
            const auto shape = spec.str("line_shape", "gaussian");
            require(shape == "gaussian" || shape == "lorentzian", "unsupported line shape");
            double nm = source.wavelength_nm;
            double mhz = spec.has("linewidth_nm") ? 299792.458e6 * spec.get("linewidth_nm").number() / (nm*nm)
                                                   : spec.get("linewidth_mhz").number();
            require(mhz >= 0 && mhz <= .05 * 299792.458e6/nm, "invalid linewidth");
            source.coherence_mm = mhz ? 299792.458/mhz : 0;
            source.lorentzian = shape == "lorentzian";
        }
        if (gaussian)
            require(source.wavelength_nm*1e-6/(pi*diameter/2) <= .25, "excessive Gaussian divergence");
        const double count = spec.num("rays", gaussian ? 1000 : 200);
        require(!source.wave || count >= 200, "wave sources require at least 200 rays");
        require(count >= 1 && count == std::floor(count) && count + scene.rays_launched <= max_rays &&
                (!spec.has("rays") || spec.get("rays").scalar.find_first_of(".eE") == string::npos),
                "invalid ray count");
        const auto n = static_cast<std::size_t>(count);
        source.count = n;
        if (source.wave) {
            require(!defer, "wave sources require the full field driver");
            // The field sampler selects position or angle after the first optic is known.
            if (!inventory) scene.rays.resize(source.first_ray + n, {source.name, {}, {}, 0., source.wavelength_nm, 0., wi});
        } else {
            require(!point || diameter < 90, "half_angle_deg must be less than 90");
            if (!defer && !inventory) emit_pupil(source, 0, n, scene.rays);
        }
    } else {
        throw std::invalid_argument("unsupported source: " + source.type);
    }
    scene.rays_launched += source.count;
    scene.sources.push_back(std::move(source));
}

#include "scene/surface_scene.h"

} // namespace

Profile Profile::parse(const Value& spec, const std::string& suffix) {
    Profile p;
    p.conic = dimension(spec.num("conic"+suffix, 0));
    if (spec.has("asphere"+suffix))
        for (const auto& v : spec.get("asphere"+suffix).list()) p.terms.push_back(dimension(v.number()));
    return p;
}

double Profile::bound(double curvature, double r) const {
    double c = std::abs(curvature), d = 1-(1+conic)*c*c*r*r;
    double h = d > 0 ? c*r*r/(1+std::sqrt(d)) : (1+1e-6)/(c*(1+conic));
    for (std::size_t j=0; j<terms.size(); ++j)
        h += std::abs(terms[j])*std::pow(r,4.+2*j);
    require(std::isfinite(h), "invalid asphere bound");
    return h;
}

namespace {

#include "scene/element_scene.h"

void pack(Records& records, const std::vector<Surface>& faces, const std::vector<double>& wavelengths,
          om::transport::Packed& p) {
    const auto n = faces.size(), w = wavelengths.size();
    require(n && w && n <= 1000000 / w, "unsupported size of optical index table");
    p.sf.resize(n * NF);
    p.si.resize(n * NI);
    for (const auto& s : faces) p.n_asph = std::max(p.n_asph, I(s.profile.terms.size()));
    for (const auto& s : faces)
        if (s.phase.gx || s.phase.gy) p.n_asph = std::max<I>(p.n_asph, 3);
    require(n <= 16000000 / std::size_t(p.n_asph), "asphere table too large");
    p.sa.resize(n * p.n_asph);
    for (const auto& s : faces) p.n_poly = std::max(p.n_poly, I(s.polygon.size()));
    require(n <= 8000000 / std::size_t(p.n_poly), "polygon table too large");
    p.sp.resize(2 * n * p.n_poly);
    std::size_t samples = 0;
    for (const auto& s : faces) samples += s.response.width();
    require(samples <= 2000000, "coating table too large");
    p.n_spectrum = std::max<I>(1, I(samples));
    p.ss.resize(8 * p.n_spectrum);
    I offset = 0;
    p.ntab.resize(n * w * NTAB_COLS, 1.);
    for (std::size_t k = 0; k < n; ++k) {
        const auto& s = faces[k];
        p.names.push_back(s.name);
        p.monitor_direction.push_back(s.monitor_direction);
        auto* f = p.sf.data() + k * NF;
        auto* ints = p.si.data() + k * NI;
        ints[I_KIND] = s.kind;
        s.response.pack(p, offset, f, ints);
        offset += I(s.response.width());
        ints[I_SHAPE] = !s.polygon.empty() ? 4 : s.shape >= 0 ? s.shape : s.half_width ? 0 : -1;
        ints[I_NPOLY] = I(s.polygon.size());
        for (std::size_t i = 0; i < s.polygon.size(); ++i)
            std::copy_n(s.polygon[i].begin(), 2, p.sp.data() + 2*(k*p.n_poly+i));
        for (int j = 0; j < 3; ++j) {
            f[O+j] = s.origin[j];
            for (int a = 0; a < 3; ++a) f[R0 + 3*j + a] = s.frame[a][j];
        }
        f[K1] = 1 + s.profile.conic;
        f[WY] = s.cylinder ? 0 : 1;
        f[AP_COS] = s.aperture_cos;
        f[EDGE_X] = s.edge_slope[0];
        f[EDGE_Y] = s.edge_slope[1];
        f[FOCAL] = s.focal;
        if (!s.phase.orders.empty()) pack_phase(s, f, ints, p.sa.data() + k*p.n_asph);
        if (s.filter_radius) {
            ints[I_PROF] = 1;
            f[PR_W] = s.filter_radius;
        }
        ints[I_NASPH] = I(s.profile.terms.size());
        std::copy(s.profile.terms.begin(), s.profile.terms.end(), p.sa.begin() + k*p.n_asph);
        f[C] = s.curvature;
        f[APRAD] = s.radius;
        f[STOPRAD] = s.stop;
        f[AP0] = s.half_width;
        f[AP1] = s.half_height;
        f[EDGE0] = s.edge_start;
        f[EDGE1] = s.edge_end;
        f[REFL] = s.reflectance;
        f[TRANS] = s.transmittance;
        if (s.kind == KIND_SPLIT) f[POL_S] = 1; // Default quarter-wave split phase.
        if (s.kind == KIND_PBS) std::copy(s.shares.begin(), s.shares.end(), f+PBS_TS);
        if (s.kind == KIND_POLARIZER || s.kind == KIND_WAVEPLATE || s.kind == KIND_FARADAY) {
            f[POL_C] = std::cos(s.axis);
            f[POL_S] = std::sin(s.axis);
            f[POL_X] = s.pol_x;
            if (s.kind == KIND_WAVEPLATE) {
                require(s.design_nm || w == 1, "waveplate requires design_wavelength_nm for several wavelengths");
                f[POL_X] = s.pol_x * (s.design_nm ? s.design_nm : wavelengths[0]) * 1e-6;
            }
        }
        if (s.sp) {
            ints[I_SP] = 1;
            std::tie(f[SP_C], f[SP_S]) = phase_components(s.sp_phase);
        }
        double r = s.half_width ? std::hypot(s.half_width, s.half_height) : std::max(s.radius, s.stop);
        double h = std::max(std::abs(s.edge_start), std::abs(s.edge_end));
        if (s.kind == KIND_EDGE) {
            h += s.radius * std::hypot(s.edge_slope[0],s.edge_slope[1]);
        } else {
            r *= 2 / s.aperture_cos;
            h = s.profile.bound(s.curvature,r);
        }
        f[BR2] = square(std::hypot(r, h) * (1 + 1e-9) + 1e-6);
        for (std::size_t j = 0; j < w; ++j) {
            auto* t = p.ntab.data() + (k*w+j)*NTAB_COLS;
            double nm = wavelengths[j];
            t[NT_WL] = nm * 1e-6;
            t[2] = nm >= s.lo_nm && nm <= s.hi_nm ? s.coating : BARE;
            if (!s.phase.orders.empty()) {
                for (std::size_t slot = 0; slot < s.phase.orders.size(); ++slot)
                    t[eff_col(I(slot))] = s.phase.orders[slot].second;
            } else if (s.kind == KIND_REFRACT || s.kind == KIND_SPLIT || s.kind == KIND_FILTER) {
                t[0] = s.before.index(records, nm);
                t[1] = s.after.index(records, nm);
            }
            if (s.phase.orders.empty() && s.kind != KIND_REFRACT && s.kind != KIND_DETECTOR && s.kind != KIND_EDGE) {
                t[NT_REFL] = s.response.curves[0].at(nm, s.reflectance);
                t[NT_TRANS] = s.response.curves[1].at(nm, s.transmittance);
                if (s.sp) {
                    t[NT_REFL_P] = s.response.curves[2].at(nm, s.refl_p);
                    t[NT_TRANS_P] = s.response.curves[3].at(nm, s.trans_p);
                }
            }
        }
    }
}
} // namespace

double Profile::height(double c, double r) const {
    const double d = 1-(1+conic)*c*c*r*r;
    require(d > 0, "aperture outside conic domain");
    double z = c*r*r/(1+std::sqrt(d));
    for (std::size_t i=0; i<terms.size(); ++i) z += terms[i]*std::pow(r,4.+2*i);
    require(std::isfinite(z), "invalid sag");
    return z;
}

Vec unit(const Vec& v) {
    Sum squares;
    for (double x : v) squares.add(x*x);
    const double norm = std::sqrt(squares.total());
    if (!(norm > 0)) throw std::invalid_argument("axis must not be the zero vector");
    return {v[0]/norm, v[1]/norm, v[2]/norm};
}

std::pair<double, std::vector<double>> lens_vertices(const std::vector<double>& thicknesses) {
    // The position is the midpoint of the outer vertices, including cemented stacks.
    Sum length;
    for (double t : thicknesses) length.add(t);
    std::vector<double> z{-length.total() / 2};
    for (double t : thicknesses) z.push_back(z.back() + t);
    return {length.total(), std::move(z)};
}

Frame frame_from_axis(const Vec& axis) {
    Vec z = unit(axis);
    Vec x = std::abs(z[2]) > 1 - 1e-12 ? unit({1 - z[0]*z[0], -z[0]*z[1], -z[0]*z[2]})
                                       : unit(cross({0, 0, 1}, z));
    return {x, cross(z, x), z};
}

std::array<double, 2> sunflower(std::size_t i, std::size_t n) {
    const double radius = std::sqrt(double(i) / std::max<std::size_t>(1, n-1));
    const double angle = double(i) * (pi * (3 - std::sqrt(5.)));
    return {radius * std::cos(angle), radius * std::sin(angle)};
}

// One normalization and frame transform for streamed and in-memory pupils.
// A preview supplies local samples, otherwise indices refer to the full disk.
template<class Emit>
static void launch_pupil(const Vec& origin, const Frame& frame, bool point, double size,
                         std::size_t first, std::size_t stop, std::size_t total,
                         const double* preview, Emit emit) {
    const double scale = point ? std::tan(size * (pi / 180)) : size;
    for (std::size_t i = first; i < stop; ++i) {
        const auto [u,v] = preview ? std::array<double,2>{preview[2*i],preview[2*i+1]} : sunflower(i,total);
        if (point)
            emit(i, origin, world_vector(frame, unit({u * scale, v * scale, 1})));
        else
            emit(i, offset(origin, world_vector(frame, {u * scale / 2, v * scale / 2, 0}), 1), frame[2]);
    }
}

void pupil_columns(const Vec& origin, const Frame& frame, bool point, double size,
                   std::size_t first, std::size_t stop, std::size_t total,
                   const double* preview, double* positions, double* directions) {
    launch_pupil(origin, frame, point, size, first, stop, total, preview,
                 [&](std::size_t i, const Vec& pos, const Vec& dir) {
        std::copy(pos.begin(), pos.end(), positions + (i-first)*3);
        std::copy(dir.begin(), dir.end(), directions + (i-first)*3);
    });
}

void emit_pupil(const Source& s, std::size_t first, std::size_t stop, std::vector<om::transport::Ray>& rays) {
    const double weight = s.power * (1. / s.count);
    launch_pupil(s.position, frame_from_axis(s.axis), s.type=="point", s.waist_diameter, first, stop, s.count,
                 nullptr, [&](std::size_t, const Vec& pos, const Vec& dir) {
        rays.push_back({s.name, pos, dir, weight, s.wavelength_nm, 0, s.wavelength_index});
    });
}

Scene build_scene(const Value& root, Records& records, LaunchMode mode) {
    root.keys({"name", "elements", "sources", "table", "mount_defaults", "optimize", "fresnel", "children", "coupling",
               "cages", "obstacles", "tolerancing", "thermal"});
    if (root.has("tolerancing")) require(root.get("tolerancing").is_map(), "expected tolerancing mapping");
    if (root.has("thermal")) require(root.get("thermal").is_map(), "expected thermal mapping");
    if (root.has("coupling")) {
        const auto& coupling = root.get("coupling");
        coupling.keys({"model"});
        require(coupling.str("model") == "field", "unsupported coupling model: specify field or use optomech trace");
    }
    Scene scene;
    scene.has_thermal = root.has("thermal");
    trace_settings(scene, root);
    scene.name = root.str("name", "untitled");
    if (root.has("table")) scene.table = root.get("table");
    if (root.has("cages")) scene.cages = root.get("cages");
    if (root.has("mount_defaults")) {
        scene.mount_defaults = root.get("mount_defaults");
        require(scene.mount_defaults.is_map(), "expected mount_defaults mapping");
        for (const auto& entry : scene.mount_defaults.fields) entry.second.text();
    }
    if (root.has("optimize")) require(root.get("optimize").is_map(), "expected optimize mapping");
    std::set<string> names;
    std::vector<double> wavelengths;
    auto unique_name = [&](const Value& spec) {
        auto name = spec.get("name").text();
        require(names.insert(name).second, "duplicate name: " + name);
    };
    for (const auto& src : root.get("sources").list()) {
        unique_name(src);
        double nm = positive(src.get("wavelength_nm"));
        auto where = std::find(wavelengths.begin(), wavelengths.end(), nm);
        const auto wi = where - wavelengths.begin();
        if (where == wavelengths.end()) wavelengths.push_back(nm);
        launch(scene, records, src, wi, mode);
    }
    require(!scene.sources.empty(), "scene has no sources");
    std::vector<Surface> faces, edges;
    for (const auto& spec : root.get("elements").list()) {
        unique_name(spec);
        const auto before = faces.size(), rim = edges.size();
        element(scene, records, spec, faces, edges);
        scene.elements.back().faces = faces.size()-before;
        scene.elements.back().edges = edges.size()-rim;
    }
    if (root.has("obstacles")) {
        for (const auto& spec : root.get("obstacles").list()) {
            spec.keys({"name", "center", "size", "yaw_deg"});
            unique_name(spec);
            mech::Body body{spec.get("center").vec(), spec.get("size").vec()};
            for (auto d : body.size) require(d > 0, "obstacle dimensions must be positive");
            body.yaw = dimension(spec.num("yaw_deg", 0)) * (pi / 180);
            scene.obstacles.emplace_back(spec.get("name").text(), body);
        }
    }
    faces.insert(faces.end(), edges.begin(), edges.end());
    pack(records, faces, wavelengths, scene.packed);
    require(mode!=LaunchMode::Batched || !scene.polarized, "polarization needs the full driver");
    if (mode==LaunchMode::Full && scene.wave) launch_wave(scene);
    if (mode==LaunchMode::Full && scene.polarized) polarize_launch(scene);
    scene.assemblies = pack_mechanics(scene, records, scene.packed);
    return scene;
}
} // namespace optomech
