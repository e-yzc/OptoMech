#include "scene.h"
#include "glass_geometry.h"
#include "phase_geometry.h"
#include "coating.h"
#include "records.h"
#include "polarization.h"
#include "wave_scene.h"
#include "interaction.h"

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

#include "fiber_scene.h"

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

struct Medium {
    string name;
    double constant = 1;

    Medium() = default;
    explicit Medium(const Value& v) {
        if (v.plain && v.scalar.find_first_not_of("0123456789.+-eE") == string::npos)
            constant = positive(v);
        else
            name = v.text();
    }
    double index(Records& records, double nm) const {
        return name.empty() ? constant : records.index(name, nm);
    }
};

// The kernel expects optical faces in scene order followed by all lens rims.
struct Diffraction {
    std::vector<std::pair<double, double>> orders; // order, efficiency
    double gx = 0, gy = 0, axicon = 0;
    I response = 0;
    std::array<double,3> parameters{}; // blaze tangent and peaks, or Bragg length, efficiency and index
};

double fraction(double x) {
    require(x >= 0 && x <= 1, "power fraction must lie between 0 and 1");
    return x;
}

#include "coating_scene.h"

struct Surface {
    Coating response;
    string name;
    I kind;
    Vec origin;
    Frame frame;
    double radius, stop;
    double curvature = 0, half_width = 0, half_height = 0;
    double reflectance = 1, transmittance = 0, edge_start = 0, edge_end = 0;
    double coating = BARE, lo_nm = 0, hi_nm = Infinity;
    std::array<double, 4> shares{};
    double axis = 0, pol_x = 0, design_nm = 0;
    double refl_p = 0, trans_p = 0, sp_phase = 0;
    bool sp = false;
    Medium before, after;
    double aperture_cos = 1;
    glass::Point edge_slope{};
    Profile profile;
    I shape = -1;
    std::vector<std::array<double,2>> polygon;
    bool cylinder = false;
    double focal = 0, filter_radius = 0;
    std::int8_t monitor_direction = 0;
    Diffraction phase;

    Surface(const Element& e, I type, double opening, double bezel)
        : name(e.name), kind(type), origin(e.position), frame(frame_from_axis(e.axis)),
          radius(opening), stop(bezel) {}
};

double curvature(const Value& r) {
    if (r.is_null()) return 0;
    string s = r.scalar;
    for (char& c : s) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    if (!s.empty() && (s.front() == '-' || s.front() == '+')) s.erase(0, 1);
    if (s == ".inf" || s == "inf" || s == "infinity") return 0;
    const double radius = dimension(r.number());
    if (radius == 0) return 0;
    require(std::abs(radius) >= 1e-9, "invalid surface radius");
    return 1 / radius;
}

double ratio(const Value& spec, const string& key, double fallback = Infinity) {
    if (!spec.has(key)) return fallback;
    const auto& v = spec.get(key);
    if (v.scalar == ".inf" || v.scalar == "inf" || v.scalar == "infinity") return Infinity;
    double x = positive(v);
    require(x > 1, "extinction ratio must exceed one");
    return x;
}

void transmission(Surface& s, const Value& params, bool catalog) {
    if (s.kind == KIND_POLARIZER || s.kind == KIND_FARADAY || s.kind == KIND_WAVEPLATE) {
        s.reflectance = 0;
        s.transmittance = fraction(params.num("transmittance", 1));
        require(s.transmittance > 0, "transmittance must be positive");
        const auto key = s.kind == KIND_POLARIZER ? "transmission_axis_deg" :
                         s.kind == KIND_FARADAY ? "rotation_deg" : "fast_axis_deg";
        s.axis = dimension(params.get(key).number()) * (pi / 180);
        if (s.kind == KIND_POLARIZER) s.pol_x = 1 / ratio(params, "extinction_ratio");
        if (s.kind == KIND_WAVEPLATE) {
            auto& ret = params.get("retardance");
            const double waves = ret.scalar == "half" ? .5 : ret.scalar == "quarter" ? .25 : positive(ret);
            double order = dimension(params.num("order", 0));
            require(order >= 0 && std::floor(order) == order && (!params.has("order") ||
                    params.get("order").scalar.find_first_of(".eE") == string::npos), "invalid waveplate order");
            s.pol_x = order + waves;
            if (params.has("design_wavelength_nm") || catalog)
                s.design_nm = positive(params.get("design_wavelength_nm"));
        }
        return;
    }
    if (s.kind == KIND_PBS) {
        require(!params.has("reflectance") && !params.has("transmittance") && !params.has("sp_phase_deg"),
                "a polarizing splitter requires extinction ratios instead of optical fractions");
        s.shares = pbs_shares(ratio(params, "extinction_ratio", 1000), ratio(params, "reflected_extinction_ratio"));
        s.reflectance = (s.shares[2] + s.shares[3])/2;
        s.transmittance = (s.shares[0] + s.shares[1])/2;
        return;
    }
    require(!params.has("extinction_ratio") && !params.has("reflected_extinction_ratio"),
            "extinction ratios require a polarizing beamsplitter");
    bool separate = false;
    auto amount = [&](const string& key, int j, double fallback) {
        if (!params.has(key)) return fallback;
        const auto& spec = params.get(key);
        const bool sp = spec.has("s") || spec.has("p");
        if (sp) {
            spec.keys({"s","p"});
            separate = true;
        }
        const auto& v = sp ? spec.get(j < 2 ? "s" : "p") : spec;
        if (!v.is_map()) return fraction(v.number());
        s.response.curves[j] = spectrum_curve(v, s.kind == KIND_FILTER ? 0 : 45);
        return s.response.curves[j].samples.second.front();
    };
    auto split = [&](int j, double& r, double& t) {
        r = amount("reflectance", j, s.kind == KIND_FILTER ? 0 : s.kind == KIND_SPLIT ? .5 : 1.);
        t = amount("transmittance", j+1, 1-r);
        auto& rc = s.response.curves[j];
        auto& tc = s.response.curves[j+1];
        if (s.kind == KIND_SPLIT && !params.has("transmittance")) {
            tc = rc;
            for (auto& y : tc.samples.second) y = 1-y;
        }
        if (!rc.samples.first.empty() && !tc.samples.first.empty())
            require(rc.index == tc.index && rc.aoi == tc.aoi, "inconsistent angular response");
        // The sum of two linear curves is bounded by its values at their knots.
        require(r+t <= 1+1e-9, "reflectance + transmittance exceeds one");
        for (const auto* curve : {&rc, &tc})
            for (double nm : curve->samples.first)
                require(rc.at(nm,r,false) + tc.at(nm,t,false) <= 1+1e-9,
                        "reflectance + transmittance exceeds one");
    };
    split(0, s.reflectance, s.transmittance);
    if (separate) split(2, s.refl_p, s.trans_p);
    else {
        s.refl_p = s.reflectance;
        s.trans_p = s.transmittance;
    }
    s.sp_phase = dimension(params.num("sp_phase_deg", 0));
    // A nonzero p phase changes the splitter passivity bound. Only the
    // full scene validator currently checks this at both polarizations.
    require(s.kind != KIND_SPLIT || !s.sp_phase, "unsupported splitter sp_phase_deg");
    s.sp = separate || s.sp_phase != 0;
    if (s.sp && !separate) {
        s.response.curves[2] = s.response.curves[0];
        s.response.curves[3] = s.response.curves[1];
    }
}

#include "substrate_scene.h"
#include "diffraction_scene.h"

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

void lens(const Value& spec, Element& e, bool flip, double opening, double stop,
          std::vector<Surface>& faces, std::vector<Surface>& edges) {
    std::vector<double> cs, ts;
    std::vector<Medium> media;
    if (spec.has("radii")) {
        require(!spec.has("r1") && !spec.has("r2") && !spec.has("material") && !spec.has("thickness"),
                "mixed lens prescriptions");
        for (auto& r : spec.get("radii").list()) cs.push_back(curvature(r));
        for (auto& t : spec.get("thicknesses").list()) ts.push_back(positive(t));
        for (auto& m : spec.get("materials").list()) media.emplace_back(m);
        require(!ts.empty() && cs.size() == ts.size()+1 && media.size() == ts.size(),
                "inconsistent lens prescription");
    } else {
        require(!spec.has("materials") && !spec.has("thicknesses"), "missing radii");
        cs = {curvature(spec.get("r1")), curvature(spec.get("r2"))};
        ts = {positive(spec.get("thickness"))};
        media.emplace_back(spec.get("material"));
    }
    if (media.size()==1) e.glass=media.front().name.empty() ? "numeric" : media.front().name;
    std::vector<Profile> profiles(cs.size());
    if (spec.has("radii")) {
        require(!spec.has("conic1") && !spec.has("conic2") && !spec.has("asphere1") && !spec.has("asphere2"),
                "asphere requires a single lens");
    } else {
        profiles = {Profile::parse(spec, "1"), Profile::parse(spec, "2")};
    }
    if (flip) {
        std::reverse(profiles.begin(), profiles.end());
        for (auto& p : profiles) for (double& a : p.terms) a = -a;
        std::reverse(cs.begin(), cs.end());
        for (auto& c : cs) c = -c;
        std::reverse(ts.begin(), ts.end());
        std::reverse(media.begin(), media.end());
    }
    e.front = profiles.front();
    e.back = profiles.back();
    e.cylinder = spec.has("cylinder_deg");
    e.curvature_front = cs.front();
    e.curvature_back = cs.back();
    const auto [hx,hy]=e.lens_half_size;
    const double radius=e.diameter/2, reach=e.cylinder && hx ? hx : radius;
    e.lens_frame=frame_from_axis(e.axis);
    if (e.cylinder) e.lens_frame=glass::turned(e.lens_frame,dimension(spec.get("cylinder_deg").number()));
    for (std::size_t i = 0; i < ts.size(); ++i) {
        for (int j=1; j<=64; ++j) {
            double r = reach*j/64;
            require(ts[i] - profiles[i].height(cs[i], r) + profiles[i+1].height(cs[i+1], r) > 0,
                    "nonpositive lens thickness");
        }
    }
    auto [total, vertices] = lens_vertices(ts);
    e.thickness = total;
    for (std::size_t i = 0; i < cs.size(); ++i) {
        Surface face(e, KIND_REFRACT, opening, stop);
        face.name += ".s" + std::to_string(i + 1);
        face.origin = offset(e.position, e.axis, vertices[i]);
        face.curvature = cs[i];
        face.profile = profiles[i];
        face.cylinder = e.cylinder;
        face.frame=e.lens_frame;
        face.half_width=hx;
        face.half_height=hy;
        if (i) face.before = media[i-1];
        if (i < ts.size()) face.after = media[i];
        if (i == 0 || i == ts.size()) exterior_coating(face,spec);
        faces.push_back(std::move(face));
    }
    Surface edge(e, KIND_EDGE, radius, 0);
    edge.name += ".edge";
    edge.frame=e.lens_frame;
    edge.half_width=hx;
    edge.half_height=hy;
    const double inner=e.cylinder ? 0 : hx ? std::min(hx,hy) : radius;
    edge.edge_start=Infinity;
    edge.edge_end=-Infinity;
    for (int j=inner==reach ? 32 : 0;j<=32;++j) {
        const double r=inner+(reach-inner)*j/32;
        edge.edge_start=std::min(edge.edge_start,-e.thickness/2+e.front.height(cs.front(),r));
        edge.edge_end=std::max(edge.edge_end,e.thickness/2+e.back.height(cs.back(),r));
    }
    edges.push_back(std::move(edge));
}

void element(Scene& scene, Records& records, const Value& spec, std::vector<Surface>& faces,
             std::vector<Surface>& edges) {
    Element e{};
    e.name = spec.get("name").text();
    e.position = spec.get("position").vec();
    e.axis = axis_of(spec);
    mounting(scene,e,spec);

    Value params;
    if (spec.has("part")) {
        spec.keys({"name", "position", "axis", "yaw_deg", "pitch_deg", "mount", "base_deg", "part", "type", "flip",
                   "transmission_axis_deg", "fast_axis_deg", "rf_mhz", "order", "orders", "sound_deg", "groove_deg",
                   "trace_substrate", "wedge_azimuth_deg", "roll_deg", "fiber", "fiber_end", "cable"});
        e.part = spec.get("part").text();
        const auto& part = records.part(e.part);
        e.type = part.get("kind").text();
        const bool objective = e.type == "objective";
        if (objective) {
            require(!spec.has("fiber") && !spec.has("fiber_end") && !spec.has("cable"), "invalid objective fields");
            e.type = "ideal_lens";
            const auto& optical = part.get("optical");
            params.kind = Value::Mapping;
            const auto& barrel = part.get("mechanical");
            const double f = optical.get("focal_length").number();
            const double s = f - optical.get("parfocal_length").number();
            e.objective = Objective{s, s + barrel.get("shoulder_to_nose").number(),
                barrel.get("thread_length").number(), barrel.get("diameter").number(),
                f, optical.get("working_distance").number(), {}};
            if (spec.has("mount")) {
                require(e.mount.has("objective_adapter") && e.mount.has("optic_mount"),
                        "objective thread requires objective_adapter and optic_mount");
                const auto& a = records.part(e.mount.str("objective_adapter"));
                require(a.str("kind") == "objective_adapter", "expected objective adapter");
                e.objective->seat = s - a.get("mechanical").get("shoulder_to_seat").number();
            }
            params.fields["focal_length"] = optical.get("focal_length");
            params.fields["housing_diameter"] = part.get("mechanical").get("diameter");
        } else if (e.type == "fiber_mount") {
            require(spec.has("fiber"), "a fibre mount needs a catalog fiber");
            fiber_adapter(e,spec,records);
            e.type = "detector";
            params.kind = Value::Mapping;
            params.fields["fiber"] = spec.get("fiber");
            params.fields["clear_aperture"] = part.get("mechanical").get("clear_aperture");
        } else {
            require(!spec.has("fiber") && !spec.has("fiber_end") && !spec.has("cable"),
                    "fiber requires a fibre mount or inline detector");
            params = part.get("optical");
        }
        require(spec.str("type", e.type) == e.type, "part and type disagree");
        if (spec.has("roll_deg")) params.fields["roll_deg"] = spec.get("roll_deg");
        if (spec.has("trace_substrate")) {
            require(e.type == "beamsplitter", "trace_substrate requires a catalog splitter");
            if (spec.get("trace_substrate").boolean()) {
                require(part.has("substrate_model"), "no catalog substrate model for " + e.part);
                const auto& model = part.get("substrate_model");
                params.fields.insert(model.fields.begin(), model.fields.end());
                if (model.has("wedge_deg")) {
                    params.fields["wedge_azimuth_deg"] = spec.get("wedge_azimuth_deg");
                }
            }
        }
        require(!spec.has("wedge_azimuth_deg") || params.has("wedge_deg"), "unexpected wedge azimuth");
        require(!spec.has("order") || e.type == "aom" || e.type == "grating", "unsupported order override");
        for (const char* key : {"transmission_axis_deg", "fast_axis_deg", "rf_mhz", "order", "orders", "sound_deg", "groove_deg"})
            if (spec.has(key)) params.fields[key] = spec.get(key);
        const auto& mech = part.get("mechanical");
        for (const char* key : {"diameter", "cube_side"})
            if (mech.has(key)) params.fields[key] = mech.get(key);
        if (objective) params.fields["diameter"] = part.get("optical").get("pupil_diameter");
        params.fields.erase("coating");
        params.fields.erase("coating_lines_nm");
        if ((e.type == "lens" || e.type == "prism") && params.has("ar_reflectance") &&
            params.has("wavelength_range_nm"))
            params.fields["ar_band_nm"] = params.get("wavelength_range_nm");
        params.fields.erase("wavelength_range_nm");
        if (e.type != "lens") e.thickness = mech.num("thickness", 0);
    } else {
        e.type = spec.get("type").text();
        params = spec;
        for (const char* key : {"name", "position", "axis", "yaw_deg", "pitch_deg", "mount", "base_deg", "type", "flip"})
            params.fields.erase(key);
    }
    require(!spec.has("flip") || e.type == "lens", "only a lens can be flipped");
    if (e.type == "prism") {
        params.keys({"profile", "height", "material", "roll_deg", "ar_reflectance", "ar_band_nm", "ground_faces"});
        require(!params.has("ar_band_nm") || params.has("ar_reflectance"), "missing ar_reflectance");
        prism(e,params,faces);
        scene.elements.push_back(std::move(e));
        return;
    }
    Value aperture;
    if (params.has("aperture")) {
        require(e.type == "block" || e.type == "mirror" || e.type == "monitor" ||
                e.type == "detector" || e.type == "filter" || e.type == "beamsplitter",
                "unsupported shaped aperture on " + e.type);
        require(!params.has("size") && !params.has("diameter") && !params.has("clear_aperture"),
                "specify one aperture");
        aperture = std::move(params.fields.at("aperture"));
        params.fields.erase("aperture");
        require(aperture.is_map() && aperture.fields.size() == 1, "expected one aperture shape");
    }
    if (e.type == "lens") {
        params.keys({"diameter", "size", "clear_aperture", "r1", "r2", "thickness", "material", "ar_reflectance",
                     "cylinder_deg", "asphere1", "asphere2", "conic1", "conic2", "ar_band_nm", "radii", "thicknesses", "materials"});
        require(!params.has("ar_band_nm") || params.has("ar_reflectance"), "missing ar_reflectance");
    } else if (e.type == "mirror") {
        params.keys({"diameter", "clear_aperture", "reflectance", "radius", "thickness", "sp_phase_deg", "conic", "asphere"});
    } else if (e.type == "beamsplitter") {
        params.keys({"diameter", "clear_aperture", "reflectance", "transmittance", "cube_side", "thickness",
                     "polarizing", "extinction_ratio", "reflected_extinction_ratio", "sp_phase_deg", "substrate",
                     "rear_ar_reflectance", "face_ar_reflectance", "wedge_deg", "wedge_azimuth_deg"});
    } else if (e.type == "polarizer") {
        params.keys({"diameter", "clear_aperture", "size", "transmission_axis_deg", "extinction_ratio",
                     "transmittance", "thickness"});
    } else if (e.type == "waveplate") {
        params.keys({"diameter", "clear_aperture", "size", "fast_axis_deg", "retardance", "order",
                     "design_wavelength_nm", "thickness"});
    } else if (e.type == "grating") {
        params.keys({"diameter", "size", "clear_aperture", "lines_per_mm", "period_um", "reflects",
                     "order", "orders", "second_order", "efficiency", "groove_deg", "blaze"});
    } else if (e.type == "aom") {
        params.keys({"diameter", "size", "clear_aperture", "rf_mhz", "rf_band_mhz", "acoustic_velocity_m_s",
                     "crystal_index", "interaction_length", "order", "efficiency", "sound_deg"});
    } else if (e.type == "phase_plate") {
        params.keys({"diameter", "size", "clear_aperture", "phase", "design_wavelength_nm", "dispersion",
                     "reflects", "order", "orders", "second_order", "efficiency"});
    } else if (e.type == "faraday_rotator") {
        params.keys({"diameter", "clear_aperture", "rotation_deg", "transmittance", "thickness"});
    } else if (e.type == "monitor") {
        params.keys({"diameter","size","direction"});
        require(e.part.empty() && e.mount.is_null(), "a monitor cannot have a mount");
    } else if (e.type == "block") {
        params.keys({"diameter","size","hole_diameter"});
    } else if (e.type == "ideal_lens") {
        params.keys({"diameter","focal_length","housing_diameter"});
    } else if (e.type == "filter") {
        params.keys({"diameter","size","clear_aperture","thickness","transmittance","transmission_profile",
                     "substrate","rear_ar_reflectance","wedge_deg","wedge_azimuth_deg"});
    } else if (e.type == "detector") {
        params.keys({"diameter", "clear_aperture", "size", "pixel_um", "mode_field_diameter", "fiber"});
        if (params.has("fiber")) {
            require(!params.has("mode_field_diameter"), "specify either fiber or mode_field_diameter");
            e.fiber=params.get("fiber").text();
            for (const auto& s : scene.sources)
                e.mode_radii[s.wavelength_nm] = adapter_radius(e,records,s.wavelength_nm);
        } else if (params.has("mode_field_diameter")) {
            double radius = positive(params.get("mode_field_diameter"))/2;
            for (const auto& s : scene.sources) e.mode_radii[s.wavelength_nm] = radius;
        }
        if (params.has("pixel_um")) positive(params.get("pixel_um"));
    } else {
        throw std::invalid_argument("unsupported optical element: " + e.type);
    }

    const bool rectangular = params.has("size");
    require(!aperture.is_null() || rectangular != params.has("diameter"), "specify size, aperture or diameter");
    double width = 0, height = 0;
    I shape = -1;
    std::vector<std::array<double,2>> polygon;
    if (aperture.has("polygon")) {
        const auto& points = aperture.get("polygon").list();
        require(points.size() >= 3, "polygon requires three or more vertices");
        for (const auto& point : points) {
            const auto& xy = point.list();
            require(xy.size() == 2, "expected local x and y");
            const double x = dimension(xy[0].number()), y = dimension(xy[1].number());
            polygon.push_back({x,y});
            e.diameter = std::max(e.diameter, 2*std::hypot(x,y));
        }
        double area = 0;
        for (std::size_t j = 0; j < polygon.size(); ++j) {
            const auto& a = polygon[j];
            const auto& b = polygon[(j+1)%polygon.size()];
            area += a[0]*b[1] - a[1]*b[0];
        }
        require(std::abs(area) > 2e-9, "degenerate polygon");
    } else if (!aperture.is_null()) {
        aperture.keys({"rectangle","ellipse","annulus"});
        const auto& size = aperture.fields.begin()->second.list();
        require(size.size() == 2, "expected a pair of aperture dimensions");
        width = positive(size[0])/2;
        height = positive(size[1])/2;
        shape = aperture.has("annulus") ? 3 : aperture.has("ellipse") ? 1 : 0;
        require(shape != 3 || width < height, "annulus hole must fit inside the opening");
        e.diameter = 2*(shape == 0 ? std::hypot(width,height) : std::max(width,height));
        if (shape == 0 && e.type == "detector") e.sensor_half_height = height;
    } else if (rectangular) {
        const auto& size = params.get("size").list();
        require(size.size() == 2, "expected rectangular dimensions");
        width = positive(size[0]) / 2;
        height = positive(size[1]) / 2;
        e.diameter = 2 * std::hypot(width, height);
        if (e.type == "detector") e.sensor_half_height = height;
    } else {
        e.diameter = positive(params.get("diameter"));
    }
    if (params.has("hole_diameter")) {
        require(!e.part.empty(), "hole_diameter requires a catalog pinhole");
        shape = 3;
        width = positive(params.get("hole_diameter"))/2;
        height = e.diameter/2;
        require(width < height, "invalid hole diameter");
    }
    double opening = e.diameter / 2, stop = 0;
    if (params.has("clear_aperture")) {
        double clear = positive(params.get("clear_aperture"));
        require(!rectangular && !params.has("cube_side") && clear <= e.diameter + 1e-9, "invalid clear aperture");
        if (clear < e.diameter - 1e-9) {
            stop = opening;
            opening = clear / 2;
        }
    }
    if (e.type == "lens") {
        if (rectangular) e.lens_half_size={width,height};
        e.lens_flipped = spec.has("flip") && spec.get("flip").boolean();
        lens(params, e, e.lens_flipped, opening, stop, faces, edges);
    } else {
        if (params.has("thickness")) e.thickness = positive(params.get("thickness"));
        if (params.has("cube_side")) {
            require(!params.has("thickness"), "cube cannot specify thickness");
            e.cube_side = positive(params.get("cube_side"));
            width = e.cube_side / std::sqrt(2.);
            height = e.cube_side / 2;
        }
        const bool pbs = params.has("polarizing") && params.get("polarizing").boolean();
        const I kind = e.type == "aom" ? KIND_PHASE :
                       (e.type == "grating" || e.type == "phase_plate") ?
                           (params.get("reflects").boolean() ? KIND_PHASE_R : KIND_PHASE) :
                       e.type == "ideal_lens" ? KIND_IDEAL :
                       e.type == "monitor" ? KIND_MONITOR : e.type == "block" ? KIND_ABSORBER :
                       e.type == "filter" ? KIND_FILTER : e.type == "mirror" ? KIND_MIRROR :
                       e.type == "beamsplitter" ? (pbs ? KIND_PBS : KIND_SPLIT) :
                       e.type == "polarizer" ? KIND_POLARIZER : e.type == "waveplate" ? KIND_WAVEPLATE :
                       e.type == "faraday_rotator" ? KIND_FARADAY : KIND_DETECTOR;
        Surface face(e, kind, opening, stop);
        if (e.facet) {
            face.origin = e.facet->position;
            face.frame = frame_from_axis(reverse(e.facet->launch));
        }
        if (kind == KIND_MONITOR) {
            auto direction = params.str("direction","both");
            require(direction == "forward" || direction == "backward" || direction == "both",
                    "monitor direction must be forward, backward or both");
            face.monitor_direction = direction == "forward" ? 1 : direction == "backward" ? -1 : 0;
        }
        face.shape = shape;
        face.polygon = std::move(polygon);
        face.half_width = width;
        face.half_height = height;
        if (params.has("radius")) {
            face.curvature = curvature(params.get("radius"));
            e.curvature_front = face.curvature;
        }
        if (kind == KIND_MIRROR) {
            face.profile = Profile::parse(params, "");
            e.front = face.profile;
            require(face.curvature || !face.profile.conic, "conic requires a curved mirror");
            face.profile.height(face.curvature, e.diameter/2);
        }
        if (kind == KIND_IDEAL) {
            face.focal = dimension(params.get("focal_length").number());
            require(face.focal != 0, "focal_length cannot be zero");
            if (params.has("housing_diameter")) {
                face.stop = positive(params.get("housing_diameter"))/2;
                require(face.stop > opening, "housing must be larger than the aperture");
            }
        }
        if (kind == KIND_PHASE || kind == KIND_PHASE_R) {
            diffraction(face, params, e, records);
        } else if (kind == KIND_FILTER) {
            require(params.has("transmittance"), "filter needs transmittance");
            transmission(face, params, !e.part.empty());
            if (params.has("transmission_profile")) {
                const auto& p = params.get("transmission_profile");
                p.keys({"gaussian"});
                p.get("gaussian").keys({"radius"});
                face.filter_radius = positive(p.get("gaussian").get("radius"));
            }
        } else transmission(face, params, !e.part.empty());
        scene.polarized |= face.sp || kind == KIND_PBS || kind == KIND_POLARIZER ||
                           kind == KIND_WAVEPLATE || kind == KIND_FARADAY;
        faces.push_back(std::move(face));
        if (e.type == "beamsplitter" || e.type == "filter") substrate(e,params,faces,edges);
    }
    scene.elements.push_back(std::move(e));
}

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
    root.keys({"name", "elements", "sources", "table", "mount_defaults", "optimize", "fresnel", "children", "coupling", "cages", "obstacles", "tolerancing"});
    if (root.has("tolerancing")) require(root.get("tolerancing").is_map(), "expected tolerancing mapping");
    if (root.has("coupling")) {
        const auto& coupling = root.get("coupling");
        coupling.keys({"model"});
        require(coupling.str("model") == "field", "unsupported coupling model: specify field or use optomech trace");
    }
    Scene scene;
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
