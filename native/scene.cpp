#include "scene.h"
#include "records.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace optomech {
namespace {
using namespace physics;
using std::string;

void require(bool condition, const string& message) {
    if (!condition) throw std::invalid_argument(message);
}

Vec cross(const Vec& a, const Vec& b) {
    return {a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]};
}

Vec offset(Vec point, const Vec& direction, double distance) {
    for (int j = 0; j < 3; ++j) point[j] += distance * direction[j];
    return point;
}

Vec world_vector(const Frame& frame, const Vec& local) {
    Vec result{};
    for (int i = 0; i < 3; ++i) result = offset(result, frame[i], local[i]);
    return result;
}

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

void launch(Scene& scene, const Value& spec, I wi) {
    Source source{};
    source.name = spec.get("name").text();
    source.type = spec.get("type").text();
    source.position = spec.get("position").vec();
    source.axis = axis_of(spec);
    source.wavelength_nm = positive(spec.get("wavelength_nm"));
    if (spec.has("body")) source.body = spec.get("body");
    auto frame = frame_from_axis(source.axis);
    const double flux = power(spec);
    auto emit = [&](Vec pos, Vec dir, double weight) {
        scene.rays.push_back({source.name, pos, dir, weight, source.wavelength_nm, 0, wi});
    };
    constexpr std::size_t max_rays = 5000000;
    if (source.type == "rays") {
        spec.keys({"name", "type", "position", "axis", "yaw_deg", "pitch_deg", "wavelength_nm",
                   "launch", "power", "body"});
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
    } else if (source.type == "collimated") {
        spec.keys({"name", "type", "position", "axis", "yaw_deg", "pitch_deg", "wavelength_nm",
                   "diameter", "rays", "power", "body"});
        const double diameter = positive(spec.get("diameter"));
        const double count = spec.num("rays", 200);
        require(count >= 1 && count == std::floor(count) && count + scene.rays.size() <= max_rays &&
                (!spec.has("rays") || spec.get("rays").scalar.find_first_of(".eE") == string::npos),
                "invalid collimated ray count");
        const auto n = static_cast<std::size_t>(count);
        for (std::size_t i = 0; i < n; ++i) {
            const auto [u, v] = sunflower(i, n);
            Vec local{u * diameter / 2, v * diameter / 2, 0};
            emit(offset(source.position, world_vector(frame, local), 1), frame[2], flux * (1 / count));
        }
    } else {
        throw std::invalid_argument("unsupported source: " + source.type);
    }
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
struct Surface {
    string name;
    I kind;
    Vec origin;
    Frame frame;
    double radius, stop;
    double curvature = 0, half_width = 0, half_height = 0;
    double reflectance = 1, transmittance = 0, edge_start = 0, edge_end = 0;
    double coating = BARE, lo_nm = 0, hi_nm = Infinity;
    Medium before, after;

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

double fraction(double x) {
    require(x >= 0 && x <= 1, "power fraction must lie between 0 and 1");
    return x;
}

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
    if (flip) {
        std::reverse(cs.begin(), cs.end());
        for (auto& c : cs) c = -c;
        std::reverse(ts.begin(), ts.end());
        std::reverse(media.begin(), media.end());
    }
    e.curvature_front = cs.front();
    e.curvature_back = cs.back();
    double radius = e.diameter / 2;
    for (std::size_t i = 0; i < ts.size(); ++i) {
        require(ts[i] - sag(cs[i], radius) + sag(cs[i+1], radius) > 0, "nonpositive lens edge thickness");
    }
    auto [total, vertices] = lens_vertices(ts);
    e.thickness = total;
    for (std::size_t i = 0; i < cs.size(); ++i) {
        Surface face(e, KIND_REFRACT, opening, stop);
        face.name += ".s" + std::to_string(i + 1);
        face.origin = offset(e.position, e.axis, vertices[i]);
        face.curvature = cs[i];
        if (i) face.before = media[i-1];
        if (i < ts.size()) face.after = media[i];
        if (spec.has("ar_reflectance") && (i == 0 || i == ts.size())) {
            face.coating = fraction(spec.get("ar_reflectance").number());
            require(face.coating < 1, "ar_reflectance must be less than one");
            const auto band = spec.has("ar_band_nm") ? "ar_band_nm" : "wavelength_range_nm";
            if (spec.has(band)) {
                const auto& values = spec.get(band).list();
                require(values.size() == 2, "expected a coating band");
                face.lo_nm = positive(values[0]);
                face.hi_nm = positive(values[1]);
                require(face.lo_nm < face.hi_nm, "invalid coating band");
            }
        }
        faces.push_back(std::move(face));
    }
    Surface edge(e, KIND_EDGE, radius, 0);
    edge.name += ".edge";
    edge.edge_start = -e.thickness/2 + sag(cs.front(), radius);
    edge.edge_end = e.thickness/2 + sag(cs.back(), radius);
    edges.push_back(std::move(edge));
}

void element(Scene& scene, Records& records, const Value& spec, std::vector<Surface>& faces,
             std::vector<Surface>& edges) {
    Element e{};
    e.name = spec.get("name").text();
    e.position = spec.get("position").vec();
    e.axis = axis_of(spec);
    if (spec.has("mount")) {
        e.mount = spec.get("mount");
        require(e.mount.is_map(), "expected a mount mapping");
        e.mount.fields.insert(scene.mount_defaults.fields.begin(), scene.mount_defaults.fields.end());
    }
    if (spec.has("base_deg")) {
        e.base_deg = std::fmod(dimension(spec.get("base_deg").number()), 360.);
        if (e.base_deg < 0) e.base_deg += 360;
    }

    Value params;
    if (spec.has("part")) {
        spec.keys({"name", "position", "axis", "yaw_deg", "pitch_deg", "mount", "base_deg", "part", "type", "flip"});
        e.part = spec.get("part").text();
        const auto& part = records.part(e.part);
        e.type = part.get("kind").text();
        require(spec.str("type", e.type) == e.type, "part and type disagree");
        params = part.get("optical");
        const auto& mech = part.get("mechanical");
        for (const char* key : {"diameter", "cube_side"})
            if (mech.has(key)) params.fields[key] = mech.get(key);
        params.fields.erase("coating");
        if (e.type == "lens" && params.has("ar_reflectance") && params.has("wavelength_range_nm"))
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
    if (e.type == "lens") {
        params.keys({"diameter", "clear_aperture", "r1", "r2", "thickness", "material", "ar_reflectance",
                     "ar_band_nm", "radii", "thicknesses", "materials"});
        require(!params.has("ar_band_nm") || params.has("ar_reflectance"), "missing ar_reflectance");
    } else if (e.type == "mirror") {
        params.keys({"diameter", "clear_aperture", "reflectance", "radius", "thickness"});
    } else if (e.type == "beamsplitter") {
        params.keys({"diameter", "clear_aperture", "reflectance", "transmittance", "cube_side", "thickness"});
    } else if (e.type == "detector") {
        params.keys({"diameter", "clear_aperture", "size", "pixel_um"});
        if (params.has("pixel_um")) positive(params.get("pixel_um"));
    } else {
        throw std::invalid_argument("unsupported optical element: " + e.type);
    }

    const bool rectangular = params.has("size");
    require(rectangular != params.has("diameter"), "specify size or diameter");
    double width = 0, height = 0;
    if (rectangular) {
        const auto& size = params.get("size").list();
        require(size.size() == 2, "expected rectangular dimensions");
        width = positive(size[0]) / 2;
        height = positive(size[1]) / 2;
        e.diameter = 2 * std::hypot(width, height);
    } else {
        e.diameter = positive(params.get("diameter"));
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
        lens(params, e, spec.has("flip") && spec.get("flip").boolean(), opening, stop, faces, edges);
    } else {
        if (params.has("thickness")) e.thickness = positive(params.get("thickness"));
        if (params.has("cube_side")) {
            require(!params.has("thickness"), "cube cannot specify thickness");
            e.cube_side = positive(params.get("cube_side"));
            width = e.cube_side / std::sqrt(2.);
            height = e.cube_side / 2;
        }
        const I kind = e.type == "mirror" ? KIND_MIRROR : e.type == "beamsplitter" ? KIND_SPLIT : KIND_DETECTOR;
        Surface face(e, kind, opening, stop);
        face.half_width = width;
        face.half_height = height;
        if (params.has("radius")) {
            face.curvature = curvature(params.get("radius"));
            sag(face.curvature, e.diameter / 2);
        }
        face.reflectance = fraction(params.num("reflectance", kind == KIND_SPLIT ? .5 : 1.));
        face.transmittance = fraction(params.num("transmittance", 1 - face.reflectance));
        require(face.reflectance + face.transmittance <= 1 + 1e-12, "reflectance + transmittance exceeds one");
        faces.push_back(std::move(face));
    }
    scene.elements.push_back(std::move(e));
}

void pack(Records& records, const std::vector<Surface>& faces, const std::vector<double>& wavelengths,
          om::transport::Packed& p) {
    const auto n = faces.size(), w = wavelengths.size();
    require(n && w && n <= 1000000 / w, "unsupported size of optical index table");
    p.sf.resize(n * NF);
    p.si.resize(n * NI);
    p.sa.resize(n);
    p.sp.resize(2 * n);
    p.ss.resize(8);
    p.ntab.resize(n * w * NTAB_COLS, 1.);
    for (std::size_t k = 0; k < n; ++k) {
        const auto& s = faces[k];
        p.names.push_back(s.name);
        auto* f = p.sf.data() + k * NF;
        auto* ints = p.si.data() + k * NI;
        ints[I_KIND] = s.kind;
        ints[I_SHAPE] = s.half_width ? 0 : -1;
        for (int j = 0; j < 3; ++j) {
            f[O+j] = s.origin[j];
            for (int a = 0; a < 3; ++a) f[R0 + 3*j + a] = s.frame[a][j];
        }
        f[K1] = f[WY] = f[AP_COS] = 1;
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
        double r = s.half_width ? std::hypot(s.half_width, s.half_height) : std::max(s.radius, s.stop);
        double h = std::max(std::abs(s.edge_start), std::abs(s.edge_end));
        if (s.kind != KIND_EDGE) {
            r *= 2;
            h = std::abs(s.curvature)*r < 1 ? std::abs(sag(s.curvature, r)) : (1 + 1e-6)/std::abs(s.curvature);
        }
        f[BR2] = square(std::hypot(r, h) * (1 + 1e-9) + 1e-6);
        for (std::size_t j = 0; j < w; ++j) {
            auto* t = p.ntab.data() + (k*w+j)*NTAB_COLS;
            double nm = wavelengths[j];
            t[NT_WL] = nm * 1e-6;
            t[2] = nm >= s.lo_nm && nm <= s.hi_nm ? s.coating : BARE;
            if (s.kind == KIND_REFRACT) {
                t[0] = s.before.index(records, nm);
                t[1] = s.after.index(records, nm);
            } else if (s.kind == KIND_MIRROR || s.kind == KIND_SPLIT) {
                t[NT_REFL] = s.reflectance;
                t[NT_TRANS] = s.transmittance;
            }
        }
    }
}
} // namespace

double sag(double c, double r) {
    require(std::abs(c)*r < 1, "diameter exceeds the sphere of curvature");
    return c*r*r / (1 + std::sqrt(1 - c*c*r*r));
}

Vec unit(const Vec& v) {
    Sum squares;
    for (double x : v) squares.add(x*x);
    const double norm = std::sqrt(squares.total());
    require(norm > 0, "axis must not be the zero vector");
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

Scene build_scene(const Value& root, Records& records) {
    root.keys({"name", "elements", "sources", "table", "mount_defaults", "optimize"});
    Scene scene;
    scene.name = root.str("name", "untitled");
    if (root.has("table")) scene.table = root.get("table");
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
        launch(scene, src, wi);
    }
    require(!scene.sources.empty(), "scene has no sources");
    std::vector<Surface> faces, edges;
    for (const auto& spec : root.get("elements").list()) {
        unique_name(spec);
        element(scene, records, spec, faces, edges);
    }
    faces.insert(faces.end(), edges.begin(), edges.end());
    pack(records, faces, wavelengths, scene.packed);
    scene.assemblies = pack_mechanics(scene, records, scene.packed);
    return scene;
}
} // namespace optomech
