#include "geometric.h"
#include "spot.h"
#include <cmath>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace optomech {
std::string quote(const std::string& text) {
    std::string s = "\"";
    for (unsigned char c : text) {
        if (c < 32) {
            constexpr char hex[] = "0123456789abcdef";
            s += "\\u00";
            s += hex[c >> 4];
            s += hex[c & 15];
        } else {
            if (c == '"' || c == '\\') s += '\\';
            s += char(c);
        }
    }
    return s + '"';
}

namespace {
struct Comma {
    bool first = true;
    const char* operator()() { return std::exchange(first, false) ? "" : ","; }
};

double number(double v) {
    if (!std::isfinite(v)) throw std::runtime_error("nonfinite geometric result");
    return v;
}

using Hit = om::transport::Hit;
void detector(std::ostream& out, const std::vector<const Hit*>& rows, bool group = true) {
    std::vector<double> x,y,d,power,opl;
    for (const auto* h : rows) {
        if (h->power <= 0) continue;
        x.push_back(h->x);
        y.push_back(h->y);
        d.insert(d.end(),h->dir.begin(),h->dir.end());
        power.push_back(h->power);
        opl.push_back(h->opl);
    }
    auto s = measure_spot(x.size(),x.data(),y.data(),d.data(),power.data(),opl.data());
    out << R"({"rays":)" << rows.size() << R"(,"power":)" << number(s.power);
    if (group && !rows.empty()) {
        std::map<std::string, std::vector<const Hit*>> sources;
        for (auto* h : rows) sources[h->source].push_back(h);
        if (sources.size() > 1) {
            out << R"(,"by_source":{)";
            Comma comma;
            for (const auto& [source, hits] : sources) {
                out << comma() << quote(source) << ':';
                detector(out, hits, false);
            }
            out << '}';
        }
    }
    if (s.power <= 1e-300) {
        out << R"(,"dark":true})";
        return;
    }
    out << R"(,"centroid_mm":[)" << number(s.x) << ',' << number(s.y)
        << R"(],"rms_radius_mm":)" << number(s.rms) << R"(,"max_radius_mm":)" << number(s.radius)
        << R"(,"divergence_rms_mrad":)" << number(s.divergence)
        << R"(,"tilt_mrad":[)" << number(s.tilt_x) << ',' << number(s.tilt_y)
        << R"(],"mean_opl_mm":)" << number(s.mean_opl)
        << R"(,"collimated":)" << (s.collimated ? (*s.collimated ? "true" : "false") : "null");
    if (s.shift)
        out << R"(,"best_focus_shift_mm":)" << number(*s.shift)
            << R"(,"rms_radius_at_best_focus_mm":)" << number(*s.focused_radius);
    else out << R"(,"best_focus_shift_mm":null,"rms_radius_at_best_focus_mm":null)";
    out << '}';
}
}

std::string geometric_report(const Scene& scene, bool hits, std::size_t workers) {
    om::transport::Params params;
    params.workers = workers;
    const auto& p = scene.packed;
    auto result = om::transport::trace(scene.rays, p, params);
    if (result.ray_limit || result.stopped_at_bounce_limit)
        throw std::runtime_error("geometric trace exceeded the ray or bounce limit");
    for (std::size_t i = 0; i < p.names.size(); ++i)
        if (result.surface_wrong_medium[i])
            throw std::runtime_error("unexpected incident medium at " + p.names[i]);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha;
    out << R"({"mode":"geometric","scene":)" << quote(scene.name)
        << R"(,"rays_launched":)" << scene.rays.size()
        << R"(,"rays_blocked":)" << result.blocked << R"(,"rays_escaped":)" << result.escaped
        << R"(,"total_internal_reflections":)" << result.total_internal_reflections
        << R"(,"detectors":{)";
    std::map<std::string,std::vector<const Hit*>> by_detector;
    for (const auto& e : scene.elements)
        if (e.type == "detector") by_detector[e.name];
    for (const auto& h : result.hits) by_detector[h.detector].push_back(&h);
    Comma comma;
    for (const auto& [name,rows] : by_detector) {
        out << comma() << quote(name) << ':';
        detector(out,rows);
    }
    out << R"(},"surfaces":[)";
    comma = {};
    for (std::size_t i = 0; i < p.names.size(); ++i) {
        out << comma() << R"({"name":)" << quote(p.names[i])
            << R"(,"hits":)" << result.surface_hits[i] << R"(,"power":)" << number(result.hit_power[i])
            << R"(,"clipped":)" << result.surface_clipped[i] << R"(,"stopped":)" << result.surface_stopped[i]
            << R"(,"from_behind":)" << result.surface_from_behind[i] << '}';
    }
    out << R"(],"blocked":[)";
    comma = {};
    for (std::size_t i=0; i<result.body_hits.size(); ++i) {
        if (!result.body_hits[i]) continue;
        out << comma() << R"({"element":)" << quote(p.body_names.at(i))
            << R"(,"role":)" << quote(p.body_roles.at(i)) << R"(,"part":)"
            << (p.body_parts.at(i).empty() ? "null" : quote(p.body_parts[i]))
            << R"(,"rays":)" << result.body_hits[i] << R"(,"power":)" << number(result.body_power.at(i)) << '}';
    }
    out << R"(],"collisions":null,"mechanics":{"collision_bodies":{"mode":"skipped"},"assemblies":{)";
    comma = {};
    for (const auto& a : scene.assemblies) {
        out << comma() << quote(a.name) << R"(:{"post_xy_mm":[)" << number(a.post[0]) << ',' << number(a.post[1])
            << R"(],"reachable":)" << a.reachable << R"(,"range_mm":[)" << number(a.lo) << ',' << number(a.hi) << ']';
        if (a.reachable) out << R"(,"post_inserted_mm":)" << number(a.inserted);
        if (a.bolt) out << R"(,"bolt_hole_mm":[)" << number((*a.bolt)[0]) << ',' << number((*a.bolt)[1]) << ']';
        if (a.base_deg) out << R"(,"base_deg":)" << number(*a.base_deg);
        out << '}';
    }
    out << "}}";
    if (hits) {
        out << R"(,"hits":[)";
        comma = {};
        for (const auto& h : result.hits) {
            out << comma() << R"({"source":)" << quote(h.source) << R"(,"detector":)" << quote(h.detector)
                << R"(,"ray":)" << h.id << R"(,"x":)" << number(h.x) << R"(,"y":)" << number(h.y)
                << R"(,"power":)" << number(h.power) << R"(,"opl":)" << number(h.opl)
                << R"(,"wavelength_nm":)" << number(h.wavelength_nm) << R"(,"dir":[)"
                << number(h.dir[0]) << ',' << number(h.dir[1]) << ',' << number(h.dir[2]) << "]}";
        }
        out << ']';
    }
    out << '}';
    return out.str();
}
}
