#include "tracing/geometric.h"
#include "tracing/spot.h"
#include "wave/polarization.h"
#include "core/reduction.h"
#include "scene/wave_scene.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace optomech {
std::string cell_fit_json(const CellFit& fit) {
    if (!(fit.engagement>0)) return {};
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(12);
    auto rounded = [](double x, int decimals) {
        double scale = decimals==6 ? 1e6 : 1e3;
        return std::round(x*scale)/scale;
    };
    out << R"(,"cell_fit":{"pitch_mm":0.635,"carrier_seat_mm":)" << fit.seat
        << R"(,"shoulder_to_seat_mm":)" << fit.offset << R"(,"clear_aperture_mm":)" << fit.aperture
        << R"(,"cell_engagement_mm":)" << rounded(fit.engagement,6)
        << R"(,"cell_turns":)" << rounded(fit.engagement/.635,3)
        << R"(,"depth_margin_mm":)" << rounded(fit.margin,6);
    if (fit.adapter>0) out << R"(,"adapter_engagement_mm":)" << rounded(fit.adapter,6)
                           << R"(,"adapter_turns":)" << rounded(fit.adapter/.635,3);
    out << "}";
    return out.str();
}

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

std::string interface_datums_json(const Scene& scene) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    auto vec = [&](const char* key, const Vec& v) {
        out << ',' << quote(key) << ":[" << v[0] << ',' << v[1] << ',' << v[2] << ']';
    };
    bool first = true;
    for (const auto* e : scene.bench_elements()) if (e->objective) {
        const auto& o = *e->objective;
        out << (first ? R"(,"objectives":{)" : ",") << quote(e->name) << R"(:{"part":)" << quote(e->part);
        first = false;
        auto point = [&](const char* key, double distance) {
            Vec v = e->position;
            for (int j=0;j<3;++j) v[j] += distance*e->axis[j];
            vec(key,v);
        };
        point("shoulder_mm",o.shoulder);
        point("nose_mm",o.nose);
        point("focus_mm",o.focus);
        if (o.seat) point("adapter_seat_mm",*o.seat);
        out << R"(,"working_distance_mm":)" << o.wd << R"(,"nose_to_focus_mm":)" << o.focus-o.nose
            << R"(,"clearance_minus_wd_mm":)" << o.focus-o.nose-o.wd << '}';
    }
    if (!first) out << '}';
    first = true;
    for (const auto* e : scene.bench_elements()) if (e->facet) {
        const auto& f = *e->facet;
        out << (first ? R"(,"fiber_ports":{)" : ",") << quote(e->name)
            << R"(:{"part":)" << quote(e->part) << R"(,"fiber":)" << quote(e->fiber);
        first = false;
        vec("tip_mm", f.position);
        vec("stop_mm", e->position);
        vec("launch_axis", f.launch);
        vec("plate_axis", e->axis);
        vec("ferrule_axis", f.outward);
        vec("normal", f.normal);
        out << R"(,"facet_transmission":)" << f.transmission;
        if (!e->cable.empty()) out << R"(,"cable":)" << quote(e->cable);
        out << '}';
    }
    if (!first) out << '}';
    return out.str();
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
using Rows = std::vector<const Hit*>;

bool has_field(const Hit* h) {
    return std::apply(physics::tracked, h->field);
}

void ghost_report(std::ostream& out, const Rows& rows, int order) {
    auto total = [](const Rows& group) {
        return reduction::sum(0, group.size(), [&](auto i) { return group[i]->power; });
    };
    std::map<physics::I, Rows> orders;
    for (auto* h : rows) orders[h->order].push_back(h);
    out << R"(,"ghosts":{"order_traced":)" << order << R"(,"rays":)" << rows.size()
        << R"(,"power":)" << number(total(rows)) << R"(,"by_order":[)";
    Comma comma;
    for (const auto& [n, group] : orders)
        out << comma() << R"({"order":)" << n << R"(,"rays":)" << group.size()
            << R"(,"power":)" << number(total(group)) << '}';
    out << "]}";
}

void detector(std::ostream& out, const Rows& rows, const Scene& scene, const Rows* ghosts = nullptr,
              int order = 0, const SourceWaves* waves = nullptr, const Wave* plane = nullptr,
              const FiberFacet* facet = nullptr) {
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
    if (ghosts) ghost_report(out, *ghosts, order);
    const bool mixed = waves && !rows.empty() && std::any_of(rows.begin(), rows.end(),
        [&](const Hit* h) { return h->source != rows.front()->source; });
    if (waves && !mixed && waves->size() == 1) plane = &waves->begin()->second;
    auto facet_power = [&](double coupled) {
        if (facet) out << R"(,"coupled_power":)" << number(coupled)
                       << R"(,"facet_transmission":)" << number(facet->transmission)
                       << R"(,"guided_power":)" << number(coupled * facet->transmission);
    };
    if (plane) {
        out << R"(,"wave":{"model":)" << (plane->radius ? R"("free_space_gaussian")" : R"("beamlets")")
            << R"(,"paths":)" << plane->paths
            << R"(,"port_power":)" << number(plane->port_power);
        if (plane->visibility)
            out << R"(,"visibility":)" << number(*plane->visibility);
        if (plane->radius)
            out << R"(,"incident_radius_mm":)" << number(plane->radius)
                << R"(,"curvature_per_mm":)" << number(plane->curvature)
                << R"(,"rayleigh_range_mm":)" << number(plane->rayleigh)
                << R"(,"waist_position_mm":)" << number(plane->waist);
        else
            out << R"(,"beamlets":)" << plane->beamlets
                << R"(,"missing_power":)" << number(plane->missing)
                << R"(,"edge_share":)" << number(plane->edge_share)
                << R"(,"spread_error_rad":)" << number(plane->spread)
                << R"(,"tilt_error_rad":)" << number(plane->tilt);
        if (plane->coupling) out << R"(,"coupling_model":"field","coupling":)" << number(*plane->coupling);
        if (plane->coupling) facet_power(*plane->coupling * plane->coherent_power);
        out << '}';
    } else if (mixed && !waves->empty()) {
        // Different sources do not interfere. Each mode projection uses the
        // coherent port power of its source, even with a finite linewidth.
        double total = reduction::sum(0, rows.size(), [&](auto i) {
            return waves->count(rows[i]->source) ? 0. : rows[i]->power;
        });
        double guided = 0, coherent = 0;
        bool valid = true;
        for (const auto& entry : *waves) {
            const auto& w = entry.second;
            total += w.port_power;
            coherent += w.coherent_power;
            if (w.coupling) guided += *w.coupling * w.coherent_power;
            else valid = false;
        }
        out << R"(,"wave":{"model":"beamlets","port_power":)" << number(total);
        if (valid) out << R"(,"coupling_model":"field","coupling":)" << number(coherent ? guided/coherent : 0.);
        if (valid) facet_power(guided);
        out << '}';
    }
    if (scene.polarized && s.power > 1e-300 && std::any_of(rows.begin(), rows.end(), has_field)) {
        auto v = stokes(rows, scene.packed);
        out << R"(,"polarization":{"stokes_s1":)" << number(v[0]) << R"(,"stokes_s2":)" << number(v[1])
            << R"(,"stokes_s3":)" << number(v[2]) << '}';
    }
    if (waves && !rows.empty()) {
        std::map<std::string, std::vector<const Hit*>> sources;
        for (auto* h : rows) sources[h->source].push_back(h);
        if (sources.size() > 1) {
            out << R"(,"by_source":{)";
            Comma comma;
            for (const auto& [source, hits] : sources) {
                out << comma() << quote(source) << ':';
                detector(out, hits, scene, nullptr, 0, nullptr, waves->count(source) ? &waves->at(source) : nullptr, facet);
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

om::transport::Result trace_bench(Scene& scene, om::transport::Params& params) {
    const auto& p=scene.packed;
    auto result = om::transport::trace(scene.rays, p, params);
    if (scene.wave && !scene.polarized && !result.ray_limit && !result.stopped_at_bounce_limit) {
        // Match trace_many: retrace only interfering wave sources as two
        // incoherent launch states. Other sources retain their scalar rays.
        std::map<std::pair<std::string, std::string>, Arrival> arrivals;
        for (const auto& h : result.hits) arrivals[{h.source, h.detector}].add(h.optical_path, h.power);
        std::vector<bool> selected(scene.rays.size());
        for (const auto& s : scene.sources) {
            if (!s.wave) continue;
            for (const auto& [key, arrival] : arrivals)
                if (key.first == s.name && arrival.multiple) selected[s.first_ray] = true;
        }
        if (std::find(selected.begin(), selected.end(), true) != selected.end()) {
            result = {};
            scene.polarized = params.polarized = true;
            polarize_launch(scene, selected);
            result = om::transport::trace(scene.rays, p, params);
        }
    }
    return result;
}

std::string geometric_report(Scene&& scene, const ReportOptions& options, std::size_t workers) {
    om::transport::Params params;
    params.workers = workers;
    params.wave_history = scene.wave && !options.no_field;
    params.polarized = scene.polarized;
    params.min_child_power = scene.min_child_power;
    params.ghost_order = options.ghosts.value_or(scene.ghost_order);
    if (params.ghost_order < 0 || params.ghost_order > max_ghost_order)
        throw std::invalid_argument("ghosts must be an integer from 0 to 8");
    WaveMap waves;
    const auto& p = scene.packed;
    auto result=trace_bench(scene,params);
    if (result.ghost_budget_exceeded || result.ghost_dropped)
        throw std::runtime_error("ghost trace exceeded its budget");
    if (result.ray_limit || result.stopped_at_bounce_limit)
        throw std::runtime_error("geometric trace exceeded the ray or bounce limit");
    for (std::size_t i = 0; i < p.names.size(); ++i)
        if (result.surface_wrong_medium[i])
            throw std::runtime_error("unexpected incident medium at " + p.names[i]);
    if (params.wave_history) waves = detector_fields(scene, result, workers);
    const bool direct = !waves.empty() && waves.begin()->second.begin()->second.radius > 0;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha;
    out << R"({"mode":)" << (direct ? R"("free_space_gaussian")" : params.wave_history ? R"("beamlets")" : R"("geometric")")
        << R"(,"scene":)" << quote(scene.name);
    out << interface_datums_json(scene);
    if (scene.wave) out << R"(,"field_calculated":)" << params.wave_history;
    if (params.ghost_order) out << R"(,"ghost_order":)" << params.ghost_order;
    out << R"(,"rays_launched":)" << scene.rays_launched
        << R"(,"rays_blocked":)" << result.blocked << R"(,"rays_escaped":)" << result.escaped
        << R"(,"total_internal_reflections":)" << result.total_internal_reflections
        << R"(,"detectors":{)";
    std::map<std::string,const FiberFacet*> facets;
    for (const auto& e : scene.elements) if (e.facet) facets.emplace(e.name,&*e.facet);
    std::map<std::string,std::vector<const Hit*>> by_detector;
    for (const auto& e : scene.elements)
        if (e.type == "detector" || e.type == "monitor") by_detector[e.name];
    for (const auto& h : result.hits) by_detector[h.detector].push_back(&h);
    std::map<std::string, Rows> ghosts;
    for (const auto& h : result.ghost_hits) ghosts[h.detector].push_back(&h);
    Comma comma;
    for (const auto& [name,rows] : by_detector) {
        out << comma() << quote(name) << ':';
        detector(out, rows, scene, params.ghost_order ? &ghosts[name] : nullptr,
                 int(params.ghost_order), &waves[name], nullptr, facets[name]);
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
        if (std::isfinite(a.ring_face)) out << R"(,"ring_face_x_mm":)" << number(a.ring_face);
        if (std::isfinite(a.mount_offset)) out << R"(,"mount_offset_mm":)" << number(a.mount_offset);
        out << cell_fit_json(a.cell_fit);
        if (a.bolt) out << R"(,"bolt_hole_mm":[)" << number((*a.bolt)[0]) << ',' << number((*a.bolt)[1]) << ']';
        if (a.base_deg) out << R"(,"base_deg":)" << number(*a.base_deg);
        out << '}';
    }
    out << R"(}},"diagnostics":[)";
    comma = {};
    if (scene.has_thermal) out << comma() << quote(thermal_reference_note);
    for (const auto& note : scene.support_notes) out << comma() << quote(note);
    out << ']';
    auto crossings = [&](const std::vector<Hit>& rows) {
        out << '[';
        comma = {};
        // Selective polarization keeps scalar rays in a mixed detector's
        // Jones columns as zero vectors. A scalar-only detector omits them.
        std::vector<bool> tracked;
        if (scene.polarized) {
            tracked.resize(p.names.size());
            for (const auto& h : rows)
                if (has_field(&h)) tracked[h.surface] = true;
        }
        for (const auto& h : rows) {
            out << comma() << R"({"source":)" << quote(h.source) << R"(,"detector":)" << quote(h.detector)
                << R"(,"ray":)" << h.id << R"(,"x":)" << number(h.x) << R"(,"y":)" << number(h.y)
                << R"(,"power":)" << number(h.power) << R"(,"opl":)" << number(h.opl)
                << R"(,"wavelength_nm":)" << number(h.wavelength_nm) << R"(,"dir":[)"
                << number(h.dir[0]) << ',' << number(h.dir[1]) << ',' << number(h.dir[2]) << ']';
            if (h.order) {
                auto via = physics::unpack_via(h.via);
                out << R"(,"order":)" << h.order << R"(,"via":[)" << via[0] << ',' << via[1] << ']';
            }
            if (scene.polarized && tracked[h.surface]) {
                auto j = detector_jones(h, p);
                out << R"(,"pol_copy":)" << int(h.copy) << R"(,"jones":[[)"
                    << number(j[0].real()) << ',' << number(j[0].imag()) << "],["
                    << number(j[1].real()) << ',' << number(j[1].imag()) << "]]";
            }
            out << '}';
        }
        out << ']';
    };
    if (options.hits) {
        out << R"(,"hits":)";
        crossings(result.hits);
        if (params.ghost_order) {
            out << R"(,"ghost_hits":)";
            crossings(result.ghost_hits);
        }
    }
    out << '}';
    return out.str();
}
}
