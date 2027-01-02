#include "tolerancing/tolerance.h"
#include "tracing/geometric.h"
#include "tracing/spot.h"
#include "tolerancing/tolerance_check.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

namespace optomech::tolerance {
namespace {
using std::size_t;
using std::string;
constexpr double pi = 3.14159265358979323846;
using validation::check;
} // namespace

// SplitMix64. Each realization owns a disjoint block of counters, including
// both variates of each Box-Muller pair. No thread-local generator state.
double Study::uniform(std::uint64_t seed, std::uint64_t counter) {
    auto x = seed + 0x9e3779b97f4a7c15ULL * (counter + 1);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return (double((x ^ (x >> 31)) >> 12) + .5) * 0x1p-52;
}

Vec Study::rotate(Vec v, Vec axis, double angle) {
    const auto c = std::cos(angle), s = std::sin(angle);
    const auto perp = cross(axis, v);
    const auto dot = std::inner_product(axis.begin(), axis.end(), v.begin(), 0.);
    for (int k=0; k<3; ++k) v[k] = c*v[k] + s*perp[k] + (1-c)*dot*axis[k];
    return v;
}

// Packed rows put every optical face before every rim. Both pose errors
// and actuators must move all rows belonging to the element.
std::vector<size_t> Study::surfaces_of(const Element& element) const {
    size_t face=0, edge=0;
    for (const auto& e : bench.elements) edge+=e.faces;
    std::vector<size_t> rows;
    for (const auto& e : bench.elements) {
        if (&e==&element) {
            for (size_t i=0; i<e.faces; ++i) rows.push_back(face+i);
            for (size_t i=0; i<e.edges; ++i) rows.push_back(edge+i);
            break;
        }
        face+=e.faces;
        edge+=e.edges;
    }
    return rows;
}

Study::Study(Value root, Records& records,bool sweep) {
    auto cfg=root.fields.extract("thermal");
    check(!sweep || cfg,"thermal command requires a thermal block");
    auto spec = sweep && !root.has("tolerancing") ? parse_yaml("{}") : root.get("tolerancing");
    if (sweep) spec.fields["errors"]=parse_yaml("[]");

    root.fields.erase("tolerancing");
    if (root.str("kind")=="sequential" || root.str("kind")=="sequential-surfaces") {
        spec.keys({"correlations","worst_case","robust_design","allocation","errors","requirements","compensators","max_evaluations","fields_deg","rays_per_wavelength"});
        prepare_ordered(root,spec,records);
    } else {
        spec.keys({"correlations","worst_case","robust_design","allocation","errors","requirements","compensators","max_evaluations"});
        bench = build_scene(root, records);
        launches=bench.rays.size();
    }
    check(!bench.wave && !bench.polarized && !bench.ghost_order && !root.has("coupling"),
          "only scalar geometric scenes without ghosts are supported");
    for (const auto& source : bench.sources) emitted += source.power;
    check(std::isfinite(emitted) && emitted > 0, "invalid emitted power");
    const auto& input = spec.get("errors").list();
    check((sweep || !input.empty()) && input.size() <= 256, "expected 1 to 256 errors");
    std::set<string> names;
    for (const auto& row : input) {
        const auto target = row.get("of").text(), axis = row.get("vary").text();
        const auto name = row.str("name", target+"."+axis);
        check(names.insert(name).second, "duplicate error " + name);
        const bool wedge=axis=="wedge_x_deg" || axis=="wedge_y_deg";
        const bool manufacturing=wedge || axis=="r1" || axis=="r2" || axis=="thickness" ||
                                 axis=="gap_after" || axis=="index" || (ordered && ordered->barrel && axis=="bore_diameter");
        const bool rotation = wedge || axis=="tilt_x_deg" || axis=="tilt_y_deg" || axis=="roll_deg";
        const bool local = axis=="local_x" || axis=="local_y" || axis=="local_z";
        check(!ordered || manufacturing,"sequential prescriptions require manufacturing errors");
        check(system || manufacturing || rotation || local || axis=="x" || axis=="y" || axis=="z", "unknown axis " + axis);
        const bool coefficient=system && axis.size()>1 && axis.front()=='a' &&
                               axis.find_first_not_of("0123456789",1)==string::npos;
        const string unit=coefficient ? "coefficient" : axis=="conic" ? "conic" : axis=="index" ? "index" : rotation ? "deg" : "mm";
        string width="half_width_"+unit, sigma="sigma_"+unit;
        bool normal = row.has(sigma);
        row.keys({"bias","of","vary","name",normal ? sigma.c_str() : width.c_str()});
        double scale = row.get(normal ? sigma : width).number(true);
        check(scale <= 1e6, "error scale exceeds supported range");
        Error e{name,target,axis,{},{},rotation,normal,scale,{}};
        e.bias=row.num("bias",0);
        check(std::abs(e.bias)<=1e6,"bias exceeds supported range");
        if (system) {
            add_surface_error(e);
            errors.push_back(std::move(e));
            continue;
        }
        if (ordered && ordered->barrel && axis=="bore_diameter") {
            check(target=="barrel","bore_diameter requires of: barrel");
            errors.push_back(e);
            continue;
        }
        if (manufacturing) {
            add_manufacturing(e);
            errors.push_back(std::move(e));
            continue;
        }
        Vec optical{};
        for (const auto& el : bench.elements) if (el.name==target) {
            e.pivot=el.position;
            optical=el.axis;
            e.surfaces=surfaces_of(el);
        }
        for (const auto& src : bench.sources) if (src.name == target) {
            e.first = src.first_ray;
            e.count = src.count;
            e.pivot = src.position;
            optical = src.axis;
        }
        check(e.count || !e.surfaces.empty(), "unknown optical target " + target);
        if (local || rotation) {
            const int k = axis=="tilt_x_deg" || axis=="local_x" ? 0 :
                          axis=="tilt_y_deg" || axis=="local_y" ? 1 : 2;
            e.direction = frame_from_axis(optical)[k];
        } else e.direction[axis.front()-'x'] = 1;
        errors.push_back(std::move(e));
    }
    if (sweep && !spec.has("requirements")) {
        unconstrained=true;
        auto& rows=spec.fields["requirements"];
        rows.kind=Value::Sequence;
        auto add=[&](const string& name) {
            for (auto metric:{"throughput, min: 0","rms_radius_mm, max: 1e30","centroid_displacement_mm, max: 1e30"})
                rows.items.push_back(parse_yaml("{at: "+quote(name)+", measure: "+metric+"}"));
        };
        if (sequential()) add("image");
        else for (const auto& e:bench.elements) if (e.type=="detector") add(e.name);
    }
    check(spec.get("requirements").list().size()<=256, "expected at most 256 requirements");
    for (const auto& r : spec.get("requirements").list()) {
        const auto at = r.get("at").text(), metric = r.get("measure").text();
        check(sequential() ? at=="image" : std::any_of(bench.elements.begin(),bench.elements.end(),[&](const Element& el) {
            return el.name==at && el.type=="detector";
        }), "unknown detector " + at);
        const bool lower = metric=="throughput" || metric=="coverage";
        check(lower || metric=="rms_radius_mm" || metric=="centroid_displacement_mm", "unknown measure " + metric);
        const char* key = lower ? "min" : "max";
        if (sequential()) r.keys({"at","measure",key,"min_coverage","wavelength_nm"});
        else r.keys({"at","measure",key,"min_coverage"});
        const double limit = r.get(key).number(), coverage = r.num("min_coverage",lower ? 0 : 1);
        check(limit>=0 && (!lower || limit<=1) && coverage>=0 && coverage<=1, "invalid requirement bounds");
        if (!sequential()) requirements.push_back({at,metric,lower,limit,coverage});
        else {
            const auto before=requirements.size();
            const auto wavelength=r.has("wavelength_nm") ? r.get("wavelength_nm").number(true) : 0.;
            for (size_t k=0;k<fields.size()*bench.sources.size();++k)
                if (!wavelength || bench.sources[k%bench.sources.size()].wavelength_nm==wavelength)
                    requirements.push_back({at,metric,lower,limit,coverage,k});
            check(requirements.size()>before,"unknown prescription wavelength");
            check(requirements.size()<=1024,"too many field and wavelength requirements");
        }
    }
    check(!requirements.empty(), "expected at least one requirement");
    if (cfg) prepare_thermal(cfg.mapped(),root,records);
    if (!sweep) {
        configure_alignment(spec,records);
        configure_search(spec);
    }
    Workspace work(bench);
    reference = evaluate(work, {});
    check(!reference.front().invalid,"invalid nominal lens geometry");
    for (size_t i=0; i<requirements.size(); ++i)
        check(unconstrained || requirements[i].measure!="centroid_displacement_mm" || reference[i].throughput>0,
              "no nominal centroid at " + requirements[i].detector);
}

std::vector<Study::Reading> Study::evaluate(Workspace& work, const Point& delta, const Point& settings,const Condition* condition) const {
    // Recreate every pose from nominal, including the fixed seat before actuation.
    // Neither optical errors nor the preceding candidate can change the stops.
    if (system) return trace_surfaces(delta,settings,condition);
    if (ordered) return trace_ordered(delta,settings,condition);
    work.packed.sf = bench.packed.sf;
    if (!condition && !conditions.empty()) work.packed.sa=bench.packed.sa;
    std::vector<Vec> moves;
    if (!parts.empty() || (!conditions.empty() && !conditions.front().paths.empty())) {
        try {
            moves=manufacture(work.packed,delta,condition);
        } catch (const std::invalid_argument&) {
            return invalid_geometry();
        }
    }
    bool sourceMoved = false;
    for (size_t i=0; i<delta.size(); ++i) {
        if (delta[i]==0 || errors[i].lens) continue;
        const auto& e = errors[i];
        const double angle = delta[i]*(pi/180.);
        auto point = [&](Vec p) {
            if (e.rotation) {
                for (int k=0; k<3; ++k) p[k] -= e.pivot[k];
                p = rotate(p,e.direction,angle);
                for (int k=0; k<3; ++k) p[k] += e.pivot[k];
            } else {
                for (int k=0; k<3; ++k) p[k] += delta[i]*e.direction[k];
            }
            return p;
        };
        if (e.count && !sourceMoved) {
            work.rays = bench.rays;
            sourceMoved = true;
        }
        for (size_t j=e.first; j<e.first+e.count; ++j) {
            auto& ray = work.rays[j];
            ray.pos = point(ray.pos);
            if (e.rotation) ray.dir = rotate(ray.dir,e.direction,angle);
        }
        for (auto j : e.surfaces) {
            auto* f = work.packed.sf.data()+physics::NF*j;
            auto* o = f+physics::O;
            auto origin = point({o[0],o[1],o[2]});
            std::copy(origin.begin(),origin.end(),o);
            if (e.rotation) for (int k=0; k<3; ++k) {
                auto* a = f+physics::R0+k;
                auto v = rotate({a[0],a[3],a[6]},e.direction,angle);
                for (int t=0; t<3; ++t) a[t*3] = v[t];
            }
        }
    }
    if (!controls.empty() || !conditions.empty()) work.packed.bf=bench.packed.bf;
    if (!settings.empty()) actuate(work.packed,settings);
    // Pose errors use room-temperature pivots. Translate the entire local
    // frame afterwards so roll cannot rotate the seat displacement.
    for (size_t i=0;i<moves.size();++i)
        for (auto row:conditions.front().paths[i].rows) for (size_t k=0;k<3;++k)
            work.packed.sf[row*physics::NF+physics::O+k]+=moves[i][k];
    if (condition) for (const auto& motion:condition->motions) {
        for (auto row:motion.rows) for (size_t k=0;k<3;++k)
            work.packed.sf[row*physics::NF+physics::O+k]+=motion.offset[k];
        for (auto body:motion.bodies) {
            using namespace physics;
            auto* b=work.packed.bf.data()+body*work.packed.body_stride;
            for (size_t k=0;k<3;++k) {
                b[B_C+k]+=motion.offset[k];
                b[B_H+k]*=motion.body_scale;
            }
            b[B_BORE]*=motion.body_scale;
            b[B_BOREZ]*=motion.body_scale;
            b[B_BOREEND]*=motion.body_scale;
            b[B_BR2]*=motion.body_scale*motion.body_scale;
        }
    }
    om::transport::Params params;
    params.min_child_power = bench.min_child_power;
    const auto result = om::transport::trace(sourceMoved ? work.rays : bench.rays, work.packed, params);
    check(!result.ray_limit && !result.stopped_at_bounce_limit, "truncated trace");
    std::vector<Reading> out;
    for (const auto& r : requirements) {
        work.x.clear();
        work.y.clear();
        work.power.clear();
        std::fill(work.seen.begin(), work.seen.end(), 0);
        size_t arrivals = 0;
        for (const auto& h : result.hits) if (h.detector==r.detector && h.power>0) {
            work.x.push_back(h.x);
            work.y.push_back(h.y);
            work.power.push_back(h.power);
            if (!work.seen.at(h.id)) ++arrivals;
            work.seen[h.id] = 1;
        }
        auto spot = measure_position(work.x.size(),work.x.data(),work.y.data(),work.power.data(),true);
        out.push_back({spot.x,spot.y,spot.rms,spot.power/emitted,double(arrivals)/bench.rays.size()});
    }
    return out;
}

void Study::describe_requirement(std::ostream& out,const Requirement& r) const {
    out << "\"at\":" << quote(r.detector) << ",\"measure\":" << quote(r.measure)
        << ",\"" << (r.lower ? "min" : "max") << "\":" << r.limit
        << ",\"min_coverage\":" << r.coverage;
    if (sequential()) {
        auto field=fields[r.channel/bench.sources.size()];
        out << ",\"field_deg\":[" << field[0] << ',' << field[1] << "],\"wavelength_nm\":"
            << bench.sources[r.channel%bench.sources.size()].wavelength_nm;
    }
}

std::pair<double,bool> Study::measurement(size_t i, const Reading& v) const {
    if (i>=requirements.size()) i%=requirements.size();
    const auto& r=requirements[i];
    const double value = r.measure=="throughput" ? v.throughput : r.measure=="coverage" ? v.coverage :
                         r.measure=="rms_radius_mm" ? v.rms : std::hypot(v.x-reference[i].x,v.y-reference[i].y);
    check(std::isfinite(value), "nonfinite measurement");
    return {value,v.throughput>0 && v.coverage>=r.coverage && (r.lower ? value>=r.limit : value<=r.limit)};
}

std::pair<double,double> Study::wilson(size_t passed,size_t n) {
    constexpr double z=1.959963984540054;
    const double p=double(passed)/n, d=n+z*z;
    const double center=(passed+z*z/2)/d, half=z*std::sqrt(n*p*(1-p)+z*z/4)/d;
    return {passed ? center-half : 0., passed==n ? 1. : center+half};
}

} // namespace optomech::tolerance
