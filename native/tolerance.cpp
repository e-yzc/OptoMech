#include "tolerance.h"
#include "geometric.h"
#include "parallel.h"
#include "spot.h"
#include <exception>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>

namespace optomech::tolerance {
namespace {
using std::size_t;
using std::string;
constexpr double pi = 3.14159265358979323846;

void check(bool ok, const string& message) {
    if (!ok) throw std::invalid_argument("tolerancing: " + message);
}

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

Study::Study(Value root, Records& records) {
    auto spec = root.get("tolerancing");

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
    check(!input.empty() && input.size() <= 256, "expected 1 to 256 errors");
    std::set<string> names;
    for (const auto& row : input) {
        const auto target = row.get("of").text(), axis = row.get("vary").text();
        const auto name = row.str("name", target+"."+axis);
        check(names.insert(name).second, "duplicate error " + name);
        const bool wedge=axis=="wedge_x_deg" || axis=="wedge_y_deg";
        const bool manufacturing=wedge || axis=="r1" || axis=="r2" || axis=="thickness" ||
                                 axis=="gap_after" || axis=="index";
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
    configure_alignment(spec,records);
    configure_search(spec);
    Workspace work(bench);
    reference = evaluate(work, {});
    check(!reference.front().invalid,"invalid nominal lens geometry");
    for (size_t i=0; i<requirements.size(); ++i)
        check(requirements[i].measure!="centroid_displacement_mm" || reference[i].throughput>0,
              "no nominal centroid at " + requirements[i].detector);
}

std::vector<Study::Reading> Study::evaluate(Workspace& work, const Point& delta, const Point& settings) const {
    // Recreate every pose from nominal, including the fixed seat before actuation.
    // Neither optical errors nor the preceding candidate can change the stops.
    if (system) return trace_surfaces(delta,settings);
    if (ordered) return trace_ordered(delta,settings);
    work.packed.sf = bench.packed.sf;
    if (!parts.empty()) {
        try {
            manufacture(work.packed,delta);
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
    if (!controls.empty()) work.packed.bf=bench.packed.bf;
    if (!settings.empty()) actuate(work.packed,settings);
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

std::string Study::run(size_t samples, std::uint64_t seed, size_t first, bool details, size_t workers, bool compensate) const {
    check(!compensate || !controls.empty(), "compensation requires declared compensators");
    const bool sensitivity = samples==0;
    check(first<=0xffffffffULL && samples<=10000000, "invalid trial range");
    const size_t count = sensitivity ? 2*errors.size() : samples;
    check(!sensitivity || first==0, "sensitivity starts at zero");
    check(first+count-1 <= 0xffffffffULL, "trial index exceeds replay range");
    // Limit simultaneous launch storage on large benches. The transport
    // kernel also allocates space for active branches and detector arrivals.
    workers = std::min(workers, std::max<size_t>(1, 2000000 / std::max<size_t>(1,sequential() ? rays : launches)));
    struct Trial {
        std::vector<double> delta;
        std::vector<Reading> readings;
        Alignment alignment;
    };
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha;
    out << "{\"method\":\"" << (sensitivity ? "sensitivity" : "monte_carlo")
        << "\",\"seed\":" << seed << ",\"first\":" << first << ",\"samples\":" << count
        << ",\"rays_per_trial\":" << launches;
    if (sequential()) out << ",\"kind\":\"" << (system ? "sequential-surfaces" : "sequential")
                          << "\",\"rays_per_wavelength\":" << rays;
    out << ",\"errors\":[";
    for (size_t i=0; i<errors.size(); ++i) {
        const auto& e = errors[i];
        if (i) out << ',';
        out << "{\"name\":" << quote(e.name) << ",\"of\":" << quote(e.target) << ",\"vary\":" << quote(e.axis)
            << ",\"unit\":\"" << (e.axis=="a2" || e.term ? "coefficient" : e.axis=="conic" ? "conic" : e.axis=="index" ? "index" : e.rotation ? "deg" : "mm") << "\",\""
            << (e.normal ? "sigma" : "half_width") << "\":" << e.scale;
        if (e.bias) out << ",\"bias\":" << e.bias;
        out << '}';
    }
    std::vector<size_t> failures(requirements.size()), aligned_failures(requirements.size());
    std::optional<size_t> first_failure, first_unrecovered;
    auto score = [&](const std::vector<Reading>& readings, bool write, std::vector<size_t>* misses) {
        bool passed = true;
        if (write) out << "{\"measurements\":[";
        for (size_t i=0; i<requirements.size(); ++i) {
            const auto& r = requirements[i];
            const auto& v = readings[i];
            auto [value,met]=measurement(i,v);
            if (misses && !met) ++(*misses)[i];
            passed &= met;
            if (write) {
                if (i) out << ',';
                out << "{\"value\":";
                if (!v.invalid && (v.throughput>0 || r.lower)) out << value;
                else out << "null";
                out << ",\"coverage\":" << v.coverage << ",\"met\":" << met << '}';
            }
        }
        if (write) {
            out << "],\"passed\":" << passed;
            if (readings.front().invalid) out << ",\"invalid_geometry\":true";
            out << '}';
        }
        return passed;
    };
    out << "],\"nominal\":";
    score(reference,true,nullptr);
    out << ",\"trials\":[";
    size_t invalid=0, passed=0, aligned=0, evaluations=0, lost_after_setting=0;
    std::map<std::string,size_t> statuses;
    Point peak(controls.size()), travel(controls.size());
    std::vector<size_t> limits(controls.size());
    // Bound temporary storage independently of population size. Join before
    // reducing in trial order so worker scheduling never affects the report.
    constexpr size_t batch = 512;
    for (size_t offset=0; offset<count; offset+=batch) {
        std::vector<Trial> trials(std::min(batch,count-offset));
        std::vector<std::exception_ptr> exceptions(trials.size());
        om::parallel_for(trials.size(),workers,[&](size_t begin,size_t end) {
            try {
                Workspace work(bench);
                for (size_t j=begin; j<end; ++j) {
                    auto& t = trials[j];
                    const auto id = first+offset+j;
                    if (sensitivity) {
                        for (const auto& e : errors) t.delta.push_back(e.bias);
                        t.delta[id/2] += (id%2 ? 1 : -1)*errors[id/2].scale;
                    } else {
                        t.delta=draw(seed,id);
                        for (size_t k=0;k<errors.size();++k)
                            t.delta[k]=errors[k].bias+errors[k].scale*t.delta[k];
                    }
                    t.readings = evaluate(work,t.delta);
                    if (compensate) t.alignment=align(work,t.delta,t.readings,seed,id);
                }
            } catch (...) {
                exceptions[begin] = std::current_exception();
            }
        });
        for (auto& error : exceptions) if (error) std::rethrow_exception(error);
        for (size_t j=0; j<trials.size(); ++j) {
            const auto& t = trials[j];
            const bool write = sensitivity || details;
            if (write) {
                if (offset+j) out << ',';
                out << "{\"index\":" << first+offset+j << ",\"offsets\":[";
                for (size_t i=0; i<t.delta.size(); ++i) {
                    if (i) out << ',';
                    out << t.delta[i];
                }
                out << "],\"result\":";
            }
            invalid+=t.readings.front().invalid;
            if (score(t.readings,write,&failures)) ++passed;
            else if (!first_failure) first_failure = first+offset+j;
            if (compensate) {
                const auto& a=t.alignment;
                evaluations+=a.evaluations;
                ++statuses[a.status];
                if (write) out << ",\"alignment\":{\"search_status\":" << quote(a.status)
                               << ",\"evaluations\":" << a.evaluations << ",\"settings\":[";
                for (size_t k=0;k<controls.size();++k) {
                    const auto& c=controls[k];
                    const double x=a.actual[k];
                    const bool limit=(x!=0 && (x==c.lo || x==c.hi));
                    peak[k]=std::max(peak[k],std::abs(x));
                    travel[k]+=std::abs(x);
                    limits[k]+=limit;
                    if (write) {
                        if (k) out << ',';
                        out << "{\"command\":" << a.commanded[k] << ",\"actual\":" << x
                            << ",\"at_limit\":" << limit << ",\"remaining\":[" << x-c.lo << ',' << c.hi-x << "]}";
                    }
                }
                if (write) out << "],\"result\":";
                if (score(a.readings,write,&aligned_failures)) ++aligned;
                else {
                    if (a.status=="target_met") ++lost_after_setting;
                    if (!first_unrecovered) first_unrecovered=first+offset+j;
                }
                if (write) out << '}';
            }
            if (write) out << '}';
        }
    }
    out << "],\"requirements\":[";
    for (size_t i=0; i<requirements.size(); ++i) {
        const auto& r = requirements[i];
        if (i) out << ',';
        out << '{';
        describe_requirement(out,r);
        out << ",\"failures\":" << failures[i];
        if (compensate) out << ",\"aligned_failures\":" << aligned_failures[i];
        out << '}';
    }
    out << "],\"passed\":" << passed;
    if (sequential() || !parts.empty()) out << ",\"invalid_geometry\":" << invalid;
    auto yield_report=[&](size_t successes,std::optional<size_t> failure) {
        if (sensitivity) return;
        out << ",\"first_failure\":" << (failure ? std::to_string(*failure) : "null");
        const auto [lo,hi]=wilson(successes,count);
        out << ",\"yield\":" << double(successes)/count << ",\"wilson_95\":[" << lo << ',' << hi << ']';
    };
    yield_report(passed,first_failure);
    if (compensate) {
        out << ",\"aligned\":{\"passed\":" << aligned << ",\"recovered\":" << aligned-passed
            << ",\"lost_after_setting\":" << lost_after_setting
            << ",\"evaluations\":" << evaluations << ",\"max_evaluations\":" << max_evaluations;
        yield_report(aligned,first_unrecovered);
        out << ",\"search_statuses\":{";
        bool comma=false;
        for (const auto& [key,n] : statuses) {
            if (comma) out << ',';
            out << quote(key) << ':' << n;
            comma=true;
        }
        out << "},\"compensators\":[";
        for (size_t k=0;k<controls.size();++k) {
            const auto& c=controls[k];
            if (k) out << ',';
            out << "{\"of\":" << quote(c.target) << ",\"vary\":" << quote(c.axis)
                << ",\"installed_limits\":[" << c.physical_lo << ',' << c.physical_hi
                << "],\"bounds\":[" << c.lo << ',' << c.hi << "],\"resolution\":" << c.resolution
                << ",\"repeatability_sigma\":" << c.sigma << ",\"max_abs_travel\":" << peak[k]
                << ",\"mean_abs_travel\":" << travel[k]/count << ",\"at_limit\":" << limits[k] << '}';
        }
        out << "]}";
    }
    out << '}';
    return out.str();
}
} // namespace optomech::tolerance
