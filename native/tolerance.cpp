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

// Search and standalone Monte Carlo share draw IDs, factory checks, alignment
// commands and repeatability. Keep only one bounded batch of trials in memory.
std::vector<Study::Trial> Study::simulate(size_t n,std::uint64_t seed,size_t first,size_t workers,
                                          bool compensate,bool sensitivity) const {
    std::vector<Trial> trials(n);
    std::vector<std::exception_ptr> exceptions(trials.size());
    om::parallel_for(trials.size(),workers,[&](size_t begin,size_t end) {
        try {
            Workspace work(bench);
            for (size_t j=begin; j<end; ++j) {
                auto& t = trials[j];
                const auto id = first+j;
                if (sensitivity) {
                    for (const auto& e : errors) t.delta.push_back(e.bias);
                    t.delta[id/2] += (id%2 ? 1 : -1)*errors[id/2].scale;
                } else {
                    t.delta=draw(seed,id);
                    for (size_t k=0;k<errors.size();++k)
                        t.delta[k]=errors[k].bias+errors[k].scale*t.delta[k];
                }
                // Assembly precedes cooling. An impossible installation
                // cannot be repaired by scoring only the operating cases.
                std::vector<Reading> factory;
                if (!conditions.empty() && (sequential() || !parts.empty() || (compensate && !shared_alignment))) {
                    factory=evaluate(work,t.delta);
                    t.factory_invalid=factory.front().invalid;
                }
                t.readings=envelope(work,t.delta,{},factory.empty() ? nullptr : &factory);
                if (!compensate) continue;
                if (t.factory_invalid) {
                    t.alignment={Point(controls.size()),Point(controls.size()),t.readings,"invalid_geometry"};
                } else if (conditions.empty() || shared_alignment) {
                    t.alignment=align(work,t.delta,t.readings,seed,id);
                } else {
                    auto& a=t.alignment;
                    a=align(work,t.delta,factory,seed,id);
                    a.readings=envelope(work,t.delta,a.actual,&a.readings);
                }
            }
        } catch (...) {
            exceptions[begin] = std::current_exception();
        }
    });
    for (auto& error : exceptions) if (error) std::rethrow_exception(error);
    return trials;
}

Study::Yield Study::manufacturing_yield(size_t n,std::uint64_t seed,size_t first,size_t workers,bool compensate) const {
    check(!compensate || !controls.empty(),"compensation requires declared compensators");
    Yield result{};
    result.samples=n;
    const size_t total=conditions.size()*requirements.size();
    const size_t batch=std::min<size_t>(512,262144/total);
    workers=std::min(workers,std::max<size_t>(1,2000000/rays));
    for (size_t offset=0;offset<n;offset+=batch) {
        for (const auto& trial:simulate(std::min(n-offset,batch),seed,first+offset,workers,compensate,false)) {
            const auto& readings=compensate ? trial.alignment.readings : trial.readings;
            bool passed=true,invalid=false;
            for (size_t i=0;i<readings.size();++i) {
                invalid|=readings[i].invalid;
                passed&=measurement(i,readings[i]).second;
            }
            result.invalid+=invalid;
            result.passed+=passed;
        }
    }
    return result;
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
    const size_t cases=std::max<size_t>(1,conditions.size()), width=requirements.size();
    const size_t total=cases*width;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha;
    out << "{\"method\":\"" << (sensitivity ? "sensitivity" : "monte_carlo")
        << "\",\"seed\":" << seed << ",\"first\":" << first << ",\"samples\":" << count
        << ",\"rays_per_trial\":" << launches*cases;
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
    std::vector<size_t> failures(total), aligned_failures(total);
    std::vector<size_t> successes(cases), adjusted(cases);
    auto case_counts=[&](const std::vector<Reading>& readings,std::vector<size_t>& counts) {
        for (size_t k=0;k<conditions.size();++k) {
            bool ok=true;
            for (size_t i=0;i<width;++i) ok &= measurement(i,readings[k*width+i]).second;
            counts[k]+=ok;
        }
    };
    std::optional<size_t> first_failure, first_unrecovered;
    auto score = [&](const std::vector<Reading>& readings, bool write, std::vector<size_t>* misses) {
        bool passed = true;
        if (write) out << "{\"measurements\":[";
        for (size_t i=0; i<total; ++i) {
            const auto& r = requirements[i%width];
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
            if (std::any_of(readings.begin(),readings.end(),[](auto& v){return v.invalid;})) out << ",\"invalid_geometry\":true";
            out << '}';
        }
        return passed;
    };
    out << "],\"nominal\":";
    if (conditions.empty()) score(reference,true,nullptr);
    else {
        Workspace work(bench);
        score(envelope(work,{}),true,nullptr);
        out << ",\"reference_k\":" << reference_k << ",\"compensation\":"
            << quote(compensate ? (shared_alignment ? "shared" : "reference_only") : "none");
    }
    if (ordered && ordered->barrel) out << R"(,"barrel":)" << ordered->barrel->report(ordered->lenses);
    out << ",\"trials\":[";
    size_t factory_invalid=0, recovered=0, invalid=0, passed=0, aligned=0, evaluations=0, lost_after_setting=0;
    std::map<std::string,size_t> statuses;
    Point peak(controls.size()), travel(controls.size());
    std::vector<size_t> limits(controls.size());
    // Bound temporary storage independently of population size. Join before
    // reducing in trial order so worker scheduling never affects the report.
    const size_t batch = std::min<size_t>(512,262144/total);
    for (size_t offset=0; offset<count; offset+=batch) {
        auto trials=simulate(std::min(batch,count-offset),seed,first+offset,workers,compensate,sensitivity);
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
            factory_invalid+=t.factory_invalid;
            invalid+=std::any_of(t.readings.begin(),t.readings.end(),[](auto& v){return v.invalid;});
            case_counts(t.readings,successes);
            const bool as_built=score(t.readings,write,&failures);
            if (as_built) ++passed;
            else if (!first_failure) first_failure = first+offset+j;
            auto geometry=[&](double focus) {
                if (!write || !ordered || !ordered->barrel) return;
                report_barrel(out,t.delta,nullptr,focus);
                if (conditions.empty()) return;
                out << R"(,"barrel_cases":[)";
                bool comma=false;
                for (const auto& c:conditions) {
                    if (comma) out << ',';
                    out << R"({"name":)" << quote(c.name);
                    report_barrel(out,t.delta,&c,focus);
                    out << '}';
                    comma=true;
                }
                out << ']';
            };
            geometry(0);
            if (compensate) {
                const auto& a=t.alignment;
                evaluations+=a.evaluations;
                lost_after_setting+=a.lost_after_setting;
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
                case_counts(a.readings,adjusted);
                if (score(a.readings,write,&aligned_failures)) {
                    ++aligned;
                    recovered+=!as_built;
                }
                else {
                    if (!first_unrecovered) first_unrecovered=first+offset+j;
                }
                geometry(a.actual.empty() ? 0 : a.actual.front());
                if (write) out << '}';
            }
            if (write) out << '}';
        }
    }
    out << "],\"requirements\":[";
    for (size_t i=0; i<total; ++i) {
        const auto& r = requirements[i%width];
        if (i) out << ',';
        out << '{';
        describe_requirement(out,r);
        if (!conditions.empty()) out << ",\"case\":" << quote(conditions[i/width].name);
        out << ",\"failures\":" << failures[i];
        if (compensate) out << ",\"aligned_failures\":" << aligned_failures[i];
        out << '}';
    }
    out << "],\"passed\":" << passed;
    if (sequential() || !parts.empty()) out << ",\"invalid_geometry\":" << invalid;
    if (!conditions.empty()) out << ",\"factory_invalid_geometry\":" << factory_invalid;
    auto yield_report=[&](size_t successes,std::optional<size_t> failure) {
        if (sensitivity) return;
        out << ",\"first_failure\":" << (failure ? std::to_string(*failure) : "null");
        const auto [lo,hi]=wilson(successes,count);
        out << ",\"yield\":" << double(successes)/count << ",\"wilson_95\":[" << lo << ',' << hi << ']';
    };
    yield_report(passed,first_failure);
    if (!conditions.empty()) {
        out << ",\"thermal_cases\":[";
        for (size_t k=0;k<cases;++k) {
            if (k) out << ',';
            auto& report=conditions[k].report;
            out << report.substr(0,report.size()-1) << ",\"passed\":" << successes[k];
            auto rates=[&](size_t n) {
                if (sensitivity) return;
                auto [lo,hi]=wilson(n,count);
                out << ",\"yield\":" << double(n)/count << ",\"wilson_95\":[" << lo << ',' << hi << ']';
            };
            rates(successes[k]);
            if (compensate) {
                out << ",\"aligned\":{\"passed\":" << adjusted[k];
                rates(adjusted[k]);
                out << '}';
            }
            out << '}';
        }
        out << ']';
    }
    if (compensate) {
        out << ",\"aligned\":{\"passed\":" << aligned << ",\"recovered\":" << recovered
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
