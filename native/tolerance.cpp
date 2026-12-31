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

// SplitMix64. Each realization owns a disjoint block of counters, including
// both variates of each Box-Muller pair. No thread-local generator state.
double uniform(std::uint64_t seed, std::uint64_t counter) {
    auto x = seed + 0x9e3779b97f4a7c15ULL * (counter + 1);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return (double((x ^ (x >> 31)) >> 12) + .5) * 0x1p-52;
}

Vec rotate(Vec v, Vec axis, double angle) {
    const auto c = std::cos(angle), s = std::sin(angle);
    const auto perp = cross(axis, v);
    const auto dot = std::inner_product(axis.begin(), axis.end(), v.begin(), 0.);
    for (int k=0; k<3; ++k) v[k] = c*v[k] + s*perp[k] + (1-c)*dot*axis[k];
    return v;
}
}

struct Study::Workspace {
    om::transport::Packed packed;
    std::vector<om::transport::Ray> rays;
    std::vector<double> x, y, power;
    std::vector<unsigned char> seen;
    explicit Workspace(const Scene& s) : packed(s.packed), seen(s.rays.size()) {}
};

Study::Study(Value root, Records& records) {
    auto spec = root.get("tolerancing");
    spec.keys({"errors","requirements"});
    root.fields.erase("tolerancing");
    bench = build_scene(root, records);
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
        const bool rotation = axis=="tilt_x_deg" || axis=="tilt_y_deg" || axis=="roll_deg";
        const bool local = axis=="local_x" || axis=="local_y" || axis=="local_z";
        check(rotation || local || axis=="x" || axis=="y" || axis=="z", "unknown axis " + axis);
        string width = rotation ? "half_width_deg" : "half_width_mm";
        string sigma = rotation ? "sigma_deg" : "sigma_mm";
        bool normal = row.has(sigma);
        row.keys({"of","vary","name",normal ? sigma.c_str() : width.c_str()});
        double scale = row.get(normal ? sigma : width).number(true);
        check(scale <= 1e6, "error scale exceeds supported range");
        Error e{name,target,axis,{},{},rotation,normal,scale,{}};
        Vec optical{};
        size_t face = 0, edge = 0;
        for (const auto& el : bench.elements) edge += el.faces;
        for (const auto& el : bench.elements) {
            if (el.name == target) {
                e.pivot = el.position;
                optical = el.axis;
                for (size_t j=0; j<el.faces; ++j) e.surfaces.push_back(face+j);
                for (size_t j=0; j<el.edges; ++j) e.surfaces.push_back(edge+j);
            }
            face += el.faces;
            edge += el.edges;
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
        check(std::any_of(bench.elements.begin(),bench.elements.end(),[&](const Element& el) {
            return el.name==at && el.type=="detector";
        }), "unknown detector " + at);
        const bool lower = metric=="throughput" || metric=="coverage";
        check(lower || metric=="rms_radius_mm" || metric=="centroid_displacement_mm", "unknown measure " + metric);
        const char* key = lower ? "min" : "max";
        r.keys({"at","measure",key,"min_coverage"});
        const double limit = r.get(key).number(), coverage = r.num("min_coverage",lower ? 0 : 1);
        check(limit>=0 && (!lower || limit<=1) && coverage>=0 && coverage<=1, "invalid requirement bounds");
        requirements.push_back({at,metric,lower,limit,coverage});
    }
    check(!requirements.empty(), "expected at least one requirement");
    Workspace work(bench);
    reference = evaluate(work, {});
    for (size_t i=0; i<requirements.size(); ++i)
        check(requirements[i].measure!="centroid_displacement_mm" || reference[i].throughput>0,
              "no nominal centroid at " + requirements[i].detector);
}

std::vector<Study::Reading> Study::evaluate(Workspace& work, const std::vector<double>& delta) const {
    // Reset poses from nominal. The packed hardware, coating and glass tables
    // remain unchanged for the lifetime of this worker.
    work.packed.sf = bench.packed.sf;
    bool sourceMoved = false;
    for (size_t i=0; i<delta.size(); ++i) {
        if (delta[i]==0) continue;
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

std::string Study::run(size_t samples, std::uint64_t seed, size_t first, bool details, size_t workers) const {
    const bool sensitivity = samples==0;
    check(first<=0xffffffffULL && samples<=10000000, "invalid trial range");
    const size_t count = sensitivity ? 2*errors.size() : samples;
    check(!sensitivity || first==0, "sensitivity starts at zero");
    check(first+count-1 <= 0xffffffffULL, "trial index exceeds replay range");
    // Limit simultaneous launch storage on large benches. The transport
    // kernel also allocates space for active branches and detector arrivals.
    workers = std::min(workers, std::max<size_t>(1, 2000000 / std::max<size_t>(1,bench.rays.size())));
    struct Trial {
        std::vector<double> delta;
        std::vector<Reading> readings;
    };
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha;
    out << "{\"method\":\"" << (sensitivity ? "sensitivity" : "monte_carlo")
        << "\",\"seed\":" << seed << ",\"first\":" << first << ",\"samples\":" << count
        << ",\"rays_per_trial\":" << bench.rays.size() << ",\"errors\":[";
    for (size_t i=0; i<errors.size(); ++i) {
        const auto& e = errors[i];
        if (i) out << ',';
        out << "{\"name\":" << quote(e.name) << ",\"of\":" << quote(e.target) << ",\"vary\":" << quote(e.axis)
            << ",\"unit\":\"" << (e.rotation ? "deg" : "mm") << "\",\""
            << (e.normal ? "sigma" : "half_width") << "\":" << e.scale << '}';
    }
    std::vector<size_t> failures(requirements.size());
    std::optional<size_t> first_failure;
    auto score = [&](const std::vector<Reading>& readings, bool write, bool nominal) {
        bool passed = true;
        if (write) out << "{\"measurements\":[";
        for (size_t i=0; i<requirements.size(); ++i) {
            const auto& r = requirements[i];
            const auto& v = readings[i];
            double value = r.measure=="throughput" ? v.throughput : r.measure=="coverage" ? v.coverage :
                           r.measure=="rms_radius_mm" ? v.rms : std::hypot(v.x-reference[i].x,v.y-reference[i].y);
            check(std::isfinite(value), "nonfinite measurement");
            bool valid = v.throughput>0;
            bool met = valid && v.coverage>=r.coverage && (r.lower ? value>=r.limit : value<=r.limit);
            if (!nominal && !met) ++failures[i];
            passed &= met;
            if (write) {
                if (i) out << ',';
                out << "{\"value\":";
                if (valid || r.lower) out << value;
                else out << "null";
                out << ",\"coverage\":" << v.coverage << ",\"met\":" << met << '}';
            }
        }
        if (write) out << "],\"passed\":" << passed << '}';
        return passed;
    };
    out << "],\"nominal\":";
    score(reference,true,true);
    out << ",\"trials\":[";
    size_t passed = 0;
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
                    t.delta.resize(errors.size());
                    if (sensitivity) t.delta[id/2] = (id%2 ? 1 : -1)*errors[id/2].scale;
                    else for (size_t k=0; k<errors.size(); ++k) {
                        const auto counter = std::uint64_t(id)*512+2*k;
                        const auto u = uniform(seed,counter);
                        const auto z = errors[k].normal ?
                            std::sqrt(-2*std::log(u))*std::cos(2*pi*uniform(seed,counter+1)) : 2*u-1;
                        t.delta[k] = errors[k].scale*z;
                    }
                    t.readings = evaluate(work,t.delta);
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
            if (score(t.readings,write,false)) ++passed;
            else if (!first_failure) first_failure = first+offset+j;
            if (write) out << '}';
        }
    }
    out << "],\"requirements\":[";
    for (size_t i=0; i<requirements.size(); ++i) {
        const auto& r = requirements[i];
        if (i) out << ',';
        out << "{\"at\":" << quote(r.detector) << ",\"measure\":" << quote(r.measure)
            << ",\"" << (r.lower ? "min" : "max") << "\":" << r.limit
            << ",\"min_coverage\":" << r.coverage << ",\"failures\":" << failures[i] << '}';
    }
    out << "],\"passed\":" << passed;
    if (!sensitivity) {
        out << ",\"first_failure\":" << (first_failure ? std::to_string(*first_failure) : "null");
        constexpr double z = 1.959963984540054;
        const double p = double(passed)/count, d = count+z*z;
        const double center = (passed+z*z/2)/d;
        const double half = z*std::sqrt(count*p*(1-p)+z*z/4)/d;
        out << ",\"yield\":" << p << ",\"wilson_95\":[" << (passed ? center-half : 0.)
            << ',' << (passed==count ? 1. : center+half) << ']';
    }
    out << '}';
    return out.str();
}
} // namespace optomech::tolerance
