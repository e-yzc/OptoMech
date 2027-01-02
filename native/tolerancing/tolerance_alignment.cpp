#include "tolerancing/tolerance.h"
#include "sequential/ordered_solve.h"
#include "bindings/poll.h"
#include "scene/records.h"
#include <numeric>
#include <set>

namespace optomech::tolerance {
namespace {
using std::size_t;
using std::string;
using optimization::Point;
constexpr double rad = 3.14159265358979323846 / 180.;

void require(bool ok, const string& message) {
    if (!ok) throw std::invalid_argument("tolerancing: " + message);
}
}

void Study::configure_alignment(const Value& spec, Records& records) {
    if (!spec.has("compensators")) {
        require(!spec.has("max_evaluations"), "max_evaluations needs compensators");
        return;
    }
    const auto& rows = spec.get("compensators").list();
    require(!rows.empty() && rows.size()<=32, "expected 1 to 32 compensators");
    const double budget = spec.num("max_evaluations",64);
    require(budget>=2 && budget<=10000 && std::floor(budget)==budget, "max_evaluations must be 2 to 10000");
    max_evaluations = size_t(budget);
    auto add_control=[&](const Value& row,const string& name,const string& key,double low,double high) {
        Control c{name,key,low,high,row.num("min",low),row.num("max",high),
                  row.num("resolution",0),row.num("repeatability_sigma",0)};
        require(c.lo>=low && c.hi<=high && c.lo<=0 && c.hi>=0 && c.lo<c.hi,
                name+"."+key+": bounds must include zero and stay within installed travel");
        require(c.resolution>=0 && c.sigma>=0 && c.sigma<=1e6, "invalid resolution or repeatability");
        if (c.resolution>0) {
            require((c.hi-c.lo)/c.resolution<1e12, "resolution too small for travel");
            c.lo = std::max(c.lo,std::ceil(c.lo/c.resolution-1e-12)*c.resolution);
            c.hi = std::min(c.hi,std::floor(c.hi/c.resolution+1e-12)*c.resolution);
            require(c.lo<c.hi, "resolution exceeds available travel");
        }
        controls.push_back(c);
    };
    std::set<std::pair<string,string>> used;
    for (const auto& row : rows) {
        row.keys({"of","vary","min","max","resolution","repeatability_sigma"});
        const auto name = row.get("of").text(), key = row.get("vary").text();
        require(used.emplace(name,key).second, "duplicate compensator "+name+"."+key);
        if (sequential()) {
            auto last=system ? "S"+std::to_string(system->rows.size()-2) : ordered->lenses.back().name;
            const auto gap=system ? system->rows[system->rows.size()-2].gap : ordered->lenses.back().gap;
            require(key=="adjust_gap_mm" && name==last,
                    "sequential refocus requires adjust_gap_mm on the last lens");
            const auto lo=row.get("min").number(), hi=row.get("max").number();
            require(gap>0 ? gap+lo>0 && gap+hi<=1e9 : gap+hi<0 && gap+lo>=-1e9,
                    "invalid image gap travel");
            add_control(row,name,key,lo,hi);
            continue;
        }
        const auto seat = std::find_if(bench.assemblies.begin(),bench.assemblies.end(),
                                       [&](const Assembly& a){return a.name==name;});
        require(seat!=bench.assemblies.end() && seat->reachable, name+": expected a reachable installed mount");
        const auto el = std::find_if(bench.elements.begin(),bench.elements.end(),
                                     [&](const Element& e){return e.name==name;});
        require(el!=bench.elements.end(), "missing optical element "+name);
        const auto& m = records.part(el->mount.str("optic_mount",el->part)).get("mechanical");
        require(m.str("style").empty() && m.has("axis_height"), name+": unsupported adjustable mount");
        const double range = m.num("adjust_range_deg",0);
        const bool plates = m.has("front_plate_thickness") && range>0;
        const double pitch = std::atan2(el->axis[2],std::hypot(el->axis[0],el->axis[1]))/rad;
        double low=0, high=0;
        if (key=="adjust_height_mm") {
            low = seat->lo-el->position[2];
            high = seat->hi-el->position[2];
        } else if (key=="adjust_post_deg") {
            low=-180;
            high=180;
        } else if (plates && (key=="adjust_yaw_deg" || key=="adjust_pitch_deg")) {
            const double offset = key=="adjust_pitch_deg" ? pitch : 0;
            low = -range-offset;
            high = range-offset;
        } else throw std::invalid_argument(name+": unavailable adjuster "+key);
        add_control(row,name,key,low,high);
        if (!conditions.empty() && !conditions.front().paths.empty())
            require(key=="adjust_height_mm","assembly paths support height compensation only");
        auto& drive = drives[name];
        drive.axis[key] = controls.size()-1;
        if (drive.axis.size()>1) continue;
        drive.pivot = el->position;
        drive.post = {seat->post[0],seat->post[1],0};
        drive.transverse = frame_from_axis(el->axis)[0];
        drive.surfaces=surfaces_of(*el);
        if (!conditions.empty()) for (const auto& p:conditions.front().paths)
            if (p.parent && p.root==name)
                drive.surfaces.insert(drive.surfaces.end(),p.rows.begin(),p.rows.end());
        require(!drive.surfaces.empty(), name+": missing surfaces");
        for (size_t j=0; j<bench.hardware.size(); ++j) {
            if (bench.packed.body_names[j]!=name) continue;
            const auto& role = bench.packed.body_roles[j];
            if (role=="mount" || role=="camera" || role=="post") drive.bodies.push_back(j);
            // pack_mechanics appends back then front for kinematic mounts.
            if (role=="mount" && plates) drive.front=j;
        }
        require(!plates || drive.front.has_value(), name+": missing kinematic plate");
    }
}

void Study::actuate(om::transport::Packed& packed, const Point& values) const {
    for (const auto& entry : drives) {
        const auto& drive=entry.second;
        auto get = [&](const char* key) {
            auto it = drive.axis.find(key);
            return it==drive.axis.end() ? 0. : values[it->second];
        };
        const double height=get("adjust_height_mm"), post=get("adjust_post_deg")*rad;
        const double pitch=get("adjust_pitch_deg")*rad, yaw=get("adjust_yaw_deg")*rad;
        if (!height && !post && !pitch && !yaw) continue;
        // Rotate the as-built optic and moving plate about the installed seat,
        // then swivel the assembly around its actual post and shift its height.
        auto turn = [&](Vec v) {
            if (pitch) v=rotate(v,drive.transverse,-pitch);
            if (yaw) v=rotate(v,{0,0,1},yaw);
            return v;
        };
        auto point = [&](Vec p, bool front) {
            if (front && (pitch || yaw)) {
                for (int k=0;k<3;++k) p[k]-=drive.pivot[k];
                p=turn(p);
                for (int k=0;k<3;++k) p[k]+=drive.pivot[k];
            }
            if (post) {
                for (int k=0;k<3;++k) p[k]-=drive.post[k];
                p=rotate(p,{0,0,1},post);
                for (int k=0;k<3;++k) p[k]+=drive.post[k];
            }
            p[2]+=height;
            return p;
        };
        for (auto j : drive.surfaces) {
            auto* f = packed.sf.data()+physics::NF*j;
            auto* o = f+physics::O;
            auto origin=point({o[0],o[1],o[2]},true);
            std::copy(origin.begin(),origin.end(),o);
            for (int k=0;k<3;++k) {
                auto* a=f+physics::R0+k;
                auto v=turn({a[0],a[3],a[6]});
                if (post) v=rotate(v,{0,0,1},post);
                for (int t=0;t<3;++t) a[t*3]=v[t];
            }
        }
        for (auto j : drive.bodies) {
            bool front = drive.front==j;
            auto body=bench.hardware[j];
            body.center=point(body.center,front);
            body.anchor=point(body.anchor,front);
            body.yaw+=post+(front ? yaw : 0);
            if (front) body.pitch+=pitch;
            mech::pack_body(packed.bf.data()+j*packed.body_stride,body,mech::frame(body.yaw,body.pitch));
        }
    }
}

double Study::Control::setting(double requested) const {
    if (resolution) requested = std::round(requested/resolution)*resolution;
    return std::clamp(requested,lo,hi);
}

Study::Alignment Study::align(Workspace& work, const Point& delta, const std::vector<Reading>& initial,
                              std::uint64_t seed, size_t id) const {
    const auto n=controls.size();
    Alignment result{Point(n),Point(n),initial,"already_passed"};
    // The caller checked factory feasibility. A cold image-plane
    // collision may still be cleared by a shared focus adjustment.
    const bool invalid=std::any_of(initial.begin(),initial.end(),[](auto& v){return v.invalid;});
    if (invalid && !(shared_alignment && sequential())) {
        result.status="invalid_geometry";
        return result;
    }
    // Missing light can never improve a blur score. Rank the remaining
    // candidates by normalized requirement violations, then centering.
    auto rank = [&](const std::vector<Reading>& values) {
        if (std::any_of(values.begin(),values.end(),[](auto& v){return v.invalid;})) return optimization::Rank{2.,0.,0.,0.};
        double missing=0, violation=0, center=0;
        bool passed=true;
        for (size_t i=0;i<values.size();++i) {
            const auto& r=requirements[i%requirements.size()];
            const auto& v=values[i];
            auto [value,met]=measurement(i,v);
            passed &= met;
            if (!v.throughput) ++missing;
            const double scale=r.lower ? 1. : std::max(1e-12,r.limit);
            const double excess=std::max(0.,r.lower ? r.limit-value : value-r.limit)/scale;
            const double loss=std::max(0.,r.coverage-v.coverage);
            violation+=excess*excess+loss*loss;
            if (r.measure=="centroid_displacement_mm") center+=value/scale;
        }
        return optimization::Rank{passed ? 0. : 1.,missing,violation,center};
    };
    auto best=rank(initial);
    if (!best.front()) return result;
    // Reserve one physical verification after applying repeatability. Quantize
    // during the search, so the optimizer cannot select an unreachable setting.
    std::map<Point,optimization::Rank> visited{{Point(n),best}};
    auto test = [&](const Point& command, std::vector<Reading>* readings=nullptr) {
        auto found=visited.find(command);
        if (found!=visited.end()) return found->second;
        auto v=shared_alignment ? envelope(work,delta,command) : evaluate(work,delta,command);
        ++result.evaluations;
        auto value=rank(v);
        visited.emplace(command,value);
        if (value<best) {
            result.commanded=command;
            best=value;
        }
        if (readings) *readings=std::move(v);
        return value;
    };
    auto available=[&]{return result.evaluations+1<max_evaluations;};
    // Estimate a coupled centering move from signed detector coordinates.
    // Work in fractions of travel so angular and linear actuators can mix.
    auto centroid=[&](const std::vector<Reading>& readings) {
        Point xy;
        for (size_t j=0;j<readings.size();++j) {
            size_t i=j%requirements.size();
            if (requirements[i].measure!="centroid_displacement_mm") continue;
            if (!readings[j].throughput) return Point{};
            const double norm=std::max(requirements[i].limit,1e-12);
            xy.push_back((readings[j].x-reference[i].x)/norm);
            xy.push_back((readings[j].y-reference[i].y)/norm);
        }
        return xy;
    };
    auto xy=centroid(initial);
    if (!xy.empty() && n+2<=max_evaluations) {
        std::vector<Point> columns(n,Point(xy.size()));
        for (size_t j=0;j<n && best.front();++j) {
            const auto& c=controls[j];
            const double span=c.hi-c.lo;
            Point probe(n);
            probe[j]=c.setting(std::copysign(std::max(c.resolution,span*1e-5),c.hi>=-c.lo ? 1. : -1.));
            std::vector<Reading> v;
            test(probe,&v);
            if (v.empty()) continue;
            auto displaced=centroid(v);
            for (size_t k=0;k<displaced.size();++k)
                columns[j][k]=(displaced[k]-xy[k])*span/probe[j];
        }
        if (best.front()) {
            auto dot=[](const Point& a,const Point& b) {
                return std::inner_product(a.begin(),a.end(),b.begin(),0.);
            };
            Point h(n*n),g(n);
            for (size_t i=0;i<n;++i) {
                g[i]=dot(columns[i],xy);
                for (size_t j=0;j<n;++j) h[i*n+j]=dot(columns[i],columns[j]);
            }
            Point step;
            try {
                step=optimization::damped_step(h,g,1e-7);
            } catch (const std::invalid_argument&) {
                // Ambiguous numerical rank: leave recovery to the bounded poll.
            }
            if (!step.empty()) {
                for (size_t j=0;j<n;++j) {
                    const auto& c=controls[j];
                    step[j]=c.setting(step[j]*(c.hi-c.lo));
                }
                test(step);
            }
        }
    }
    // A quarter-span poll rounds back to the incumbent on a two-position
    // adjuster. Exhaust small grids, reserving the final physical trace.
    size_t combinations=1;
    for (const auto& c:controls) {
        if (!c.resolution) { combinations=0; break; }
        auto steps=1+std::llround((c.hi-c.lo)/c.resolution);
        if (steps>static_cast<long long>(max_evaluations/combinations)) { combinations=0; break; }
        combinations*=steps;
    }
    for (size_t code=0;code<combinations && best.front() && available();++code) {
        Point command(n);
        auto index=code;
        for (size_t i=0;i<n;++i) {
            const auto& c=controls[i];
            const size_t steps=1+std::llround((c.hi-c.lo)/c.resolution);
            command[i]=c.setting(c.lo+(index%steps)*c.resolution);
            index/=steps;
        }
        test(command);
    }
    // On a continuous or large grid the poll can stall on a flat
    // invalid region. Probe maximum clearance to seed a feasible point.
    if (invalid && !combinations && available()) {
        const auto& c=controls.front();
        const bool reverse=system && system->rows[system->rows.size()-2].gap<0;
        test({reverse ? c.lo : c.hi});
    }
    // Mixed grids can also include coarse axes.
    for (size_t i=0;!combinations && i<n && best.front();++i) {
        const auto& c=controls[i];
        if (c.resolution<(c.hi-c.lo)/2) continue;
        for (double x:{c.lo,c.hi}) if (available() && best.front()) {
            auto command=result.commanded;
            command[i]=x;
            test(command);
        }
    }
    result.status="target_met";
    if (best.front()) {
        // Poll also handles a missing centroid, clipping and non-centroid
        // requirements. Bound both the trace count and repeated grid probes.
        Point start(n);
        for (size_t i=0;i<n;++i) {
            const auto& c=controls[i];
            start[i]=(result.commanded[i]-c.lo)/(c.hi-c.lo);
        }
        auto evaluate_probe=[&](const Point& probe) {
            if (!available()) return std::make_pair(best,string("evaluation_limit"));
            Point command(n);
            for (size_t j=0;j<n;++j) {
                const auto& c=controls[j];
                command[j]=c.setting(c.lo+probe[j]*(c.hi-c.lo));
            }
            auto score=test(command);
            return std::make_pair(score,string(score.front() ? "" : "target_met"));
        };
        auto basis=[&] {
            Point matrix(n*n);
            // Householder reflection about (1,...,1,sqrt(n)+1).
            Point v(n,1.);
            v.back()+=std::sqrt(double(n));
            double norm=std::inner_product(v.begin(),v.end(),v.begin(),0.);
            for (size_t i=0;i<n;++i) for (size_t j=0;j<n;++j)
                matrix[i*n+j]=double(i==j)-2*v[i]*v[j]/norm;
            return matrix;
        };
        auto search=optimization::poll(start,best,true,96,1e-8,evaluate_probe,basis);
        result.status=search.status=="converged" ? "no_recovery" : search.status;
    }
    for (size_t i=0;i<n;++i) {
        const auto& c=controls[i];
        double value=result.commanded[i];
        if (value && c.sigma) {
            // Separate counter domain from manufacturing draws. Search never
            // observes this sample of the final positioning error.
            const auto key=(std::uint64_t(1)<<48)+std::uint64_t(id)*64+2*i;
            value+=c.sigma*std::sqrt(-2*std::log(uniform(seed,key)))*std::cos(360*rad*uniform(seed,key+1));
        }
        result.actual[i]=std::clamp(value,c.lo,c.hi);
    }
    result.readings=shared_alignment ? envelope(work,delta,result.actual) : evaluate(work,delta,result.actual);
    ++result.evaluations;
    // Compare commanded and achieved performance on the same targets,
    // before reference-only alignment is scored at operating temperatures.
    result.lost_after_setting=result.status=="target_met" && rank(result.readings).front()!=0;
    return result;
}
} // namespace optomech::tolerance
