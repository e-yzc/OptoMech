// The inline report is a strict subset of the complete report contract.
// Refuse any request for which the full driver owns additional information.
#include "poll.h"
#include "report.h"
#include "geometric.h"
#include "reduction.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace optomech {
const std::map<std::string,double>& default_depths() {
    static const std::map<std::string,double> depths{
        {"beamsplitter",1.}, {"detector",1.5}, {"block",3.}, {"ideal_lens",1.}, {"filter",2.},
        {"grating",6.}, {"phase_plate",3.}, {"polarizer",2.}, {"waveplate",2.}, {"faraday_rotator",2.},
        {"aom",2.}, {"mirror",6.}};
    return depths;
}

namespace {
using std::size_t;
using std::string;
using reduction::sum;
using Hit = om::transport::Hit;
using Rows = std::vector<const Hit*>;

void supported(bool condition) {
    if (!condition) throw std::invalid_argument("This scene requires the complete trace driver");
}

std::ostringstream stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha;
    return out;
}

// Use the same decimal precision as Python round(), with a separate policy
// below 1e-3 so a dim detector is distinguishable from an unlit one.
string rounded(double x, int places=6) {
    supported(std::isfinite(x));
    auto out = stream();
    out << std::fixed << std::setprecision(places) << x;
    return out.str();
}
string power(double x) {
    if (std::abs(x) >= 1e-3) return rounded(x);
    supported(std::isfinite(x));
    auto out = stream();
    out << std::setprecision(6) << x;
    return out.str();
}

double square(double x) { return x*x; }
}

// Fit one monochromatic wavefront. Eliminate piston before the two tilt
// columns, retaining the residuals at their own scale. Do not form normal
// equations for the intercept and the million-wave common path length.
RayReport ray_report(size_t n, const double* x, const double* y, const double* d,
                     const double* w, const double* opl, const double* nm, bool fit) {
    RayReport r{measure_spot(n,x,y,d,w,opl), {}};
    const Spot& s = r.spot;
    if (!fit || !s.collimated || !(nm[0] > 0)) return r;
    for (size_t i=1; i<n; ++i) if (nm[i] != nm[0]) return r;
    const bool plane = *s.collimated;
    const auto m = plane ? measure_direction(n,d,w,s.power,false).mean : Vec{};
    std::vector<double> z(n), a(plane ? n : 0), b(a.size());
    for (size_t i=0; i<n; ++i) {
        double dx=x[i]-s.x, dy=y[i]-s.y;
        const auto* u = d+3*i;
        double t;
        if (plane) {
            const double dot=u[0]*m[0]+u[1]*m[1]+u[2]*m[2];
            if (std::abs(dot)<1e-12) return r;
            t=-(dx*m[0]+dy*m[1])/dot;
            a[i]=dx+t*u[0];
            b[i]=dy+t*u[1];
        } else t=-(dx*u[0]+dy*u[1]);
        z[i]=(opl[i]-opl[0])+t;
    }
    auto center = [&](auto& v) {
        const double mean=sum(0,n,[&](auto i){return w[i]*v[i];})/s.power;
        for (auto& value : v) value -= mean;
    };
    auto norm = [&](const auto& v) { return sum(0,n,[&](auto i){return w[i]*square(v[i]);}); };
    center(z);
    if (plane) {
        center(a);
        center(b);
        if (norm(a)<norm(b)) a.swap(b);
        const double aa=norm(a);
        auto project = [&](const auto& v, double vv, auto& target) {
            const double slope=sum(0,n,[&](auto i){return w[i]*v[i]*target[i];})/vv;
            for (size_t i=0; i<n; ++i) target[i] -= slope*v[i];
        };
        if (aa>0) {
            project(a,aa,b);
            project(a,aa,z);
            const double bb=norm(b);
            if (bb>0 && bb < 1e-20*std::max(aa,s.power)) return r; // nearly collinear
            if (bb>0) project(b,bb,z);
        }
    }
    r.waves=std::sqrt(norm(z)/s.power)/(nm[0]*1e-6);
    return r;
}

string ray_json(size_t count, const RayReport& r, bool fit) {
    const auto& s=r.spot;
    auto out=stream();
    out << R"({"rays":)" << count << R"(,"power":)" << power(s.power);
    if (!count) return out.str()+"}";
    if (s.power<=1e-300) return out.str()+R"(,"dark":true})";
    out << R"(,"centroid_mm":[)" << rounded(s.x) << ',' << rounded(s.y)
        << R"(],"rms_radius_mm":)" << rounded(s.rms)
        << R"(,"max_radius_mm":)" << rounded(s.radius)
        << R"(,"divergence_rms_mrad":)" << rounded(s.divergence)
        << R"(,"tilt_mrad":[)" << rounded(s.tilt_x) << ',' << rounded(s.tilt_y) << ']';
    if (fit && s.collimated) {
        supported(r.waves.has_value());
        out << R"(,"wavefront_rms_waves":)" << rounded(*r.waves)
            << R"(,"wavefront_reference":)" << (*s.collimated ? R"("plane")" : R"("focus")");
    } else out << R"(,"wavefront_rms_waves":null,"wavefront_reference":null)";
    out << R"(,"mean_opl_mm":)" << rounded(s.mean_opl)
        << R"(,"collimated":)" << (s.collimated ? (*s.collimated ? "true" : "false") : "null")
        << R"(,"best_focus_shift_mm":)" << (s.shift ? rounded(*s.shift) : "null")
        << R"(,"rms_radius_at_best_focus_mm":)" << (s.focused_radius ? rounded(*s.focused_radius) : "null") << '}';
    return out.str();
}

namespace {
string detector_summary(const Rows& rows, bool per_source, bool split) {
    if (rows.empty()) return R"({"rays":0,"power":0.0})";
    std::map<string,Rows> groups;
    std::vector<double> x,y,d,w,opl,nm;
    for (auto* h : rows) {
        if (!per_source) groups[h->source].push_back(h);
        else supported(h->optical_path==rows[0]->optical_path && (h->dir[2]>0)==(rows[0]->dir[2]>0));
        supported(h->power>1e-300);
        x.push_back(h->x);
        y.push_back(h->y);
        d.insert(d.end(),h->dir.begin(),h->dir.end());
        w.push_back(h->power);
        opl.push_back(h->opl);
        nm.push_back(h->wavelength_nm);
    }
    bool fit=groups.size()<2;
    auto r=ray_report(w.size(),x.data(),y.data(),d.data(),w.data(),opl.data(),nm.data(),fit);
    auto result=ray_json(rows.size(),r,fit);
    if (split && !per_source) {
        result.pop_back();
        result+=R"(,"by_source":{)";
        bool first=true;
        for (const auto& [name,group] : groups) {
            if (!first) result+=',';
            result+=quote(name)+':'+detector_summary(group,true,false);
            first=false;
        }
        result+="}}";
    }
    return result;
}

double length(const Vec& a, const Vec& b) {
    return std::sqrt(square(a[0]-b[0])+square(a[1]-b[1])+square(a[2]-b[2]));
}

string coordinate(const Vec& p) {
    return "["+rounded(p[0],4)+","+rounded(p[1],4)+","+rounded(p[2],4)+"]";
}

double distance(const Vec& p, const Vec& a, const Vec& b) {
    Vec step{}, near{};
    double dot=0, norm=0;
    for (int i=0; i<3; ++i) {
        step[i]=b[i]-a[i];
        dot+=(p[i]-a[i])*step[i];
        norm+=square(step[i]);
    }
    const double t=std::clamp(dot/std::max(1e-30,norm),0.,1.);
    for (int i=0; i<3; ++i) near[i]=a[i]+step[i]*t;
    return length(near,p);
}

string opening(const Value& spec, const Element& e) {
    auto text=stream();
    if (spec.has("size")) {
        const auto& size=spec.get("size").list();
        text << std::setprecision(4) << size.at(0).number() << " x " << size.at(1).number() << " mm "
             << (e.type=="detector" ? "sensor" : e.type=="beamsplitter" ? "splitting plane" : "rectangle");
    } else text << spec.num("clear_aperture",e.diameter) << " mm aperture";
    return text.str();
}

// A separating sphere around each inline optic also encloses every corner
// of its upright primitive box. Possible overlap goes to the full checker.
void require_disjoint(const Scene& scene, const std::vector<Value>& specs, double travel=0.) {
    using namespace physics;
    std::vector<std::pair<Vec,double>> bounds;
    const auto& p=scene.packed;
    size_t edge=0;
    while (edge<p.names.size() && p.si[edge*NI+I_KIND]!=KIND_EDGE) ++edge;
    for (size_t i=0; i<scene.elements.size(); ++i) {
        const auto& e=scene.elements[i];
        if (e.type=="monitor") continue;
        const auto& spec=specs[i];
        supported(!spec.has("radius") && !spec.has("asphere") && !spec.has("housing_diameter"));
        double depth;
        if (e.type=="lens") {
            supported(edge<p.names.size());
            depth=std::max({e.thickness/2,std::abs(p.sf[edge*NF+EDGE0]),std::abs(p.sf[edge*NF+EDGE1])});
            ++edge;
        } else depth=std::max(e.thickness,default_depths().at(e.type));
        // Each projected axis spans at most hypot(radius, depth) on
        // either side of the origin. Round up sqrt(3) conservatively.
        const double radius=2*std::hypot(e.diameter/2,depth);
        for (const auto& [center, r] : bounds) {
            if (travel && i+1==scene.elements.size()) {
                // The placement solver can narrow a detector's interval at an
                // optic. Require its entire stroke to clear each enclosing
                // sphere along the sensor normal, including the 0.1 mm gap.
                double gap=0;
                for (size_t j=0; j<3; ++j) gap+=(e.position[j]-center[j])*e.axis[j];
                supported(gap>r+radius+travel+.1);
            } else supported(length(center,e.position)>radius+r);
        }
        bounds.emplace_back(e.position,radius);
    }
}
}

std::string missed_message(const string& name, std::optional<double> nearest) {
    auto text=stream();
    text << "'" << name << "' is not hit by any ray.";
    if (nearest) text << " The nearest chief ray passes " << rounded(*nearest,2) << " mm from its centre.";
    return text.str();
}

std::string clipped_message(const string& name, const string& opening, size_t count, double power, double total) {
    auto text=stream();
    text << count << " rays (" << rounded(100*power/total,1) << "% of the launched power) pass outside the "
         << opening << " of '" << name << "' and are not blocked.";
    return text.str();
}

// Both report and placement need launch validation, the same physical faces
// and a guarantee that there is no separate hardware or field calculation.
static Scene inline_scene(Value& root, Records& records, int rays) {
    const auto& elements=root.get("elements").list();
    supported(!elements.empty());
    for (const auto& el : elements) {
        const string type=el.str("type");
        supported(type=="lens" || type=="detector" || type=="monitor" || type=="mirror" ||
                  type=="filter" || type=="beamsplitter" || type=="block" || type=="ideal_lens");
        for (auto key : {"part","mount","base_deg","fiber","pixel_um","mode_field_diameter",
                         "cube_side","aperture","transmission_profile","substrate","polarizing"})
            supported(!el.has(key));
    }
    size_t launched=0;
    supported(root.get("sources").is_list());
    for (auto& src : root.fields.at("sources").items) {
        const auto type=src.str("type");
        supported((type=="point" || type=="collimated" || type=="rays") &&
                  !src.has("body") && !src.has("polarization") && !src.has("diffraction"));
        if (rays && type!="rays") {
            // Check the original value before the CLI override, as in set_rays.
            if (src.has("rays")) {
                const auto& v=src.get("rays");
                supported(v.number(true)>=1 && v.scalar.find_first_of(".eE")==string::npos);
            }
            auto& value=src.fields["rays"];
            value.kind=Value::Scalar;
            value.plain=true;
            value.scalar=std::to_string(rays);
        }
        const double n=type=="rays" ? double(src.get("launch").list().size()) : src.num("rays",200);
        supported(n>=1 && n<=200000-launched);
        launched+=size_t(n);
    }
    auto scene=build_scene(root,records);
    supported(!scene.polarized && !scene.wave && !scene.ghost_order && scene.rays_launched==launched);
    return scene;
}

string inline_report(Value root, Records& records, size_t workers, bool primitives, int rays, int bounces) {
    root.keys({"name","sources","elements"});
    auto scene=inline_scene(root,records,rays);
    const auto& elements=root.get("elements").list();
    const auto bodies=std::count_if(scene.elements.begin(),scene.elements.end(),
                                    [](const auto& e){return e.type!="monitor";});
    if (primitives && bodies>1) require_disjoint(scene,elements);
    om::transport::Params params;
    params.max_bounces=bounces;
    params.recording=om::transport::Recording::Chief;
    params.workers=workers;
    params.min_child_power=scene.min_child_power;
    const auto& p=scene.packed;
    auto r=om::transport::trace(scene.rays,p,params);
    supported(!r.ray_limit && !r.blocked);
    const auto& seg=r.segments;
    auto out=stream();
    out << R"({"scene":)" << quote(scene.name) << R"(,"device":"cpu","dtype":"float64","rays_launched":)"
        << scene.rays_launched << R"(,"rays_escaped":)" << r.escaped << R"(,"rays_blocked":0,"blocked":[],"chief_rays":{)";
    double total=0;
    std::map<size_t,std::vector<size_t>> paths;
    for (size_t i=0; i<seg.ray.size(); ++i) paths[seg.ray[i]].push_back(i);
    bool first=true;
    for (const auto& source : scene.sources) {
        total+=source.power;
        if (!first) out << ',';
        first=false;
        out << quote(source.name) << ":[";
        bool begin=true;
        for (auto i : paths[source.first_ray]) {
            if (!begin) out << ',';
            begin=false;
            const auto k=seg.surface[i];
            out << R"({"bounce":)" << seg.bounce[i] << R"(,"from_mm":)" << coordinate(seg.start[i])
                << R"(,"to_mm":)" << coordinate(seg.end[i]) << R"(,"hits":)"
                << (k<0 ? "null" : quote(p.names.at(k))) << R"(,"stopped_by":null,"length_mm":)"
                << (k<0 ? "null" : rounded(length(seg.start[i],seg.end[i]),4)) << '}';
        }
        out << ']';
    }
    out << R"(},"elements":{)";
    std::vector<string> diagnostics;
    string unmounted="[";
    size_t face=0;
    for (size_t i=0; i<elements.size(); ++i) {
        const auto& e=scene.elements[i];
        const auto& spec=elements[i];
        const size_t count=e.type=="lens" ? (spec.has("radii") ? spec.get("radii").list().size() : 2) : 1;
        physics::I hits=0, clipped=0;
        double loss=0;
        for (size_t j=0; j<count; ++j,++face) {
            supported(!r.surface_wrong_medium.at(face) && !r.surface_stopped[face] && !r.surface_from_behind[face]);
            hits=std::max(hits,r.surface_hits[face]);
            clipped=std::max(clipped,r.surface_clipped[face]);
            loss=std::max(loss,r.clipped_power[face]);
        }
        if (i) out << ',';
        out << quote(e.name) << R"(:{"type":)" << quote(e.type) << R"(,"part":null,"rays_hit":)" << hits
            << R"(,"rays_clipped":)" << clipped << '}';
        if (e.type!="monitor") {
            if (unmounted.size()>1) unmounted+=',';
            unmounted+=quote(e.name);
        }
        if (!hits) {
            std::optional<double> nearest;
            for (size_t k=0; k<seg.ray.size(); ++k) {
                double d=distance(e.position,seg.start[k],seg.end[k]);
                if (!nearest || d<*nearest) nearest=d;
            }
            diagnostics.push_back(missed_message(e.name,nearest));
        }
        if (clipped) diagnostics.push_back(clipped_message(e.name,opening(spec,e),clipped,loss,total));
    }
    for (;face<p.names.size();++face)
        supported(p.si.at(face*physics::NI+physics::I_KIND)==physics::KIND_EDGE && !r.surface_hits[face]);
    unmounted+=']';
    out << R"(},"detectors":{)";
    std::map<string,Rows> hits;
    for (const auto& h : r.hits) hits[h.detector].push_back(&h);
    first=true;
    for (const auto& e : scene.elements) {
        if (e.type!="detector" && e.type!="monitor") continue;
        if (!first) out << ',';
        first=false;
        out << quote(e.name) << ':' << detector_summary(hits[e.name],scene.sources.size()==1,scene.sources.size()>1);
    }
    out << R"(},"mechanics":{"table":null,"assemblies":{},"unmounted":)" << unmounted << R"(,"collision_bodies":)";
    if (primitives) out << R"({"mode":"primitives","checked":)" << bodies << R"(}},"collisions":[])";
    else out << R"({"mode":"skipped"}},"collisions":null)";
    out << R"(,"parts_list":{"items":[],"total_parts":0,"not_in_catalog":)" << unmounted
        << R"(,"not_orderable":[],"priced_subtotal_usd":0,"total_cost_usd":)" << (bodies?"null":"0")
        << R"(,"unpriced":[],"assumptions":[]},"diagnostics":[)";
    if (r.total_internal_reflections)
        diagnostics.push_back(std::to_string(r.total_internal_reflections)+" total internal reflections occurred.");
    if (r.stopped_at_bounce_limit)
        diagnostics.push_back(std::to_string(r.stopped_at_bounce_limit)+" rays were still bouncing at the bounce limit.");
    for (size_t i=0; i<diagnostics.size(); ++i) out << (i?",":"") << quote(diagnostics[i]);
    return out.str()+"]}";
}
}

namespace optomech {
// One translatable detector at the end of a fixed inline optical train.
// Require full coverage and no unresolved placement or collision diagnostics.
std::string inline_optimize(Value& root, Records& records, size_t workers, const string& mode, int maximum) {
    root.keys({"name","sources","elements","optimize"});
    const auto& elements=root.get("elements").list();
    supported(!elements.empty());
    for (size_t i=0; i+1<elements.size(); ++i) {
        auto type=elements[i].str("type");
        supported(type=="lens" || type=="ideal_lens" || type=="filter" || type=="mirror");
    }
    const auto& detector=elements.back();
    detector.keys({"name","type","position","axis","size","diameter"});
    supported(detector.str("type")=="detector");
    const string name=detector.get("name").text();
    const auto& plan=root.get("optimize");
    plan.keys({"variables","objective","constraints"});
    const auto& variables=plan.get("variables").list();
    supported(variables.size()==1);
    const auto& var=variables.front();
    var.keys({"of","vary","min","max"});
    const string axis=var.str("vary");
    const auto k=string("xyz").find(axis);
    supported(axis.size()==1 && k<3 && var.str("of")==name);
    const double low=var.get("min").number(), high=var.get("max").number();
    const double initial=detector.get("position").vec()[k];
    supported(low<=initial && high>=initial && high>low && high-low<1e9);
    // The scene writer can only express six fractional digits. Defer bounds
    // that would require its inside-the-interval rounding rules.
    auto grid=[](double v){
        auto in=std::istringstream(rounded(v));
        in.imbue(std::locale::classic());
        double value;
        supported(bool(in>>value));
        return value;
    };
    supported(grid(low)==low && grid(high)==high && grid(initial)==initial);
    const auto& objective=plan.get("objective");
    objective.keys({"at","measure","aggregation","group_by","weighting"});
    const string weighting=objective.str("weighting","power");
    supported(weighting=="power" || weighting=="uniform");
    auto consistent=[&](const Value& spec) {
        return spec.str("at")==name && spec.str("measure")=="rms_radius_mm" &&
               spec.str("group_by")=="source" && spec.str("weighting","power")==weighting;
    };
    const auto aggregation=objective.str("aggregation","max");
    supported(consistent(objective) && (aggregation=="max" || aggregation=="mean"));
    std::optional<double> limit;
    if (plan.has("constraints")) {
        const auto& constraints=plan.get("constraints").list();
        supported(constraints.size()==1);
        const auto& bound=constraints.front();
        bound.keys({"at","measure","group_by","weighting","max"});
        supported(consistent(bound));
        limit=bound.get("max").number();
        supported(*limit>=0);
    }
    auto scene=inline_scene(root,records,0);
    if (elements.size()>1) require_disjoint(scene,elements,std::max(initial-low,high-initial));
    const auto count=scene.rays_launched;
    const auto& packed=scene.packed;
    size_t sensor=0;
    while (sensor<packed.names.size() && packed.si[sensor*physics::NI+physics::I_KIND]!=physics::KIND_DETECTOR)
        ++sensor;
    supported(sensor<packed.names.size() && packed.names[sensor]==name);
    om::transport::Params params;
    params.workers=workers;
    size_t evaluations=0;
    const double lo=low-initial, hi=high-initial;
    const double start=-lo/(hi-lo);
    auto position=[&](double point) {
        if (point==start) return initial;
        const double shift=point==1 ? hi : std::clamp(lo+(hi-lo)*point,lo,hi);
        return grid(initial+shift);
    };
    auto evaluate=[&](double point) {
        ++evaluations;
        scene.packed.sf.at(sensor*physics::NF+physics::O+k)=position(point);
        auto result=om::transport::trace(scene.rays,scene.packed,params);
        supported(result.hits.size()==count && !result.ray_limit && !result.stopped_at_bounce_limit &&
                  !result.total_internal_reflections && !result.blocked);
        for (size_t i=0; i<packed.names.size(); ++i) {
            supported(!result.surface_clipped[i] && !result.surface_wrong_medium[i] &&
                      !result.surface_stopped[i] && !result.surface_from_behind[i]);
            // No unused optics or edge strikes that would require diagnostics.
            supported(i<=sensor ? result.surface_hits[i]>0 : !result.surface_hits[i]);
        }
        double worst=-1;
        string field;
        std::vector<double> radii;
        for (const auto& src : scene.sources) {
            std::vector<double> x(src.count),y(src.count),w(src.count);
            for (size_t i=0; i<src.count; ++i) {
                const auto& hit=result.hits.at(src.first_ray+i);
                supported(hit.id==src.first_ray+i);
                x[i]=hit.x; y[i]=hit.y;
                w[i]=weighting=="uniform" ? 1. : hit.power;
            }
            auto spot=measure_position(src.count,x.data(),y.data(),w.data(),true);
            supported(std::isfinite(spot.rms) && spot.power>1e-300);
            if (aggregation=="mean") radii.push_back(spot.rms);
            if (spot.rms>worst) {worst=spot.rms; field=src.name;}
        }
        double score=radii.empty() ? worst : sum(0,radii.size(),[&](size_t i){return radii[i];})/radii.size();
        return std::make_tuple(score,worst,field);
    };
    using namespace optimization;
    std::map<double,Rank> cache;
    auto rank=[&](double x) {
        auto old=cache.find(x);
        if (old!=cache.end()) return old->second;
        auto [value,worst,field]=evaluate(x);
        double excess=limit ? std::max(0.,worst-*limit)/std::max(1.,*limit) : 0;
        return cache[x]=excess ? Rank{1,excess,excess,value} : Rank{0,value};
    };
    auto first=rank(start);
    auto result=poll({start},first,true,maximum,1e-5,
                     [&](const Point& p){return std::make_pair(rank(p[0]),string{});}, []{return Point{};});
    const auto [value,worst,source]=evaluate(result.x[0]);
    auto out=stream();
    string label=R"({"source":)"+quote(source)+R"(,"field":null})";
    const bool feasible=!limit || worst<=*limit;
    out << std::setprecision(17) << R"({"objective":)" << value << R"(,"objective_limiting_field":)" << label
        << R"(,"constraints":[)";
    if (limit)
        out << R"({"name":)" << quote("rms_radius_mm at "+name) << R"(,"value":)" << worst
            << R"(,"bound":"max","limit":)" << *limit << R"(,"margin":)" << *limit-worst
            << R"(,"met":)" << feasible << R"(,"limiting_field":)" << label << R"(,"reason":null})";
    out << R"(],"feasible":)" << feasible << R"(,"geometry_valid":true,"valid":true,"reason":null,"initial_objective":)"
        << first.back() << R"(,"converged":)" << (result.status=="converged") << R"(,"status":)" << quote(result.status)
        << R"(,"iterations":)" << result.iterations << R"(,"evaluations":)" << evaluations
        << R"(,"rays_traced":)" << evaluations*count << R"(,"collision_rejections":0,"scene":)" << quote(scene.name)
        << R"(,"variables":[{"of":[)" << quote(name) << R"(],"vary":)" << quote(axis)
        << R"(,"shift":)" << position(result.x[0])-initial << R"(}],"scene_diagnostics":[],"collisions":)"
        << (mode=="skipped" ? "null" : "[]");
    if (mode!="cad") out << R"(,"collision_mode":)" << quote(mode);
    return out.str()+"}";
}
}
