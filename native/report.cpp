#include "bench_design.h"
#include "bench_collision.h"
#include "ghost_report.h"
#include "launch_batches.h"
#include "report_format.h"
#include "fiber_report.h"
// The inline report is a strict subset of the complete report contract.
// Refuse any request for which the full driver owns additional information.
#include "poll.h"
#include "damped_search.h"
#include "ordered_solve.h"
#include "differentials.h"
#include "polarization.h"
#include "report.h"
#include "bill.h"
#include "records.h"
#include "geometric.h"
#include "reduction.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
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

using namespace report_format;
double square(double x) { return x*x; }
}

// Fit one monochromatic wavefront. Eliminate piston before the two tilt
// columns, retaining the residuals at their own scale. Do not form normal
// equations for the intercept and the million-wave common path length.
static void fit_wavefront(RayReport& r,size_t n,const double* x,const double* y,const double* d,
                          const double* w,const double* opl,double nm,bool plane,
                          std::vector<double>* deviations=nullptr) {
    const Spot& s=r.spot;
    const auto m = plane ? measure_direction(n,d,w,s.power,false).mean : Vec{};
    std::vector<double> z(n), a(plane ? n : 0), b(a.size());
    for (size_t i=0; i<n; ++i) {
        double dx=x[i]-s.x, dy=y[i]-s.y;
        const auto* u = d+3*i;
        double t;
        if (plane) {
            const double dot=u[0]*m[0]+u[1]*m[1]+u[2]*m[2];
            if (std::abs(dot)<1e-12) return;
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
            if (bb>0 && bb < 1e-20*std::max(aa,s.power)) return; // nearly collinear
            if (bb>0) project(b,bb,z);
        }
    }
    r.waves=std::sqrt(norm(z)/s.power)/(nm*1e-6);
    if (deviations) {
        for (auto& v:z) v/=nm*1e-6;
        *deviations=std::move(z);
    }
}

RayReport ray_report(size_t n, const double* x, const double* y, const double* d,
                     const double* w, const double* opl, const double* nm, bool fit) {
    RayReport r{measure_spot(n,x,y,d,w,opl), {}};
    const Spot& s = r.spot;
    if (!fit || !s.collimated || !(nm[0] > 0)) return r;
    for (size_t i=1; i<n; ++i) if (nm[i] != nm[0]) return r;
    fit_wavefront(r,n,x,y,d,w,opl,nm[0],*s.collimated);
    return r;
}

static void wavefront_json(std::ostringstream& out, const RayReport& r, bool fit) {
    const auto& s=r.spot;
    if (fit && s.collimated) {
        supported(r.waves.has_value());
        out << R"(,"wavefront_rms_waves":)" << rounded(*r.waves)
            << R"(,"wavefront_reference":)" << (*s.collimated ? R"("plane")" : R"("focus")");
    } else out << R"(,"wavefront_rms_waves":null,"wavefront_reference":null)";
}

string ray_json(size_t count, const RayReport& r, bool fit, double pixel_um) {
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
    wavefront_json(out,r,fit);
    if (pixel_um>0) {
        // Pixel measures use the rounded public millimetre values.
        auto px=[&](double x){return rounded(reported_value(rounded(x))/(pixel_um/1000),2);};
        out << R"(,"centroid_px":[)" << px(s.x) << ',' << px(s.y)
            << R"(],"rms_radius_px":)" << px(s.rms);
    }
    out << R"(,"mean_opl_mm":)" << rounded(s.mean_opl)
        << R"(,"collimated":)" << (s.collimated ? (*s.collimated ? "true" : "false") : "null")
        << R"(,"best_focus_shift_mm":)" << (s.shift ? rounded(*s.shift) : "null")
        << R"(,"rms_radius_at_best_focus_mm":)" << (s.focused_radius ? rounded(*s.focused_radius) : "null") << '}';
    return out.str();
}

namespace {
RayReport summarize_rows(const Rows& rows, bool fit) {
    std::vector<double> x,y,d,w,opl,nm;
    x.reserve(rows.size()); y.reserve(rows.size()); d.reserve(3*rows.size());
    w.reserve(rows.size()); opl.reserve(rows.size()); nm.reserve(rows.size());
    for (auto* h : rows) {
        if (!(h->power>0)) continue;
        x.push_back(h->x);
        y.push_back(h->y);
        d.insert(d.end(),h->dir.begin(),h->dir.end());
        w.push_back(h->power);
        opl.push_back(h->opl);
        nm.push_back(h->wavelength_nm);
    }
    if (w.empty()) return {};
    return ray_report(w.size(),x.data(),y.data(),d.data(),w.data(),opl.data(),nm.data(),fit);
}

// Passive monitors retain the incoming optical path. A return through that
// plane has a separate piston even when it follows the same branch.
using PathKey = std::pair<bool,physics::I>;
PathKey path_key(const Hit* h) { return {h->dir[2]>0,h->optical_path}; }

string branch_report(const Rows& rows, bool& branched, double pixel, bool port=false) {
    const auto first=path_key(rows.front());
    branched=std::any_of(rows.begin()+1, rows.end(), [&](auto h){return path_key(h)!=first;});
    auto result=ray_json(rows.size(),summarize_rows(rows,!branched),!branched,pixel);
    if (!branched) return result;

    std::map<PathKey,Rows> paths;
    for (auto h : rows) paths[path_key(h)].push_back(h);
    std::vector<std::pair<double,string>> reports;
    for (const auto& [key,group] : paths) {
        auto fit=summarize_rows(group,true);
        if (!(fit.spot.power>1e-300)) continue;
        auto text=stream();
        const auto p=power(fit.spot.power);
        text << R"({"direction":")" << (key.first ? "forward" : "backward")
             << R"(","path":)" << key.second << R"(,"rays":)" << group.size()
             << R"(,"power":)" << p << R"(,"mean_opl_mm":)" << rounded(fit.spot.mean_opl);
        wavefront_json(text,fit,true);
        text << '}';
        // The public ordering is by reported power, retaining the path
        // order for ties after rounding.
        reports.emplace_back(reported_value(p),text.str());
    }
    if (reports.size()==1) {
        branched=false;
        return ray_json(rows.size(),summarize_rows(rows,true),true,pixel);
    }
    std::stable_sort(reports.begin(),reports.end(),[](const auto& a,const auto& b){return a.first>b.first;});
    result.pop_back();
    result+=port ? R"(,"power_basis":"ray_counted","power_note":"Power counts rays without interference. Use wave.port_power for the fringe and wavefront_by_path for individual wavefronts.","wavefront_by_path":[)" :
        R"(,"power_basis":"ray_counted","power_note":"Ray powers add without interference. The wavefront fit removes piston per path.","wavefront_by_path":[)";
    for (size_t i=0; i<reports.size(); ++i) result+=(i?",":"")+reports[i].second;
    return result+"]}";
}

string light_report(const Scene&,const Element&,const Rows&,const SourceWaves&,bool,std::vector<string>*);
string detector_summary(const Rows& rows,const Scene& scene, const Element& el,const SourceWaves& waves,
                        double pixel,std::vector<string>& notes) {
    if (rows.empty()) return R"({"rays":0,"power":0.0})";
    bool branched=false;
    auto single=[&](const Rows& group,std::vector<string>* diagnostics){
        branched=false;
        if (!(sum(0,group.size(),[&](auto i){return group[i]->power;})>1e-300))
            return ray_json(group.size(),{},false);
        auto w=waves.find(group.front()->source);
        const bool port=w!=waves.end() && w->second.paths>1 && !w->second.both;
        auto data=branch_report(group,branched,pixel,port);
        data.pop_back();
        return data+light_report(scene,el,group,waves,false,diagnostics)+"}";
    };
    if (scene.sources.size()==1) return single(rows,&notes);
    std::map<string,Rows> groups;
    for (auto h : rows) groups[h->source].push_back(h);
    const bool mixed=std::count_if(groups.begin(),groups.end(),[](const auto& entry){
        const auto& g=entry.second;
        return sum(0,g.size(),[&](auto i){return g[i]->power;})>1e-300;
    })>1;
    string result, sources;
    bool any_paths=false;
    for (const auto& [name,group] : groups) {
        auto summary=single(group,mixed ? nullptr : &notes);
        any_paths|=branched;
        if (!mixed) result=summary;
        if (!sources.empty()) sources+=',';
        sources+=quote(name)+':'+summary;
    }
    if (mixed) result=ray_json(rows.size(),summarize_rows(rows,false),false,pixel);
    else if (groups.size()>1) result=single(rows,nullptr);
    result.pop_back();
    if (mixed) result+=light_report(scene,el,rows,waves,true,&notes);
    if (mixed && any_paths)
        result+=R"(,"power_basis":"ray_counted","power_note":"Power counts rays without interference. See by_source for each source's wavefronts.")";
    return result+R"(,"by_source":{)"+sources+"}}";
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
    for (size_t k=0; k<p.body_names.size(); ++k) {
        const double* b=p.bf.data()+k*p.body_stride;
        Vec pos{b[B_C],b[B_C+1],b[B_C+2]};
        // Also enclose the upright primitive of a pitched source body.
        double radius=2*std::sqrt(b[B_BR2]);
        for (const auto& [center,r] : bounds) supported(length(center,pos)>radius+r);
        bounds.emplace_back(pos,radius);
    }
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
            } else supported(length(center,e.position)>radius+r+travel);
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

std::string stop_message(const string& name, const string& reason, size_t count, double power, double total,
                         double diameter, bool bezel) {
    auto text=stream();
    text << count << " rays";
    if (reason=="medium") {
        text << " met a surface of '" << name << "' from the wrong medium, "
                "most likely after entering or leaving the lens past its edge.";
        return text.str();
    }
    text << " (" << rounded(100*power/total,1) << "% of the launched power) ";
    if (reason=="housing")
        text << "land on the housing of '" << name << "' outside its " << diameter << " mm "
             << (bezel ? "clear aperture (its bezel)" : "aperture") << " and are stopped.";
    else if (reason=="behind")
        text << "reach detector '" << name << "' from behind, against its axis; its body takes them and they are not counted. "
                "Turn the detector round (yaw_deg + 180) if that light is the signal.";
    else if (reason=="edge")
        text << "reach the ground edge of '" << name << "' (" << diameter << " mm) and are stopped there.";
    else throw std::invalid_argument("unknown surface stop");
    return text.str();
}

namespace {
std::string xy(const mech::XY& v, int digits=9) {
    return "["+rounded(v[0],digits)+","+rounded(v[1],digits)+"]";
}

string piece(const om::transport::Packed& p, size_t i) {
    if (p.body_roles[i]!="mount") return {};
    auto pair=[&](size_t j) { return p.body_names[j]==p.body_names[i] && p.body_roles[j]=="mount"; };
    if (i>=2 && pair(i-1) && pair(i-2)) return "rods";
    if (i && i+1<p.body_names.size() && pair(i-1) && pair(i+1)) return "top arm";
    if (i+2<p.body_names.size() && pair(i+1) && pair(i+2)) return "bottom arm";
    if (i && pair(i-1)) return "front";
    if (i+1<p.body_names.size() && pair(i+1)) return "back";
    return {};
}

string blocker_label(const om::transport::Packed& p, size_t i) {
    static const std::map<string,string> labels{{"mount","optic mount"},{"post","post"},
        {"post_holder","post holder"},{"base","base"},{"placeholder","placeholder holder"},
        {"camera","camera body"},{"laser","laser box"},{"stand","laser stand"},
        {"cell_adapter","lens cell adapter"},{"lens_cell","threaded lens cell"},{"objective_adapter","objective adapter"},{"fiber_plug","fibre plug"},{"fiber_cable","fibre cable"}};
    const auto& role=p.body_roles[i];
    const auto& part=p.body_parts[i];
    if (role=="obstacle") return "the keep-out obstacle '"+p.body_names[i]+"'";
    if (role=="table") return "the breadboard ("+part+")";
    supported(labels.count(role));
    auto half=piece(p,i);
    if (half=="front" || half=="back") half+=" plate";
    return "the "+(half.empty() ? "" : half+" of the ")+labels.at(role)+" of '"+p.body_names[i]+"'"+
           (part.empty() ? "" : " ("+part+")");
}

// With blocking disabled still report where a chief ray would hit a support.
void clearance_advice(const Scene& scene,const om::transport::Segments& seg,std::vector<string>& notes) {
    const auto& p=scene.packed;
    std::map<string,Vec> centers;
    std::set<size_t> chief;
    std::vector<string> targets;
    for (const auto& s:scene.sources) {centers[s.name]=s.position; chief.insert(s.first_ray);}
    for (const auto& e:scene.elements) {
        centers[e.name]=e.position;
        targets.insert(targets.end(),e.faces,e.name);
    }
    for (const auto& e:scene.elements) targets.insert(targets.end(),e.edges,e.name);
    std::set<std::tuple<string,string,string>> seen;
    for (size_t i=0;i<seg.ray.size();++i) if (chief.count(seg.ray[i])) {
        const auto& a=seg.start[i];
        const auto& b=seg.end[i];
        auto target=seg.surface[i]<0 ? string() : targets.at(seg.surface[i]);
        for (size_t k=0;k<scene.hardware.size();++k) {
            const auto& body=scene.hardware[k];
            const auto& name=p.body_names[k];
            const auto& role=p.body_roles[k];
            if (role=="table") continue;
            if ((role=="laser" || role=="stand") && length(centers.at(name),a)<1e-6) continue;
            if ((role=="mount" || role=="camera" || role=="adapter") &&
                std::min(length(centers.at(name),a),length(centers.at(name),b))<body.size[1]) continue;
            if (!mech::segment_hits(body.center,body.size,mech::frame(body.yaw,body.pitch),a,b)) continue;
            if (!seen.emplace(name,role,target).second) continue;
            string where=target.empty() ? "leaving the setup" : "on its way to '"+target+"'";
            notes.push_back("The chief ray "+where+" passes through "+blocker_label(p,k)+".");
        }
    }
}

using Suggestions=std::map<string,std::vector<string>>;
static std::vector<string> alternatives(const Assembly& a,const Element& e,double top,Records& records) {
    supported(records.support_parts!=nullptr);
    const auto& holder=records.part(e.mount.str("post_holder"));
    const auto& post=records.part(e.mount.str("post"));
    mech::Stock holders,posts;
    for (size_t i=0;i<records.support_count;++i) {
        const auto& part=records.part(records.support_parts[i]);
        const bool sleeve=part.str("kind")=="post_holder";
        const auto& current=sleeve ? holder : post;
        const auto thread=sleeve ? "base_thread" : "stud_thread";
        if (part.str("vendor")!=current.str("vendor") ||
            part.get("mechanical").str(thread)!=current.get("mechanical").str(thread)) continue;
        const auto& m=part.get("mechanical");
        auto pn=part.str("part_number");
        if (part.str("kind")=="post_holder")
            holders.emplace_back(pn,m.get("height").number(),m.get("bore_depth").number());
        else posts.emplace_back(pn,m.get("length").number(),0.);
    }
    return mech::alternatives(e.position[2],top,a.base_thickness,a.axis_height,holders,posts);
}

string support_advice(const Scene& scene, const om::transport::Segments& seg, size_t k,const Suggestions& fixes) {
    const auto& name=scene.packed.body_names[k];
    const auto& role=scene.packed.body_roles[k];
    if (role!="post" && role!="post_holder" && role!="base") return {};
    std::vector<double> z;
    for (size_t i=0;i<seg.blocker.size();++i)
        if (seg.blocker[i]==physics::I(k)) z.push_back(seg.end[i][2]);
    supported(!z.empty());
    auto mid=z.begin()+z.size()/2;
    std::nth_element(z.begin(),mid,z.end());
    double h=z.size()%2 ? *mid : (*mid+*std::max_element(z.begin(),mid))/2;
    auto a=std::find_if(scene.assemblies.begin(),scene.assemblies.end(),[&](const auto& row){return row.name==name;});
    if (a==scene.assemblies.end()) return {};
    if (!a->reachable) {
        const auto bench=scene.bench_elements();
        auto found=std::find_if(bench.begin(),bench.end(),[&](const auto* e){return e->name==name;});
        supported(found!=bench.end());
        const auto* it=*found;
        double top=role=="post" ? a->mount_bottom : role=="post_holder" ? a->holder_top :
            scene.board->top+a->base_thickness;
        double beam=it->position[2];
        auto text=stream();
        text << " Its top is at " << rounded(top,1) << " mm, " << rounded(std::abs(top-beam),1)
             << " mm " << (top>=beam ? "above" : "below") << " the beam at " << beam << " mm: "
             << it->mount.str("post_holder") << " with " << it->mount.str("post") << " reach "
             << rounded(a->lo,1) << " to " << rounded(a->hi,1) << " mm; ";
        const auto& choices=fixes.at(name);
        for (const auto& v:choices) text << (&v==&choices.front() ? "" : " or ") << v;
        text << (choices.empty() ? "no catalog combination reaches it." : " reach it.");
        return text.str();
    }
    if (role!="post") {
        double top=role=="post_holder" ? a->holder_top : scene.board->top+a->base_thickness;
        auto advice=" Its top is at "+rounded(top,1)+" mm";
        if (top<=h) return advice+": move '"+name+"' out of their path.";
        auto what=role=="post_holder" ? "a shorter post holder" : "no base";
        return advice+", "+rounded(top-h,1)+" mm above the rays it stops ("+rounded(h,1)+
            " mm high): lower it by more than that ("+what+") or move '"+name+"' out of their path.";
    }
    return " They meet it at "+rounded(h,1)+" mm, between its holder's top at "+rounded(a->holder_top,1)
         +" mm and its mount at "+rounded(a->mount_bottom,1)+" mm: move '"+name+"' out of their path.";
}

// The bench was already placed to build opaque blockers. Report those exact
// anchors rather than repeating the placement search at reporting time.
void bench_json(std::ostream& out,const Scene& scene, Records& records,std::vector<string>& notes,Suggestions& fixes) {
    std::map<mech::XY,std::vector<string>> claimed;
    std::vector<mech::XY> holes;
    auto claim=[&](mech::XY hole,const string& name) {
        auto& occupants=claimed[hole];
        if (occupants.empty()) holes.push_back(hole);
        occupants.push_back(name);
    };
    std::set<string> held;
    out << R"(,"mechanics":{"table":)";
    if (!scene.board) out << "null";
    else {
        const auto& t=*scene.board;
        const auto& board=records.part(scene.table.str("part"));
        out << R"({"part":)" << quote(board.str("part_number")) << R"(,"corner":)" << xy(t.corner)
            << R"(,"size":)" << xy(t.size) << R"(,"thickness":)" << board.get("mechanical").num("thickness",0)
            << R"(,"pitch":)" << t.pitch << R"(,"first_hole":)" << xy(t.first)
            << R"(,"holes":[)" << t.count[0] << ',' << t.count[1] << R"(],"top_z":)" << t.top << '}';
    }
    if (!scene.cage_anchors.empty()) {
        out << R"(,"cages":{)";
        bool first=true;
        for (const auto& [name,anchors]:scene.cage_anchors) {
            const auto& entry=scene.cages.get(name);
            out << (first ? "" : ",") << quote(name) << R"(:{"members":[)";
            first=false;
            const auto& members=(entry.is_map() ? entry.get("members") : entry).list();
            for (const auto& m:members) {
                out << (&m==&members.front() ? "" : ",") << quote(m.text());
                held.insert(m.text());
            }
            claim(anchors.second,name);
            out << R"(],"center_mm":)" << xy(anchors.first) << R"(,"bolt_hole_mm":)" << xy(anchors.second) << '}';
        }
        out << '}';
    }
    out << R"(,"assemblies":{)";
    size_t j=0;
    const auto bench=scene.bench_elements();
    for (const auto* item:bench) {
        const auto& e=*item;
        if (e.mount.is_null()) continue;
        const auto& a=scene.assemblies.at(j++);
        const auto& t=*scene.board;
        supported(a.name==e.name && a.placement_clear);
        if (!a.reachable) {
            auto& choices=fixes[a.name];
            choices=alternatives(a,e,t.top,records);
            auto text=stream();
            text << "'" << a.name << "': beam height " << e.position[2] << " mm is out of reach for "
                 << e.mount.str("post_holder") << " with " << e.mount.str("post")
                 << " (range " << rounded(a.lo,1) << " to " << rounded(a.hi,1) << " mm).";
            for (const auto& v:choices) text << (&v==&choices.front() ? " These reach it: " : "; ") << v;
            if (choices.empty()) text << " No catalog combination reaches it";
            text << ". The stack's own overlaps (post, holder, base, mount) follow from this.";
            notes.push_back(text.str());
        }
        auto hole=a.bolt;
        const auto [x,y]=a.post;
        if (x<t.corner[0] || x>t.corner[0]+t.size[0] || y<t.corner[1] || y>t.corner[1]+t.size[1]) {
            auto text=stream();
            text << "'" << a.name << "': its post at [" << std::setprecision(4) << x << ", " << y << "] is off the table.";
            notes.push_back(text.str());
        }
        if (!e.mount.has("base")) {
            auto nearest=mech::nearest_hole(t,a.post);
            double off=std::hypot(nearest[0]-x,nearest[1]-y);
            if (off<=mech::touch) hole=nearest;
            else {
                hole.reset();
                auto text=stream();
                text << "'" << a.name << "': its post holder is " << rounded(off,2)
                     << " mm from the nearest table hole at [" << nearest[0] << ", " << nearest[1]
                     << "]. Move '" << a.name << "' by [" << std::setprecision(4) << nearest[0]-x
                     << ", " << nearest[1]-y << "] mm in x and y to put it there, or add a base.";
                notes.push_back(text.str());
            }
        }
        if (hole) claim(*hole,a.name);
        const auto& rec=records.part(e.mount.str("optic_mount",e.part));
        const auto& m=rec.get("mechanical");
        out << (j>1 ? "," : "") << quote(a.name) << ":{";
        for (const auto& [role,pn]:e.mount.fields) out << quote(role) << ':' << quote(pn.text()) << ',';
        out << R"("beam_height_mm":)" << std::setprecision(17) << e.position[2]
            << R"(,"reachable":)" << a.reachable << R"(,"post_inserted_mm":)" << (a.reachable ? rounded(a.inserted,3) : "null")
            << R"(,"height_range_mm":)" << xy({a.lo,a.hi},2)
            << R"(,"bolt_hole_mm":)" << (hole ? xy(*hole) : "null") << R"(,"post_position_mm":)" << xy(a.post,3)
            << R"(,"tilt_deg":)" << rounded(std::asin(std::min(1.,std::abs(e.axis[2])))*180/3.14159265358979323846,4)
            << R"(,"adjust_range_deg":)" << m.num("adjust_range_deg",0);
        if (std::isfinite(a.mount_offset)) out << R"(,"mount_offset_mm":)" << a.mount_offset;
        out << cell_fit_json(a.cell_fit);
        if (std::isfinite(a.ring_face)) out << R"(,"ring_face_x_mm":)" << a.ring_face;
        if (a.base_deg) out << R"(,"base_deg":)" << *a.base_deg;
        if (!e.mount.has("optic_mount") && e.type=="grating") {
            double h=mech::placeholder_height;
            auto w=rounded(e.diameter,3), d=rounded(e.thickness,3);
            out << R"(,"placeholder_holder":{"block_mm":[)" << d << ',' << w << ',' << h
                << R"(],"body_mm":[)" << d << ',' << w << ',' << w << "]}";
            auto text=stream();
            text << "'" << e.name << "': no " << rec.str("vendor") << " mount holds " << e.part
                 << " (its body is " << reported_value(d) << " mm along the beam, " << reported_value(w)
                 << " mm across and " << reported_value(w) << " mm tall), so it stands on a placeholder holder, a "
                 << h << " mm block under it that is not a catalog part. Choose a holder for it; the parts list names it under not_in_catalog.";
            notes.push_back(text.str());
        }
        out << '}';
    }
    for (const auto& hole:holes) {
        const auto& names=claimed.at(hole);
        if (names.size()<2) continue;
        auto text=stream();
        for (const auto& name:names) {
            supported(name.find_first_of("'\\\n\t")==string::npos);
            text << (&name==&names.front() ? "" : " and ") << "'" << name << "'";
        }
        text << " are bolted into the same table hole at [" << hole[0] << ", " << hole[1]
             << "]. Move one of them so it reaches another hole.";
        notes.push_back(text.str());
    }
    notes.insert(notes.end(),scene.support_notes.begin(),scene.support_notes.end());
    out << R"(},"unmounted":[)";
    bool first=true;
    for (const auto* item:bench) {
        const auto& e=*item;
        if (!e.mount.is_null() || e.type=="monitor" || held.count(e.name)) continue;
        out << (first ? "" : ",") << quote(e.name);
        first=false;
    }
    out << R"(],"collision_bodies":)";
}

// Wavelength checks use an unobstructed sample of each beam. A coating's
// band matters only for light that reaches its element, before blocking.
void band_report(std::ostream& out,const Scene& scene,Records& records,std::vector<string>& notes,size_t workers) {
    std::map<size_t,std::set<size_t>> reach;
    string rows;
    size_t first=0;
    for (const auto& e:scene.elements) {
        auto index=first;
        first+=e.faces;
        if (e.part.empty() || !records.part(e.part).has("optical")) continue;
        const auto& spec=records.part(e.part).get("optical");
        const bool lines = spec.has("coating_lines_nm");
        if (!lines && !spec.has("wavelength_range_nm")) continue;
        const auto& band=spec.get(lines ? "coating_lines_nm" : "wavelength_range_nm").list();
        supported(lines ? !band.empty() : band.size()==2);
        auto label=stream();
        string values = lines ? R"(,"coating_lines_nm":[)" : R"(,"range_nm":[)";
        for (size_t j=0;j<band.size();++j) {
            if (j) { label << (lines ? '/' : '-'); values+=','; }
            label << band[j].number();
            values+=rounded(band[j].number(),9);
        }
        for (const auto& s:scene.sources) {
            if (lines ? std::any_of(band.begin(),band.end(),[&](const auto& wl){return wl.number()==s.wavelength_nm;})
                      : s.wavelength_nm>=band[0].number() && s.wavelength_nm<=band[1].number()) continue;
            auto [it,added]=reach.try_emplace(s.first_ray);
            if (added) {
                Scene probe;
                probe.packed=scene.packed;
                probe.packed.body_names.clear();
                probe.packed.bf.clear();
                probe.sources.push_back(s);
                auto& src=probe.sources.front();
                src.first_ray=0;
                if (s.type=="rays") {
                    supported(!scene.polarized && s.count<=8192);
                    probe.rays.assign(scene.rays.begin()+s.first_ray,scene.rays.begin()+s.first_ray+s.count);
                } else {
                    src.count=std::min<size_t>(19,s.count);
                    if (src.wave) {
                        probe.rays.resize(src.count,{src.name,{}, {},0.,src.wavelength_nm,0.,src.wavelength_index});
                        launch_wave(probe);
                    } else emit_pupil(src,0,src.count,probe.rays);
                }
                if (scene.polarized) polarize_launch(probe);
                om::transport::Params settings;
                settings.polarized=scene.polarized;
                settings.min_child_power=scene.min_child_power;
                settings.workers=workers;
                settings.recording=om::transport::Recording::All;
                auto segments=om::transport::trace(probe.rays,probe.packed,settings).segments;
                for (size_t i=0;i<segments.surface.size();++i)
                    if (segments.surface[i]>=0 && segments.power[i]>0) it->second.insert(segments.surface[i]);
            }
            auto pos=it->second.lower_bound(index);
            if (pos==it->second.end() || *pos>=first) continue;
            if (!rows.empty()) rows+=',';
            rows+=R"({"element":)"+quote(e.name)+R"(,"part":)"+quote(e.part)+R"(,"source":)"+quote(s.name)
                +R"(,"wavelength_nm":)"+rounded(s.wavelength_nm,9)+values+"]}";
            auto msg=stream();
            msg << "'" << e.name << "' (" << e.part;
            if (spec.has("coating")) msg << ", " << spec.str("coating");
            msg << ") is specified for " << label.str() << " nm, but the light of source '" << s.name
                << "' at " << s.wavelength_nm << " nm meets it. Use a part whose coating covers it.";
            notes.push_back(msg.str());
        }
    }
    if (!rows.empty()) out << R"(,"wavelength_mismatches":[)" << rows << ']';
}

string stokes_json(Vec s) {
    auto e=polarization_ellipse(s);
    return R"({"stokes_s1":)"+rounded(s[0])+R"(,"stokes_s2":)"+rounded(s[1])+
        R"(,"stokes_s3":)"+rounded(s[2])+R"(,"dop":)"+rounded(std::min(1.,e.degree))+
        R"(,"pol_angle_deg":)"+(e.angle_deg ? rounded(*e.angle_deg,4):"null")+
        R"(,"ellipticity":)"+(e.ellipticity ? rounded(*e.ellipticity):"null")+"}";
}

string light_report(const Scene& scene,const Element& e,const Rows& rows,const SourceWaves& waves,
                    bool combined,std::vector<string>* diagnostics) {
    if (rows.empty()) return {};
    const Wave* w=nullptr;
    size_t count=0,sources=0;
    double edge=0,error=0,spread=0,per=0,arrived=0,guided=0;
    string names;
    for (const auto& [name,source]:waves) {
        if (!combined && rows.front()->source!=name) continue;
        supported(!combined || !sources || (w->paths==1 && source.paths==1));
        w=&source;
        ++sources;
        count+=w->beamlets;
        edge=std::max(edge,w->edge_share);
        spread=std::max(spread,w->spread);
        per=std::max(per,w->rays_per_radian);
        error=std::max({error,w->spread,w->tilt});
        names+=(names.empty() ? "'" : ", '")+name+"'";
        if (w->coupling) {
            arrived+=w->coherent_power;
            guided+=*w->coupling*w->coherent_power;
        }
    }
    auto out=stream();
    std::vector<string> notes;
    if (w) {
        supported(count<=40000);
        out << R"(,"wave":{"beamlets":)" << count;
        const bool both=std::any_of(rows.begin(),rows.end(),[](auto h){return h->power>0 && h->dir[2]<0;}) &&
                        std::any_of(rows.begin(),rows.end(),[](auto h){return h->power>0 && h->dir[2]>0;});
        if (both) {
            string why="light crosses in both directions. Select direction: forward or backward on a monitor to measure one field";
            out << R"(,"skipped":)" << quote(why);
            notes.push_back("Field skipped at '"+e.name+"' ("+std::to_string(rows.size())+" crossings). "+why+".");
        } else {
            if (edge>0) {
                out << R"(,"edge_power_share":)" << rounded(edge,4);
                if (!e.mode_radii.empty()) {
                    supported(w->coupling && sources==1);
                    double residual=.25*(*w->coupling)*edge*edge;
                    supported(residual<=.005);
                    out << R"(,"edge_coupling_error":)" << rounded(residual,4);
                }
            }
            if (sources>1) out << R"(,"sources":)" << sources;
            else {
                supported(w->moments.has_value());
                const auto& m=*w->moments;
                out << R"(,"beam_diameter_mm":)" << xy(m.diameter,7)
                    << R"(,"waist_diameter_mm":)" << xy(m.waist,7)
                    << R"(,"waist_shift_mm":)" << xy(m.shift,7)
                    << R"(,"rayleigh_range_mm":)" << xy(m.rayleigh,7)
                    << R"(,"m2":)" << xy(m.m2,4);
                if (reported_value(rounded(m.angle,2))) out << R"(,"axes_deg":)" << rounded(m.angle,2);
            }
            if (!e.mode_radii.empty()) {
                supported(arrived>0 && w->coupling);
                out << R"(,"coupling":)" << rounded(guided/arrived) << R"(,"coupled_power":)" << power(guided);
                if (e.facet)
                    out << R"(,"facet_transmission":)" << rounded(e.facet->transmission,9)
                        << R"(,"guided_power":)" << power(reported_value(power(guided)) * e.facet->transmission);
            }
            if (error>.05) {
                out << R"(,"beamlet_phase_error_rad":)" << rounded(error,3);
                auto text=stream();
                text << "The field at '" << e.name << "' is blurred: its beamlets are too wide ";
                if (spread>.05 && per>0) {
                    const auto need=std::ceil(per*std::pow(.03,-2./3.)/100)*100;
                    out << R"(,"rays_needed":)" << rounded(need,0);
                    text << "for how unevenly the optics bend the light, a " << reported_value(rounded(error,3))
                         << " rad phase error. Give " << names << " about 'rays: " << rounded(need,0)
                         << "', or put the detector where the beam is less divergent.";
                } else {
                    text << "there for a beam this divergent, a " << reported_value(rounded(error,3))
                         << " rad phase error, and more rays would not resolve it. Make the beam less divergent where it meets '"
                         << e.name << "' (for light focused onto it: put the focus on it, or focus more slowly), or move '"
                         << e.name << "' if the design may.";
                }
                notes.push_back(text.str());
            }
            if (w->paths>1) {
                supported(sources==1 && w->visibility.has_value());
                out << R"(,"paths":)" << w->paths << R"(,"port_power":)" << power(w->port_power)
                    << R"(,"visibility":)" << rounded(*w->visibility,4);
                if (w->line) out << R"(,"path_difference_mm":)" << rounded(w->delay)
                                 << R"(,"degree_of_coherence":)" << rounded(w->degree,4);
                if (w->path_spread>0) {
                    out << R"(,"path_opl_spread_mm":)" << rounded(w->path_spread);
                    auto text=stream();
                    text << std::setprecision(3) << "The optical path of one beam at '" << e.name
                         << "' spreads by " << reported_value(rounded(w->path_spread)) << " mm rms "
                         << "across it, against a coherence length of " << w->coherence_mm << " mm ("
                         << names << "): port_power and visibility take each path as coherent "
                         << "within itself, which this spread breaks: the fringe they show is deeper than the light's. Narrow the "
                         << "linewidth, or put the detector square to the beam where the paths meet.";
                    notes.push_back(text.str());
                }
            }
        }
        out << '}';
    }
    if (!e.mode_radii.empty()) out << fiber_json(scene,e,rows,waves,diagnostics);
    if (diagnostics) diagnostics->insert(diagnostics->end(),notes.begin(),notes.end());
    if (scene.polarized && std::any_of(rows.begin(),rows.end(),[](auto h){return std::apply(physics::tracked,h->field);})) {
        auto p=stokes_json(stokes(rows,scene.packed));
        if (w && w->moments && w->moments->stokes && w->port_power>0) {
            supported(sources==1);
            p.pop_back();
            p+=R"(,"field":)"+stokes_json(*w->moments->stokes)+"}";
        }
        out << R"(,"polarization":)" << p;
    }
    return out.str();
}

}

static void collision_report(std::ostringstream& out,const Scene& scene,Records& records,
                             std::vector<string>& diagnostics,const Suggestions& fixes) {
    const mech::BenchBodies bench(scene,records);
    const auto& p=scene.packed;
    const auto& bodies=bench.bodies;
    const auto collisions=mech::primitive_collisions(bodies,bench.slab);
    out << R"({"mode":"primitives","checked":)" << bodies.size() << R"(}},"collisions":[)";
    auto ref=[&](size_t i) {
        const bool optic=i<bench.optics;
        const size_t index=optic ? i : i-bench.optics;
        const auto& part=optic ? bench.parts[i] : p.body_parts.at(index);
        const auto& owner=optic ? bodies[i].owner : p.body_names.at(index);
        auto role=optic ? "optic" : p.body_roles.at(index);
        out << R"({"element":)" << quote(owner) << R"(,"role":)" << quote(role)
            << R"(,"part":)" << (part.empty() ? "null" : quote(part)) << '}';
        return optic ? "the optic of '"+owner+"'"+(part.empty() ? "" : " ("+part+")") : blocker_label(p,index);
    };
    bool first=true;
    for (const auto& c:collisions) {
        out << (first?"":",") << R"({"a":)";
        first=false;
        auto message=ref(c.first);
        message[0]='T';
        out << R"(,"b":)";
        auto other=ref(c.second);
        if (c.second==bodies.size()) {
            const auto& b=bodies[c.first].body;
            double low=bench.slab->center[2]+bench.slab->size[2]/2-(b.center[2]-b.size[2]/2);
            message+=" reaches "+rounded(low,2)+" mm into "+other+". Raise it or lower what it stands on.";
        } else {
            message+=" and "+other+" overlap, "+rounded(c.depth,2)+" mm deep. Move one of them by at least that much.";
        }
        out << R"(,"overlap":true,"depth_mm":)" << rounded(c.depth,3) << R"(,"message":)" << quote(message) << '}';
        // The unreachable stack already has one actionable diagnosis. Its
        // internal overlaps remain in the machine-readable collision list.
        if (!fixes.empty() && fixes.count(bodies[c.first].owner) &&
            (c.second==bodies.size() || bodies[c.second].owner==bodies[c.first].owner)) continue;
        diagnostics.push_back(message);
    }
    out << ']';
}

static Scene inline_scene(Value& root, Records& records, int rays, bool report=false, bool allow_large=false, bool viewer=false) {
    const auto& elements=root.get("elements").list();
    supported(report || !elements.empty());
    for (const auto& el : elements) {
        supported(report || !el.has("part"));
        const auto* part=el.has("part") ? &records.part(el.str("part")) : nullptr;
        const string type=part ? part->str("kind") : el.str("type");
        supported(report || type=="lens" || type=="detector" || type=="monitor" || type=="mirror" ||
                  type=="filter" || type=="beamsplitter" || type=="block" || type=="ideal_lens");
        if (!report) for (auto key : {"mount","base_deg","trace_substrate"}) supported(!el.has(key));
        const auto& optics=part && part->has("optical") ? part->get("optical") : el;
        if (!report) for (auto key : {"fiber","mode_field_diameter","cube_side","hole_diameter","aperture",
                         "transmission_profile","substrate","polarizing"})
            supported(!optics.has(key));
        if (optics.has("pixel_um")) supported(report && optics.get("pixel_um").number(true)>0);
    }
    size_t launched=0;
    bool scalar=true;
    supported(root.get("sources").is_list());
    for (auto& src : root.fields.at("sources").items) {
        const auto type=src.str("type");
        supported((type=="point" || type=="collimated" || type=="rays" || (report && type=="gaussian")) &&
                  (report || (!src.has("body") && !src.has("polarization") && !src.has("diffraction"))));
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
        const double n=type=="rays" ? double(src.get("launch").list().size()) : src.num("rays",type=="gaussian" ? 1000:200);
        scalar &= (type=="point" || type=="collimated") && !src.has("polarization") && !src.has("diffraction");
        const size_t limit=report && !viewer && scalar ? (allow_large ? 5000000 : 400000) : 200000;
        supported(n>=1 && launched<limit && n<=limit-launched);
        launched+=size_t(n);
    }
    const bool batched=launched>200000;
    auto scene=build_scene(root,records,batched ? LaunchMode::Batched : LaunchMode::Full);
    if (report && !allow_large) {
        // Keep scene.build.check_rays' guard, including wave and surface costs.
        std::size_t units=0;
        for (const auto& src:scene.sources) units+=src.count*(src.wave ? 55u : 10u);
        supported(units*std::clamp<std::size_t>(scene.packed.names.size(),32,64)<=4000000u*32u);
    }
    supported((report || (!scene.polarized && !scene.wave)) && (report || !scene.ghost_order) && scene.rays_launched==launched);
    return scene;
}

// Stream scalar launch batches directly into the transport queue. The kernel
// chunks the intersection work but preserves the exact global bounce order
// for branches, detector fits and power tallies. No second full Ray array.
static om::transport::Result large_report_trace(Scene& scene,const om::transport::Params& params) {
    using namespace om::transport;
    LaunchBatches batches(scene,0,params.max_rays,true,true,params.workers);
    std::vector<State> live;
    live.reserve(batches.total);
    size_t src=0;
    batches.run(scene,65536,[&](size_t first,size_t, const auto& rows,const auto&) {
        for (const auto& r:rows) {
            const auto id=first++;
            if (src+1<scene.sources.size() && id==scene.sources[src+1].first_ray) ++src;
            live.push_back({r.pos,r.dir,r.power,r.medium,r.opl,r.wavelength_nm,physics::I(id),r.wi,
                            0,-1,id==scene.sources[src].first_ray});
        }
    });
    auto result=propagate(std::move(live),packed_tables(scene.packed),params);
    for (auto* group:{&result.hits,&result.ghost_hits}) for (auto& h:*group) {
        auto next=std::upper_bound(scene.sources.begin(),scene.sources.end(),h.id,
            [](size_t id,const Source& s){return id<s.first_ray;});
        h.source=std::prev(next)->name;
        h.detector=scene.packed.names[h.surface];
    }
    return result;
}

string inline_report(Value root, Records& records, size_t workers, bool primitives, int rays, int bounces,
                     int ghosts,ReportViewer viewer,bool allow_large,bool blocking) {

    auto scene=inline_scene(root,records,rays,true,allow_large,bool(viewer));
    if (root.has("optimize")) validate_plan(root,scene);
    const auto& elements=root.get("elements").list();
    om::transport::Params params;
    params.max_bounces=bounces;
    params.recording=viewer ? om::transport::Recording::All : om::transport::Recording::Report;
    params.ghost_order=ghosts<0 ? scene.ghost_order : ghosts;
    supported(params.ghost_order<=om::transport::max_ghost_order);
    params.report_tallies=true;
    std::vector<physics::I> solid;
    size_t first_face=0;
    for (const auto& e:scene.elements) {
        if (e.type=="prism") {
            if (solid.empty()) solid.assign(scene.packed.names.size(),-1);
            std::fill_n(solid.begin()+first_face,e.faces,physics::I(first_face));
            params.solid=solid.data();
        }
        first_face+=e.faces;
    }
    params.polarized=scene.polarized;
    params.workers=workers;
    params.min_child_power=scene.min_child_power;
    const auto& p=scene.packed;
    bool selective=scene.wave && !scene.polarized;
    params.wave_history=scene.wave;
    std::vector<double> bodies;
    if (!blocking) scene.packed.bf.swap(bodies);
    auto r=scene.rays.empty() ? large_report_trace(scene,params) : trace_bench(scene,params);
    supported(!r.ray_limit && !r.ghost_budget_exceeded && !r.ghost_dropped);
    WaveMap fields;
    if (scene.wave) fields=detector_fields(scene,r,workers,true);
    if (!blocking) scene.packed.bf.swap(bodies);
    if (viewer) viewer(scene,r);

    auto blocker=[&](size_t k) { return blocker_label(p,k); };
    const auto& seg=r.segments;
    auto out=stream();
    out << R"({"scene":)" << quote(scene.name) << R"(,"device":"cpu","dtype":"float64","rays_launched":)"
        << scene.rays_launched << R"(,"rays_escaped":)" << r.escaped << R"(,"rays_blocked":)" << r.blocked
        << interface_datums_json(scene) << R"(,"chief_rays":{)";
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
                << (k<0 ? "null" : quote(p.names.at(k))) << R"(,"stopped_by":)"
                << (seg.blocker[i]<0 ? "null" : quote(blocker(seg.blocker[i]))) << R"(,"length_mm":)"
                << (k==-1 ? "null" : rounded(length(seg.start[i],seg.end[i]),4)) << '}';
        }
        out << ']';
    }
    out << R"(},"elements":{)";
    std::vector<string> diagnostics;
    for (const auto& s:scene.sources)
        if (s.monitor_only && s.type=="gaussian")
            diagnostics.push_back("Only monitors intersect the axis of Gaussian source '"+s.name+"'. The last monitor sets the "
                "launch distance. Adding a distant monitor can change upstream ray power. Place a fixed "
                "detector beyond the monitors to keep the launch distance constant.");
    size_t face=0;
    size_t edge=0;
    while (edge<p.names.size() && p.si[edge*physics::NI+physics::I_KIND]!=physics::KIND_EDGE) ++edge;
    const size_t faces=edge;
    for (size_t i=0; i<elements.size(); ++i) {
        const auto& e=scene.elements[i];
        const auto& spec=e.part.empty() || !records.part(e.part).has("optical") ? elements[i] : records.part(e.part).get("optical");
        const auto count=e.faces;
        const auto start=face;
        physics::I through=0;
        bool annulus=false;
        double passed=0;
        physics::I hits=0, clipped=0, stopped=0, behind=0, wrong=0;
        double loss=0, bezel=0, back=0;
        for (size_t j=0; j<count; ++j,++face) {
            supported(face<faces);
            if (p.si[face*physics::NI+physics::I_SHAPE]==3) {
                annulus=true;
                through=std::max(through,r.through.at(face));
                passed=std::max(passed,r.through_power.at(face));
            }
            wrong+=r.surface_wrong_medium[face];
            stopped=std::max(stopped,r.surface_stopped[face]);
            behind+=r.surface_from_behind[face];
            bezel=std::max(bezel,r.stopped_power[face]);
            back+=r.from_behind_power[face];
            hits=std::max(hits,r.surface_hits[face]);
            clipped=std::max(clipped,r.surface_clipped[face]);
            loss=std::max(loss,r.clipped_power[face]);
        }
        if (i) out << ',';
        out << quote(e.name) << R"(:{"type":)" << quote(e.type) << R"(,"part":)"
            << (e.part.empty() ? "null" : quote(e.part)) << R"(,"rays_hit":)" << hits
            << R"(,"rays_clipped":)" << clipped;
        if (hits && e.part=="BSN11" && count==1)
            diagnostics.push_back("'"+e.name+"' (BSN11) uses an ideal splitting plane. Its 5 mm fused silica substrate "
                                  "would shift the transmitted beam about 1.6 mm at 45 degrees and 780 nm. "
                                  "Set trace_substrate: true and give wedge_azimuth_deg for the thick edge of its 30 arcmin wedge.");
        if (annulus) out << R"(,"rays_through_opening":)" << through << R"(,"power_through_opening":)" << rounded(passed);
        if (e.type=="polarizer" && r.pol_met.at(start)>=1e-3*total) {
            auto fraction=r.pol_passed[start]/r.pol_met[start];

            out << R"(,"forward_transmission":)" << rounded(fraction);
        }
        if (stopped) {
            out << R"(,"rays_stopped_by_housing":)" << stopped;
            diagnostics.push_back(stop_message(e.name,"housing",stopped,bezel,total,
                                  spec.num("clear_aperture",e.diameter),spec.has("clear_aperture")));
        }
        if (behind) {
            out << R"(,"rays_from_behind":)" << behind;
            diagnostics.push_back(stop_message(e.name,"behind",behind,back,total,0,false));
        }
        for (size_t j=0;j<e.edges;++j) {
            supported(edge<p.names.size() && e.edges==1);
            if (auto count_edge=r.surface_hits[edge]) {
                out << R"(,"rays_stopped_by_edge":)" << count_edge;
                diagnostics.push_back(stop_message(e.name,"edge",count_edge,r.hit_power[edge],total,e.diameter,false));
            }
            ++edge;
        }
        if (!hits && !through) {
            std::optional<double> nearest;
            for (size_t k=0; k<seg.ray.size(); ++k) {
                if (std::none_of(scene.sources.begin(),scene.sources.end(),[&](const auto& src){ return src.first_ray==size_t(seg.ray[k]); })) continue;
                double d=distance(e.position,seg.start[k],seg.end[k]);
                if (!nearest || d<*nearest) nearest=d;
            }
            diagnostics.push_back(missed_message(e.name,nearest));
        }
        if (clipped) diagnostics.push_back(clipped_message(e.name,e.type=="prism" ? "faces" : opening(spec,e),clipped,loss,total));
        if (wrong) diagnostics.push_back(stop_message(e.name,"medium",wrong,0,total,0,false));
        bool evanescent=false;
        for (const auto& [key,value]:r.evanescent) {
            const auto [surface,slot,nm]=key;
            if (size_t(surface)<start || size_t(surface)>=face) continue;
            const auto [rays,watts]=value;
            const auto order=int(p.sf[surface*physics::NF+physics::PH_M+slot]);
            out << (evanescent ? "," : R"(,"evanescent_orders":[)")
                << R"({"order":)" << order << R"(,"wavelength_nm":)" << std::setprecision(17) << nm
                << R"(,"rays":)" << rays << R"(,"power":)" << rounded(watts) << '}';
            evanescent=true;
            auto text=stream();
            text << rays << " rays (" << rounded(100*watts/total,1) << "% of the launched power in that order) meet '"
                 << e.name << "' at " << nm << " nm where its order " << order << " does not propagate (the grating "
                 << "equation gives a sine above 1: an evanescent order), and that light is lost. Use a lower order, "
                 << "a longer period (fewer lines per mm), or turn it so the light meets it less steeply.";
            diagnostics.push_back(text.str());
        }
        if (evanescent) out << ']';
        if (e.type=="polarizer" && r.pol_met.at(start)>=1e-3*total && r.pol_passed[start]<1e-3*r.pol_met[start]) {
            auto message=stream();
            const double angle=elements[i].num("transmission_axis_deg",spec.num("transmission_axis_deg",0));
            message<<std::setprecision(3)<<"Polarizer '"<<e.name<<"' passes "<<100*(r.pol_passed[start]/r.pol_met[start])
                   <<"% of the light that first meets it ("<<rounded(100*r.pol_met[start]/total,1)
                   <<"% of the launched power): that light is polarized across its transmission axis ("
                   <<std::setprecision(6)<<angle<<" deg). Turn transmission_axis_deg toward the light's polarization (a "
                   "monitor before it gives pol_angle_deg), or turn the light with a waveplate before it.";
            diagnostics.push_back(message.str());
        }
        out << '}';
    }
    supported(face==faces && edge==p.names.size());

    out << R"(},"detectors":{)";
    std::map<string,Rows> hits;
    for (const auto& h : r.hits) hits[h.detector].push_back(&h);
    std::map<string,GhostPaths> reflections;
    for (const auto& h:r.ghost_hits)
        reflections[h.detector].add(h.x,h.y,h.power,h.order,physics::unpack_via(h.via));
    first=true;
    for (size_t i=0; i<scene.elements.size(); ++i) {
        const auto& e=scene.elements[i];
        if (e.type!="detector" && e.type!="monitor") continue;
        if (!first) out << ',';
        first=false;
        const auto& spec=e.part.empty() || !records.part(e.part).has("optical") ? elements[i] : records.part(e.part).get("optical");
        auto pixel=spec.num("pixel_um",0);
        auto data=detector_summary(hits[e.name],scene,e,fields[e.name],pixel,diagnostics);
        if (params.ghost_order) {
            auto& paths=reflections[e.name];
            Spot signal;
            if (!paths.weights.empty()) {
                std::vector<double> x,y,w;
                for (auto* h:hits[e.name]) {
                    x.push_back(h->x);
                    y.push_back(h->y);
                    w.push_back(h->power);
                }
                signal=measure_position(w.size(),x.data(),y.data(),w.data(),true);
            }
            data.pop_back();
            data+=R"(,"ghosts":)"+paths.report(int(params.ghost_order),p.names,signal,e.name,
                     e.type=="monitor" ? nullptr : &diagnostics)+"}";
        }
        if (pixel && !hits[e.name].empty()) {
            data.pop_back();
            out << quote(e.name) << ':' << data << R"(,"pixel_um":)" << std::setprecision(17) << pixel << '}';
        } else out << quote(e.name) << ':' << data;
    }
    out << '}';
    if (params.ghost_order) out << R"(,"ghost_order":)" << params.ghost_order;
    string ports,lines,interference;
    for (const auto& src:scene.sources) {
        if (src.coherence_mm>0) {
            if (!lines.empty()) lines+=',';
            lines+=quote(src.name)+R"(:{"linewidth_mhz":)"+rounded(299792.458/src.coherence_mm)
                +R"(,"line_shape":)"+quote(src.lorentzian ? "lorentzian":"gaussian")
                +R"(,"coherence_length_mm":)"+rounded(src.coherence_mm)+"}";
        }
        string seen;
        for (const auto& el:scene.elements) if (fields.count(el.name) && fields.at(el.name).count(src.name)) {
            const auto& w=fields.at(el.name).at(src.name);
            if (w.paths<=1) continue;
            if (ports.empty() && !w.both) ports=el.name;
            if (!seen.empty()) seen+=',';
            seen+=quote(el.name);
        }
        if (selective && !seen.empty()) {
            if (!interference.empty()) interference+=',';
            interference+=quote(src.name)+":["+seen+"]";
        }
    }
    if (!interference.empty()) out << R"(,"unpolarized_interference":{)" << interference << '}';
    if (!lines.empty()) out << R"(,"sources":{)" << lines << '}';
    Suggestions fixes;
    bench_json(out,scene,records,diagnostics,fixes);
    if (primitives) collision_report(out,scene,records,diagnostics,fixes);
    else out << R"({"mode":"skipped"}},"collisions":null)";
    if (!scene.obstacles.empty()) {
        out << R"(,"obstacles":[)";
        for (size_t i=0; i<scene.obstacles.size(); ++i) out << (i?",":"") << quote(scene.obstacles[i].first);
        out << ']';
    }
    std::vector<size_t> blocked;
    for (size_t k=0; k<r.body_hits.size(); ++k) if (r.body_hits[k]) blocked.push_back(k);
    std::stable_sort(blocked.begin(),blocked.end(),[&](size_t a,size_t b){return r.body_power[a]>r.body_power[b];});
    std::map<size_t,std::vector<string>> chiefs;
    for (size_t i=0;i<r.chief_body.size();++i)
        for (const auto& src:scene.sources)
            if (size_t(r.chief_ray[i])==src.first_ray) chiefs[r.chief_body[i]].push_back(src.name);
    out << R"(,"blocked":[)";
    for (size_t k : blocked) {
        if (k!=blocked.front()) out << ',';
        out << R"({"element":)" << quote(p.body_names[k]) << R"(,"role":)" << quote(p.body_roles[k])
            << R"(,"part":)" << (p.body_parts[k].empty() ? "null" : quote(p.body_parts[k]));
        if (auto half=piece(p,k);!half.empty()) out << R"(,"piece":)" << quote(half);
        out << R"(,"rays":)" << r.body_hits[k] << R"(,"power":)" << rounded(r.body_power[k])
            << R"(,"power_basis":"ray_counted","chief_ray_of":[)";
        std::set<string> seen;
        string names;
        for (const auto& name : chiefs[k]) {
            if (!seen.empty()) out << ',';
            out << quote(name);
            if (!seen.insert(name).second) continue;
            // The complete driver's diagnostic uses repr() for source names.
            supported(name.find_first_of("'\\\n\t\r")==string::npos);
            names+=(names.empty() ? "'" : ", '")+name+"'";
        }
        out << "]}";
        if (r.body_power[k]>=5e-4*total || !names.empty()) {
            string msg=std::to_string(r.body_hits[k])+" rays ("+rounded(100*r.body_power[k]/total,1)
                      +"% of the launched power) are stopped by "+blocker(k)+".";
            if (!ports.empty()) msg+=" This ray-counted share ignores interference. For fringe power at '"+ports+
                "', read wave.port_power. Measure the blocked beam with a forward-facing monitor set to direction: forward before the obstruction.";
            msg+=support_advice(scene,seg,k,fixes);
            if (!names.empty()) msg+=" This includes the chief ray of "+names+".";
            diagnostics.push_back(msg);
        }
    }
    out << ']';
    if (!blocking) clearance_advice(scene,seg,diagnostics);
    band_report(out,scene,records,diagnostics,workers);
    out << R"(,"parts_list":)" << bill_json(scene,records) << R"(,"diagnostics":[)";
    if (r.total_internal_reflections)
        diagnostics.push_back(std::to_string(r.total_internal_reflections)+" total internal reflections occurred.");
    if (r.stopped_at_bounce_limit)
        diagnostics.push_back(std::to_string(r.stopped_at_bounce_limit)+" rays were still bouncing at the bounce limit.");
    for (size_t i=0; i<diagnostics.size(); ++i) out << (i?",":"") << quote(diagnostics[i]);
    return out.str()+"]}";
}
}

namespace optomech {
namespace {
using namespace optimization;

// Writable parameters are in decimal millimetres. Work on exactly the
// six-place grid of the scene writer, including each trial and verification.
double grid(double v) {
    return reported_value(rounded(v));
}

struct Translation {
    string name, axis;
    const Value* token;
    double initial, low, high;
    std::vector<std::pair<size_t,double>> origins;
    size_t variable;
    double factor;
    double displacement(double x) const {
        return x==1 ? high : std::clamp(low+(high-low)*x,low,high);
    }
    double position(double x) const { return grid(initial+factor*displacement(x)); }
};

struct Measure {
    string name;
    bool coverage=false, minimum=false, mean=false, uniform=false, chief=false;
    double bound=0, required=1;
    std::vector<size_t> selected;

    Measure(const Value& v, const Scene& scene, bool objective) {
        const auto& sensor=scene.elements.back().name;
        v.keys({"at","measure","aggregation","group_by","weighting","source","sources","name","min","max",
                "min_coverage","require_chief"});
        auto grouping=v.str("group_by","field"), weighting=v.str("weighting","power");
        supported(v.str("at")==sensor && (grouping=="source" || grouping=="field") &&
                  (weighting=="power" || weighting=="uniform"));
        uniform=weighting=="uniform";
        auto kind=v.str("measure");
        coverage=kind=="coverage";
        supported(kind=="rms_radius_mm" || (coverage && !objective));
        if (objective) {
            supported(!v.has("name") && !v.has("min") && !v.has("max"));
            auto aggregation=v.str("aggregation","max");
            mean=aggregation=="mean";
            supported(mean || aggregation=="max");
        } else {
            supported(!v.has("aggregation") && v.has("min")!=v.has("max"));
            name=v.str("name",kind+" at "+sensor);
            minimum=v.has("min");
            bound=v.get(minimum?"min":"max").number();
            supported(bound>=0 && (!coverage || bound<=1));
        }
        supported(!coverage || !(v.has("min_coverage") || v.has("require_chief")));
        required=v.num("min_coverage",1.);
        chief=v.has("require_chief") && v.get("require_chief").boolean();
        supported(required>=0 && required<=1 && !(v.has("source") && v.has("sources")));
        std::vector<string> names;
        if (v.has("source")) names.push_back(v.str("source"));
        if (v.has("sources")) {
            for (const auto& s : v.get("sources").list()) names.push_back(s.text());
            supported(!names.empty());
        }
        for (size_t i=0; i<scene.sources.size(); ++i)
            if (names.empty() || std::find(names.begin(),names.end(),scene.sources[i].name)!=names.end())
                selected.push_back(i);
        supported(!selected.empty() && (names.empty() || selected.size()==names.size()));
    }

    double margin(double x) const {return minimum ? x-bound : bound-x;}
};

struct Variable {
    std::vector<size_t> elements;
    string axis;
    double lo=0,hi=0;
};

struct Target {
    string at,measure,source,reference;
    Point wanted;
    double tolerance;
};

struct Plan {
    std::vector<Variable> variables;
    std::vector<Target> targets;
    std::vector<Measure> rules;
    bool avoid;
    Plan(const Value& root,const Scene& scene) {
        const auto& plan=root.get("optimize");
        const bool scalar=plan.has("objective");
        if (scalar) plan.keys({"variables","objective","constraints","avoid_collisions"});
        else plan.keys({"variables","targets","avoid_collisions"});
        avoid=plan.has("avoid_collisions") && plan.get("avoid_collisions").boolean();
        const auto& vars=plan.get("variables").list();
        supported(!vars.empty() && vars.size()<=32);
        const auto& elements=root.get("elements").list();
        std::set<std::pair<string,string>> seen;
        for (const auto& item:vars) {
            item.keys({"of","vary","min","max","range"});
            auto& variable=variables.emplace_back();
            variable.axis=item.get("vary").text();
            const auto& axis=variable.axis;
            const auto coord=string("xyz").find(axis);
            const bool xyz=axis.size()==1 && coord<3,along=axis=="along_axis";
            const auto& of=item.get("of");
            const size_t names=of.is_list()?of.list().size():1;
            supported(names && (xyz || (names==1 && (along || axis=="yaw_deg" || axis=="pitch_deg"))));
            for (size_t n=0;n<names;++n) {
                const auto name=(of.is_list()?of.list()[n]:of).text();
                auto it=std::find_if(scene.elements.begin(),scene.elements.end(),[&](const auto& e){return e.name==name;});
                supported(it!=scene.elements.end() && seen.emplace(name,axis).second);
                variable.elements.push_back(it-scene.elements.begin());
                const auto& spec=elements.at(variable.elements.back());
                if (!xyz && !along) supported(!spec.has("axis") && spec.has(axis));
                if (item.has("range")) {
                    supported(!item.has("min") && !item.has("max"));
                    variable.hi=item.get("range").number(true);
                    variable.lo=-variable.hi;
                } else {
                    supported(names==1 && !along);
                    const double start=xyz?it->position[coord]:spec.get(axis).number();
                    variable.lo=item.get("min").number()-start;
                    variable.hi=item.get("max").number()-start;
                }
                supported(variable.lo<=0 && variable.hi>=0 && variable.hi>variable.lo && variable.hi-variable.lo<1e9);
            }
        }
        if (scalar) {
            supported(!scene.elements.empty() && scene.elements.back().type=="detector");
            rules.emplace_back(plan.get("objective"),scene,true);
            if (plan.has("constraints"))
                for (const auto& c:plan.get("constraints").list()) rules.emplace_back(c,scene,false);
            return;
        }
        for (const auto& t:plan.get("targets").list()) {
            t.keys({"at","measure","target","tolerance","reference","source"});
            auto& goal=targets.emplace_back();
            goal.at=t.get("at").text();
            auto e=std::find_if(scene.elements.begin(),scene.elements.end(),[&](const Element& el){return el.name==goal.at;});
            supported(e!=scene.elements.end() && (e->type=="detector" || e->type=="monitor"));
            goal.measure=t.get("measure").text();
            const auto& key=goal.measure;
            const bool two=key=="centroid_mm" || key=="tilt_mrad",wavefront=key=="wavefront_rms_waves";
            const bool fraction=key=="coupling" || key=="visibility";
            supported(two || wavefront || fraction || key=="power" || key=="port_power" ||
                      key=="rms_radius_mm" || key=="divergence_rms_mrad");
            if (fraction || key=="port_power") supported(scene.wave);
            if (key=="coupling") supported(!e->mode_radii.empty());
            if (key=="power" || key=="port_power") supported(t.has("target"));
            if (t.has("target")) {
                const auto& a=t.get("target");
                if (a.is_list()) for (const auto& x:a.list()) goal.wanted.push_back(x.number());
                else goal.wanted.push_back(a.number());
            } else goal.wanted.assign(two?2:1,fraction?1.:0.);
            supported(goal.wanted.size()==(two?2:1) && (two || goal.wanted[0]>=0) && (!fraction || goal.wanted[0]<=1));
            goal.tolerance=t.num("tolerance",key=="centroid_mm" || key=="rms_radius_mm" || key=="port_power" ? 1e-3:1e-2);
            supported(goal.tolerance>0 && t.has("reference")==wavefront);
            if (wavefront) {
                goal.reference=t.get("reference").text();
                supported(goal.reference=="focus" || goal.reference=="plane");
            }
            if (t.has("source")) {
                goal.source=t.get("source").text();
                supported(std::any_of(scene.sources.begin(),scene.sources.end(),[&](const Source& s){return s.name==goal.source;}));
            }
        }
        supported(!targets.empty());
    }
};

struct Group {
    double coverage;
    bool chief;
    std::optional<double> radius[2];
};

struct Score {
    Rank rank;
    Point values;
    std::vector<size_t> limiting;
    std::optional<string> diagnostic;
    std::optional<double> objective;

    void measure(const std::vector<Measure>& rules, const std::vector<Group>& groups) {
        double largest=0;
        size_t missing=0;
        Point violations;
        for (const auto& rule : rules) {
            Point rows;
            size_t best=0;
            for (size_t i : rule.selected) {
                const auto& g=groups[i];
                if (!rule.coverage && (g.coverage<rule.required || (rule.chief && !g.chief) || !g.radius[rule.uniform]))
                    break;
                const double value=rule.coverage ? g.coverage : *g.radius[rule.uniform];
                if (!rows.empty() && (rule.minimum ? value<rows[best] : value>rows[best])) best=rows.size();
                rows.push_back(value);
            }
            if (rows.size()!=rule.selected.size()) {++missing; continue;}
            const double value=rule.mean ? sum(0,rows.size(),[&](size_t i){return rows[i];})/rows.size() : rows[best];
            if (&rule==&rules.front()) objective=value;
            else {
                const double excess=std::max(0.,-rule.margin(value))/std::max(1.,rule.bound);
                largest=std::max(largest,excess);
                violations.push_back(excess);
            }
            values.push_back(value);
            limiting.push_back(rule.selected[best]);
        }
        if (missing) rank={2,double(missing),largest};
        else if (largest) {
            double total=0;
            for (double v : violations) total+=v;
            rank={1,largest,total,values.front()};
        } else rank={0,values.front()};
    }
};

// A rotation made of Givens factors keeps multidimensional placement polls
// deterministic without a dependency on a particular QR or random library.
Point placement_basis(size_t n, size_t iteration) {
    Point q(n*n);
    for (size_t i=0; i<n; ++i) q[i*n+i]=1;
    for (size_t i=1; i<n; ++i) {
        const double a=(iteration+i)*2.399963229728653;
        const double c=std::cos(a), s=std::sin(a);
        for (size_t j=0; j<n; ++j) {
            const double x=q[j], y=q[i*n+j];
            q[j]=c*x-s*y; q[i*n+j]=s*x+c*y;
        }
    }
    return q;
}

// libyaml indexes Unicode characters, whereas std::string stores UTF-8 bytes.
// Check each scalar before replacing it. All comments and whitespace survive.
void write_positions(string& text, const std::vector<Translation>& moves, const Point& positions) {
    std::map<size_t,size_t> edits;
    for (size_t i=0; i<moves.size(); ++i)
        if (positions[i]!=moves[i].initial) edits.emplace(moves[i].token->index,i);
    size_t byte=text.compare(0,3,"\xef\xbb\xbf")==0 ? 3 : 0, character=0;
    string output;
    size_t from=0;
    for (const auto& [index,i] : edits) {
        while (character<index && byte<text.size()) {
            do { ++byte; } while (byte<text.size() && (text[byte]&0xc0)==0x80);
            ++character;
        }
        const auto& before=moves[i].token->scalar;
        supported(byte>=from && text.compare(byte,before.size(),before)==0);
        auto after=rounded(positions[i]);
        after.erase(after.find_last_not_of('0')+1);
        if (after.back()=='.') after.pop_back();
        output.append(text,from,byte-from);
        output+=after=="-0" ? "0" : after;
        from=byte+before.size();
    }
    output.append(text,from);
    text.swap(output);
}


// Keep the ray identity beside each geometric residual. The two derivative
// trials can illuminate different parts of a finite aperture.
struct Observations {
    using Key=std::tuple<size_t,physics::I,int>;
    std::vector<Key> keys;
    Point x,y,w,d,opl,nm;
    std::vector<const Hit*> hits;

    void add(const Hit& h) {
        keys.emplace_back(h.id,h.optical_path,h.copy);
        x.push_back(h.x); y.push_back(h.y); w.push_back(h.power);
        d.insert(d.end(),h.dir.begin(),h.dir.end());
        opl.push_back(h.opl); nm.push_back(h.wavelength_nm);
        hits.push_back(&h);
    }

    Residual geometry(const Target& goal) const {
        const auto n=x.size();
        auto spot=measure_spot(n,x.data(),y.data(),d.data(),w.data(),opl.data());
        Residual b;
        if (!(spot.power>1e-300)) return b;
        b.power=spot.power;
        const auto& measure=goal.measure;
        if (measure=="power") b.values={spot.power};
        else if (measure=="tilt_mrad") b.values={spot.tilt_x,spot.tilt_y};
        else if (measure=="centroid_mm") b.values={spot.x,spot.y};
        else if (measure=="rms_radius_mm") {
            b.values={spot.rms};
            if (goal.wanted[0]==0) for (size_t i=0;i<n;++i) {
                const double weight=std::sqrt(w[i]/spot.power);
                b.errors.push_back(weight*(x[i]-spot.x)/goal.tolerance);
                b.errors.push_back(weight*(y[i]-spot.y)/goal.tolerance);
            }
        } else if (measure=="wavefront_rms_waves") {
            for (size_t i=1;i<n;++i)
                supported(nm[i]==nm[0] && std::get<1>(keys[i])==std::get<1>(keys[0]) &&
                          d[3*i+2]*d[2]>0 && hits[i]->source==hits[0]->source);
            RayReport fit{spot,{}};
            Point z;
            fit_wavefront(fit,n,x.data(),y.data(),d.data(),w.data(),opl.data(),nm[0],goal.reference=="plane",&z);
            supported(fit.waves.has_value());
            b.values={*fit.waves};
            if (goal.wanted[0]==0)
                for (size_t i=0;i<n;++i) b.errors.push_back(std::sqrt(w[i]/spot.power)*z[i]/goal.tolerance);
        } else supported(false);
        b.quadratic=!b.errors.empty();
        if (!b.quadratic) for (size_t i=0;i<b.values.size();++i)
            b.errors.push_back((b.values[i]-goal.wanted[i])/goal.tolerance);
        return b;
    }
};

// Trace five independent probes instead of differentiating every Gaussian
// sample for a paraxial coupling objective. Their frame and displacement
// convention is shared with field::differentials.
Residual fiber_target(const Target& goal,const Scene& scene,const Observations& samples,
                      const om::transport::Params& params) {
    const auto& source=scene.sources.front();
    supported(scene.sources.size()==1 && source.type=="gaussian" && !scene.polarized);
    const auto detector=std::find_if(scene.elements.begin(),scene.elements.end(),
                                  [&](const auto& e){return e.name==goal.at;});
    supported(detector!=scene.elements.end());
    const auto path=samples.hits.front()->optical_path;
    for (auto* h:samples.hits) supported(h->optical_path==path);
    std::vector<om::transport::Ray> launch(5,scene.rays.front());
    for (int i=0;i<5;++i) {
        auto& r=launch[i];
        field::launch_rays(source,&r,i,1);
        r.id=i; r.power=source.power;
    }
    const auto probes=om::transport::trace(launch,scene.packed,params);
    std::array<const Hit*,5> rays{};
    for (const auto& hit:probes.hits)
        if (hit.detector==goal.at && hit.optical_path==path) rays.at(hit.id)=&hit;
    for (auto* r:rays) supported(r!=nullptr);
    std::array<double,16> j;
    const auto& c=*rays[0];
    for (size_t i=0;i<4;++i) {
        const auto& h=*rays[i+1];
        const double eps=i<2 ? field::eps_position:field::eps_direction;
        j[i]=(h.x-c.x)/eps;
        j[4+i]=(h.y-c.y)/eps;
        for (size_t k=0;k<2;++k) j[(2+k)*4+i]=(h.dir[k]-c.dir[k])/eps;
    }
    auto mode=chief_projection(source,*detector,samples.hits,c,j,true);
    supported(mode.fit.rms<=.25 && !(mode.passed<.99 && mode.eta<.99));
    const double fraction=mode.fit.share*mode.passed,eta=mode.eta*fraction;
    Residual b;
    b.power=sum(0,samples.w.size(),[&](auto i){return samples.w[i];});
    b.values={eta};
    if (goal.wanted[0]==1) {
        b.quadratic=true;
        const auto& a=mode.amplitudes;
        const auto phase=std::conj(a[0])/std::max(std::abs(a[0]),1e-300);
        for (size_t i=1;i<a.size();++i) {
            const auto value=a[i]*phase*std::sqrt(fraction);
            b.errors.push_back(value.real());
            b.errors.push_back(value.imag());
        }
        b.errors.push_back(std::sqrt(std::max(0.,1-eta-Residual::dot(b.errors,b.errors))));
        const double loss=Residual::dot(b.errors,b.errors);
        if (loss>0) {
            const double logloss=loss<.5 ? -std::log1p(-loss) : -std::log(std::max(eta,1e-300));
            const double limit=-std::log(std::max(1-goal.tolerance,1e-300));
            for (double& v:b.errors) v*=std::sqrt(logloss/(loss*limit));
        }
    } else b.errors={(eta-goal.wanted[0])/goal.tolerance};
    return b;
}

Residual port_target(const Target& goal,const Scene& scene,const field::Groups& groups,const Observations& samples,
                     size_t workers) {
    const auto& source=scene.sources.front();
    supported(scene.sources.size()==1 && source.wave);
    const auto it=groups.find({source.name,goal.at});
    supported(it!=groups.end());
    const auto beam=field::attach(source.launch,source,it->second);
    supported(!beam.rows.empty() && !beam.missing);
    const auto port=field::integrate(source.launch,source,beam,workers);
    Residual b;
    b.power=sum(0,samples.w.size(),[&](auto i){return samples.w[i];});
    b.values={port.power};
    if (goal.wanted[0]==0) {
        b.quadratic=true;
        b.errors={0};
        for (auto v:port.dark) b.errors.push_back(v/std::sqrt(goal.tolerance));
    } else b.errors={(port.power-goal.wanted[0])/goal.tolerance};
    return b;
}

struct AlignmentTrial:Trial {
    std::vector<Observations> columns;
    om::transport::Result result;
};

Point differences(const Plan& plan,const AlignmentTrial& base,const AlignmentTrial& probe) {
    Point delta;
    for (size_t i=0;i<plan.targets.size();++i) {
        const auto& t=plan.targets[i];
        const auto& a=base.columns[i];
        const auto& b=probe.columns[i];
        const auto& r=base.blocks[i];
        const auto offset=delta.size();
        delta.resize(offset+r.errors.size());
        if (probe.blocks[i].errors.empty()) continue;
        if (a.keys==b.keys || t.measure=="power" || t.measure=="port_power" || t.measure=="coupling") {
            supported(probe.blocks[i].errors.size()==r.errors.size());
            for (size_t j=0;j<r.errors.size();++j) delta[offset+j]=probe.blocks[i].errors[j]-r.errors[j];
            continue;
        }
        // Refit both wavefronts on the intersection and restore the base
        // row order, leaving the missing rays with zero derivative.
        std::map<Observations::Key,const Hit*> overlap;
        for (size_t j=0;j<b.keys.size();++j) overlap.emplace(b.keys[j],b.hits[j]);
        Observations ref,other;
        std::vector<size_t> index;
        for (size_t j=0;j<a.keys.size();++j) {
            auto found=overlap.find(a.keys[j]);
            if (found==overlap.end()) continue;
            index.push_back(j);
            ref.add(*a.hits[j]);
            other.add(*found->second);
        }
        if (index.empty()) continue;
        auto left=ref.geometry(t),right=other.geometry(t);
        if (left.errors.empty() || right.errors.empty()) continue;
        auto width=r.quadratic ? left.errors.size()/index.size() : 1;
        for (size_t j=0;j<left.errors.size();++j) {
            auto k=r.quadratic ? index[j/width]*width+j%width : j;
            delta.at(offset+k)=right.errors[j]-left.errors[j];
        }
    }
    return delta;
}

// A prepared search owns its working copy of the YAML numbers. Every
// trial is an absolute perturbation from the original frame. Rebuild
// mounts for real poses, never translate an existing blocker by hand.
struct TargetBench {
    const Plan& plan;
    Records& records;
    size_t workers;
    Value root;
    std::vector<Translation> moves;
    std::vector<Value*> tokens;
    std::vector<size_t> first;
    Alignment<AlignmentTrial> fit;
    Scene& nominal;
    bool fixed;
    size_t traces=0,rays=0;
    bool wave=false,coupling=false;
    int rejected=0;

    TargetBench(const Plan& goals,const Value& initial,Scene& scene,Records& catalog,size_t threads,bool installed)
        :plan(goals),records(catalog),workers(threads),root(initial),nominal(scene),fixed(installed) {
        supported(!scene.ghost_order && !initial.has("coupling") && !scene.polarized && scene.rays_launched<=200000);
        root.fields.erase("optimize");
        for (const auto& t:plan.targets) {
            wave|=t.measure=="port_power";
            coupling|=t.measure=="coupling";
            supported(t.measure!="visibility" && t.measure!="divergence_rms_mrad");
        }
        supported(!(coupling && wave));
        auto& writable=root.fields.at("elements").items;
        const auto& elements=initial.get("elements").list();
        for (const auto& v:plan.variables) {
            const auto j=fit.x.size();
            fit.x.push_back(0); fit.scale.push_back((v.hi-v.lo)/2);
            fit.lo.push_back(v.lo); fit.hi.push_back(v.hi);
            first.push_back(moves.size());
            for (auto index:v.elements) {
                const auto& e=scene.elements.at(index);
                const auto& spec=elements.at(index);
                auto& edit=writable.at(index);
                supported(!installed || (e.mount.is_null() && scene.cages.is_null()));
                auto add=[&](const Value& token,Value& change,double factor) {
                    if (!factor) return;
                    for (const auto& m:moves) supported(m.token!=&token);
                    moves.push_back({e.name,v.axis,&token,token.number(),v.lo,v.hi,{},j,factor});
                    tokens.push_back(&change);
                };
                if (v.axis=="yaw_deg" || v.axis=="pitch_deg") add(spec.get(v.axis),edit.fields.at(v.axis),1.);
                else for (size_t k=0;k<3;++k)
                    add(spec.get("position").list().at(k),edit.fields.at("position").items.at(k),
                        v.axis=="along_axis" ? e.axis[k] : double(k==string("xyz").find(v.axis)));
            }
        }
        // The complete driver narrows travel when an optic can reach
        // a detector plane. Only search the original bounds when every
        // combination of translations stays clear, including roundoff.
        for (const auto& d:scene.elements) {
            if (std::none_of(plan.targets.begin(),plan.targets.end(),
                    [&](const auto& t){return d.name==t.at;})) continue;
            for (const auto& e:scene.elements) {
                if (e.type=="detector" || e.type=="monitor") continue;
                double gap=0,motion=0;
                for (size_t k=0;k<3;++k) gap+=(d.position[k]-e.position[k])*d.axis[k];
                if (gap<=0) continue;
                for (const auto& v:plan.variables) for (auto index:v.elements) {
                    const auto& owner=scene.elements.at(index);
                    if (&owner!=&e && &owner!=&d) continue;
                    if (v.axis=="yaw_deg" || v.axis=="pitch_deg") {
                        supported(&owner!=&d);
                        continue;
                    }
                    double rate=0;
                    for (size_t k=0;k<3;++k)
                        rate+=d.axis[k]*(v.axis=="along_axis" ? owner.axis[k]:double(k==string("xyz").find(v.axis)));
                    motion+=std::abs(rate)*std::max(-v.lo,v.hi);
                }
                if (motion>1e-12) supported(gap>motion+e.diameter+e.thickness+e.cube_side+.10001);
            }
        }
    }
    Point place(const Point& shift,bool rounded_pose) {
        Point values;
        for (size_t i=0;i<moves.size();++i) {
            const auto& m=moves[i];
            double value=m.initial+m.factor*shift[m.variable];
            if (rounded_pose) value=grid(value);
            values.push_back(value);
            auto s=stream();
            s << std::setprecision(17) << value;
            tokens[i]->scalar=s.str();
        }
        return values;
    }
    bool collides(const Scene& scene) {
        mech::BenchBodies bench(scene,records);
        return !mech::primitive_collisions(bench.bodies,bench.slab).empty();
    }
    Scene candidate(LaunchMode mode) {
        auto scene=build_scene(root,records,mode);
        // Installed poses may only move unmounted optics. Check the
        // complete packed hardware as well as the bolt registration.
        if (fixed) {
            const auto& base=nominal.packed.bf;
            const auto& trial=scene.packed.bf;
            // An open bore has a NaN endpoint in both packs.
            supported(std::equal(base.begin(),base.end(),trial.begin(),trial.end(),[](double a,double b) {
                return a==b || (std::isnan(a) && std::isnan(b));
            }) && scene.assemblies.size()==nominal.assemblies.size());
            for (size_t i=0;i<scene.assemblies.size();++i) {
                const auto& a=scene.assemblies[i];
                const auto& b=nominal.assemblies[i];
                supported(a.name==b.name && a.post==b.post && a.bolt==b.bolt && a.base_deg==b.base_deg);
            }
        }
        return scene;
    }
    AlignmentTrial evaluate(const Point& shift,bool check,bool verify=false) {
        if (check && plan.avoid && !verify) {
            place(shift,true);
            if (collides(candidate(LaunchMode::Inventory))) {++rejected;return {};}
        }
        place(shift,verify);
        // Position-only designs retain the launch pupil unless moving a
        // face changes the source sampling decision. Interference may add
        // polarized copies, so that route owns its own launch.
        bool reuse=!wave;
        auto scene=candidate(reuse ? LaunchMode::Inventory:LaunchMode::Full);
        if (reuse) for (const auto& s:nominal.sources) {
            if (s.wave && field::first_optic(s,nominal.packed)!=field::first_optic(s,scene.packed)) {
                reuse=false;
                scene=candidate(LaunchMode::Full);
                break;
            }
        }
        if (check && plan.avoid && collides(scene)) {++rejected;return {};}
        auto exchange=[&] {
            if (reuse) {
                scene.sources.swap(nominal.sources);
                scene.rays.swap(nominal.rays);
            }
        };
        exchange();
        om::transport::Params params;
        params.workers=workers;
        params.min_child_power=scene.min_child_power;
        params.wave_history=wave;
        AlignmentTrial trial;
        auto& result=trial.result;
        result=wave ? trace_bench(scene,params) : om::transport::trace(scene.rays,scene.packed,params);
        supported(!result.ray_limit && !result.stopped_at_bounce_limit);
        auto groups=wave ? field::differentials(scene,result,workers) : field::Groups{};
        if (!verify) ++traces;
        rays+=scene.rays_launched*(wave ? (scene.polarized ? 15:5):1);
        if (verify && !coupling && std::any_of(scene.elements.begin(),scene.elements.end(),
                [](const auto& e){return !e.mode_radii.empty();}))
            for (const auto& s:scene.sources) if (s.type=="gaussian") rays+=5;
        for (const auto& goal:plan.targets) {
            auto& a=trial.columns.emplace_back();
            for (const auto& h:result.hits)
                if (h.detector==goal.at && (goal.source.empty() || goal.source==h.source)) a.add(h);
            auto& b=trial.blocks.emplace_back();
            if (a.hits.empty()) continue;
            if (goal.measure=="port_power") b=port_target(goal,scene,groups,a,workers);
            else if (goal.measure=="coupling") {
                b=fiber_target(goal,scene,a,params);
                rays+=5;
            } else b=a.geometry(goal);
        }
        exchange();
        if (check) for (const auto& block:trial.blocks) if (block.errors.empty()) return {};
        return trial;
    }
    void solve(int maximum) {
        auto probe=[&](const auto& base,const auto& point) {
            auto other=evaluate(point,false);
            rejected=0;
            return differences(plan,base,other);
        };
        fit.solve(maximum,[&](const auto& x,bool check){return evaluate(x,check);},probe,[&]{return rejected;});
    }
};

string optimize_targets(const Value& root,Records& records,size_t workers,const string& mode,int maximum,
                        string* solved,bool installed) {
    supported(mode!="cad" && maximum>0);
    auto copy=root;
    auto scene=inline_scene(copy,records,0,true);
    Plan plan(root,scene);
    TargetBench bench(plan,root,scene,records,workers,installed);
    bench.solve(maximum);
    auto& fit=bench.fit;
    auto final=bench.evaluate(fit.x,true,true);
    supported(!final.blocks.empty());
    auto values=bench.place(fit.x,true);
    // Verify the rounded, reloaded scene, including blockers and diagnostics.
    const auto checked=parse_yaml(inline_report(bench.root,records,workers,mode=="primitives"));
    auto out=stream();
    const auto& history=fit.history;
    const bool success=fit.status=="converged";
    std::vector<string> diagnostics;
    if (fit.status=="iteration_limit")
        diagnostics.push_back("The search stopped at its limit of "+std::to_string(maximum)+
             " iterations while still improving; run it again on the solved scene or raise the limit.");
    else if (fit.status=="no_slope")
        diagnostics.push_back("A target outside tolerance does not respond to the available adjustments.");
    else if (fit.status=="collision_limit")
        diagnostics.push_back("All trial placements overlapped another body.");
    else supported(success);
    out << std::setprecision(17) << R"({"scene":)" << quote(scene.name)
        << R"(,"converged":)" << success << R"(,"status":)" << quote(fit.status)
        << R"(,"iterations":)" << history.size()-1 << R"(,"traces":)" << bench.traces
        << R"(,"rays_traced":)" << bench.rays << R"(,"collision_mode":)" << quote(mode)
        << R"(,"merit":{"start":)" << rounded(history.front()) << R"(,"end":)" << rounded(final.merit())
        << R"(,"history":[)";
    for (size_t i=0;i<history.size();++i) out << (i?",":"") << rounded(history[i]);
    out << R"txt(],"meaning":"root sum of squares of the target errors, each in units of its tolerance (a coupling or a visibility wanted at 1 adds ln(measure) / ln(1 - tolerance) to the sum of squares, a dark port its power / tolerance)"})txt"
        << R"(,"variables":[)";
    auto describe=[&](size_t i) {
        const auto& v=plan.variables[i];
        out << (i?",":"") << R"({"of":[)";
        for (size_t k=0;k<v.elements.size();++k)
            out << (k?",":"") << quote(scene.elements[v.elements[k]].name);
        out << R"(],"vary":)" << quote(v.axis)
            << R"(,"unit":)" << quote(v.axis=="yaw_deg" || v.axis=="pitch_deg" ? "deg":"mm");
    };
    for (size_t i=0;i<fit.x.size();++i) {
        const auto& v=plan.variables[i];
        describe(i);
        const bool limit=fit.x[i]<=v.lo+1e-6 || fit.x[i]>=v.hi-1e-6;
        out << R"(,"change":)" << rounded(fit.x[i]) << R"(,"allowed":[)" << rounded(v.lo) << ',' << rounded(v.hi)
            << R"(],"at_limit":)" << limit;
        if (v.elements.size()==1 && v.axis!="along_axis") {
            const auto j=bench.first[i];
            out << R"(,"start":)" << bench.moves[j].initial << R"(,"value":)" << values[j];
        }
        if (limit) diagnostics.push_back(scene.elements[v.elements[0]].name+"."+v.axis+" stopped at its limit.");
        out << '}';
    }
    auto show=[](const Point& numbers) {
        if (numbers.size()==1) return rounded(numbers[0],9);
        return "["+rounded(numbers[0],9)+","+rounded(numbers[1],9)+"]";
    };
    out << R"(],"targets":[)";
    bool all=true;
    for (size_t i=0;i<plan.targets.size();++i) {
        const auto& t=plan.targets[i];
        const auto& start=fit.initial.blocks[i];
        const auto& end=final.blocks[i];
        bool met=true;
        for (size_t k=0;k<t.wanted.size();++k) met&=std::abs(end.values.at(k)-t.wanted[k])<=t.tolerance;
        all&=met;
        out << (i?",":"") << R"({"at":)" << quote(t.at) << R"(,"measure":)" << quote(t.measure)
            << R"(,"target":)" << show(t.wanted) << R"(,"tolerance":)" << t.tolerance
            << R"(,"start":)" << show(start.values) << R"(,"value":)" << show(end.values) << R"(,"met":)" << met;
        if (!t.source.empty()) out << R"(,"source":)" << quote(t.source);
        if (!t.reference.empty()) out << R"(,"reference":)" << quote(t.reference);
        if (t.measure=="coupling") out << R"(,"model":"paraxial")";
        out << '}';
        if (!met) diagnostics.push_back("Target "+t.measure+" at '"+t.at+"' is outside its tolerance.");
        if (t.measure!="power" && end.power<.99*start.power) {
            auto msg=stream();
            msg << std::setprecision(4) << "The power on '" << t.at << "' fell from " << start.power << " to "
                << end.power << " (" << std::fixed << std::setprecision(1) << (100*(end.power/start.power-1))
                << "%): light is being cut on the way (scene_diagnostics says where). A 'power' target at '"
                << t.at << "' would hold it.";
            if (std::find(diagnostics.begin(),diagnostics.end(),msg.str())==diagnostics.end()) diagnostics.push_back(msg.str());
        }
    }
    out << R"(],"all_targets_met":)" << all
        << R"(,"sensitivity":{"meaning":"for each variable at the solution, with the others held: 'slopes_per_unit' is the change of each measure per mm or degree (spreads at a zero target have none: they grow both ways), 'holds_targets' is how far it may move [down, up] before a target leaves its tolerance, and 'limited_by' names that target. null where a target is not met at all; a linear estimate.","variables":[)";
    out << std::setprecision(9);
    for (size_t j=0;j<fit.x.size();++j) {
        describe(j);
        out << R"(,"slopes_per_unit":{)";
        double high=std::numeric_limits<double>::infinity(),low=-high;
        string left="null",right="null";
        auto column=fit.jacobian[j];
        for (double& v:column) v/=fit.scale[j];
        bool comma=false;
        size_t offset=0;
        std::set<string> labels;
        for (size_t i=0;i<plan.targets.size();++i) {
            const auto& t=plan.targets[i];
            const auto& b=fit.current.blocks[i];
            const auto& r=b.errors;
            const auto* g=column.data()+offset;
            const auto label=quote(t.measure+" at '"+t.at+"'"+(t.source.empty()?"":" ("+t.source+")"));
            if (!b.quadratic) {
                supported(labels.insert(label).second);
                out << (comma?",":"") << label << ':';
                if (r.size()==1) out << g[0]*t.tolerance;
                else out << '[' << g[0]*t.tolerance << ',' << g[1]*t.tolerance << ']';
                comma=true;
            }
            auto [lo,hi]=holds_target(r.data(),g,r.size(),b.quadratic);
            if (std::isnan(lo)) {low=high=lo;}
            if (lo>low) {low=lo;left=label;}
            if (hi<high) {high=hi;right=label;}
            offset+=r.size();
        }
        if (std::isnan(low)) out << R"(},"holds_targets":null,"limited_by":null})";
        else {
            out << R"(},"holds_targets":[)";
            if (std::isfinite(low)) out << low; else out << "null";
            out << ',';
            if (std::isfinite(high)) out << high; else out << "null";
            out << R"(],"limited_by":[)" << left << ',' << right << "]}";
        }
    }
    out << R"(]},"diagnostics":[)";
    for (size_t i=0;i<diagnostics.size();++i) out << (i?",":"") << quote(diagnostics[i]);
    out << R"(],"scene_diagnostics":[)";
    const auto& notes=checked.get("diagnostics").list();
    for (size_t i=0;i<notes.size();++i) out << (i?",":"") << quote(notes[i].text());
    if (solved) write_positions(*solved,bench.moves,values);
    return out.str()+"]}";
}
}

void validate_plan(const Value& root,const Scene& scene) {
    if (root.has("optimize")) (void)Plan(root,scene);
}

// The inline path has one detector, no hardware or polarization and no
// branching. Every source has one field. Express each translation as the
// original centre plus fixed vertex offsets, never as cumulative movement.
std::string inline_optimize(Value& root, Records& records, size_t workers, const string& mode, int maximum,
                            string* solved, bool installed) {
    if (root.get("optimize").has("targets"))
        return optimize_targets(root,records,workers,mode,maximum,solved,installed);
    root.keys({"name","sources","elements","optimize"});
    const auto& elements=root.get("elements").list();
    supported(!elements.empty() && maximum>0);
    for (size_t i=0; i+1<elements.size(); ++i) {
        auto type=elements[i].str("type");
        supported(type=="lens" || type=="ideal_lens" || type=="filter" || type=="mirror");
    }
    const auto& detector=elements.back();
    detector.keys({"name","type","position","axis","size","diameter","yaw_deg","pitch_deg"});
    supported(detector.str("type")=="detector");
    auto scene=inline_scene(root,records,0);
    Plan plan(root,scene);
    supported(!plan.rules.empty());
    auto& packed=scene.packed;
    std::vector<Translation> moves;
    Point start;
    double travel=0;
    const auto& variables=plan.variables;
    for (const auto& var:variables) {
        const auto& axis=var.axis;
        const bool along=axis=="along_axis";
        const auto coord=string("xyz").find(axis);
        supported(along || (axis.size()==1 && coord<3));
        const double lo=var.lo, hi=var.hi;
        for (auto index:var.elements) {
            const auto* it=&scene.elements.at(index);
            const auto& name=it->name;
            const auto& spec=elements.at(index);
            supported(!installed || it->mount.is_null());
            const auto& raw=root.get("optimize").get("variables").list()[start.size()];
            if (!raw.has("range")) {
                for (const auto* key:{"min","max"}) {
                    double value=raw.get(key).number();
                    supported(grid(value)==value);
                }
            }
            // Expand one solver variable into all affected YAML coordinates.
            // Overlapping variables need additive rounding in the complete driver.
            for (size_t k=0; k<3; ++k) {
                const double factor=along?it->axis[k]:double(k==coord);
                if (!factor) continue;
                const double initial=it->position[k];
                supported(grid(initial)==initial && std::abs(initial)+std::max(-lo,hi)<=1e9);
                const auto* token=&spec.get("position").list().at(k);
                for (const auto& m : moves) supported(m.token!=token);
                Translation m{name,axis,token,initial,lo,hi,{},start.size(),factor};
                auto add=[&](const string& face,double offset) {
                    const auto f=std::find(packed.names.begin(),packed.names.end(),face);
                    supported(f!=packed.names.end() && std::count(packed.names.begin(),packed.names.end(),face)==1);
                    const size_t j=(f-packed.names.begin())*physics::NF+physics::O+k;
                    supported(packed.sf.at(j)==initial+offset);
                    m.origins.emplace_back(j,offset);
                };
                if (it->type=="lens") {
                    Point thickness;
                    if (spec.has("thicknesses"))
                        for (const auto& v : spec.get("thicknesses").list()) thickness.push_back(v.number());
                    else thickness.push_back(it->thickness);
                    if (spec.has("flip") && spec.get("flip").boolean()) std::reverse(thickness.begin(),thickness.end());
                    const auto vertices=lens_vertices(thickness).second;
                    for (size_t j=0;j<vertices.size();++j) add(name+".s"+std::to_string(j+1),vertices[j]*it->axis[k]);
                    add(name+".edge",0);
                } else add(name,0);
                moves.push_back(std::move(m));
            }
        }
        start.push_back(-lo/(hi-lo));
        travel+=std::max(-lo,hi);
    }
    if (elements.size()>1) require_disjoint(scene,elements,travel);
    const auto count=scene.rays_launched;
    const auto& rules=plan.rules;
    bool need[2]{};
    for (const auto& r : rules) if (!r.coverage) need[r.uniform]=true;
    om::transport::Params params;
    params.workers=workers;
    size_t evaluations=0;
    Point positions;
    auto coordinates=[&](const Point& point) {
        Point values;
        for (const auto& m:moves)
            values.push_back(point==start ? m.initial : m.position(point[m.variable]));
        return values;
    };
    auto evaluate=[&](const Point& point,bool verify=false) {
        ++evaluations;
        positions=coordinates(point);
        for (size_t i=0;i<moves.size();++i) {
            const auto& m=moves[i];
            const double p=positions[i];
            for (auto [index,offset] : m.origins) packed.sf[index]=p+offset;
        }
        auto result=om::transport::trace(scene.rays,packed,params);
        supported(!result.ray_limit && !result.stopped_at_bounce_limit && !result.total_internal_reflections &&
                  !result.blocked);
        Score score;
        if (verify) for (size_t i=0; i<packed.names.size(); ++i) {
            supported(!result.surface_wrong_medium[i] && !result.surface_stopped[i] && !result.surface_from_behind[i]);
            const auto kind=packed.si[i*physics::NI+physics::I_KIND];
            supported(kind==physics::KIND_EDGE ? !result.surface_hits[i] : result.surface_hits[i]>0);
            if (result.surface_clipped[i]) {
                supported(kind==physics::KIND_DETECTOR);
                double power=0;
                for (const auto& s:scene.sources) power+=s.power;
                const auto& e=scene.elements.back();
                score.diagnostic=clipped_message(e.name,opening(detector,e),result.surface_clipped[i],
                                                  result.clipped_power[i],power);
            }
        }
        std::vector<const Hit*> hits(count);
        for (const auto& hit : result.hits) {
            supported(!hits.at(hit.id));
            hits[hit.id]=&hit;
        }
        std::vector<Group> groups;
        for (const auto& src : scene.sources) {
            Point x,y,w;
            x.reserve(src.count); y.reserve(src.count); w.reserve(src.count);
            for (size_t i=0; i<src.count; ++i) {
                const auto* hit=hits.at(src.first_ray+i);
                if (!hit) continue;
                x.push_back(hit->x); y.push_back(hit->y); w.push_back(hit->power);
            }
            Group group{double(x.size())/src.count,bool(hits[src.first_ray]),{}};
            for (int uniform : {0,1}) if (need[uniform] && !x.empty()) {
                if (uniform) std::fill(w.begin(),w.end(),1.);
                auto spot=measure_position(x.size(),x.data(),y.data(),w.data(),true);
                if (std::isfinite(spot.rms) && spot.power>1e-300) group.radius[uniform]=spot.rms;
            }
            groups.push_back(group);
        }
        score.measure(rules,groups);
        return score;
    };
    std::map<Point,Score> cache;
    auto first=evaluate(start);
    cache[coordinates(start)]=first;
    auto probe=[&](const Point& p) {
        auto [it,fresh]=cache.try_emplace(coordinates(p));
        if (fresh) it->second=evaluate(p);
        return std::make_pair(it->second.rank,string{});
    };
    auto measures=[&](const Point& p) {
        const auto& s=cache.at(coordinates(p));
        if (s.rank.front()>=2 || rules.size()<2) return Point{};
        auto values=s.values;
        for (size_t i=1;i<rules.size();++i) values[i]=rules[i].margin(values[i]);
        return values;
    };
    size_t rotations=0;
    auto result=poll(start,first.rank,first.rank.front()<2,maximum,1e-5,probe,
                     [&]{return placement_basis(start.size(),rotations++);},measures,[](const auto&){},rules.size()>1);
    auto final=evaluate(result.x,true);
    supported(final.rank.front()<2);
    auto label=[&](size_t i) {return R"({"source":)"+quote(scene.sources[final.limiting[i]].name)+R"(,"field":null})";};
    auto out=stream();
    out << std::setprecision(17) << R"({"objective":)" << final.values.front() << R"(,"objective_limiting_field":)"
        << label(0) << R"(,"constraints":[)";
    for (size_t i=1;i<rules.size();++i) {
        const auto& r=rules[i];
        const double value=final.values[i], margin=r.margin(value);
        out << (i>1?",":"") << R"({"name":)" << quote(r.name) << R"(,"value":)" << value
            << R"(,"bound":)" << quote(r.minimum?"min":"max") << R"(,"limit":)" << r.bound
            << R"(,"margin":)" << margin << R"(,"met":)" << (margin>=0)
            << R"(,"limiting_field":)" << label(i) << R"(,"reason":null})";
    }
    out << R"(],"feasible":)" << (final.rank.front()==0) << R"(,"geometry_valid":true,"valid":true,"reason":null,"initial_objective":)";
    if (first.objective) out << *first.objective;
    else out << "null";
    out << R"(,"converged":)" << (result.status=="converged") << R"(,"status":)" << quote(result.status)
        << R"(,"iterations":)" << result.iterations << R"(,"evaluations":)" << evaluations
        << R"(,"rays_traced":)" << evaluations*count << R"(,"collision_rejections":0,"scene":)" << quote(scene.name)
        << R"(,"variables":[)";
    for (size_t i=0,j=0;i<variables.size();++i) {
        const auto& m=moves.at(j);
        const double shift=m.axis=="along_axis" ? m.displacement(result.x[i]) : positions[j]-m.initial;
        out << (i?",":"") << R"({"of":[)";
        for (size_t first=j; j<moves.size() && moves[j].variable==i; ++j)
            if (j==first || moves[j].name!=moves[j-1].name)
                out << (j==first?"":",") << quote(moves[j].name);
        out << R"(],"vary":)" << quote(m.axis) << R"(,"shift":)" << shift << '}';
    }
    out << R"(],"scene_diagnostics":[)";
    if (final.diagnostic) out << quote(*final.diagnostic);
    out << R"(],"collisions":)" << (mode=="skipped" ? "null" : "[]");
    if (mode!="cad") out << R"(,"collision_mode":)" << quote(mode);
    if (solved) write_positions(*solved,moves,positions);
    return out.str()+"}";
}
}
