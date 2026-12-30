#include "bench_collision.h"
#include "report_format.h"
#include "fiber_report.h"
// The inline report is a strict subset of the complete report contract.
// Refuse any request for which the full driver owns additional information.
#include "poll.h"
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

static void wavefront_json(std::ostringstream& out, const RayReport& r, bool fit) {
    const auto& s=r.spot;
    if (fit && s.collimated) {
        supported(r.waves.has_value());
        out << R"(,"wavefront_rms_waves":)" << rounded(*r.waves)
            << R"(,"wavefront_reference":)" << (*s.collimated ? R"("plane")" : R"("focus")");
    } else out << R"(,"wavefront_rms_waves":null,"wavefront_reference":null)";
}

static double reported_value(const string& decimal) {
    std::istringstream number(decimal);
    number.imbue(std::locale::classic());
    double value;
    supported(bool(number>>value));
    return value;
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
        supported(h->power>1e-300);
        x.push_back(h->x);
        y.push_back(h->y);
        d.insert(d.end(),h->dir.begin(),h->dir.end());
        w.push_back(h->power);
        opl.push_back(h->opl);
        nm.push_back(h->wavelength_nm);
    }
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
        auto w=waves.find(group.front()->source);
        const bool port=w!=waves.end() && w->second.paths>1 && !w->second.both;
        auto data=branch_report(group,branched,pixel,port);
        data.pop_back();
        return data+light_report(scene,el,group,waves,false,diagnostics)+"}";
    };
    if (scene.sources.size()==1) return single(rows,&notes);
    std::map<string,Rows> groups;
    for (auto h : rows) groups[h->source].push_back(h);
    const bool mixed=groups.size()>1;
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
    if (i && pair(i-1)) return "front";
    if (i+1<p.body_names.size() && pair(i+1)) return "back";
    return {};
}

string blocker_label(const om::transport::Packed& p, size_t i) {
    static const std::map<string,string> labels{{"mount","optic mount"},{"post","post"},
        {"post_holder","post holder"},{"base","base"},{"placeholder","placeholder holder"},
        {"camera","camera body"},{"laser","laser box"},{"stand","laser stand"}};
    const auto& role=p.body_roles[i];
    const auto& part=p.body_parts[i];
    if (role=="obstacle") return "the keep-out obstacle '"+p.body_names[i]+"'";
    if (role=="table") return "the breadboard ("+part+")";
    supported(labels.count(role));
    auto half=piece(p,i);
    return "the "+(half.empty() ? "" : half+" plate of the ")+labels.at(role)+" of '"+p.body_names[i]+"'"+
           (part.empty() ? "" : " ("+part+")");
}

string support_advice(const Scene& scene, const om::transport::Segments& seg, size_t k) {
    const auto& name=scene.packed.body_names[k];
    const auto& role=scene.packed.body_roles[k];
    // Less common low-beam cases can need inventory suggestions.
    supported(role!="base" && role!="post_holder");
    if (role!="post") return {};
    std::vector<double> z;
    for (size_t i=0;i<seg.blocker.size();++i)
        if (seg.blocker[i]==physics::I(k)) z.push_back(seg.end[i][2]);
    supported(!z.empty());
    auto mid=z.begin()+z.size()/2;
    std::nth_element(z.begin(),mid,z.end());
    double h=z.size()%2 ? *mid : (*mid+*std::max_element(z.begin(),mid))/2;
    auto a=std::find_if(scene.assemblies.begin(),scene.assemblies.end(),[&](const auto& row){return row.name==name;});
    supported(a!=scene.assemblies.end() && a->reachable);
    return " They meet it at "+rounded(h,1)+" mm, between its holder's top at "+rounded(a->holder_top,1)
         +" mm and its mount at "+rounded(a->mount_bottom,1)+" mm: move '"+name+"' out of their path.";
}

// The bench was already placed to build opaque blockers. Report those exact
// anchors rather than repeating the placement search at reporting time.
void bench_json(std::ostream& out,const Scene& scene, Records& records,std::vector<string>& notes) {
    supported(scene.support_clear);
    std::set<mech::XY> claimed;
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
            supported(claimed.insert(anchors.second).second);
            out << R"(],"center_mm":)" << xy(anchors.first) << R"(,"bolt_hole_mm":)" << xy(anchors.second) << '}';
        }
        out << '}';
    }
    out << R"(,"assemblies":{)";
    size_t j=0;
    for (const auto& e:scene.elements) if (!e.mount.is_null()) {
        const auto& a=scene.assemblies.at(j++);
        const auto& t=*scene.board;
        supported(a.name==e.name && a.reachable && a.placement_clear);
        auto hole=a.bolt;
        for (int i=0;i<2;++i)
            supported(a.post[i]>=t.corner[i] && a.post[i]<=t.corner[i]+t.size[i]);
        if (!e.mount.has("base")) {
            mech::XY nearest;
            for (int i=0;i<2;++i)
                nearest[i]=t.first[i]+t.pitch*std::clamp(std::round((a.post[i]-t.first[i])/t.pitch),0.,t.count[i]-1.);
            supported(std::hypot(nearest[0]-a.post[0],nearest[1]-a.post[1])<=mech::touch);
            hole=nearest;
        }
        supported(hole && claimed.insert(*hole).second);
        const auto& rec=records.part(e.mount.str("optic_mount",e.part));
        const auto& m=rec.get("mechanical");
        out << (j>1 ? "," : "") << quote(a.name) << ":{";
        for (const auto& [role,pn]:e.mount.fields) out << quote(role) << ':' << quote(pn.text()) << ',';
        out << R"("beam_height_mm":)" << std::setprecision(17) << e.position[2]
            << R"(,"reachable":true,"post_inserted_mm":)" << rounded(a.inserted,3)
            << R"(,"height_range_mm":)" << xy({a.lo,a.hi},2)
            << R"(,"bolt_hole_mm":)" << xy(*hole) << R"(,"post_position_mm":)" << xy(a.post,3)
            << R"(,"tilt_deg":)" << rounded(std::asin(std::min(1.,std::abs(e.axis[2])))*180/3.14159265358979323846,4)
            << R"(,"adjust_range_deg":)" << m.num("adjust_range_deg",0);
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
    out << R"(},"unmounted":[)";
    bool first=true;
    for (const auto& e:scene.elements) if (e.mount.is_null() && e.type!="monitor" && !held.count(e.name)) {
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
        if (e.part.empty()) continue;
        const auto& spec=records.part(e.part).get("optical");
        if (!spec.has("wavelength_range_nm")) continue;
        const auto& band=spec.get("wavelength_range_nm").list();
        supported(band.size()==2);
        auto lo=band[0].number(),hi=band[1].number();
        for (const auto& s:scene.sources) {
            if (s.wavelength_nm>=lo && s.wavelength_nm<=hi) continue;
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
                +R"(,"wavelength_nm":)"+rounded(s.wavelength_nm,9)+R"(,"range_nm":)"+xy({lo,hi})+"}";
            auto msg=stream();
            msg << "'" << e.name << "' (" << e.part;
            if (spec.has("coating")) msg << ", " << spec.str("coating");
            msg << ") is specified for " << lo << '-' << hi << " nm, but the light of source '" << s.name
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
                             std::vector<string>& diagnostics) {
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
        diagnostics.push_back(message);
    }
    out << ']';
}

static Scene inline_scene(Value& root, Records& records, int rays, bool report=false) {
    const auto& elements=root.get("elements").list();
    supported(report || !elements.empty());
    for (const auto& el : elements) {
        supported(report || !el.has("part"));
        const auto* part=el.has("part") ? &records.part(el.str("part")) : nullptr;
        const string type=part ? part->str("kind") : el.str("type");
        supported(report || type=="lens" || type=="detector" || type=="monitor" || type=="mirror" ||
                  type=="filter" || type=="beamsplitter" || type=="block" || type=="ideal_lens");
        if (!report) for (auto key : {"mount","base_deg","trace_substrate"}) supported(!el.has(key));
        const auto& optics=part ? part->get("optical") : el;
        if (!report) for (auto key : {"fiber","mode_field_diameter","cube_side","hole_diameter","aperture",
                         "transmission_profile","substrate","polarizing"})
            supported(!optics.has(key));
        if (optics.has("pixel_um")) supported(report && optics.get("pixel_um").number(true)>0);
    }
    size_t launched=0;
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
        supported(n>=1 && n<=200000-launched);
        launched+=size_t(n);
    }
    auto scene=build_scene(root,records);
    supported((report || (!scene.polarized && !scene.wave)) && !scene.ghost_order && scene.rays_launched==launched);
    return scene;
}

string inline_report(Value root, Records& records, size_t workers, bool primitives, int rays, int bounces) {

    auto scene=inline_scene(root,records,rays,true);
    const auto& elements=root.get("elements").list();
    om::transport::Params params;
    params.max_bounces=bounces;
    params.recording=om::transport::Recording::Report;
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
    auto r=trace_bench(scene,params);
    WaveMap fields;
    if (scene.wave) fields=detector_fields(scene,r,workers,true);
    supported(!r.ray_limit);
    auto blocker=[&](size_t k) { return blocker_label(p,k); };
    const auto& seg=r.segments;
    auto out=stream();
    out << R"({"scene":)" << quote(scene.name) << R"(,"device":"cpu","dtype":"float64","rays_launched":)"
        << scene.rays_launched << R"(,"rays_escaped":)" << r.escaped << R"(,"rays_blocked":)" << r.blocked
        << R"(,"chief_rays":{)";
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
        const auto& spec=e.part.empty() ? elements[i] : records.part(e.part).get("optical");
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
            supported(fraction>=1e-3);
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
        out << '}';
    }
    supported(face==faces && edge==p.names.size());

    out << R"(},"detectors":{)";
    std::map<string,Rows> hits;
    for (const auto& h : r.hits) hits[h.detector].push_back(&h);
    first=true;
    for (size_t i=0; i<scene.elements.size(); ++i) {
        const auto& e=scene.elements[i];
        if (e.type!="detector" && e.type!="monitor") continue;
        if (!first) out << ',';
        first=false;
        const auto& spec=e.part.empty() ? elements[i] : records.part(e.part).get("optical");
        auto pixel=spec.num("pixel_um",0);
        auto data=detector_summary(hits[e.name],scene,e,fields[e.name],pixel,diagnostics);
        if (pixel && !hits[e.name].empty()) {
            data.pop_back();
            out << quote(e.name) << ':' << data << R"(,"pixel_um":)" << std::setprecision(17) << pixel << '}';
        } else out << quote(e.name) << ':' << data;
    }
    out << '}';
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
    bench_json(out,scene,records,diagnostics);
    if (primitives) collision_report(out,scene,records,diagnostics);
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
            msg+=support_advice(scene,seg,k);
            if (!names.empty()) msg+=" This includes the chief ray of "+names+".";
            diagnostics.push_back(msg);
        }
    }
    out << ']';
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
}

// The inline path has one detector, no hardware or polarization and no
// branching. Every source has one field. Express each translation as the
// original centre plus fixed vertex offsets, never as cumulative movement.
std::string inline_optimize(Value& root, Records& records, size_t workers, const string& mode, int maximum,
                            string* solved) {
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
    const auto& plan=root.get("optimize");
    plan.keys({"variables","objective","constraints","avoid_collisions"});
    if (plan.has("avoid_collisions")) plan.get("avoid_collisions").boolean();
    const auto& variables=plan.get("variables").list();
    supported(!variables.empty() && variables.size()<=32);
    auto scene=inline_scene(root,records,0);
    auto& packed=scene.packed;
    std::vector<Translation> moves;
    Point start;
    double travel=0;
    for (const auto& var : variables) {
        var.keys({"of","vary","min","max","range"});
        const auto axis=var.str("vary");
        const bool along=axis=="along_axis";
        const auto coord=string("xyz").find(axis);
        supported(along || (axis.size()==1 && coord<3));
        const auto& of=var.get("of");
        const size_t names=of.is_list()?of.list().size():1;
        supported(names && (!along || names==1) && (var.has("range") || (!along && names==1)));
        double lo=0,hi=0;
        for (size_t n=0; n<names; ++n) {
            const auto name=(of.is_list()?of.list()[n]:of).text();
            auto it=std::find_if(scene.elements.begin(),scene.elements.end(),[&](const auto& e){return e.name==name;});
            supported(it!=scene.elements.end());
            const auto& spec=elements.at(it-scene.elements.begin());
            if (var.has("range")) {
                supported(!var.has("min") && !var.has("max"));
                hi=var.get("range").number(true); lo=-hi;
            } else {
                const double low=var.get("min").number(), high=var.get("max").number();
                supported(grid(low)==low && grid(high)==high);
                lo=low-it->position[coord]; hi=high-it->position[coord];
            }
            supported(lo<=0 && hi>=0 && hi>lo && hi-lo<1e9);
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
    std::vector<Measure> rules{Measure(plan.get("objective"),scene,true)};
    if (plan.has("constraints"))
        for (const auto& c : plan.get("constraints").list()) rules.emplace_back(c,scene,false);
    bool need[2]{};
    for (const auto& r : rules) if (!r.coverage) need[r.uniform]=true;
    om::transport::Params params;
    params.workers=workers;
    size_t evaluations=0;
    Point positions;
    auto evaluate=[&](const Point& point,bool verify=false) {
        ++evaluations;
        positions.clear();
        for (size_t i=0;i<moves.size();++i) {
            const auto& m=moves[i];
            double p=point==start ? m.initial : m.position(point[m.variable]);
            positions.push_back(p);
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
    std::map<Point,Rank> cache;
    auto first=evaluate(start);
    cache[start]=first.rank;
    auto probe=[&](const Point& p) {
        auto [it,fresh]=cache.try_emplace(p);
        if (fresh) it->second=evaluate(p).rank;
        return std::make_pair(it->second,string{});
    };
    size_t rotations=0;
    auto result=poll(start,first.rank,first.rank.front()<2,maximum,1e-5,probe,
                     [&]{return placement_basis(start.size(),rotations++);});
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
