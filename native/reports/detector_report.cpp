#include "reports/report_internal.h"
#include "reports/fiber_report.h"
#include "wave/polarization.h"
#include "core/reduction.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <tuple>

namespace optomech {
using namespace report_detail;
using namespace report_format;
using reduction::sum;

// Fit one monochromatic wavefront. Eliminate piston before the two tilt
// columns, retaining the residuals at their own scale. Do not form normal
// equations for the intercept and the million-wave common path length.
void report_detail::fit_wavefront(RayReport& r,size_t n,const double* x,const double* y,const double* d,
                          const double* w,const double* opl,double nm,bool plane,
                          std::vector<double>* deviations) {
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

namespace report_detail {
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
} // namespace report_detail
} // namespace optomech
