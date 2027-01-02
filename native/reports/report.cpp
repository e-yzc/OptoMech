// The inline report is a strict subset of the complete report contract.
// Refuse any request for which the full driver owns additional information.
#include "reports/report_internal.h"
#include "reports/ghost_report.h"
#include "tracing/launch_batches.h"
#include "bindings/poll.h"
#include "core/differentials.h"
#include "wave/polarization.h"
#include "reports/bill.h"
#include "scene/records.h"
#include "tracing/geometric.h"
#include "core/reduction.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace optomech {
using namespace report_detail;
using namespace report_format;
using reduction::sum;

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
    if (scene.has_thermal) diagnostics.push_back(thermal_reference_note);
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
