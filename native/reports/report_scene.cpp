#include "reports/report_internal.h"
#include "tracing/launch_batches.h"
#include "wave/polarization.h"
#include "scene/records.h"
#include "tracing/geometric.h"
#include <algorithm>
#include <cmath>
#include <set>

namespace optomech {
using namespace report_detail;
using namespace report_format;
const std::map<std::string,double>& default_depths() {
    static const std::map<std::string,double> depths{
        {"beamsplitter",1.}, {"detector",1.5}, {"block",3.}, {"ideal_lens",1.}, {"filter",2.},
        {"grating",6.}, {"phase_plate",3.}, {"polarizer",2.}, {"waveplate",2.}, {"faraday_rotator",2.},
        {"aom",2.}, {"mirror",6.}};
    return depths;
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

namespace report_detail {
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
void require_disjoint(const Scene& scene, const std::vector<Value>& specs, double travel) {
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

Scene inline_scene(Value& root, Records& records, int rays, bool report, bool allow_large, bool viewer) {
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

} // namespace report_detail
} // namespace optomech
