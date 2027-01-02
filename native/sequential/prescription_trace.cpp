#include "sequential/prescription.h"
#include "tolerancing/tolerance.h"
#include "sequential/ordered_design.h"
#include "sequential/ordered_variant.h"
#include "sequential/ordered_tilt.h"
#include "tracing/geometric.h"
#include "sequential/aberrations.h"
#include "wave/irradiance.h"
#include "sequential/prescription_format.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace optomech {
using namespace prescription_format;
using std::string;

// A validated ordered bench has exactly two faces per lens, followed by
// the sensor. The summary and direct image routes use the same surface table.
static std::vector<om::ordered::Face> colour_faces(const Scene& scene, std::size_t i) {
    using namespace physics;
    // The general scene appends barrel edges after the detector. Those
    // blockers are not part of the ordered path.
    const auto n = 2*scene.elements.size()-1;
    check(n <= scene.packed.names.size() && scene.packed.si[(n-1)*NI+I_KIND]==KIND_DETECTOR,
          "expected two lens faces per singlet followed by the sensor");
    std::vector<om::ordered::Face> faces;
    faces.reserve(n);
    for (std::size_t k=0; k<n; ++k) {
        auto f = scene.packed.sf.data()+k*NF;
        auto t = scene.packed.ntab.data()+(k*scene.sources.size()+i)*NTAB_COLS;
        faces.push_back({f[O], f[C], square(f[APRAD]), t[0], k+1==n ? 1. : t[0]/t[1]});
        if (k+1<n) {
            const auto& lens=scene.elements[k/2];
            faces.back().shape(k%2 ? lens.back : lens.front);
        }
    }
    return faces;
}

static om::ordered::Summary trace_colour(const Scene& scene, std::size_t i, double pupil,
                                         std::size_t rays, std::size_t batch, std::size_t workers, Image* image,
                                         std::array<double,2> field = {}, bool geometry_only=false) {
    const auto& src = scene.sources[i];
    const auto faces = colour_faces(scene,i);
    auto run=geometry_only ? om::ordered::trace<true> : om::ordered::trace<false>;
    return run(faces,src.position[0],pupil,src.power,src.wavelength_nm,rays,batch,workers,
                              nullptr,image,0,nullptr,nullptr,field,nullptr,{},{},0,0.,nullptr);
}

void ordered_image(const Scene& scene, double pupil, const std::string& source, Image& image,
                   std::size_t rays, std::size_t batch, std::size_t workers) {
    check(rays && rays <= 100000000, "expected 1 to 100000000 rays per wavelength");
    bool matched = false;
    image.stop = rays;
    for (std::size_t i=0; i<scene.sources.size(); ++i) {
        const auto& src = scene.sources[i];
        if ((!source.empty() && source!=src.name) ||
            (image.wavelength && image.wavelength!=src.wavelength_nm)) continue;
        matched = true;
        trace_colour(scene, i, pupil, rays, batch, workers, &image);
    }
    check(matched, "unknown source or wavelength");
}

static std::string field_report(const Prescription& p, const Scene& scene, std::size_t rays,
                                std::size_t batch, std::size_t workers, bool export_only,
                                const std::array<double,2>* field,bool geometry_only) {
    auto out = json_stream();
    out << R"({"kind":"sequential","name":)" << quote(p.name) << R"(,"entrance_pupil_mm":)" << p.pupil
        << R"(,"image_gap_mm":)" << p.lenses.back().gap;
    if (p.barrel) out << R"(,"barrel":)" << p.barrel->report(p.lenses);
    if (export_only) return out.str()+"}";
    if (geometry_only) out << R"(,"geometry_only":true)";
    std::vector<om::ordered::FieldData> data;
    if (field) for (std::size_t i=0;i<scene.sources.size();++i)
        data.push_back(om::ordered::field_data(colour_faces(scene,i),scene.sources[i].position[0],p.pupil,*field));
    if (field) out << R"(,"field_deg":[)" << (*field)[0] << ',' << (*field)[1] << ']';
    out << R"(,"rays_per_wavelength":)" << rays << R"(,"by_source":{)";
    for (std::size_t i=0; i<scene.sources.size(); ++i) {
        const auto& src = scene.sources[i];
        auto s = trace_colour(scene, i, p.pupil, rays, batch, workers, nullptr,
                              field ? *field : std::array<double,2>{},geometry_only);
        auto [w,x,y,rms,opl] = s.metrics();
        if (i) out << ',';
        out << quote(src.name) << R"(:{"wavelength_nm":)" << src.wavelength_nm
            << R"(,"hits":)" << s.counts[0] << R"(,"clipped":)" << s.counts[1]
            << R"(,"missed":)" << s.counts[2] << R"(,"tir":)" << s.counts[3] << R"(,"power":)";
        if (geometry_only) out << "null";
        else out << w;
        if (field) {
            out << R"(,"aberrations":{)";
            bool first=true;
            for (const auto& [key,value] : om::ordered::aberrations(data[i],data[data.size()/2])) {
                if (!first) out << ',';
                first=false;
                out << quote(key) << ':';
                if (value) out << *value;
                else out << "null";
            }
            out << '}';
        }
        if (w) {
            out << R"(,"centroid_mm":[)" << x << ',' << y << R"(],"rms_radius_mm":)" << rms << R"(,"mean_opl_mm":)";
            if (geometry_only) out << "null";
            else out << opl;
        }
        else out << R"(,"centroid_mm":null,"rms_radius_mm":null,"mean_opl_mm":null)";
        out << '}';
    }
    out << '}';
    if (!p.variables.empty() || (p.barrel && !p.barrel->thermal_plan.empty())) out << R"(,"warning":"Traced the fixed prescription. The optimize block was not applied.")";
    return out.str()+"}";
}

std::string fixed_report(const Prescription& p, Records& records, std::size_t rays,
                         std::size_t batch, std::size_t workers, bool export_only,
                         const std::vector<std::array<double,2>>& fields,bool geometry_only) {
    check(rays && rays <= 100000000 && batch, "expected 1 to 100000000 rays and positive batch size");
    check(!export_only || fields.empty(), "cannot trace fields during export only");
    auto scene = build_scene(parse_yaml(p.bench()),records,LaunchMode::Batched);
    if (fields.empty()) return field_report(p,scene,rays,batch,workers,export_only,nullptr,geometry_only);
    auto out = json_stream();
    out << R"({"kind":"sequential","name":)" << quote(p.name) << R"(,"fields":[)";
    for (std::size_t i=0; i<fields.size(); ++i) {
        if (i) out << ',';
        out << field_report(p,scene,rays,batch,workers,false,&fields[i],geometry_only);
    }
    return out.str()+"]}";
}

std::string image_prescription(const Prescription& p,Records& records,std::size_t workers,ImagingOptions options) {
    auto scene=build_scene(parse_yaml(p.bench()),records,LaunchMode::Batched);
    auto& w=options.weights;
    if (w.empty()) for (const auto& src : scene.sources) w.push_back(src.power);
    check(w.size()==scene.sources.size(),"Provide one weight per wavelength");
    reduction::Accumulator sum;
    for (double weight : w) {
        check(weight>=0,"Expected non-negative spectral weights");
        sum.add(weight);
    }
    check(sum.value()>0 && std::isfinite(sum.value()),"Expected positive total spectral power");
    for (auto& weight : w) weight/=sum.value();
    if (options.field[0]!=0 || options.field[1]!=0) {
        om::ordered::Tables tables;
        std::vector<std::string> names;
        for (std::size_t i=0;i<w.size();++i) {
            tables.push_back(colour_faces(scene,i));
            names.push_back(scene.sources[i].name);
        }
        return om::radial::tilted(tables,names,p.wavelengths,w,options.offsets,scene.sources.front().position[0],
                                 p.pupil,p.lenses.back().gap,options.field,options.samples,workers);
    }
    std::vector<om::radial::Spectrum> inputs;
    for (std::size_t i=0;i<w.size();++i) {
        if (!w[i]) continue;
        const auto& src=scene.sources[i];
        const auto tables=colour_faces(scene,i);
        std::vector<om::radial::Face> faces;
        for (std::size_t k=0;k+1<tables.size();++k) {
            const auto& f=tables[k];
            const auto& profile=k%2 ? p.lenses[k/2].back : p.lenses[k/2].front;
            faces.push_back({scene.packed.names[k],f.vertex-tables.front().vertex,1.,std::sqrt(f.radius_sq),
                             f.curvature,profile.conic,profile.terms,f.index,tables[k+1].index,-1.,false});
        }
        faces.front().rim=std::min(faces.front().rim,p.pupil/2);
        auto pupil=om::radial::transport(faces,std::numeric_limits<double>::infinity(),2048);
        inputs.push_back(om::radial::spectrum(src.name,src.wavelength_nm,w[i],std::move(pupil),p.pupil/2));
    }
    return om::radial::imaging(inputs,p.lenses.back().gap,w,options.offsets,options.samples,workers);
}

std::string optimize_prescription(Prescription& p, Records& records, std::size_t rays, std::size_t batch,
                                  std::size_t workers, const std::vector<std::array<double,2>>& fields, SequentialStrategy strategy,
                                  std::size_t draft_rays) {
    if (p.barrel && !p.barrel->thermal_plan.empty()) {
        check(!draft_rays && strategy==SequentialStrategy::active_set,
              "thermal barrel search uses its own bounded solver without draft rays");
        return tolerance::Study::design_barrel(p,records,rays,fields,workers);
    }
    auto scene=build_scene(parse_yaml(p.bench()),records,LaunchMode::Batched);
    om::ordered::Tables tables;
    for (std::size_t i=0;i<scene.sources.size();++i) tables.push_back(colour_faces(scene,i));
    om::ordered::Design problem(p,std::move(tables),rays,batch,workers,fields);
    om::ordered::NativeAlgebra math;
    auto solve=[&](auto& design) {
        return strategy==SequentialStrategy::projected ? design.solve(math)
            : design.solve_v(strategy==SequentialStrategy::trust_region);
    };
    auto draft=json_stream();
    if (draft_rays) {
        check(draft_rays>=2 && draft_rays<rays,"--draft-rays must be at least 2 and smaller than --rays");
        draft << R"(,"draft":{"rays":)" << draft_rays;
        bool used=false;
        try {
            om::ordered::Design coarse(p,problem.indices,draft_rays,batch,workers,fields);
            auto [seed,summary]=solve(coarse);
            const auto result=parse_yaml(summary);
            const bool converged=result.get("converged").boolean();
            const auto iterations=result.get("iterations").number();
            draft << R"(,"iterations":)" << iterations << R"(,"merit":)" << result.get("merit").number()
                  << R"(,"converged":)" << (converged?"true":"false");
            if (result.has("stop")) draft << R"(,"stop":)" << quote(result.str("stop"));
            if (converged || (result.has("target_met") && result.get("target_met").boolean()) ||
                result.str("stop")=="budget" || (!result.has("stop") && iterations==p.max_iterations)) {
                // Only the variables change. Reuse the full problem's immutable
                // launch, material and fixed-prefix tables for both scores.
                auto score=[&](const auto& values) {
                    const auto trial=problem.evaluate(values,false);
                    return math.norm(trial.data.data(),problem.rows);
                };
                const auto candidate=score(seed),original=score(problem.initial);
                draft << R"(,"original_merit":)" << original << R"(,"candidate_merit":)" << candidate;
                if (candidate<original) {
                    problem.initial=std::move(seed);
                    used=true;
                } else draft << R"(,"reason":"no_improvement")";
            } else draft << R"(,"reason":"draft_not_converged")";
        } catch (const std::invalid_argument& error) {
            draft << R"(,"reason":"invalid_draft","detail":)" << quote(error.what());
        }
        draft << R"(,"used":)" << (used?"true":"false") << '}';
    }
    auto [x,report]=solve(problem);
    if (draft_rays) {
        report.pop_back();
        report+=draft.str()+"}";
    }
    auto objectives=std::move(p.objectives);
    p=problem.prescription_at(x);
    p.objectives=std::move(objectives);
    return report;
}

} // namespace optomech

namespace om::ordered {
std::pair<Column,std::string> Design::solve_v(bool trust) const {
    return solve_variant(*this,IgnoreVariant{},trust);
}

std::string Design::objectives_json(const Column& measured) const {
    auto out=optomech::json_stream();
    out << '[';
    std::size_t n=0;
    for (const auto& s : spectra) for (auto index : s.targets) {
        if (n) out << ',';
        const auto& [measure,target,weight,nm,tolerance]=spec.objectives[index];
        out << R"({"measure":)" << optomech::quote(measure) << R"(,"target":)" << target
            << R"(,"weight":)" << weight << R"(,"wavelength_nm":)" << spec.wavelengths[s.colour];
        if (explicit_fields) out << R"(,"field_deg":[)" << s.field[0] << ',' << s.field[1] << ']';
        if (tolerance) out << R"(,"tolerance_mm":)" << limits.at(n);
        out << R"(,"value":)" << measured.at(n++) << '}';
    }
    return out.str()+"]";
}

std::string Design::report(const Column& x,const Column& values,bool converged,int iterations,
                           int rejected,double initial_merit,double merit,const char* stop) const {
    auto out=optomech::json_stream();
    out << '{';
    if (stop) out << R"("stop":)" << optomech::quote(stop) << ',';
    if (!limits.empty()) out << R"("target_met":)" << (target_met(values)?"true":"false") << ',';
    out << R"("converged":)" << (converged?"true":"false") << R"(,"iterations":)" << iterations
        << R"(,"initial_merit":)" << initial_merit << R"(,"merit":)" << merit
        << R"(,"rejected":)" << rejected << R"(,"objectives":)" << objectives_json(values)
        << R"(,"variables":[)";
    for (std::size_t i=0;i<x.size();++i) {
        const auto& [name,attr,a,b]=spec.variables[i];
        if (i) out << ',';
        out << R"({"of":)" << optomech::quote(name) << R"(,"vary":)" << optomech::quote(attr)
            << R"(,"initial":)" << initial[i] << R"(,"value":)" << x[i] << '}';
    }
    out << ']';
    if (spec.focal_constraint) {
        double value;
        auto p=prescription_at(x,&value);
        optomech::write_constraint(out,p,value);
        out << R"(,"feasible":true)";
    }
    return out.str()+"}";
}
}
