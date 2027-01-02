#pragma once
#include "reports/report_format.h"
#include "scene/wave_scene.h"
#include "mechanics/attach.h"
#include "wave/beam_mode.h"
#include "wave/fiber_fit.h"
#include <tuple>

namespace optomech {
struct ChiefProjection {
    double eta,passed;
    field::FiberFit fit;
    field::Modes amplitudes;
};
inline ChiefProjection chief_projection(const Source& s,const Element& detector,
        const std::vector<const om::transport::Hit*>& hits,const om::transport::Hit& center,
        const std::array<double,16>& j,bool higher) {
    using namespace report_format;
    const auto [lam,w0,zr,width,curvature]=field::gaussian_beam(s.wavelength_nm,s.waist_diameter,s.waist_position);
    constexpr double pi=3.14159265358979323846;
    const double k=2*pi/lam, radius=detector.mode_radii.at(s.wavelength_nm);
    const field::Complex q(curvature,2/(k*width*width));
    auto block=[&](int i){return field::Matrix{j[i],j[i+1],j[i+4],j[i+5]};};
    const auto t=field::transfer({q,0.,0.,q},block(0),block(2),block(8),block(10));
    const auto& Q=t.Q;
    const double det=Q[0].imag()*Q[3].imag()-Q[1].imag()*Q[2].imag();
    supported(t.regular && Q[0].imag()>0 && det>0);
    const field::Gaussian beam{{center.x,center.y},{center.dir[0],center.dir[1]},Q,1.,0.};
    const double own=pi/(k*std::sqrt(det));
    auto amplitudes=field::mode_terms(beam,radius,k,higher);
    const double eta=std::norm(amplitudes[0])*2/(pi*radius*radius*own);
    if (higher) for (auto& value:amplitudes) value*=std::sqrt(2/(pi*radius*radius*own));
    supported(eta>=0 && eta<=1+1e-9);
    std::vector<field::FiberSample> samples;
    samples.reserve(hits.size());
    std::vector<std::size_t> ids;
    ids.reserve(hits.size());
    for (const auto* h:hits) {
        supported(h->id>=s.first_ray && h->id-s.first_ray<s.count);
        const auto i=h->id-s.first_ray;
        ids.push_back(i);
        if (!(h->power>0)) continue;
        const auto [u,v]=sunflower(i,s.count);
        const double path=h->opl+(h->dir[0]*(center.x-h->x)+h->dir[1]*(center.y-h->y));
        samples.push_back({u,v,path,h->power});
    }
    auto fit=field::fiber_fit(samples,lam);
    supported(fit.has_value());
    std::sort(ids.begin(),ids.end());
    ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
    auto launched=[&](std::size_t i){return s.power*s.launch.weight[i];};
    const double passed=reduction::sum(0,ids.size(),[&](auto i){return launched(ids[i]);})/
                        reduction::sum(0,s.count,launched);
    return {eta,passed,*fit,amplitudes};
}

// A path reaching the fibre can reuse the transfer of its central pupil sample.
// A seam or a lost chief requires the complete driver's regrouping pass.
inline std::string fiber_json(const Scene& scene,const Element& detector,
        const std::vector<const om::transport::Hit*>& rows,const SourceWaves& waves,
        std::vector<std::string>* diagnostics) {
    using namespace report_format;
    using Key=std::pair<physics::I,int>;
    if (detector.mode_radii.empty() || rows.empty()) return {};
    std::map<std::string,std::map<Key,std::vector<const om::transport::Hit*>>> groups;
    for (auto* h:rows) groups[h->source][{h->optical_path,h->copy}].push_back(h);
    double guided=0,carried=0;
    bool projected=true;
    std::size_t count=0;
    struct Path { double weight,eta,passed,rms; };
    Path main{};
    bool rough=false,clipped=false;
    double arrived=0,coupled=0;
    for (const auto& group:groups) {
        auto it=std::find_if(scene.sources.begin(),scene.sources.end(),
            [&](auto& s){return s.name==group.first;});
        supported(it!=scene.sources.end());
        if (it->type!="gaussian") continue;
        supported(waves.count(group.first));
        const auto& s=*it;
        const auto& wave=waves.at(s.name);
        if (wave.coupling) {
            carried+=wave.coherent_power;
            guided+=wave.coherent_power * *wave.coupling;
        } else projected=false;
        for (const auto& path:group.second) {
            ++count;
            const auto& key=path.first;
            const auto& hits=path.second;
            auto found=wave.chief_J.find(key);
            auto chief=std::find_if(hits.begin(),hits.end(),[&](auto* h){return h->id==s.first_ray;});
            supported(found!=wave.chief_J.end() && chief!=hits.end());
            const auto& center=**chief;
            const auto& j=found->second;
            auto projection=chief_projection(s,detector,hits,center,j,false);
            const auto eta=projection.eta,passed=projection.passed;
            const auto* fit=&projection.fit;
            const double p=reduction::sum(0,hits.size(),[&](auto i){return hits[i]->power;});
            Path candidate{p,eta,passed,fit->rms};
            if (std::abs(main.weight-p)<=1e-12*std::max(main.weight,p) ?
                std::make_tuple(eta,passed,-fit->rms)>std::make_tuple(main.eta,main.passed,-main.rms) :
                p>main.weight) main=candidate;
            arrived+=p;
            coupled+=p*eta*fit->share*passed;
            rough|=fit->rms>.25;
            clipped|=passed<.99 && eta<.99;
        }
    }
    if (!count) {
        if (std::none_of(scene.sources.begin(),scene.sources.end(),[](auto& s){return s.type=="gaussian";}))
            return {};
        return R"(,"fiber":{"model":"paraxial","coupling":0,"coupled_power":0})";
    }
    supported(arrived>0);
    const bool use_field=rough && projected && carried>0;
    auto out=stream();
    out << R"(,"fiber":{"model":")" << (use_field?"field":"paraxial")
        << R"(","coupling":)" << rounded(use_field?guided/carried:coupled/arrived)
        << R"(,"coupled_power":)" << power(use_field?guided:coupled)
        << R"(,"beam_coupling":)" << rounded(main.eta)
        << R"(,"aberration_waves":)" << rounded(main.rms,4)
        << R"(,"passed":)" << rounded(main.passed);
    if (count>1) out << R"(,"paths":)" << count;
    if (use_field) out << R"(,"paraxial_coupling":)" << rounded(coupled/arrived);
    const auto label="Paraxial fibre coupling at '"+detector.name+"'";
    if (rough) {
        out << R"(,"rough":true)";
        if (diagnostics) diagnostics->push_back(label+" is rough. Aberration exceeds 0.25 wave RMS. "+
            (use_field?"This report shows the field coupling and keeps the estimate in 'paraxial_coupling'.":
            "A full trace reports the field coupling instead when available.")+
            " The optimizer keeps the paraxial objective. To optimize the field coupling, set coupling: {model: field}.");
    }
    if (clipped) {
        out << R"(,"clipped_mismatch":true)";
        if (diagnostics) diagnostics->push_back(label+" may be inaccurate. Clipping and mode mismatch occur on the same path, "
            "so the cut can change the mode overlap. Check with coupling: {model: field} and "
            "increase the ray count until the coupling stabilizes.");
    }
    return out.str()+"}";
}
}
