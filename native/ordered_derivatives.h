#pragma once
#include "ordered_merit.h"
#include "dual.h"
#include "ordered_tangent.h"

namespace om::ordered {
// Differentiate the same reduced-slope recurrence as focal_lengths.
// The last air gap translates the sensor and cannot change lens power.
inline double focal_slope(const std::vector<Face>& faces,const Variation& v,bool back) {
    ad::Dual height=1,slope=0;
    for (std::size_t k=0;k+1<faces.size();++k) {
        const double after=faces[k+1].index;
        const ad::Dual curvature(faces[k].curvature,v.dc(k));
        slope=slope-(after-faces[k].index)*curvature*height;
        if (k+2<faces.size()) {
            const ad::Dual length(faces[k+1].vertex-faces[k].vertex,v.face==k+1 ? v.distance : 0.);
            height=height+slope*length/after;
        }
    }
    return ((back ? height : ad::Dual(1))/(0-slope)).derivative;
}

// All simultaneous spectra draw from the same budget. A spectrum owns
// samples and summaries once, a log per ray and variable, and one tangent
// strip per variable per worker. Include the sliced variables and centres.
struct Centre { double x,y,mean; };
struct SpotWork {
    std::size_t spectra, strips, columns;
};

inline SpotWork spot_work(std::size_t bytes,std::size_t rays,std::size_t variables,
                          std::size_t workers,std::size_t spectra) {
    const auto blocks=(rays+strip-1)/strip;
    const auto fixed=rays*sizeof(MeritSample)+blocks*sizeof(Summary);
    const auto column=rays*sizeof(double)+sizeof(Centre)+sizeof(Variation);
    const auto team=rays<parallel_threshold ? 1 : std::min(blocks,workers);
    if (!variables) return {1,team,0};

    // The cached pupil is at most 131072 rays. Even the smallest supported
    // workspace fits its samples and at least one analytical column.
    if (bytes<fixed+column+sizeof(Tangent))
        throw std::invalid_argument("Insufficient sequential derivative workspace");
    const auto capacity=(bytes-fixed)/(column+sizeof(Tangent));
    if (variables>capacity) {
        // No full-width pass fits. Share each column tile across the strip
        // pool, leaving space for at least one variable per worker.
        const auto jobs=std::min(team,(bytes-fixed-column)/sizeof(Tangent));
        return {1,jobs,(bytes-fixed)/(column+jobs*sizeof(Tangent))};
    }

    const auto per_spectrum=fixed+variables*(column+sizeof(Tangent));
    const auto outer=std::min({workers,spectra,bytes/per_spectrum});
    // Avoid disabling the strip pool to run only a few concurrent spectra.
    if (outer>1 && (team==1 || outer==std::min(workers,spectra)))
        return {outer,1,variables};
    const auto available=((bytes-fixed)/variables-column)/sizeof(Tangent);
    return {1,std::min(team,available),variables};
}

template<bool derivatives>
inline bool evaluate_spot(const std::vector<Face>& faces, const std::vector<Variation>& vars,
                          double launch, double pupil, std::size_t rays, std::size_t batch,
                          std::size_t jobs, std::array<double,2> field, const Coordinates* points,
                          const Columns* exit_rays, double weight, std::size_t stride,
                          double* out, double& measured, std::size_t first_column) {
    const auto blocks=(rays+strip-1)/strip;
    std::size_t first=faces.size();
    for (const auto& v:vars) first=std::min(first,std::min(v.face,v.dependent));
    std::vector<Summary> partial(blocks);
    std::vector<MeritSample> samples(rays);
    std::vector<double> logs(rays*vars.size());
    std::vector<Tangent> scratch(jobs*vars.size());
    const Illumination beam(field,launch-faces.front().vertex);
    Summary total;
    centre_on_chief<false>(total,beam,faces,launch,1./rays);
    std::atomic<bool> invalid{false};
    parallel_for(jobs,jobs,[&](auto begin,auto stop) {
        Columns lanes[2];
        auto* tangent=derivatives ? scratch.data()+begin*vars.size() : nullptr;
        for (auto block=blocks*begin/jobs;block<blocks*stop/jobs;++block) {
            auto& sum=partial[block];
            const auto end=std::min(rays,(block+1)*strip);
            for (auto base=block*strip;base<end;base+=std::min(batch,strip)) {
                const auto n=std::min(batch,end-base);
                if constexpr (derivatives) std::fill_n(tangent,vars.size(),Tangent{});
                // For a detector-only solve the train is fixed. Its exit
                // rays are already available and their tangents are zero.
                const auto last=faces.size()-1;
                if (!exit_rays) launch_strip(lanes[0],beam,launch,pupil,1./rays,points,rays,base,n);
                for (std::size_t k=0;!exit_rays && k<last;++k) {
                    auto& a=lanes[k%2];
                    auto& b=lanes[1-k%2];
                    if (!transmit_strip<false>(faces[k],n,a,b) ||
                        (derivatives && k>=first && !differentiate_face(faces[k],k,n,a,b,vars,tangent))) {
                        invalid=true;
                        return;
                    }
                }
                const auto& a=exit_rays ? exit_rays[block] : lanes[last%2];
                for (std::size_t i=0;i<n;++i) {
                    const double t=(faces.back().vertex-a.z[i])/a.dz[i];
                    const double x=a.x[i]+t*a.dx[i], y=a.y[i]+t*a.dy[i];
                    if (!(t>1e-9 && x*x+y*y<=faces.back().radius_sq)) {
                        invalid=true;
                        return;
                    }
                    samples[base+i]={x,y,a.w[i]};
                    sum.weight.add(a.w[i]);
                    const double dx=x-total.chief_x, dy=y-total.chief_y;
                    sum.sx.add(a.w[i]*dx);
                    sum.sy.add(a.w[i]*dy);
                    sum.sr2.add(a.w[i]*(dx*dx+dy*dy));
                    if constexpr (derivatives) for (std::size_t j=0;j<vars.size();++j) {
                        const auto& d=tangent[j];
                        const auto dt=((vars[j].face==last ? vars[j].distance : 0.)-t*d.dz[i])/a.dz[i];
                        auto* column=out+(first_column+j+1)*stride+2*(base+i);
                        column[0]=d.x[i]+t*d.dx[i]+dt*a.dx[i];
                        column[1]=d.y[i]+t*d.dy[i]+dt*a.dy[i];
                        logs[j*rays+base+i]=d.log_power[i];
                    }
                }
            }
        }
    });
    if (invalid) return false;
    for (const auto& s:partial) total.merge(s);
    const auto [w,x,y,rms,opl]=total.metrics();
    if (!(w>0)) return false;
    measured=rms;
    if constexpr (!derivatives) {
        spot_residuals(samples.data(),rays,weight,w,x,y,out);
        return true;
    }
    // Finish all centroid derivatives while the samples still hold power.
    std::vector<Centre> centres(vars.size());
    for (std::size_t j=0;j<vars.size();++j) {
        auto* column=out+(first_column+j+1)*stride;
        const auto* log=logs.data()+j*rays;
        optomech::reduction::Accumulator dw,dx,dy;
        for (std::size_t i=0;i<rays;++i) {
            const auto& s=samples[i];
            dw.add(s.weight*log[i]);
            dx.add(s.weight*(column[2*i]+(s.x-x)*log[i]));
            dy.add(s.weight*(column[2*i+1]+(s.y-y)*log[i]));
        }
        centres[j]={dx.value()/w,dy.value()/w,dw.value()/w};
    }
    // The normalized scale is shared by the residual and every column.
    for (std::size_t i=0;i<rays;++i) {
        auto& s=samples[i];
        s.weight=std::sqrt(weight*s.weight/w);
        out[2*i]=s.weight*(s.x-x);
        out[2*i+1]=s.weight*(s.y-y);
    }
    for (std::size_t j=0;j<vars.size();++j) {
        auto* column=out+(first_column+j+1)*stride;
        const auto* log=logs.data()+j*rays;
        const auto [ux,uy,mean]=centres[j];
        for (std::size_t i=0;i<rays;++i) {
            const double scale=samples[i].weight;
            const double change=.5*(log[i]-mean);
            column[2*i]=scale*(column[2*i]-ux)+out[2*i]*change;
            column[2*i+1]=scale*(column[2*i+1]-uy)+out[2*i+1]*change;
        }
    }
    return true;
}
} // namespace om::ordered
