#pragma once
#include "sequential/ordered_merit.h"
#include "core/dual.h"
#include "sequential/ordered_reverse.h"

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
    bool reverse=false;
};

inline SpotWork spot_work(std::size_t bytes,std::size_t rays,std::size_t variables,
                          std::size_t workers,std::size_t spectra,std::size_t faces=0) {
    const auto blocks=(rays+strip-1)/strip;
    const auto fixed=rays*(sizeof(MeritSample)+sizeof(double))+blocks*sizeof(Summary);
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

    const auto shared=fixed+variables*column;
    const auto tape=faces*(sizeof(Columns)+sizeof(FaceGradient));
    const bool reverse=variables>=24 && faces && tape<=bytes-shared;
    const auto scratch=reverse ? tape : variables*sizeof(Tangent);
    const auto per_spectrum=shared+scratch;
    const auto outer=std::min({workers,spectra,bytes/per_spectrum});
    // Avoid disabling the strip pool to run only a few concurrent spectra.
    if (outer>1 && (team==1 || outer==std::min(workers,spectra))) {
        const auto room=bytes-outer*(fixed+variables*column);
        return {outer,std::min({workers,outer*blocks,room/scratch}),variables,reverse};
    }
    const auto available=(bytes-shared)/scratch;
    return {1,std::min(team,available),variables,reverse};
}

// A bounded window owns one set of samples per spot. Workers borrow
// tangent storage by worker index, regardless of which spot they trace.
struct SpotTask {
    std::vector<Face> faces;
    Illumination beam;
    const Columns* exit_rays;
    double weight;
    double* out;
    double& measured;
    std::vector<Summary> partial;
    std::vector<MeritSample> samples;
    std::vector<double> logs,scale;
    Summary total;

    SpotTask(const std::vector<Face>& table,std::array<double,2> field,double launch,
             const Columns* exits,double importance,double* row,double& value,
             std::size_t rays,std::size_t columns)
        : faces(table),beam(field,launch-table.front().vertex),exit_rays(exits),
          weight(importance),out(row),measured(value),partial((rays+strip-1)/strip),
          samples(rays),logs(columns*rays),scale(columns ? rays : 0) {
        centre_on_chief<false>(total,beam,faces,launch,1./rays);
    }
};

template<bool derivatives>
inline bool trace_spot_blocks(SpotTask& task,const std::vector<Variation>& vars,
                              double launch,double pupil,std::size_t rays,std::size_t batch,
                              const Coordinates* points,std::size_t stride,std::size_t first_column,
                              Tangent* tangent,Columns* path,FaceGradient* local,
                              std::size_t first,std::size_t begin,std::size_t stop) {
    auto& [faces,beam,exit_rays,weight,out,measured,partial,samples,logs,scales,total]=task;
    Columns lanes[2];
    for (auto block=begin;block<stop;++block) {
        auto& sum=partial[block];
        const auto end=std::min(rays,(block+1)*strip);
        for (auto base=block*strip;base<end;base+=std::min(batch,strip)) {
            const auto n=std::min(batch,end-base);
            if (tangent) std::fill_n(tangent,vars.size(),Tangent{});
            // For a detector-only solve the train is fixed. Its exit
            // rays are already available and their tangents are zero.
            const auto last=faces.size()-1;
            if (!exit_rays) launch_strip(path ? path[0] : lanes[0],beam,launch,pupil,1./rays,points,rays,base,n);
            for (std::size_t k=0;!exit_rays && k<last;++k) {
                auto& a=path ? path[k] : lanes[k%2];
                auto& b=path ? path[k+1] : lanes[1-k%2];
                if (!transmit_strip<false>(faces[k],n,a,b) ||
                    (tangent && k>=first && !differentiate_face(faces[k],k,n,a,b,vars,tangent))) {
                    return false;
                }
            }
            const auto& a=exit_rays ? exit_rays[block] : (path ? path[last] : lanes[last%2]);
            for (std::size_t i=0;i<n;++i) {
                const double t=(faces.back().vertex-a.z[i])/a.dz[i];
                const double x=a.x[i]+t*a.dx[i], y=a.y[i]+t*a.dy[i];
                if (!(t>1e-9 && x*x+y*y<=faces.back().radius_sq)) {
                    return false;
                }
                samples[base+i]={x,y,a.w[i]};
                sum.weight.add(a.w[i]);
                const double dx=x-total.chief_x, dy=y-total.chief_y;
                sum.sx.add(a.w[i]*dx);
                sum.sy.add(a.w[i]*dy);
                sum.sr2.add(a.w[i]*(dx*dx+dy*dy));
                if (tangent) for (std::size_t j=0;j<vars.size();++j) {
                    const auto& d=tangent[j];
                    const auto dt=((vars[j].face==last ? vars[j].distance : 0.)-t*d.dz[i])/a.dz[i];
                    auto* column=out+(first_column+j+1)*stride+2*(base+i);
                    column[0]=d.x[i]+t*d.dx[i]+dt*a.dx[i];
                    column[1]=d.y[i]+t*d.dy[i]+dt*a.dy[i];
                    logs[j*rays+base+i]=d.log_power[i];
                }
            }
            if (path && !reverse_spot(faces,vars,path,local,first,n,rays,base,stride,
                                      out+(first_column+1)*stride,logs.data())) return false;
        }
    }
    return true;
}

// Each column is reduced in launch order. Compute the normalized
// residuals once and keep the original weights until the last column.
inline void finish_column(SpotTask& task,std::size_t rays,std::size_t stride,
                          std::size_t j,std::size_t first_column) {
    const auto [w,x,y,rms,opl]=task.total.metrics();
    auto* column=task.out+(first_column+j+1)*stride;
    const auto* log=task.logs.data()+j*rays;
    optomech::reduction::Accumulator dw,dx,dy;
    for (std::size_t i=0;i<rays;++i) {
        const auto& s=task.samples[i];
        dw.add(s.weight*log[i]);
        dx.add(s.weight*(column[2*i]+(s.x-x)*log[i]));
        dy.add(s.weight*(column[2*i+1]+(s.y-y)*log[i]));
    }
    const auto ux=dx.value()/w,uy=dy.value()/w,mean=dw.value()/w;
    for (std::size_t i=0;i<rays;++i) {
        const double scale=task.scale[i], change=.5*(log[i]-mean);
        column[2*i]=scale*(column[2*i]-ux)+task.out[2*i]*change;
        column[2*i+1]=scale*(column[2*i+1]-uy)+task.out[2*i+1]*change;
    }
}

template<bool derivatives>
inline bool evaluate_window(std::vector<SpotTask>& tasks,const std::vector<Variation>& vars,
                            double launch,double pupil,std::size_t rays,std::size_t batch,
                            std::size_t workers,const Coordinates* points,std::size_t stride,
                            std::size_t first_column,bool reverse) {
    if (tasks.empty()) return true;
    const auto blocks=(rays+strip-1)/strip;
    const auto count=blocks*tasks.size(), jobs=std::min(count,workers);
    std::size_t first=tasks.front().faces.size();
    for (const auto& v:vars) first=std::min(first,std::min(v.face,v.dependent));
    const auto depth=reverse ? tasks.front().faces.size() : 0;
    std::vector<Tangent> scratch(reverse ? 0 : jobs*vars.size());
    std::vector<Columns> paths(jobs*depth);
    std::vector<FaceGradient> gradients(jobs*depth);
    std::atomic<bool> invalid{false};
    std::atomic<std::size_t> next{0};
    const auto chunk=std::max<std::size_t>(1,count/(jobs*8));
    parallel_for(jobs,jobs,[&](auto worker,auto) {
        auto* path=reverse ? paths.data()+worker*depth : nullptr;
        auto* local=reverse ? gradients.data()+worker*depth : nullptr;
        auto* tangent=derivatives && !reverse ? scratch.data()+worker*vars.size() : nullptr;
        while (!invalid) {
            auto i=next.fetch_add(chunk,std::memory_order_relaxed);
            if (i>=count) break;
            const auto end=std::min(count,i+chunk);
            while (i<end) {
                const auto index=i/blocks, stop=std::min(end,(index+1)*blocks);
                if (!trace_spot_blocks<derivatives>(tasks[index],vars,launch,pupil,rays,batch,points,
                        stride,first_column,tangent,path,local,first,i%blocks,stop-index*blocks)) {
                    invalid=true;
                    return;
                }
                i=stop;
            }
        }
    });
    if (invalid) return false;
    for (auto& task:tasks) {
        for (const auto& s:task.partial) task.total.merge(s);
        const auto [w,x,y,rms,opl]=task.total.metrics();
        if (!(w>0)) return false;
        task.measured=rms;
        if constexpr (!derivatives) {
            spot_residuals(task.samples.data(),rays,task.weight,w,x,y,task.out);
        } else {
            for (std::size_t i=0;i<rays;++i) {
                const auto& sample=task.samples[i];
                const auto scale=std::sqrt(task.weight*sample.weight/w);
                task.scale[i]=scale;
                task.out[2*i]=scale*(sample.x-x);
                task.out[2*i+1]=scale*(sample.y-y);
            }
        }
    }
    if constexpr (derivatives) {
        const auto columns=tasks.size()*vars.size();
        parallel_for(columns,columns*rays<16384 ? 1 : jobs,[&](auto begin,auto end) {
            for (auto i=begin;i<end;++i)
                finish_column(tasks[i/vars.size()],rays,stride,i%vars.size(),first_column);
        });
    }
    return true;
}
} // namespace om::ordered
