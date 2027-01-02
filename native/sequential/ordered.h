#pragma once
#include "sequential/ordered_step.h"

namespace om::ordered {
#ifndef OM_ORDERED_WIDTH
struct MeritSample {
    double x, y, weight;
};

// Pixel lookup is independent per ray. Keep only the destination and power
// until we can add in launch order, including hits outside the image window.
struct Contribution {
    std::size_t pixel;
    double power;
};

// Field angles are independent slopes in the entrance pupil's XY axes.
// A tilted plane wave has a linear optical path across the launch plane.
struct Illumination {
    double x=0, y=0, dx=0, dy=0, dz=1;
    bool tilted, finite;
    double distance, distance_y, index;
    Illumination(std::array<double,2> field, double depth, bool finite_object=false, double n=1.,
                 std::optional<double> depth_y={})
        : tilted(field[0]!=0 || field[1]!=0), finite(finite_object), distance(-depth),
          distance_y(-depth_y.value_or(depth)), index(n) {
        if (finite && (!std::isfinite(distance) || std::abs(distance)<1e-12 ||
                       !std::isfinite(distance_y) || std::abs(distance_y)<1e-12))
            throw std::invalid_argument("Object and entrance pupil cannot coincide");
        if (!tilted) return;
        if (!(std::abs(field[0]) < 90 && std::abs(field[1]) < 90))
            throw std::invalid_argument("Field angles must lie strictly between -90 and 90 degrees");
        constexpr double rad=3.14159265358979323846/180.;
        const double tx=std::tan(field[0]*rad), ty=std::tan(field[1]*rad);
        dz=1./std::sqrt(1.+tx*tx+ty*ty);
        dx=tx*dz;
        dy=ty*dz;
        x=depth*tx;
        y=-distance_y*ty;
    }

    Ray start(double u, double v, double power) const {
        if (finite) {
            // All rays in a finite angular field leave the same object point.
            // A virtual entrance pupil can be behind that point.
            const double tx=(u-x)/distance, ty=(v-y)/distance_y;
            const double norm=std::sqrt(1.+tx*tx+ty*ty);
            return {x,y,tx/norm,ty/norm,1./norm,power,0.,0,detected};
        }
        if (!tilted) return {u,v,0.,0.,1.,power,0.,0,detected};
        return {x+u,y+v,dx,dy,dz,power,index*(u*dx+v*dy),0,detected};
    }
};

using Coordinates = std::array<double,2>;

// Solve in entrance-pupil coordinates. At infinity these translate the
// incident plane wave, while at finite conjugates they change only direction.
// Trial intersections ignore vignetting. The final trace reapplies every
// aperture and coating, even when an earlier face clips an aimed ray.
struct StopAimer {
    std::vector<Face> path;
    Illumination beam;
    double launch, radius, scale, scale_y, tolerance, initial_path=0.;

    StopAimer(const std::vector<Face>& faces,std::size_t stop,const Illumination& beam,
              double launch,double radius,double scale,std::optional<double> y_scale={})
        : path(faces.begin(),faces.begin()+stop+1),beam(beam),launch(launch),radius(radius),
          scale(scale),scale_y(y_scale.value_or(scale)),tolerance(1e-12*std::max(1.,radius)) {
        if (!(radius>0 && std::isfinite(radius)))
            throw std::invalid_argument("Iterative aiming requires a finite stop radius");
        for (auto& f:path) {
            f.radius_sq=physics::Infinity;
            f.obscuration.reset();
            if (f.profile) {
                auto p=std::make_shared<Asphere>(*f.profile);
                // The polynomial root search is bounded over twice the
                // nominal radius. Stay within that validated sag domain.
                p->f[physics::APRAD]=p->terms.empty() ? physics::Infinity : 2*p->f[physics::APRAD];
                f.profile=p;
            }
        }
        // Near grazing incidence a distant launch plane loses precision
        // twice, in the first sphere discriminant and in x + t*dx. A
        // centred convex cap is entirely downstream of its vertex. Start
        // there, preserving both the wavefront and absolute optical path.
        const auto& first=path.front();
        if (!beam.finite && beam.dz<.5 && first.direct && !first.pose && !first.profile && !first.biconic &&
            first.curvature>=0 && first.vertex>launch) {
            const double gap=first.vertex-launch;
            this->launch=first.vertex;
            this->beam.distance-=gap;
            this->beam.distance_y-=gap;
            this->beam.x=-this->beam.distance*beam.dx/beam.dz;
            this->beam.y=-this->beam.distance_y*beam.dy/beam.dz;
            initial_path=gap*beam.index/beam.dz;
        }
        chief=solve_chief();
    }

    Ray start(Coordinates input,double power,double& z) const {
        z=launch;
        Ray r=beam.start(input[0],input[1],power);
        r.opl+=initial_path;
        return r;
    }

    // Intersect the last row in local coordinates, before its refraction.
    bool project(const Illumination& light,double u,double v,Coordinates& xy,
                 std::size_t* failed_surface=nullptr) const {
        double z=launch;
        Ray r=light.start(u,v,1.);
        for (std::size_t j=0; j<path.size(); ++j) {
            r=step<true>(path[j],j,j+1==path.size(),z,r);
            if (r.status!=detected) {
                if (failed_surface && !*failed_surface) *failed_surface=j+1;
                return false;
            }
        }
        xy={r.x,r.y};
        return std::isfinite(r.x) && std::isfinite(r.y);
    }

    enum Status { success, invalid_launch, probe_failed, singular, stalled, iteration_limit };
    struct Solution {
        Coordinates input{}, hit{};
        double residual=physics::Infinity;
        std::size_t iterations=0;
        bool converged=false, recovered=false;
        Status status=invalid_launch, initial_status=invalid_launch;
        std::size_t failed_surface=0;
    };
    Solution chief;

    Solution refine(const Illumination& light,Coordinates target,Coordinates seed) const {
        Solution s;
        s.input=seed;
        auto trial=[&](double u,double v,Coordinates& hit) {
            return project(light,u,v,hit,&s.failed_surface);
        };
        if (!trial(seed[0],seed[1],s.hit)) return s;
        s.status=iteration_limit;
        auto error=[&](Coordinates hit) { return std::hypot(hit[0]-target[0],hit[1]-target[1]); };
        s.residual=error(s.hit);
        while (s.residual>tolerance && s.iterations<16) {
            ++s.iterations;
            const auto [u,v]=s.input;
            const double h=1e-6*std::max({1.,std::abs(u),std::abs(v)});
            Coordinates xp,xm,yp,ym;
            if (!trial(u+h,v,xp) || !trial(u-h,v,xm) ||
                !trial(u,v+h,yp) || !trial(u,v-h,ym)) { s.status=probe_failed; break; }
            const double a=xp[0]-xm[0], b=yp[0]-ym[0], c=xp[1]-xm[1], d=yp[1]-ym[1];
            const double det=a*d-b*c;
            if (!(std::abs(det)>1e-13*(a*a+b*b+c*c+d*d))) { s.status=singular; break; }
            const double x=target[0]-s.hit[0], y=target[1]-s.hit[1];
            const double du=2*h*(d*x-b*y)/det, dv=2*h*(a*y-c*x)/det;
            bool improved=false;
            for (double alpha=1.; alpha>=1./256; alpha*=.5) {
                Coordinates next;
                if (trial(u+alpha*du,v+alpha*dv,next) && error(next)<s.residual) {
                    s.input={u+alpha*du,v+alpha*dv};
                    s.hit=next;
                    s.residual=error(next);
                    improved=true;
                    break;
                }
            }
            if (!improved) { s.status=stalled; break; }
        }
        s.converged=s.residual<=tolerance;
        if (s.converged) {
            s.status=success;
            s.failed_surface=0;
        }
        s.initial_status=s.status;
        return s;
    }

    // Follow the chief ray out from the axis only if the direct solve fails.
    // Keep the transverse distance from the ray to the paraxial pupil
    // approximately fixed between steps, avoiding a tan(field) singularity.
    // This seed is computed once before worker threads start tracing.
    Solution solve_chief() const {
        auto direct=refine(beam,{},{});
        if (direct.converged || !beam.tilted) return direct;
        const double sine=std::hypot(beam.dx,beam.dy);
        const double angle=std::atan2(sine,beam.dz);
        double at=0., step=angle/4, cosine=1.;
        Coordinates seed{};
        for (int attempt=0; attempt<128 && step>1e-8; ++attempt) {
            const double next=std::min(angle,at+step);
            auto light=beam;
            if (next<angle) {
                light.dz=std::cos(next);
                light.dx*=std::sin(next)/sine;
                light.dy*=std::sin(next)/sine;
                light.x=-light.distance*light.dx/light.dz;
                light.y=-light.distance_y*light.dy/light.dz;
            }
            const double factor=cosine/light.dz;
            auto result=refine(light,{}, {factor*seed[0],factor*seed[1]});
            direct.iterations+=result.iterations;
            if (!result.converged) {
                step*=.5;
                continue;
            }
            if (next==angle) {
                result.iterations=direct.iterations;
                result.recovered=true;
                result.initial_status=direct.status;
                result.failed_surface=direct.failed_surface;
                return result;
            }
            seed=result.input;
            cosine=light.dz;
            at=next;
            step*=1.5;
        }
        return direct;
    }

    Solution solve(Coordinates target) const {
        for (auto& t:target) t*=radius;
        if (target==Coordinates{}) return chief;
        // Retain the original paraxial start on ordinary fields. At large
        // field angles it may miss the first face or encounter TIR.
        auto s=refine(beam,target,{target[0]/scale,target[1]/scale_y});
        if (s.converged) return s;
        auto retry=refine(beam,target,chief.converged ? chief.input : Coordinates{});
        retry.iterations+=s.iterations;
        retry.recovered=retry.converged;
        retry.initial_status=s.status;
        retry.failed_surface=s.failed_surface;
        if (retry.residual>s.residual) {
            s.iterations=retry.iterations;
            return s;
        }
        return retry;
    }
};

template<bool geometry_only>
inline void centre_on_chief(Summary& result, const Illumination& beam, const std::vector<Face>& faces,
                            double launch, double incident, const std::optional<StopAimer>& aimer = {}) {
    // Compute moments about the chief to avoid subtracting the square of
    // a large image height from a nearly identical second moment.
    if (beam.tilted || faces.front().pose) {
        if (aimer && !aimer->chief.converged) return;
        double z=launch;
        Ray chief=aimer ? aimer->start(aimer->chief.input,incident,z) : beam.start(0.,0.,incident);
        for (std::size_t j=0; j<faces.size() && chief.status==detected; ++j)
            chief=step<geometry_only>(faces[j],j,j+1==faces.size(),z,chief);
        if (chief.status==detected) {
            result.chief_x=chief.x;
            result.chief_y=chief.y;
        }
    }
}

inline void launch_strip(Columns& out, const Illumination& beam, double launch, double pupil,
                         double incident, const Coordinates* points, std::size_t count,
                         std::size_t first, std::size_t n) {
    for (std::size_t i=0; i<n; ++i) {
        const auto [u,v] = points ? points[first+i] : optomech::sunflower(first+i,count);
        out.write(i,beam.start(u*pupil/2,v*pupil/2,incident),launch);
    }
}

// Saved pupil strips at the entrance to a perturbation's first untraced face.
struct Resume {
    const Columns* columns=nullptr;
    std::size_t face=0;
};

// Balance the final group over all batches, keeping the strip merge order
// and respecting the user's limit. Cap image scratch per active worker.
inline std::size_t batch_limit(std::size_t count,std::size_t limit,std::size_t workers,bool image) {
    auto cap=std::min(limit,std::size_t(262144));
    if (image && workers>1) cap=std::min(cap,std::min(workers,std::size_t(16))*16384);
    if (cap<strip || count<=cap) return std::min(count,cap);
    cap-=cap%strip;
    const auto groups=1+(count-1)/cap;
    const auto balanced=1+(count-1)/groups;
    return ((balanced+strip-1)/strip)*strip;
}

template<bool geometry_only=false>
inline Summary trace(const std::vector<Face>& faces, double launch, double pupil, double power,
                     double wavelength_nm, std::size_t count, std::size_t batch_size, std::size_t workers,
                     double* output = nullptr, optomech::Image* image = nullptr, std::size_t offset = 0,
                     double* sphere = nullptr, MeritSample* merit = nullptr,
                     std::array<double,2> field_deg = {}, const Coordinates* pupil_cache=nullptr,
                     Resume saved={}, std::optional<double> object_distance={}, std::size_t stop_index=0,
                     double stop_radius=0., double* aim_detail=nullptr) {
    if (faces.empty() || !count || !batch_size || !workers)
        throw std::invalid_argument("Expected ordered faces and positive ray, batch and worker counts");
    if (geometry_only && (output || image || sphere || merit))
        throw std::invalid_argument("Geometry-only tracing supports summaries only");
    batch_size=batch_limit(count,batch_size,workers,image!=nullptr);
    // Merge in fixed global groups even when a user batch ends inside a group.
    const bool collect = batch_size >= strip;
    std::vector<Summary> partial(collect ? (batch_size+strip-1)/strip : 0);
    // A single task already visits pixels in launch order.
    const bool buffered = image && batch_size >= parallel_threshold && workers > 1;
    std::vector<Contribution> hits(buffered ? batch_size : 0);
    Summary pending;
    Summary result;
    const double incident = geometry_only ? 1. : power * (1. / count);
    const bool finite=object_distance && std::isfinite(*object_distance);
    if (finite) launch=faces.front().vertex-*object_distance;
    double height_scale=1.;
    const double entrance=object_distance ? pupil_z(faces,stop_index,&height_scale) : faces.front().vertex;
    double scale_y=height_scale;
    const bool split=object_distance && std::any_of(faces.begin(),faces.begin()+stop_index,
                                                     [](const Face& f){return bool(f.biconic);});
    const double entrance_y=split ? pupil_z(faces,stop_index,&scale_y,true) : entrance;
    const Illumination beam(field_deg, launch-entrance,finite,faces.front().index,launch-entrance_y);
    std::optional<StopAimer> aimer;
    if (stop_radius) {
        if (!object_distance || saved.columns) throw std::invalid_argument("Invalid aiming prescription");
        aimer.emplace(faces,stop_index,beam,launch,stop_radius,height_scale,scale_y);
    }
    const bool off_axis=beam.tilted || bool(faces.front().pose);
    if (off_axis) centre_on_chief<geometry_only>(result,beam,faces,launch,incident,aimer);
    transport::for_launch_batches(count, batch_size, [&](std::size_t first, std::size_t last) {
        std::atomic<std::size_t> next{0};
        const auto stop = last-first;
        parallel_for(stop, stop < parallel_threshold ? 1 : workers, [&](auto, auto) {
            Columns lanes[2];
            for (;;) {
                const auto base = next.fetch_add(strip, std::memory_order_relaxed);
                if (base >= stop) break;
                const auto n = std::min(strip, stop-base);
                std::size_t k = saved.face;
                if (saved.columns)
                    std::memcpy(&lanes[k%2],saved.columns+base/strip,sizeof(Columns));
                else if (!aimer)
                    launch_strip(lanes[0],beam,launch,pupil,incident,pupil_cache,count,first+base,n);
                // If any lane is exceptional, restart just this face from
                // intact input columns and classify each crossing separately.
                while (!aimer && k+1 < faces.size() && transmit_strip<geometry_only>(faces[k], n, lanes[k%2], lanes[1-k%2])) ++k;
                const auto& input = lanes[k%2];
                Summary local;
                for (std::size_t i=0; i<n; ++i) {
                    double z=launch;
                    Ray r;
                    if (aimer) {
                        const auto index=first+base+i;
                        const auto [u,v]=pupil_cache ? pupil_cache[index] : optomech::sunflower(index,count);
                        const auto aim=aimer->solve({u,v});
                        auto& stats=collect ? local : pending;
                        stats.max_iterations=std::max(stats.max_iterations,aim.iterations);
                        if (aim.converged) {
                            stats.recovered+=aim.recovered;
                            stats.max_residual=std::max(stats.max_residual,aim.residual);
                            r=aimer->start(aim.input,incident,z);
                        } else {
                            ++stats.failed;
                            r={0.,0.,0.,0.,0.,0.,0.,stop_index,aim_failed};
                        }
                        if (aim_detail) {
                            const double row[]={aim.input[0],aim.input[1],aim.hit[0],aim.hit[1],
                                                aim.residual,double(aim.iterations),double(aim.status),
                                                double(aim.initial_status),double(aim.failed_surface)};
                            std::copy_n(row,9,aim_detail+index*9);
                        }
                    } else {
                        z=input.z[i];
                        r=input.read(i);
                    }
                    for (auto j=k; j<faces.size() && r.status == detected; ++j) {
                        if (sphere && j+1 == faces.size()) {
                            // Reference sphere centred on the chief image point in air.
                            const double d = faces[j].vertex-z;
                            const double x=r.x-result.chief_x, y=r.y-result.chief_y;
                            sphere[first+base+i] = r.opl + std::sqrt(d*d + x*x + y*y);
                        }
                        r = step<geometry_only>(faces[j], j, j+1 == faces.size(), z, r);
                    }
                    auto relative=r;
                    if (off_axis) {
                        relative.x-=result.chief_x;
                        relative.y-=result.chief_y;
                    }
                    if (collect) local.record(relative);
                    else {
                        // Sub-strip batches run on one thread and can straddle a global strip.
                        pending.record(relative);
                        if ((first+base+i+1)%strip == 0 || first+base+i+1 == count) {
                            result.merge(pending);
                            pending = {};
                        }
                    }
                    if (image) {
                        auto index = optomech::Image::skipped;
                        if (r.status == detected && physics::I(r.surface) == image->surface)
                            index = image->pixel(offset+first+base+i, wavelength_nm, r.dz, r.x, r.y);
                        if (buffered) hits[base+i] = {index, r.power};
                        else image->accumulate(index, r.power);
                    }
                    if (merit) merit[first+base+i] = {r.x, r.y, r.power};
                    if (output) {
                        double* row = output + (first+base+i)*9;
                        const double values[]{r.x,r.y,r.dx,r.dy,r.dz,r.power,r.opl,double(r.surface),double(r.status)};
                        std::copy_n(values, 9, row);
                    }
                }
                if (collect) partial[base/strip] = local;
            }
        });
        if (collect) {
            for (std::size_t i=0; i<stop; i+=strip) result.merge(partial[i/strip]);
        }
        if (buffered) {
            for (std::size_t i=0; i<stop; ++i) image->accumulate(hits[i].pixel, hits[i].power);
        }
    });
    return result;
}
#endif // !OM_ORDERED_WIDTH
} // namespace om::ordered
