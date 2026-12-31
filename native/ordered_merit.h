#pragma once

#include "ordered.h"
#include <exception>
#include <new>

namespace om::ordered {
// A zero spread target uses signed deviations, retaining the slope at focus.
enum Measure { spot_radius, focal_position, effective_focal_length, opd_rms };
struct Objective {
    Measure measure;
    double target, weight;

    std::size_t rows(std::size_t rays) const {
        if (target == 0 && measure == spot_radius) return 2*rays;
        if (target == 0 && measure == opd_rms) return rays;
        return 1;
    }
};

struct ParaxialRay {
    double height, slope; // reduced slope n*theta

    void propagate(const std::vector<Face>& faces, std::size_t first, std::size_t stop) {
        for (std::size_t i=first; i<stop; ++i) {
            const auto& f = faces[i];
            const double after = faces[i+1].index;
            slope -= (after - f.index)*f.curvature*height;
            if (i+2 < faces.size()) height += slope*(faces[i+1].vertex-f.vertex)/after;
        }
    }
};

inline std::pair<double,double> focal_lengths(const std::vector<Face>& faces) {
    ParaxialRay ray{1.,0.};
    ray.propagate(faces,0,faces.size()-1);
    if (ray.slope == 0) throw std::invalid_argument("Afocal prescription has no finite focal length");
    return {-ray.height/ray.slope, -1./ray.slope};
}

// With one free curvature c the outgoing ray is affine in c. Split it
// into the ray for a plane interface and the response to unit curvature.
inline double focal_radius(std::vector<Face>& faces, std::size_t k, bool back, double target) {
    faces[k].curvature=0;
    ParaxialRay base{1.,0.};
    base.propagate(faces,0,k);
    ParaxialRay response{0.,(faces[k].index-faces[k+1].index)*base.height};
    base.propagate(faces,k,faces.size()-1);
    response.propagate(faces,k,faces.size()-1);
    const double a=(back ? base.height : 1.)+target*base.slope;
    const double b=(back ? response.height : 0.)+target*response.slope;
    if (a==0 || b==0) throw std::invalid_argument("Singular focal_constraint, choose another dependent radius");
    return -b/a;
}

inline void residuals(const std::vector<Face>& faces, double launch, double pupil, std::size_t rays,
                      std::size_t batch, std::size_t workers, const std::vector<Objective>& goals,
                      double* residual, double* measured, std::array<double,2> field,const Coordinates* pupil_cache,
                      Resume saved={}) {
    bool opd = false, focus = false, individual = false;
    for (const auto& goal : goals) {
        opd |= goal.measure == opd_rms;
        focus |= goal.measure == focal_position || goal.measure == effective_focal_length;
        individual |= goal.rows(rays) > 1;
    }
    std::vector<MeritSample> detail(opd || individual ? rays : 0);
    std::vector<double> sphere(opd ? rays : 0);
    const auto summary = trace(faces, launch, pupil, 1., 0., rays, batch, workers,
                               nullptr, nullptr, 0, opd ? sphere.data() : nullptr,
                               detail.empty() ? nullptr : detail.data(), field,pupil_cache,saved);
    const auto [w, x, y, rms, opl] = summary.metrics();
    if (!(w > 0) || summary.counts[detected] != rays)
        throw std::invalid_argument("Optimization requires an unvignetted pupil without misses or total internal reflection");
    double values[4]{rms};
    if (focus) std::tie(values[focal_position], values[effective_focal_length]) = focal_lengths(faces);
    if (opd) {
        const double chief = sphere[0];
        const double piston = optomech::reduction::sum(0, rays, [&](auto i) {
            return detail[i].weight*(sphere[i]-chief);
        }) / w;
        for (auto& value : sphere) value = value - chief - piston;
        values[opd_rms] = std::sqrt(optomech::reduction::sum(0, rays, [&](auto i) {
            return detail[i].weight*sphere[i]*sphere[i];
        }) / w);
    }
    for (const auto& goal : goals) {
        *measured++ = values[goal.measure];
        if (goal.rows(rays) == 1) {
            *residual++ = std::sqrt(goal.weight)*(values[goal.measure]-goal.target);
        } else {
            for (std::size_t i=0; i<rays; ++i) {
                const auto weight = std::sqrt(goal.weight*detail[i].weight/w);
                if (goal.measure == spot_radius) {
                    *residual++ = weight*(detail[i].x-x);
                    *residual++ = weight*(detail[i].y-y);
                } else *residual++ = weight*sphere[i];
            }
        }
    }
}

// One immutable set of nominal ray states per Jacobian, field and wavelength.
// Compare the actual tables since a dependent radius can change upstream of
// the variable. Stop before any asphere whose profile would also need comparing.
class PrefixBank {
    std::unique_ptr<Columns[]> data;
    std::vector<std::size_t> starts;
    std::size_t step=0, blocks=0;

    static bool same(const Face& a, const Face& b) {
        // Compare each scalar bitwise, including the sign of zero.
        auto equal=[](double x, double y) { return !std::memcmp(&x,&y,sizeof(x)); };
        return !a.profile && !b.profile && equal(a.vertex,b.vertex) && equal(a.curvature,b.curvature)
            && equal(a.radius_sq,b.radius_sq) && equal(a.index,b.index) && equal(a.ratio,b.ratio);
    }

public:
    PrefixBank(const std::vector<std::vector<Face>>& tables, double launch, double pupil,
               std::size_t rays, std::size_t batch, std::size_t workers, std::array<double,2> field,
               const Coordinates* points, bool forward, std::size_t jobs) {
        const auto& faces=tables.front();
        if (!points || batch<rays || faces.size()<=3) return;
        std::size_t last=0, skipped=0;
        starts.reserve(tables.size()/2);
        for (std::size_t j=1; j<tables.size(); j+=2) {
            const auto& left=tables[j];
            const auto& right=tables[j+1];
            if (right.size()!=faces.size() || (!forward && left.size()!=faces.size())) return;
            std::size_t k=0;
            while (k+1<faces.size() && same(faces[k],right[k]) && (forward || same(faces[k],left[k]))) ++k;
            // With all columns running together, a full retrace on the
            // critical path leaves no time to recover the cache setup cost.
            if (!k && jobs==tables.size()/2) return;
            starts.push_back(k);
            last=std::max(last,k);
            skipped+=forward ? k : 2*k;
        }
        if (skipped<=last) return;

        // Increase checkpoint spacing for large pupils. The stored double
        // precision strips for this channel use at most 16 MiB.
        blocks=(rays+strip-1)/strip;
        const auto slots=(16*1024*1024)/(blocks*sizeof(Columns));
        if (!slots) return;
        step=1+last/(slots+1);
        const auto depth=last/step;
        data.reset(new (std::nothrow) Columns[blocks*depth]);
        if (!data) return;
        if (!capture(data.get(),faces,launch,pupil,rays,workers,field,points,blocks,step,depth))
            data.reset(); // Let the regular trace classify exceptional rays.
    }

    static bool capture(Columns* data, const std::vector<Face>& faces, double launch, double pupil,
                        std::size_t rays, std::size_t workers, std::array<double,2> field,
                        const Coordinates* points, std::size_t blocks, std::size_t step, std::size_t depth) {
        const Illumination beam(field,launch-faces.front().vertex);
        std::atomic<bool> invalid{false};
        parallel_for(blocks,rays<parallel_threshold ? 1 : workers,[&](auto begin,auto end) {
            Columns lanes[2];
            for (auto b=begin; b<end; ++b) {
                const auto n=std::min(strip,rays-b*strip);
                launch_strip(lanes[0],beam,launch,pupil,1./rays,points,rays,b*strip,n);
                for (std::size_t k=0; k<depth*step; ++k) {
                    if (!transmit_strip<false>(faces[k],n,lanes[k%2],lanes[1-k%2])) {
                        invalid=true;
                        return;
                    }
                    if ((k+1)%step==0)
                        std::memcpy(&data[(k/step)*blocks+b],&lanes[1-k%2],sizeof(Columns));
                }
            }
        });
        return !invalid;
    }

    Resume get(std::size_t j) const {
        if (!data) return {};
        const auto group=starts[j]/step;
        if (!group) return {};
        return {data.get()+(group-1)*blocks,group*step};
    }
};

// The first table is the nominal design. Successive validated table pairs are
// the left and right perturbations. Forward columns use the nominal residual
// in place of the left perturbation and can have a negative span at a bound.
inline void equations(const std::vector<std::vector<Face>>& tables, double launch, double pupil,
                      std::size_t rays, std::size_t batch, std::size_t workers,
                      const std::vector<Objective>& goals, std::size_t rows, const double* spans,
                      double* result, double* measured, std::array<double,2> field, std::size_t stride,
                      const Coordinates* pupil_cache, bool forward=false, Resume fixed={}) {
    // With an accepted trial the caller already has the nominal residual.
    if (measured) residuals(tables[0], launch, pupil, rays, batch, workers, goals, result, measured, field,pupil_cache,fixed);
    const auto variables = tables.size()/2;
    if (!variables) return;
    // Dispatching both signs of every variable to the ray pool is costly
    // for short batches. For longer batches keep the cores on one trace,
    // especially if there are only two columns to share.
    const auto size = batch_limit(rays,batch,workers,false);
    const auto cutoff = parallel_threshold * (variables > 2 ? 4 : 2);
    // Bound simultaneous scratch to 1 MiB, including the worst case with
    // individual samples, OPD reference sphere and per-strip summaries.
    const auto bytes = (rows + goals.size())*sizeof(double) + rays*(sizeof(MeritSample)+sizeof(double))
                       + ((size+strip-1)/strip)*sizeof(Summary);
    const auto jobs = size <= cutoff ? std::min({workers,variables,1048576/bytes}) : 1;
    const auto inner = jobs > 1 ? 1 : workers;
    const PrefixBank bank(tables,launch,pupil,rays,size,workers,field,fixed.columns ? nullptr : pupil_cache,forward,jobs);
    std::atomic<std::size_t> next{0};
    auto columns = [&](std::size_t& j) {
        std::vector<double> other(forward ? 0 : rows), scratch(goals.size());
        for (; j<variables; j=jobs>1 ? next.fetch_add(1,std::memory_order_relaxed) : j+1) {
            auto* column = result + (j+1)*stride;
            const auto saved=fixed.columns ? fixed : bank.get(j);
            if (!forward) {
                if (!(spans[j] > 0)) throw std::invalid_argument("Jacobian needs a positive trial interval");
                residuals(tables[2*j+1],launch,pupil,rays,batch,inner,goals,other.data(),scratch.data(),field,pupil_cache,saved);
            }
            residuals(tables[2*j+2],launch,pupil,rays,batch,inner,goals,column,scratch.data(),field,pupil_cache,saved);
            const auto* left=forward ? result : other.data();
            for (std::size_t i=0; i<rows; ++i) column[i] = (column[i]-left[i])/spans[j];
        }
    };
    if (jobs <= 1) {
        std::size_t j=0;
        return columns(j);
    }
    // Exceptions cannot cross dispatch, OpenMP or std::execution boundaries.
    // Report the first invalid perturbation in the original variable order.
    std::vector<std::exception_ptr> failures(variables);
    parallel_for(jobs, jobs, [&](auto, auto) {
        auto j=next.fetch_add(1,std::memory_order_relaxed);
        if (j>=variables) return;
        try { columns(j); }
        catch (...) { failures[j] = std::current_exception(); }
    });
    for (const auto& failure : failures) {
        if (failure) std::rethrow_exception(failure);
    }
}
} // namespace om::ordered
