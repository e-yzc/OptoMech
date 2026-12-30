#pragma once

#include "ordered.h"
#include <exception>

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
                      double* residual, double* measured, std::array<double,2> field,const Coordinates* pupil_cache) {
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
                               detail.empty() ? nullptr : detail.data(), field,pupil_cache);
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

// The first table is the nominal design. Successive validated table pairs are
// the left and right perturbations, one pair per free variable.
inline void equations(const std::vector<std::vector<Face>>& tables, double launch, double pupil,
                      std::size_t rays, std::size_t batch, std::size_t workers,
                      const std::vector<Objective>& goals, std::size_t rows, const double* spans,
                      double* result, double* measured, std::array<double,2> field, std::size_t stride,
                      const Coordinates* pupil_cache) {
    // With an accepted trial the caller already has the nominal residual.
    if (measured) residuals(tables[0], launch, pupil, rays, batch, workers, goals, result, measured, field,pupil_cache);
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
    std::atomic<std::size_t> next{0};
    auto columns = [&](std::size_t& j) {
        std::vector<double> other(rows), scratch(goals.size());
        for (; j<variables; j=jobs>1 ? next.fetch_add(1,std::memory_order_relaxed) : j+1) {
            auto* column = result + (j+1)*stride;
            if (!(spans[j] > 0)) throw std::invalid_argument("Jacobian needs a positive trial interval");
            residuals(tables[2*j+1], launch, pupil, rays, batch, inner, goals, other.data(), scratch.data(), field,pupil_cache);
            residuals(tables[2*j+2], launch, pupil, rays, batch, inner, goals, column, scratch.data(), field,pupil_cache);
            for (std::size_t i=0; i<rows; ++i) column[i] = (column[i]-other[i])/spans[j];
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
