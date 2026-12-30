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

inline std::pair<double,double> focal_lengths(const std::vector<Face>& faces) {
    // Propagate a parallel unit-height ray with reduced slope n*theta.
    double height = 1., slope = 0.;
    for (std::size_t i=0; i+1<faces.size(); ++i) {
        const auto& f = faces[i];
        const double after = faces[i+1].index;
        slope -= (after - f.index)*f.curvature*height;
        if (i+2 < faces.size()) height += slope*(faces[i+1].vertex-f.vertex)/after;
    }
    if (slope == 0) throw std::invalid_argument("Afocal prescription has no finite focal length");
    return {-height/slope, -1./slope};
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
    // Small pupils run serially inside trace. Give each task independent
    // Jacobian columns instead. Cap aggregate extra row storage at 1 MiB.
    const auto jobs = rays < parallel_threshold ? std::min(workers, std::max<std::size_t>(1, 131072/rows)) : 1;
    auto columns = [&](std::size_t first, std::size_t stop) {
        std::vector<double> other(rows), scratch(goals.size());
        for (auto j=first; j<stop; ++j) {
            auto* column = result + (j+1)*stride;
            if (!(spans[j] > 0)) throw std::invalid_argument("Jacobian needs a positive trial interval");
            residuals(tables[2*j+1], launch, pupil, rays, batch, workers, goals, other.data(), scratch.data(), field,pupil_cache);
            residuals(tables[2*j+2], launch, pupil, rays, batch, workers, goals, column, scratch.data(), field,pupil_cache);
            for (std::size_t i=0; i<rows; ++i) column[i] = (column[i]-other[i])/spans[j];
        }
    };
    if (jobs <= 1 || variables == 1) return columns(0, variables);
    // Exceptions cannot cross dispatch, OpenMP or std::execution boundaries.
    // Report the first invalid perturbation in the original variable order.
    std::vector<std::exception_ptr> failures(variables);
    parallel_for(variables, jobs, [&](auto first, auto stop) {
        try { columns(first, stop); }
        catch (...) { failures[first] = std::current_exception(); }
    });
    for (const auto& failure : failures) {
        if (failure) std::rethrow_exception(failure);
    }
}
} // namespace om::ordered
