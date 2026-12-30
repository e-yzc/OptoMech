#pragma once
#include "field_core.h"
#include "reduction.h"
#include <algorithm>

namespace optomech::field {
using Matrix = std::array<Complex,4>;
using Vector = std::array<double,4>;
using Jacobian = std::array<double,16>;
constexpr double overlap_spacing = 2., tilt_target = .02;
constexpr int width_count = 7;

Complex sqrt_det(const Matrix& m);
struct Transfer {
    Matrix Q, M;
    Complex factor;
    bool regular;
};
Transfer transfer(const Matrix& Q, const Matrix& A, const Matrix& B, const Matrix& C, const Matrix& D);
struct Start {
    Complex amp;
    Matrix Q;
};
Start beamlet_start(const Launch& l, double width, double x, double y, double area);
struct Widths { double guess, lo, hi; };
Widths widths(const Launch& l, double path);
double footprint(const Launch& l, double width);
double tilt_error(const Matrix& q, double px, double py, double k);
double spread_error(const Matrix& q, double k, double reach, const double* unit, std::size_t count);

struct TrialRay {
    double x,y,area,weight,px,py;
    Jacobian J;
    bool kinked;
};
struct Candidate {
    Start launch;
    Transfer detector;
    double spread;
};
struct Selection {
    double width = 0, spread = 0, tilt = 0;
};
Candidate candidate(const Launch&, const TrialRay&, double width, double k,
                    const double* residuals, std::size_t neighbours);

// Score every width on the entire pupil. Store only the two weighted errors
// and write candidates directly into the caller's output columns. Only if no
// trial meets the target and the best one is earlier do we replay its rows.
template<class Read, class Write, class Residual>
Selection select_width(const Launch& l, std::size_t n, const Read& read, const Write& write,
                       const std::vector<double>& choices, const Residual& residual, std::size_t neighbours) {
    Selection best;
    std::vector<double> tilt(n), spread(n);
    const double k=2*3.14159265358979323846/l.wavelength_mm;
    auto run = [&](double width, bool score) {
        for (std::size_t i=0; i<n; ++i) {
            const auto& row=read(i);
            auto ray=candidate(l,row,width,k,neighbours ? residual(i) : nullptr,neighbours);
            write(i,ray);
            if (score) {
                spread[i]=row.weight*ray.spread;
                tilt[i]=row.kinked ? 0 : row.weight*tilt_error(ray.detector.Q,row.px,row.py,k);
            }
        }
    };
    for (double width : choices) {
        run(width,true);
        Selection trial{width,reduction::sum(0,n,[&](auto i){return spread[i];}),
                              reduction::sum(0,n,[&](auto i){return tilt[i];})};
        if (trial.tilt <= tilt_target) return trial;
        if (!best.width || std::max(trial.tilt,trial.spread) < std::max(best.tilt,best.spread))
            best=trial;
    }
    if (best.width != choices.back()) run(best.width,false);
    return best;
}
}
