#pragma once
#include "field_core.h"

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
    std::vector<Candidate> rays;
    double width = 0, spread = 0, tilt = 0;
};
Selection select_width(const Launch&, const std::vector<TrialRay>&, const std::vector<double>& widths,
                       const double* residuals, std::size_t neighbours);
}
