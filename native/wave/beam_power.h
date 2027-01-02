#pragma once
#include "wave/field_overlap.h"
#include <cstdint>
#include <vector>

namespace optomech::field {
using Int = std::int64_t;
struct Beamlets {
    const double *q, *p, *rq, *rp;
    const Complex *Q, *c, *lin, *constant, *pol;
    double k, cut;

    Complex overlap(size_t i, size_t j) const {
        Complex out = optomech::field::expanded_overlap(Q+4*i, lin+2*i, constant[i], c[i],
                                                          Q+4*j, lin+2*j, constant[j], c[j], k);
        if (!std::isfinite(out.real()) || !std::isfinite(out.imag())) out = 0;
        if (pol) out *= pol[2*i] * std::conj(pol[2*j]) + pol[2*i+1] * std::conj(pol[2*j+1]);
        return out;
    }

    bool near(size_t i, size_t j) const {
        auto close = [&](const double *x, const double *r) {
            const double dx = x[2*i] - x[2*j], dy = x[2*i+1] - x[2*j+1];
            return dx * dx + dy * dy <= cut * (r[i] * r[i] + r[j] * r[j]);
        };
        return close(q, rq) && close(p, rp);
    }
};


void reduce_pairs(const Beamlets& b, std::size_t n, const Int* left, const Int* right,
                  std::size_t pairs, const Int* wide, std::size_t nw, const unsigned char* small,
                  const unsigned char* selected, const Int* label, std::size_t m, const Int* support,
                  Complex* acc, std::size_t slices, std::size_t workers);

double coherence(double difference, double length, bool lorentzian);
void support_amplitudes(const double* passed, const double* kept, std::size_t n, double* amplitudes);
void radii(const Complex* Q, double k, double& rq, double& rp);

struct Candidates {
    std::vector<Int> left, right, wide;
    std::vector<unsigned char> narrow;
};
Candidates candidates(const double* q, const double* p, const double* rq, const double* rp,
                      std::size_t n, double cutoff, const unsigned char* selected, std::size_t budget);
std::vector<Int> launch_support(const Int* ray, const Int* piece, std::size_t n);
bool keep_held(const Complex* held, const Complex* resolved, std::size_t m, double lost);
double port_power(const Complex* gram, std::size_t m, double power);
double visibility(const Complex* gram, std::size_t m);
} // namespace optomech::field
