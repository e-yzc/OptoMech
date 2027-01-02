#pragma once
#include "wave/beam_path.h"

namespace optomech::field {
using Neighbours = std::array<int,6>;
void apply_phase(const Launch&, const Source&, Beam&, const std::vector<std::array<Complex,4>>& M,
                 const std::vector<Neighbours>& arrivals);
}

namespace optomech::phase {
using Matrix = std::array<field::Complex,4>;
inline constexpr double pi = 3.14159265358979323846;
inline constexpr double focus_margin = pi / 4;

// G^T M removes the turn of the image from the transfer, preserving the Gouy
// phase. G's second column changes handedness after an odd reflection.
inline Matrix turned(const Matrix& m, double x, double y, bool odd) {
    double norm = std::hypot(x,y);
    if (norm > 0) { x /= norm; y /= norm; }
    const double p = odd ? -1. : 1.;
    Matrix result;
    for (int j=0; j<2; ++j) {
        result[j] = x*m[j]+y*m[j+2];
        result[j+2] = -p*y*m[j] + p*x*m[j+2];
    }
    return result;
}

// A splitter reflection contributes i and other reflections -1. A tracked
// Jones vector already carries those phases. The branch ratio contributes
// another power of i, applied exactly relative to the brightest beamlet.
int reflection_turn(const Matrix& m, const Matrix& turn, int reflections, int splits, bool fixed);
inline constexpr int invalid_turn = 8;
inline field::Complex rotate(field::Complex c, int turns) {
    switch ((turns+8)&3) {
        case 1: return {-c.imag(),c.real()};
        case 2: return -c;
        case 3: return {c.imag(),-c.real()};
        default: return c;
    }
}
bool focus_flip(const Matrix& turn, double centre);
}
