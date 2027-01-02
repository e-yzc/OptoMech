#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <vector>

namespace om::transport { struct Packed; }
namespace optomech { struct Source; }

namespace optomech::field {
using Complex = std::complex<double>;

// Borrowed row-major columns. q, p and pts have two components, Q is 2x2.
// The Jones vectors, if present, give two complex components per beamlet.
// A point occupies stride complex slots starting at offset in E, twice that in dE.
struct Field {
    const double *q, *p, *opl;
    const Complex *Q, *c;
    double k;
    const double *pts;
    const Complex *pol, *paired;
    Complex *E, *dE;
    std::size_t n, stride, offset;
    // A continued sum carries raw spatial derivatives until the final batch.
    bool resume = false, finish = true;
};

// True for the regular-grid evaluator, false for direct summation.
bool evaluate(const Field& field, std::size_t count, std::size_t workers, bool grad);

// Launches are in the source frame. The sample is an XY point on the
// wavefront, or a transverse direction cosine for a far-field launch.
struct Launch {
    std::vector<double> pos, dir, weight, opl, sample, area;
    bool angle = false;
    double spacing = 0, wavelength_mm = 0, w = 0, curvature = 0, flat = 0, w0 = 0, z_waist = 0;
};

inline constexpr double truncation = 2.5;
// Trapezoid rule in squared radius.
inline double ring_area(std::size_t i, std::size_t n) { return i == 0 || i + 1 == n ? .5 : 1.; }

std::array<double, 5> gaussian_beam(double wavelength_nm, double diameter_mm, double waist_mm);
double first_optic(const Source& source, const om::transport::Packed& packed, bool* monitor_only=nullptr);
Launch launch(std::size_t n, double wavelength_nm, double diameter_mm, double waist_mm,
              double first_optic_mm, bool gaussian, const double* preview = nullptr);
} // namespace optomech::field
