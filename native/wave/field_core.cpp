// Gaussian field superposition. Both evaluators accumulate beamlets in launch order.
#include "wave/field_core.h"
#include "wave/field_grid.h"
#include "tracing/intersection.h"
#include "core/reduction.h"
#include "scene/scene.h"

#include <cmath>
#include <stdexcept>

namespace optomech::field {
namespace {
constexpr double pi = 3.14159265358979323846;
using om::grid::product;

struct Evaluator : Field {
    // Each point belongs to one worker. Never split a coherent sum across workers.
    template <size_t Channels, bool Grad>
    void sum(size_t begin, size_t end) const {
        for (size_t j = begin; j < end; ++j) {
            Complex value[Channels]{}, ex[Channels]{}, ey[Channels]{};
            if (resume) {
                for (size_t h = 0; h < Channels; ++h) {
                    const size_t out = j * stride + offset + h;
                    value[h] = E[out];
                    if constexpr (Grad) {
                        ex[h] = dE[2*out];
                        ey[h] = dE[2*out+1];
                    }
                }
            }
            for (size_t i = 0; i < n; ++i) {
                const double dx = pts[2*j] - q[2*i], dy = pts[2*j+1] - q[2*i+1];
                const Complex xx = Q[4*i], xy = Q[4*i+1], yy = Q[4*i+3];
                const Complex gx = xx * dx + xy * dy, gy = xy * dx + yy * dy;
                const double px = p[2*i], py = p[2*i+1];
                const double phase = opl[i] + px * dx + py * dy + 0.5 * (gx.real() * dx + gy.real() * dy);
                const double decay = 0.5 * (gx.imag() * dx + gy.imag() * dy);
                const double radius = std::exp(-k * decay), angle = k * phase;
                const Complex t = product(c[i], {radius * std::cos(angle), radius * std::sin(angle)});
                for (size_t h = 0; h < Channels; ++h) {
                    Complex term = t;
                    if constexpr (Channels > 1)
                        term = product(t, (h < 2 ? pol : paired)[2*i + h%2]);
                    value[h] += term;
                    if constexpr (Grad) {
                        ex[h] += product(term, gx + px);
                        ey[h] += product(term, gy + py);
                    }
                }
            }
            for (size_t h = 0; h < Channels; ++h) {
                const size_t out = j * stride + offset + h;
                E[out] = value[h];
                if constexpr (Grad) {
                    dE[2*out] = finish ? ex[h] * Complex(0, k) : ex[h];
                    dE[2*out+1] = finish ? ey[h] * Complex(0, k) : ey[h];
                }
            }
        }
    }

    template <size_t Channels>
    void run(size_t count, size_t workers, bool grad) const {
        om::parallel_for(count, workers, [&](size_t begin, size_t end) {
            if (grad)
                sum<Channels, true>(begin, end);
            else
                sum<Channels, false>(begin, end);
        });
    }
};

} // namespace

bool evaluate(const Field& columns, std::size_t m, std::size_t workers, bool grad) {
    const Evaluator field{columns};
    const auto n = field.n, stride = field.stride;
    const auto *pol = field.pol, *paired = field.paired;
    const auto k = field.k;
    if (!workers || (paired && !pol) || field.offset > stride ||
        stride - field.offset < (paired ? 4u : pol ? 2u : 1u))
        throw std::invalid_argument("Invalid field layout or worker count");
    if (!field.resume && field.finish && !pol && stride == 1 && n >= 32 && m >= 32*32) {
        auto grid = grad ? om::field_grid<true> : om::field_grid<false>;
        if (grid(field.q, field.p, field.opl, field.Q, field.c, k, field.pts,
                 field.E, field.dE, n, m, workers))
            return true;
    }
    if (paired)
        field.run<4>(m, workers, grad);
    else if (pol)
        field.run<2>(m, workers, grad);
    else
        field.run<1>(m, workers, grad);
    return false;
}

// Source fields are sampled relative to the first optical surface, ignoring
// hardware obstructions. A monitor would need the pass-through rule as well.
double first_optic(const Source& source, const om::transport::Packed& p, bool* monitor_only) {
    using namespace physics;
    auto [x, y, z] = source.position;
    const auto [dx, dy, dz] = frame_from_axis(source.axis)[2];
    const I n = I(p.names.size());
    std::vector<double> clip(n);
    double total = 0;
    for (I i = 0; i <= n; ++i) {
        auto [distance, index] = nearest_ray(x, y, z, dx, dy, dz, n, 0, 1e-9, true,
            {p.sf.data(), {n, NF}}, {p.si.data(), {n, NI}}, {p.sa.data(), {n, p.n_asph}},
            {p.sp.data(), {n, p.n_poly, 2}}, {}, {clip.data(), {n}}, {});
        if (index < 0) {
            if (monitor_only) *monitor_only=i>0;
            return i ? total : distance;
        }
        total += distance;
        if (p.si[index * NI + I_KIND] != KIND_MONITOR) return total;
        x += dx * distance;
        y += dy * distance;
        z += dz * distance;
    }
    throw std::invalid_argument("monitor traversal did not terminate");
}

std::array<double, 5> gaussian_beam(double wavelength_nm, double diameter_mm, double waist_mm) {
    const double lam = wavelength_nm * 1e-6, w0 = diameter_mm/2;
    const double zr = pi * w0 * w0 / lam;
    const double z = -waist_mm, r = z / zr;
    return {lam, w0, zr, w0 * std::sqrt(1 + r*r), z / (z*z + zr*zr)};
}

Launch launch(std::size_t n, double wavelength_nm, double diameter_mm, double waist_mm,
              double first_optic_mm, bool gaussian, const double* preview) {
    if (!n || n > std::vector<double>().max_size()/3 || !(diameter_mm > 0 && wavelength_nm > 0))
        throw std::invalid_argument("invalid source size or wavelength");
    Launch l;
    l.wavelength_mm = wavelength_nm * 1e-6;
    double scale;
    if (gaussian) {
        auto [lam, w0, zr, radius, curvature] = gaussian_beam(wavelength_nm, diameter_mm, waist_mm);
        l.angle = std::abs(first_optic_mm - waist_mm) > 3 * zr;
        if (l.angle) {
            // Beyond three Rayleigh ranges the launch samples directions through the waist.
            scale = lam / (pi * w0);
            l.w0 = w0;
            l.z_waist = waist_mm;
        } else {
            scale = l.w = radius;
            l.curvature = curvature;
        }
    } else {
        scale = l.flat = diameter_mm/2;
    }
    const double trunc = gaussian ? truncation : 1.;
    l.spacing = trunc * scale * std::sqrt(pi / n);
    l.pos.resize(n*3);
    l.dir.resize(n*3);
    l.weight.resize(n);
    l.opl.resize(n);
    l.sample.resize(n*2);
    l.area.resize(n);
    for (std::size_t i=0; i<n; ++i) {
        auto xy = preview ? std::array<double, 2>{preview[2*i]/trunc, preview[2*i+1]/trunc}
                          : sunflower(i,n);
        const double x = l.sample[2*i] = xy[0] * trunc * scale;
        const double y = l.sample[2*i+1] = xy[1] * trunc * scale;
        const double r2 = x*x + y*y;
        const double dx = l.dir[3*i] = l.angle ? x : x*l.curvature;
        const double dy = l.dir[3*i+1] = l.angle ? y : y*l.curvature;
        const double dz = l.dir[3*i+2] = std::sqrt(1 - (dx*dx + dy*dy));
        if (!(dz > 0)) throw std::invalid_argument("invalid paraxial source direction");
        l.pos[3*i] = l.angle ? -waist_mm*x / dz : x;
        l.pos[3*i+1] = l.angle ? -waist_mm*y / dz : y;
        l.opl[i] = l.angle ? -waist_mm / dz : 0.5 * l.curvature * r2;
        l.area[i] = preview ? 1. : ring_area(i,n);
        l.weight[i] = l.area[i] * (gaussian ? std::exp(-2 * r2 / (scale*scale)) : 1.);
    }
    double total = reduction::sum(0,n,[&](auto i){ return l.weight[i]; });
    for (auto& w : l.weight) w /= total;
    return l;
}
} // namespace optomech::field
