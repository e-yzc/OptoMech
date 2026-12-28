// Gaussian field superposition. Both evaluators accumulate beamlets in launch order.
#include "buffers.h"
#include "field_grid.h"
#include "parallel.h"
#include <nanobind/stl/optional.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <optional>

namespace nb = nanobind;
namespace {
using Complex = std::complex<double>;
// Use the reference real arithmetic even for exceptional inputs. This also
// avoids the platform complex multiplication helper in the inner loop.
inline Complex product(Complex a, Complex b) {
    return {a.real() * b.real() - a.imag() * b.imag(),
            a.real() * b.imag() + a.imag() * b.real()};
}

using om::Array;
using om::overlaps;
using XY = Array<const double, -1, 2>;
using Jones = Array<const Complex, -1, 2>;

struct Field {
    const double *q, *p, *opl;
    const Complex *Q, *c;
    double k;
    const double *pts;
    const Complex *pol, *paired;
    Complex *E, *dE;
    size_t n, stride, offset;

    // Each point belongs to one worker. Never split a coherent sum across workers.
    template <size_t Channels, bool Grad>
    void sum(size_t begin, size_t end) const {
        for (size_t j = begin; j < end; ++j) {
            Complex value[Channels]{}, ex[Channels]{}, ey[Channels]{};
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
                    dE[2*out] = ex[h] * Complex(0, k);
                    dE[2*out+1] = ey[h] * Complex(0, k);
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

// Return the selected evaluator for numerical regression tests.
bool field_sum(XY q, XY p, Array<const double, -1> opl, Array<const Complex, -1, 2, 2> Q,
               Array<const Complex, -1> c, double k, XY pts, bool grad,
               Array<Complex, -1, -1> E, Array<Complex, -1, -1, 2> dE,
               std::optional<Jones> pol, std::optional<Jones> paired, size_t offset, size_t workers) {
    const size_t n = q.shape(0), m = pts.shape(0), stride = E.shape(1);
    const size_t channels = paired ? 4 : pol ? 2 : 1;
    if (!workers || (paired && !pol))
        throw nb::value_error("Expected positive worker count and a Jones vector for each paired copy");
    if (p.shape(0) != n || opl.shape(0) != n || Q.shape(0) != n || c.shape(0) != n ||
        (pol && pol->shape(0) != n) || (paired && paired->shape(0) != n))
        throw nb::value_error("Beamlet row counts must match");
    if (E.shape(0) != m || offset > stride || stride - offset < channels ||
        dE.shape(0) != (grad ? m : 0) || dE.shape(1) != (grad ? stride : 0))
        throw nb::value_error("Incorrect field output dimensions");
    auto check_input = [&](const auto &a) {
        if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(double) || overlaps(a, E) || overlaps(a, dE))
            throw nb::value_error("Expected aligned field inputs disjoint from outputs");
    };
    check_input(q);
    check_input(p);
    check_input(opl);
    check_input(Q);
    check_input(c);
    check_input(pts);
    if (pol) check_input(*pol);
    if (paired) check_input(*paired);
    if (reinterpret_cast<std::uintptr_t>(E.data()) % alignof(Complex) ||
        reinterpret_cast<std::uintptr_t>(dE.data()) % alignof(Complex) || overlaps(E, dE))
        throw nb::value_error("Expected aligned disjoint field outputs");

    Field field{q.data(), p.data(), opl.data(), Q.data(), c.data(), k, pts.data(),
                pol ? pol->data() : nullptr, paired ? paired->data() : nullptr,
                E.data(), dE.data(), n, stride, offset};
    nb::gil_scoped_release release;
    if (!pol && stride == 1 && n >= 32 && m >= 32*32) {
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
} // namespace

void bind_field(nb::module_ &m) {
    using namespace nb::literals;
    m.def("field_sum", &field_sum, "q"_a.noconvert(), "p"_a.noconvert(), "opl"_a.noconvert(),
          "Q"_a.noconvert(), "c"_a.noconvert(), "k"_a, "pts"_a.noconvert(), "grad"_a,
          "E"_a.noconvert(), "dE"_a.noconvert(), "pol"_a.none().noconvert(),
          "paired"_a.none().noconvert(), "offset"_a, "workers"_a);
}
