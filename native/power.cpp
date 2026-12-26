// Overlap integrals and deterministic pair reduction, matching wave.power._pair_kernel.
#include "buffers.h"
#include "complex_math.h"
#include "parallel.h"

#include <nanobind/stl/optional.h>

#include <cmath>
#include <complex>
#include <limits>
#include <optional>

namespace nb = nanobind;
namespace {
using om::Array;
using Complex = std::complex<double>;
using Int = std::int64_t;
using Index = Array<const Int, -1>;
using Mask = Array<const bool, -1>;
using XY = Array<const double, -1, 2>;
using Jones = Array<const Complex, -1, 2>;
constexpr double pi = 3.14159265358979323846;

Complex gouy_root(Complex z) {
    double phase = std::arg(z);
    if (phase < -pi / 2) phase += 2 * pi;
    return std::polar(std::sqrt(std::abs(z)), 0.5 * phase);
}

struct Beamlets {
    const double *q, *p, *rq, *rp;
    const Complex *Q, *c, *lin, *constant, *pol;
    double k, cut;

    Complex overlap(size_t i, size_t j) const {
        const Complex ik(0, k);
        auto diff = [](const Complex *x, size_t i, size_t j) { return x[i] - std::conj(x[j]); };
        const Complex a = -ik * diff(Q, 4*i, 4*j);
        const Complex cc = -ik * diff(Q+1, 4*i, 4*j);
        const Complex d = -ik * diff(Q+3, 4*i, 4*j);
        const Complex v0 = ik * diff(lin, 2*i, 2*j);
        const Complex v1 = ik * diff(lin+1, 2*i, 2*j);
        const Complex e = ik * diff(constant, i, j);
        const Complex det = a * d - cc * cc;
        const Complex vSv = om::divide(d * v0 * v0 - 2.0 * cc * v0 * v1 + a * v1 * v1, det);
        const Complex half = (a + d) * 0.5;
        const Complex root = om::principal_root(half * half - det);
        const Complex den = gouy_root(half + root) * gouy_root(half - root);
        Complex out = om::divide(c[i] * std::conj(c[j]) * (2 * pi), den) * std::exp(0.5 * vSv + e);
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

void pair_kernel(XY q, XY p, Array<const Complex, -1, 2, 2> Q, Array<const Complex, -1> c,
                 Jones lin, Array<const Complex, -1> constant, Array<const double, -1> rq,
                 Array<const double, -1> rp, double k, Index I, Index J, Index wide,
                 Mask narrow, Mask of, bool has_of, Index label, size_t m, Index support,
                 double cut, Array<Complex, -1, -1> acc, std::optional<Jones> pol, size_t workers) {
    const size_t n = q.shape(0), slices = acc.shape(0);
    if (!workers || !slices || (m && m > std::numeric_limits<size_t>::max() / m) ||
        acc.shape(1) != (m ? m*m : n) || reinterpret_cast<std::uintptr_t>(acc.data()) % alignof(Complex))
        throw nb::value_error("Expected positive workers and aligned pair accumulators of the correct width");
    auto check = [&](const auto &x, size_t rows) {
        if (x.shape(0) != rows || reinterpret_cast<std::uintptr_t>(x.data()) % alignof(decltype(*x.data())) ||
            om::overlaps(x, acc))
            throw nb::value_error("Expected aligned pair inputs of matching length disjoint from accumulators");
    };
    check(q, n); check(p, n); check(Q, n); check(c, n); check(lin, n); check(constant, n);
    check(rq, n); check(rp, n); check(narrow, n); check(of, n); check(label, n); check(support, n);
    check(I, I.size()); check(J, I.size()); check(wide, wide.size());
    if (pol) check(*pol, n);
    if (!n) {
        if (I.size() || wide.size()) throw nb::value_error("Empty beamlet set has no pairs");
        return;
    }
    const Beamlets b{q.data(), p.data(), rq.data(), rp.data(), Q.data(), c.data(), lin.data(),
                     constant.data(), pol ? pol->data() : nullptr, k, cut};
    const auto *selected = reinterpret_cast<const unsigned char *>(of.data());
    const auto *small = reinterpret_cast<const unsigned char *>(narrow.data());
    nb::gil_scoped_release release;
    auto check_bounds = [](const Index &x, size_t limit) {
        for (size_t t = 0; t < x.size(); ++t)
            if (x.data()[t] < 0 || size_t(x.data()[t]) >= limit)
                throw nb::value_error("Pair index or path label out of range");
    };
    check_bounds(I, n); check_bounds(J, n); check_bounds(wide, n);
    if (m) check_bounds(label, m);

    // Partition by accumulator row, not by worker, to preserve reduction order.
    om::parallel_for(slices, workers, [&](size_t begin, size_t end) {
        for (size_t s = begin; s < end; ++s) {
            Complex *row = acc.data() + s * acc.shape(1);
            auto add = [&](size_t i, size_t j) {
                if (support.data()[i] != support.data()[j] || !b.near(i, j)) return;
                const Complex o = b.overlap(i, j);
                if (!m) {
                    row[i] += o.real();
                    row[j] += o.real();
                } else {
                    row[label.data()[i] * m + label.data()[j]] += o;
                    row[label.data()[j] * m + label.data()[i]] += std::conj(o);
                }
            };
            for (size_t t = s * I.size() / slices; t < (s+1) * I.size() / slices; ++t)
                add(I.data()[t], J.data()[t]);
            for (size_t w = s * wide.size() / slices; w < (s+1) * wide.size() / slices; ++w) {
                const size_t i = wide.data()[w];
                for (size_t j = 0; j < n; ++j) {
                    if (j == i || (!small[j] && j < i)) continue;
                    if (has_of && !selected[i] && !selected[j]) continue;
                    add(i, j);
                }
            }
            for (size_t i = s * n / slices; i < (s+1) * n / slices; ++i)
                if (!has_of || selected[i])
                    row[m ? label.data()[i] * (m+1) : i] += b.overlap(i, i).real();
        }
    });
}
} // namespace

void bind_power(nb::module_ &m) {
    using namespace nb::literals;
    m.def("pair_kernel", &pair_kernel, "q"_a.noconvert(), "p"_a.noconvert(), "Q"_a.noconvert(),
          "c"_a.noconvert(), "lin"_a.noconvert(), "constant"_a.noconvert(), "rq"_a.noconvert(),
          "rp"_a.noconvert(), "k"_a, "I"_a.noconvert(), "J"_a.noconvert(), "wide"_a.noconvert(),
          "narrow"_a.noconvert(), "of"_a.noconvert(), "has_of"_a, "label"_a.noconvert(),
          "m"_a, "support"_a.noconvert(), "cut"_a, "acc"_a.noconvert(), "pol"_a.none().noconvert(), "workers"_a);
}
