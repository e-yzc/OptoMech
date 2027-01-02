// Overlap integrals and deterministic pair reduction.
#include "wave/beam_power.h"
#include "bindings/owned.h"

#include <nanobind/stl/optional.h>

#include <algorithm>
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

nb::tuple pair_terms(XY q, XY p, Array<const Complex, -1, 2, 2> Q, Array<const double, -1> opl) {
    const size_t n = q.shape(0);
    om::check_rows(n, q, p, Q, opl);
    om::Owned<Complex> lin(n, 2), constant(n);
    {
        nb::gil_scoped_release release;
        for (size_t i = 0; i < n; ++i)
            constant[i] = optomech::field::pair_terms(q.data()+2*i, p.data()+2*i, Q.data()+4*i,
                                                       opl(i), lin.data()+2*i);
    }
    return nb::make_tuple(lin.array(), constant.array());
}

using optomech::field::Beamlets;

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

    optomech::field::reduce_pairs(b, n, I.data(), J.data(), I.size(), wide.data(), wide.size(), small,
                                  has_of ? selected : nullptr, label.data(), m, support.data(),
                                  acc.data(), slices, workers);
}

auto indices(std::vector<Int>&& values) {
    auto data = std::make_unique<std::vector<Int>>(std::move(values));
    if (data->empty()) data->reserve(1);
    const size_t n = data->size();
    nb::capsule owner(data.get(), [](void* p) noexcept { delete static_cast<std::vector<Int>*>(p); });
    return nb::ndarray<nb::numpy, Int>(data.release()->data(), {n}, owner);
}

nb::tuple power_candidates(XY q, XY p, Array<const Complex,-1,2,2> Q, double k,
                           double cutoff, std::optional<Mask> of, size_t budget) {
    const size_t n = q.shape(0);
    om::check_rows(n,q,p,Q);
    om::Owned<double> rq(n), rp(n);
    if (of) om::check_rows(n,*of);
    optomech::field::Candidates result;
    om::Owned<bool> narrow(n);
    {
        nb::gil_scoped_release release;
        for (size_t i = 0; i < n; ++i)
            optomech::field::radii(Q.data()+4*i,k,rq[i],rp[i]);
        result = optomech::field::candidates(q.data(),p.data(),rq.data(),rp.data(),n,cutoff,
            of ? reinterpret_cast<const unsigned char*>(of->data()) : nullptr,budget);
        std::copy(result.narrow.begin(),result.narrow.end(),narrow.data());
    }
    return nb::make_tuple(indices(std::move(result.left)),indices(std::move(result.right)),
                          indices(std::move(result.wide)),narrow.array(),rq.array(),rp.array());
}

using Gram = Array<const Complex,-1,-1>;
size_t square(Gram gram) {
    om::check_rows(gram.shape(1),gram);
    return gram.shape(0);
}
} // namespace

void bind_power(nb::module_ &m) {
    using namespace nb::literals;
    m.def("power_candidates", &power_candidates, "q"_a.noconvert(), "p"_a.noconvert(),
          "Q"_a.noconvert(), "k"_a, "cutoff"_a, "of"_a.none().noconvert(), "budget"_a);
    m.def("support_amplitudes", [](Array<const double,-1> passed, Array<const double,-1> kept) {
        om::check_rows(passed.size(),passed,kept);
        om::Owned<double> out(passed.size());
        optomech::field::support_amplitudes(passed.data(),kept.data(),passed.size(),out.data());
        return out.array();
    });
    m.def("coherence", [](Array<const double,-1> delta, double length, bool lorentzian) {
        om::check_rows(delta.size(),delta);
        om::Owned<double> out(delta.size());
        for (size_t i = 0; i < delta.size(); ++i)
            out[i] = optomech::field::coherence(delta(i),length,lorentzian);
        return out.array();
    });
    m.def("launch_support", [](Index ray, Index piece) {
        om::check_rows(ray.size(),ray,piece);
        std::vector<Int> labels;
        {
            nb::gil_scoped_release release;
            labels = optomech::field::launch_support(ray.data(),piece.data(),ray.size());
        }
        return indices(std::move(labels));
    });
    m.def("keep_held", [](Gram held, Gram resolved, double lost) {
        size_t n = square(held);
        if (square(resolved) != n) throw nb::value_error("Expected matching Gram matrices");
        nb::gil_scoped_release release;
        return optomech::field::keep_held(held.data(),resolved.data(),n,lost);
    });
    m.def("port_power", [](Gram gram, double power) {
        return optomech::field::port_power(gram.data(),square(gram),power);
    });
    m.def("visibility", [](Gram gram) {
        return optomech::field::visibility(gram.data(),square(gram));
    });
    m.def("pair_terms", &pair_terms, "q"_a.noconvert(), "p"_a.noconvert(),
          "Q"_a.noconvert(), "opl"_a.noconvert());
    m.def("pair_kernel", &pair_kernel, "q"_a.noconvert(), "p"_a.noconvert(), "Q"_a.noconvert(),
          "c"_a.noconvert(), "lin"_a.noconvert(), "constant"_a.noconvert(), "rq"_a.noconvert(),
          "rp"_a.noconvert(), "k"_a, "I"_a.noconvert(), "J"_a.noconvert(), "wide"_a.noconvert(),
          "narrow"_a.noconvert(), "of"_a.noconvert(), "has_of"_a, "label"_a.noconvert(),
          "m"_a, "support"_a.noconvert(), "cut"_a, "acc"_a.noconvert(), "pol"_a.none().noconvert(), "workers"_a);
}
