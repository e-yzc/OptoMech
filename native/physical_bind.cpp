#include "angular_transfer.h"
#include "fresnel_sampling.h"
#include "owned.h"
#include <nanobind/stl/tuple.h>

namespace nb = nanobind;

template <class T>
static auto sampling(om::Array<const T, -1, -1> field, om::Array<const double, -1> x,
                     om::Array<const double, -1> phase, std::size_t workers) {
    const auto n = field.shape(1);
    om::check_rows(n, field, x, phase);
    if (!n || n > 2048 || !workers)
        throw nb::value_error("Expected a square field of 1 to 2048 samples and positive worker count");
    nb::gil_scoped_release release;
    auto result = optomech::fresnel_sampling(field.data(), x.data(), phase.data(), n, workers);
    return std::make_tuple(result.radius_sq, result.aliased);
}

void bind_physical(nb::module_& m) {
    using namespace nb::literals;
    m.def("fresnel_sampling", &sampling<double>, "field"_a.noconvert(), "x"_a.noconvert(),
          "phase"_a.noconvert(), "workers"_a);
    m.def("fresnel_sampling", &sampling<std::complex<double>>, "field"_a.noconvert(), "x"_a.noconvert(),
          "phase"_a.noconvert(), "workers"_a);
    m.def("transpose_field", [](om::Array<std::complex<double>, -1, -1> field, std::size_t workers) {
        const auto n = field.shape(0);
        om::check_rows(field.shape(1), field);
        if (!n || n > 2048 || !workers)
            throw nb::value_error("Expected a square field and positive worker count");
        nb::gil_scoped_release release;
        // Each task owns a diagonal block and its matching off-diagonal
        // pairs. Interleave long and short rows to balance their work.
        auto* data = field.data();
        constexpr std::size_t block = 32;
        const auto blocks = (n + block - 1) / block;
        om::parallel_for(blocks, workers, [&](auto start, auto stop) {
            for (auto i = start; i < stop; ++i) {
                const auto row = (i % 2 ? blocks - 1 - i/2 : i/2) * block;
                for (std::size_t col = 0; col <= row; col += block)
                    for (auto y = row; y < std::min(n, row+block); ++y)
                        for (auto x = col; x < std::min(y, col+block); ++x)
                            std::swap(data[y*n+x], data[x*n+y]);
            }
        });
    }, "field"_a.noconvert(), "workers"_a);
    m.def("angular_transfer", [](om::Array<std::complex<double>, -1, -1> spectrum, double phase,
                                 double wavelength_over_pitch, double distance, double width, std::size_t workers) {
        const auto size = spectrum.shape(0);
        om::check_rows(spectrum.shape(1), spectrum);
        if (!size || size > 2048 || !workers)
            throw nb::value_error("Expected a nonempty square FFT of at most 2048 samples and positive worker count");
        nb::gil_scoped_release release;
        auto energy = optomech::angular_transfer(spectrum.data(), size, phase, wavelength_over_pitch, distance,
                                                 width, workers);
        return std::make_tuple(energy.high, energy.wrapped, energy.evanescent);
    }, "spectrum"_a.noconvert(), "phase"_a, "wavelength_over_pitch"_a, "distance"_a, "width"_a, "workers"_a);
}
