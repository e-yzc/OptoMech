#include "scalar_grid.h"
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
    m.def("scalar_launch", [](std::size_t n, double pitch, double power, double radius,
                             double phase, bool gaussian, std::size_t workers) {
        if (!n || n>2048 || !(radius>0) || !(pitch>0) || !(power>=0) || !workers)
            throw nb::value_error("Invalid source grid");
        om::Owned<std::complex<double>> out(n,n);
        {
            nb::gil_scoped_release release;
            optomech::scalar::launch(out.data(),n,pitch,power,radius,phase,gaussian,workers);
        }
        return out.array();
    });
    m.def("ideal_phase", [](om::Array<const double,-1,-1> x, om::Array<const double,-1,-1> y,
                           double focal, double nm) {
        const auto n=x.shape(0);
        om::check_rows(n,x,y);
        if (!n || n>2048 || x.shape(1)!=n || y.shape(1)!=n || !focal || !(nm>0))
            throw nb::value_error("Invalid ideal phase grid");
        om::Owned<double> out(n,n);
        {
            nb::gil_scoped_release release;
            for (std::size_t i=0;i<n*n;++i)
                out[i]=optomech::scalar::lens_phase(x.data()[i],y.data()[i],focal,nm);
        }
        return out.array();
    }, "x"_a.noconvert(), "y"_a.noconvert(), "focal"_a, "nm"_a);
    m.def("angular_step", [](om::Array<const std::complex<double>, -1, -1> input, std::size_t size,
                              double phase, double ratio, double distance, double width, std::size_t workers) {
        const auto n = input.shape(0);
        om::check_rows(input.shape(1),input);
        if (n<8 || n>size || size>2048 || !workers)
            throw nb::value_error("Expected a square grid and padding to at most 2048 samples");
        om::Owned<std::complex<double>> out(n,n);
        optomech::scalar::Sampling s;
        {
            nb::gil_scoped_release release;
            s=optomech::scalar::advance(input.data(),out.data(),n,size,phase,ratio,distance,width,workers);
        }
        return nb::make_tuple(out.array(),s.spectrum.high,s.spectrum.wrapped,s.spectrum.evanescent,s.edge);
    }, "input"_a.noconvert(), "size"_a, "phase"_a, "ratio"_a, "distance"_a, "width"_a, "workers"_a);
}
