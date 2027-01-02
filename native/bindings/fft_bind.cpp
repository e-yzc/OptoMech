#include "wave/fft.h"
#include "bindings/owned.h"

void bind_fft(nanobind::module_& m) {
    using namespace nanobind::literals;
    auto bind = [&](const char* name, auto transform) {
        m.def(name, [transform](om::Array<std::complex<double>, -1, -1> field, bool inverse, std::size_t workers) {
            om::check_rows(field.shape(0), field);
            nanobind::gil_scoped_release release;
            transform(field.data(), field.shape(0), field.shape(1), inverse, workers);
        }, "field"_a.noconvert(), "inverse"_a, "workers"_a);
    };
    bind("fft_rows", om::fft_rows);
    bind("fft2", om::fft2);
}
