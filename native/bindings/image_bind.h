#pragma once

#include "wave/irradiance.h"
#include "bindings/owned.h"
#include "tracing/transport.h"

namespace optomech {
// The tuple owns the contiguous source arrays throughout propagation.
inline Image make_image(nanobind::tuple args) {
    namespace nb = nanobind;
    Image out;
    if (args.size() != 10) throw nb::value_error("Expected ten image parameters");
    out.surface = nb::cast<Image::I>(args[0]);
    out.first = nb::cast<std::size_t>(args[1]);
    out.stop = nb::cast<std::size_t>(args[2]);
    out.wavelength = nb::cast<double>(args[3]);
    out.direction = nb::cast<Image::I>(args[4]);
    auto x = nb::cast<om::Array<const double, -1>>(args[5], false);
    auto y = nb::cast<om::Array<const double, -1>>(args[6], false);
    auto pixels = nb::cast<om::Array<double, -1, -1>>(args[9], false);
    if (x.size() < 2 || y.size() < 2 || pixels.shape(1) != x.size()-1 ||
        pixels.shape(0) != y.size()-1 ||
        om::overlaps(x, pixels) || om::overlaps(y, pixels))
        throw nb::value_error("Invalid image grid");
    om::check_rows(x.size(), x);
    om::check_rows(y.size(), y);
    om::check_rows(pixels.shape(0), pixels);
    out.grid = {{x.data(), x.size()-1, nb::cast<bool>(args[7])},
                {y.data(), y.size()-1, nb::cast<bool>(args[8])}, pixels.data()};
    return out;
}

inline double finish_image(const Image &im) { return im.excluded.value(); }
} // namespace optomech
