#pragma once

#include "core/reduction.h"
#include "tracing/transport.h"
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace optomech {
// Match linspace on each boundary. Include the final endpoint exactly.
inline void image_edges(double center, double size, std::size_t n, double* edge) {
    double lo = center-size/2, hi = center+size/2;
    if (!n || !(hi > lo) || !std::isfinite(hi-lo))
        throw std::invalid_argument("Invalid irradiance window");
    double step = (hi-lo)/n;
    edge[0] = lo;
    for (std::size_t i=1; i<=n; ++i) {
        edge[i] = i==n ? hi : lo+i*step;
        if (!(edge[i] > edge[i-1])) throw std::invalid_argument("Unresolvable pixel boundaries");
    }
}

inline std::pair<double,double> normalize_image(double* pixels, std::size_t n, double area) {
    if (!n || !(area > 0) || !std::isfinite(area))
        throw std::invalid_argument("Invalid pixel area or empty image");
    double binned = reduction::sum(0,n,[&](auto i){return pixels[i];});
    for (std::size_t i=0; i<n; ++i) pixels[i] /= area;
    return {binned,*std::max_element(pixels,pixels+n)};
}

struct PixelAxis {
    const double* edge;
    std::size_t count;
    bool closed;

    std::size_t bin(double x) const {
        if (!(x >= edge[0] && (closed ? x <= edge[count] : x < edge[count]))) return count;
        // Estimate on the regular grid, then check against the actual boundaries.
        // This keeps pixels shared by adjacent tiles identical even after rounding.
        const double pos = (x-edge[0]) / (edge[count]-edge[0]) * count;
        if (pos >= 0 && pos < count) {
            const auto k = static_cast<std::size_t>(pos);
            if (edge[k] <= x && x < edge[k+1]) return k;
        }
        return std::upper_bound(edge+1, edge+count, x) - (edge+1);
    }
};

struct PixelGrid {
    PixelAxis cols, rows;
    double *image;

    static constexpr std::size_t outside = std::numeric_limits<std::size_t>::max();

    std::size_t pixel(double x, double y) const {
        auto col = cols.bin(x), row = rows.bin(y);
        return col >= cols.count || row >= rows.count ? outside : row*cols.count + col;
    }
};

struct Image : om::transport::BinnedSink {
    using I = om::transport::I;
    I surface{}, direction{};
    std::size_t first{}, stop{};
    double wavelength{};
    PixelGrid grid{};
    reduction::Accumulator excluded;

    // A filtered hit contributes neither pixel power nor excluded power.
    static constexpr std::size_t skipped = PixelGrid::outside - 1;

    std::size_t pixel(std::size_t id, double nm, double dz, double x, double y) const {
        if (id < first || id >= stop || (wavelength && nm != wavelength) ||
            (direction && !(direction * dz > 0))) return skipped;
        return grid.pixel(x, y);
    }

    bool outside(std::size_t index, double power) const {
        if (index < skipped) grid.image[index] += power;
        return index == PixelGrid::outside;
    }

    std::size_t locate(I face, std::size_t id, double nm, double dz, double x, double y) const override {
        return face == surface ? pixel(id, nm, dz, x, y) : skipped;
    }

    void accumulate(std::size_t index, double power) override {
        if (outside(index, power)) excluded.add(power);
    }

    void add(const om::transport::Hit &h) override {
        if (!h.order && h.surface == surface)
            accumulate(pixel(h.id, h.wavelength_nm, h.dir[2], h.x, h.y), h.power);
    }
};

// Visit hits in trace order. A repeated crossing can add to the same pixel,
// so parallel accumulation would change the rounding of its power.
inline double bin_power(std::size_t n, const double* x, const double* y, const double* power,
                        const Image::I* id, const double* nm, const double* dir, const Image& image) {
    std::vector<double> excluded;
    for (std::size_t i=0; i<n; ++i) {
        if (image.outside(image.pixel(id[i], nm[i], dir[3*i+2], x[i], y[i]), power[i])) {
            // Keep the pairwise reduction order of the original selected powers.
            excluded.push_back(power[i]);
        }
    }
    return reduction::sum(0, excluded.size(), [&](auto i) { return excluded[i]; });
}
} // namespace optomech
