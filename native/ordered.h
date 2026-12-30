#pragma once

#include "scene.h"
#include "intersection.h"
#include "interaction.h"
#include "parallel.h"
#include "reduction.h"
#include <atomic>

namespace om::ordered {
// All centred faces share the local frame (world Y, Z, X). The image plane
// is the final row. Its diameter is the same as in the converted bench.
struct Face {
    double vertex, curvature, radius_sq, index, ratio;
};

enum Status { detected, clipped, missed, tir };
struct Ray {
    double x, y, dx, dy, dz, power, opl;
    std::size_t surface;
    Status status;
};

inline Ray advance(const Face& f, std::size_t k, bool image, double& z, Ray r) {
    using namespace physics;
    auto [x, y, dx, dy, dz, power, opl, surface, status] = r;
    const double c = f.curvature, lz = z - f.vertex;
    auto [a, b, disc] = quadric_roots(x, y, lz, dx, dy, dz, c, 1., 1.);
    // A sphere also has a far sheet. Choose the first forward crossing
    // of the vertex sheet inside the physical aperture.
    double t = Infinity;
    bool outside = false;
    for (double d : {a, b}) {
        if (disc < 0 || !(d > 1e-9 && d < t) || c * (lz + d * dz) > 1.000001) continue;
        if (square(x + d * dx) + square(y + d * dy) <= f.radius_sq) t = d;
        else outside = true;
    }
    if (!std::isfinite(t))
        return {x, y, dx, dy, dz, 0, opl, k, outside ? clipped : missed};
    x += t * dx;
    y += t * dy;
    z += t * dz;
    opl += t * f.index;
    if (image)
        return {x, y, dx, dy, dz, power, opl, k, detected};

    // Incident-facing unit normal of the spherical cap (also a plane at c=0).
    double mx = c * x, my = c * y, mz = c * (z - f.vertex) - 1.;
    const double norm = std::sqrt(mx * mx + my * my + mz * mz);
    mx /= norm;
    my /= norm;
    mz /= norm;
    const double cosi = -(dz * mz + dx * mx + dy * my);
    if (cosi <= 0) return {x, y, dx, dy, dz, 0, opl, k, missed};
    const double sin2 = transmitted_sine_sq(f.ratio, cosi);
    if (sin2 > 1.) return {x, y, dx, dy, dz, 0, opl, k, tir};
    const double cost = std::sqrt(1. - sin2);
    power *= 1. - reflectance(cosi, cost, f.ratio, -1.);
    std::tie(dx, dy, dz) = transmit(dx, dy, dz, mx, my, mz, f.ratio, cosi, cost);
    const double length = std::sqrt(dz * dz + dx * dx + dy * dy);
    dx /= length;
    dy /= length;
    dz /= length;
    return {x, y, dx, dy, dz, power, opl, k, detected};
}

struct Summary {
    std::size_t counts[4]{};
    optomech::reduction::Accumulator weight, sx, sy, sr2, sopl;

    void record(const Ray& r) {
        ++counts[r.status];
        if (r.status != detected) return;
        weight.add(r.power);
        sx.add(r.power * r.x);
        sy.add(r.power * r.y);
        // Centred on-axis pupils have the chief at (0,0). Compute moments
        // about that fixed origin so batch boundaries cannot move the spot.
        sr2.add(r.power * (r.x*r.x + r.y*r.y));
        sopl.add(r.power * r.opl);
    }
};

// The caller can retain individual rays or feed a detector consumer. Summary
// mode alone uses a capped scratch array regardless of the launch count.
inline Summary trace(const std::vector<Face>& faces, double launch, double pupil, double power,
                     double wavelength_nm, std::size_t count, std::size_t batch_size, std::size_t workers,
                     double* output = nullptr, transport::HitSink* sink = nullptr, std::size_t offset = 0) {
    if (faces.empty() || !count || !batch_size || !workers)
        throw std::invalid_argument("Expected ordered faces and positive ray, batch and worker counts");
    batch_size = std::min({count, batch_size, std::size_t(262144)});
    std::vector<Ray> scratch(batch_size);
    Summary result;
    physics::I path = 0;
    for (std::size_t i = 1; i <= faces.size(); ++i)
        path = (path * transport::multiplier + i) % transport::modulus;
    const double incident = power * (1. / count);
    transport::for_launch_batches(count, batch_size, [&](std::size_t first, std::size_t last) {
        Ray* rows = scratch.data();
        std::atomic<std::size_t> next{0};
        const auto stop = last-first;
        parallel_for(stop, stop < 512 ? 1 : workers, [&](auto, auto) {
            // Process a cache-resident strip surface by surface. Independent
            // launches can overlap the square roots and divisions in refraction.
            constexpr std::size_t strip = 64;
            double z[strip];
            // Load balance clipped rays and workers with different speeds.
            for (;;) {
                const auto base = next.fetch_add(strip, std::memory_order_relaxed);
                if (base >= stop) break;
                const auto n = std::min(strip, stop-base);
                auto* ray = rows + base;
                for (std::size_t i=0; i<n; ++i) {
                    const auto [u, v] = optomech::sunflower(first+base+i, count);
                    ray[i] = {u*pupil/2, v*pupil/2, 0., 0., 1., incident, 0, 0, detected};
                    z[i] = launch;
                }
                for (std::size_t k=0; k<faces.size(); ++k)
                    for (std::size_t i=0; i<n; ++i)
                        if (ray[i].status == detected)
                            ray[i] = advance(faces[k], k, k+1 == faces.size(), z[i], ray[i]);
            }
        });
        for (std::size_t i = 0; i < last - first; ++i) {
            const auto& r = rows[i];
            result.record(r);
            if (output) {
                double* row = output + (first+i)*9;
                const double values[]{r.x, r.y, r.dx, r.dy, r.dz, r.power, r.opl, double(r.surface), double(r.status)};
                std::copy_n(values, 9, row);
            }
            if (sink && r.status == detected) {
                transport::Hit hit{{}, {}, offset + first+i, r.x, r.y, r.power, r.opl,
                                   {r.dx, r.dy, r.dz}, wavelength_nm, path, physics::I(r.surface)};
                hit.optical_path = path;
                sink->add(hit);
            }
        }
    });
    return result;
}
} // namespace om::ordered
