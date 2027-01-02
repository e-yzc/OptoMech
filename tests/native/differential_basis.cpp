#include "core/differentials.h"
#include "wave/polarization.h"
#include <cmath>
#include <iostream>

int main() {
    using namespace optomech;
    Scene scene;
    scene.polarized = true;
    auto& s = scene.sources.emplace_back();
    s.axis = {1., 0., 0.};
    s.wave = true;
    s.count = 1;
    s.power = 1.;
    s.polarization = Jones{1., 0.};
    s.launch.pos = {0., 0., 0.};
    // A skew ray distinguishes the projected-X and LP01 launch bases.
    s.launch.dir = {.1, .15, std::sqrt(1. - .01 - .0225)};
    s.launch.weight = {1.};
    s.launch.opl = {0.};
    om::transport::Ray ray{};
    std::vector<field::LaunchRow> rows{{&s, &ray, true}};
    for (bool reciprocal : {false, true}) {
        s.reciprocal_basis = reciprocal;
        for (int role = 1; role <= 4; ++role) {
            auto rays = field::neighbours(scene, rows, role);
            const auto& r = rays.at(0);
            auto expected = launch_basis(r.dir, frame_from_axis(s.axis), reciprocal).first;
            auto [rx, ix, ry, iy, rz, iz] = r.field;
            std::array<Complex, 3> field{Complex(rx, ix), Complex(ry, iy), Complex(rz, iz)};
            for (int i = 0; i < 3; ++i) {
                if (!(std::abs(field[i] - expected[i]) < 1e-13)) {
                    std::cerr << "Wrong launch basis for role " << role << ", LP01=" << reciprocal << '\n';
                    return 1;
                }
            }
        }
    }
}
