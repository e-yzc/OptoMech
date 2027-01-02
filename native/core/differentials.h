#pragma once
#include "scene/scene.h"
#include <limits>

namespace optomech::field {
inline constexpr double eps_position = 1e-6, eps_direction = 1e-7, focus_eps = 1e-9;
struct LaunchRow {
    const Source* source = nullptr;
    const om::transport::Ray* ray = nullptr;
    bool polarized = false;
};

std::vector<om::transport::Ray> neighbours(const Scene&, const std::vector<LaunchRow>&, int role);
void launch_rays(const Source&, om::transport::Ray* out, int role,
                 std::size_t limit=std::numeric_limits<std::size_t>::max());
}
