#pragma once
#include "scene.h"

namespace optomech::field {
inline constexpr double eps_position = 1e-6, eps_direction = 1e-7, focus_eps = 1e-9;
void launch_rays(const Source&, om::transport::Ray* out, int role);
}
