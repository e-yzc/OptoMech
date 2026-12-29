#pragma once
#include "scene.h"

namespace optomech {
std::string geometric_report(const Scene& scene, bool hits, std::size_t workers);
std::string quote(const std::string& s);
}
