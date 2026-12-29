#pragma once
#include "scene.h"

namespace optomech {
struct ReportOptions {
    bool hits = false;
    bool no_field = false;
    std::optional<int> ghosts;
};
std::string geometric_report(Scene&& scene, const ReportOptions& options, std::size_t workers);
std::string quote(const std::string& s);
}
