#pragma once
#include "scene.h"

namespace optomech {
struct ReportOptions {
    bool hits = false;
    bool no_field = false;
    std::optional<int> ghosts;
};
std::string geometric_report(Scene&& scene, const ReportOptions& options, std::size_t workers);
std::string physical_image(const Value& root, Records& records, const std::string& detector,
                           const std::vector<std::string>& options, std::size_t workers);
std::string geometric_image(Scene&& scene, const std::string& detector,
                            const std::vector<std::string>& options, std::size_t workers, double pupil = 0.);
std::string quote(const std::string& s);
}
