#pragma once
#include "scene/scene.h"

namespace optomech {
inline constexpr char thermal_reference_note[] =
    "Traced reference geometry only. Run optomech thermal to evaluate the temperature cases.";
struct ReportOptions {
    bool hits = false;
    bool no_field = false;
    std::optional<int> ghosts;
};
om::transport::Result trace_bench(Scene&, om::transport::Params&);
std::string geometric_report(Scene&& scene, const ReportOptions& options, std::size_t workers);
std::string physical_image(const Value& root, Records& records, const std::string& detector,
                           const std::vector<std::string>& options, std::size_t workers);
std::string geometric_image(Scene&& scene, const std::string& detector,
                            const std::vector<std::string>& options, std::size_t workers, double pupil = 0.);
std::string quote(const std::string& s);
std::string cell_fit_json(const CellFit&);
std::string interface_datums_json(const Scene&);
}
