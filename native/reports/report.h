#pragma once
#include "scene/scene.h"
#include "tracing/spot.h"
#include <functional>

namespace optomech {
const std::map<std::string, double>& default_depths();
// One illuminated branch. An absent fit asks the caller for a more general
// wavelength- or rank-aware fit. No detector columns are retained.
struct RayReport {
    Spot spot;
    std::optional<double> waves;
};
RayReport ray_report(std::size_t n, const double* x, const double* y, const double* direction,
                     const double* power, const double* opl, const double* nm, bool fit);
std::string ray_json(std::size_t crossings, const RayReport& r, bool fit, double pixel_um=0);
std::string missed_message(const std::string& name, std::optional<double> nearest);
std::string stop_message(const std::string& name, const std::string& reason, std::size_t count,
                         double power, double total, double diameter, bool bezel);
std::string clipped_message(const std::string& name, const std::string& opening, std::size_t count,
                            double power, double total);
using ReportViewer = std::function<void(const Scene&, const om::transport::Result&)>;
std::string inline_report(Value root, Records& records, std::size_t workers, bool primitives,
                          int rays=0, int bounces=64, int ghosts=-1, ReportViewer viewer={},
                          bool allow_large=false, bool blocking=true);
void validate_plan(const Value& root, const Scene& scene);
std::string inline_optimize(Value& root, Records& records, std::size_t workers, const std::string& collision_mode,
                            int max_iterations, std::string* solved=nullptr, bool installed=false);
}
