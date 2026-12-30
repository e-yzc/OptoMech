#pragma once
#include "geometric.h"
#include "prescription.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace optomech {
std::string geometric_image(Scene&& scene, const std::string& detector,
                            const std::vector<std::string>& options, std::size_t workers, double pupil = 0.);

// The packaged driver handles commands outside the supported subset and
// supplies the established validation diagnostics for malformed requests.
template<class Char>
std::optional<std::string> try_irradiance(int argc, Char** argv, Records& records, std::size_t workers) {
    if (argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') return std::nullopt;
    try {
        std::vector<std::string> options;
        for (int i=4; i<argc; ++i) options.push_back(std::filesystem::path(argv[i]).u8string());
        std::ifstream in(std::filesystem::path(argv[2]), std::ios::binary);
        if (!in) return std::nullopt;
        std::string text(std::istreambuf_iterator<char>(in), {});
        if (in.bad()) return std::nullopt;
        auto root = parse_scene_yaml(text);
        double pupil = 0.;
        auto flag = std::find(options.begin(),options.end(),"--sequential");
        if (flag != options.end()) {
            options.erase(flag);
            auto spec = prescription(root);
            pupil = spec.pupil;
            root = parse_yaml(spec.bench());
        }
        return geometric_image(build_scene(root, records, true),
                               std::filesystem::path(argv[3]).u8string(), options, workers, pupil);
    } catch (const std::exception&) {
        return std::nullopt;
    }
}
} // namespace optomech
