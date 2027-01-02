#pragma once
#include "tracing/geometric.h"
#include "sequential/prescription.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace optomech {
inline bool exchange_prescription(const std::filesystem::path& path,const std::string& data) {
    auto extension=path.extension().u8string();
    std::transform(extension.begin(),extension.end(),extension.begin(),
                   [](unsigned char c){return static_cast<char>(std::tolower(c));});
    return extension==".zmx" || extension==".zar" || extension==".seq" ||
           extension==".json" || data.find("sequential-surfaces")!=std::string::npos;
}

// The packaged driver handles commands outside the supported subset and
// supplies the established validation diagnostics for malformed requests.
template<class Char>
std::optional<std::string> try_image(int argc, Char** argv, Records& records, std::size_t workers) {
    if (argc < 4 || argv[2][0] == '-' || argv[3][0] == '-') return std::nullopt;
    try {
        std::vector<std::string> options;
        for (int i=4; i<argc; ++i) options.push_back(std::filesystem::path(argv[i]).u8string());
        std::ifstream in(std::filesystem::path(argv[2]), std::ios::binary);
        if (!in) return std::nullopt;
        std::string text(std::istreambuf_iterator<char>(in), {});
        if (in.bad()) return std::nullopt;
        auto flag = std::find(options.begin(),options.end(),"--sequential");
        if (flag!=options.end() && exchange_prescription(std::filesystem::path(argv[2]),text))
            return std::nullopt;
        auto root = parse_scene_yaml(text);
        if (std::filesystem::path(argv[1])=="physical")
            return physical_image(root,records,std::filesystem::path(argv[3]).u8string(),options,workers);
        double pupil = 0.;
        if (flag != options.end()) {
            options.erase(flag);
            auto spec = prescription(root);
            pupil = spec.pupil;
            root = parse_yaml(spec.bench());
        }
        return geometric_image(build_scene(root, records, LaunchMode::Batched),
                               std::filesystem::path(argv[3]).u8string(), options, workers, pupil);
    } catch (const std::exception&) {
        return std::nullopt;
    }
}
} // namespace optomech
