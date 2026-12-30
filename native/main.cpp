#include "geometric.h"
#include "records.h"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <thread>
#ifdef _WIN32
#include <filesystem>
#endif
#ifdef OPTOMECH_COMPLETE_CLI
#ifdef _WIN32
int run_runtime(wchar_t** argv);
#else
int run_runtime(char** argv);
#endif
#endif

namespace {
struct Entry { std::string_view key, value; };
#include "records.inc"

template<std::size_t N>
std::string lookup(const Entry (&rows)[N], std::string key, bool material) {
    for (char& c : key) if (c >= 'a' && c <= 'z') c -= 'a'-'A';
    if (material) {
        key.erase(std::remove_if(key.begin(), key.end(), [](char c) {
            return std::string_view("-_ \t\r\n\v\f").find(c) != std::string_view::npos;
        }), key.end());
        if (key == "AIR" || key == "VACUUM") return {};
    }
    auto it = std::lower_bound(std::begin(rows), std::end(rows), key,
        [](const Entry& row, std::string_view k) { return row.key < k; });
    if (it == std::end(rows) || it->key != key)
        throw std::invalid_argument((material ? "unknown material " : "unknown part ") + key);
    return std::string(it->value);
}

unsigned workers() {
    unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    if (const char* env = std::getenv("OPTOMECH_NUM_THREADS")) {
        unsigned limit = 0;
        const char* end = env + std::char_traits<char>::length(env);
        auto parsed = std::from_chars(env, end, limit);
        if (!limit || parsed.ptr != end || parsed.ec != std::errc{})
            throw std::invalid_argument("OPTOMECH_NUM_THREADS must be a positive integer");
        return std::min(cores, limit);
    }
    return cores;
}

#ifdef _WIN32
using Path = std::filesystem::path;
#else
using Path = std::string;
#endif
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
#ifdef OPTOMECH_COMPLETE_CLI
        if (argc < 2 || Path(argv[1]) != "geometric")
            return run_runtime(argv);
        constexpr auto usage = "Usage: optomech geometric SCENE.yaml [--hits] [--ghosts N] [--no-field]";
#else
        constexpr auto usage = "Usage: optomech-native trace SCENE.yaml [--hits] [--ghosts N] [--no-field]";
#endif
        if ((argc == 2 && Path(argv[1]) == "--help") ||
            (argc == 3 && (Path(argv[1]) == "trace" || Path(argv[1]) == "geometric")
                       && (Path(argv[2]) == "--help" || Path(argv[2]) == "-h"))) {
            std::cout << usage << "\nRay transport, polarization, ghost rays and Gaussian fields. No collision checks.\n";
            return 0;
        }
        if (argc < 3 || (Path(argv[1]) != "trace" && Path(argv[1]) != "geometric"))
            throw std::invalid_argument(usage);
        Path path;
        optomech::ReportOptions options;
        for (int i = 2; i < argc; ++i) {
            if (Path(argv[i]) == "--hits") options.hits = true;
            else if (Path(argv[i]) == "--no-field") options.no_field = true;
            else if (Path(argv[i]) == "--ghosts") {
                if (++i == argc) throw std::invalid_argument(usage);
                if (argv[i][0] < '0' || argv[i][0] > '8' || argv[i][1])
                    throw std::invalid_argument("ghosts must be an integer from 0 to 8");
                options.ghosts = argv[i][0] - '0';
            }
            else if (path.empty()) path = argv[i];
            else throw std::invalid_argument(usage);
        }
        if (path.empty()) throw std::invalid_argument(usage);
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open scene file");
        std::string data(std::istreambuf_iterator<char>(in), {});
        optomech::Records records(
            [](const std::string& name){ return lookup(parts, name, false); },
            [](const std::string& name){ return lookup(materials, name, true); });
        auto scene = optomech::build_scene(optomech::parse_yaml(data), records);
        std::cout << optomech::geometric_report(std::move(scene), options, workers()) << '\n';
    } catch (const std::exception& e) {
        std::cout << "{\"error\":" << optomech::quote(e.what()) << "}\n";
        return 2;
    }
}
