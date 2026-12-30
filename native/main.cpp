#include "geometric.h"
#include "records.h"
#include "prescription.h"
#include "image_cli.h"
#include <cstdio>
#include <filesystem>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <thread>
#ifdef OPTOMECH_COMPLETE_CLI
#include "catalog_files.h"
#include <cstdint>
std::filesystem::path runtime_directory();
#ifdef _WIN32
int run_runtime(wchar_t** argv);
#else
int run_runtime(char** argv);
#endif
#endif

namespace {
struct Entry { std::string_view key, value; };
#include "records.inc"

#ifdef OPTOMECH_COMPLETE_CLI
// An audit can update an installed YAML file. On any change let the ordinary
// catalog loader validate the new records and recompute the audit summaries.
bool listing_current(bool glass = false) {
    try {
        auto root = runtime_directory();
        if (!std::filesystem::exists(root)) return true;  // standalone embedded catalog
#ifdef _WIN32
        root /= "Lib";
#else
        root /= "lib/python3.12";
#endif
        Files files;
        root /= "site-packages/optomech/parts";
        if (glass) {
            std::ifstream in(root / "materials.yaml", std::ios::binary);
            if (!in) return false;
            files.emplace_back("materials.yaml", std::string(std::istreambuf_iterator<char>(in), {}));
        } else scan((root / "catalog").u8string().c_str(), files);
        std::sort(files.begin(), files.end());
        std::uint64_t hash = 14695981039346656037ULL;
        for (const auto& [name, data] : files) {
            for (const auto* field : {&name, &data}) {
                for (unsigned char c : *field) hash = (hash ^ c) * 1099511628211ULL;
                hash *= 1099511628211ULL;  // NUL separator
            }
        }
        return hash == (glass ? glass_fingerprint : listing_fingerprint);
    } catch (const std::runtime_error&) {
        return false;
    }
}

template<class Char>
int list_parts(int argc, Char** argv) {
    // Leave help, unusual argparse spellings and syntax errors to the shared parser.
    std::string vendor;
    if (argc > 2) {
        auto option = std::filesystem::path(argv[2]).u8string();
        if (argc == 3 && option.rfind("--vendor=", 0) == 0)
            vendor = option.substr(9);
        else if (argc == 4 && option == "--vendor" && argv[3][0] != '-')
            vendor = std::filesystem::path(argv[3]).u8string();
        else return run_runtime(argv);
    }
    auto key = vendor;
    for (char& c : key) {
        if (c < 32 || c > 126) return run_runtime(argv);  // Unicode case folding
        if (c >= 'A' && c <= 'Z') c += 'a'-'A';
    }
    if (!listing_current()) return run_runtime(argv);
    bool first = true;
    for (const auto& row : listing) {
        if (argc > 2 && row.key != key) continue;
        std::cout << (first ? "{\n  \"parts\": [\n" : ",\n") << row.value;
        first = false;
    }
    if (first) {
        auto error = "unknown vendor '" + vendor + "'. Vendors in the catalog: " + listing_vendors;
        std::cout << "{\n  \"error\": " << optomech::quote(error) << "\n}\n";
        return 2;
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
#endif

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

using Path = std::filesystem::path;

template<class Char>
std::optional<std::string> sequential(int argc, Char** argv, optomech::Records& records) {
    std::size_t rays = 200, batch = 65536;
    bool export_only = false;
    Path input, bench;
    for (int i=2; i<argc; ++i) {
        auto arg = Path(argv[i]).u8string();
        if (arg == "--export-only") export_only = true;
        else if (arg == "--bench" && i+1<argc) {
            bench = argv[++i];
            if (bench.empty() || bench.u8string().front() == '-') return {};
        }
        else if ((arg == "--rays" || arg == "--batch-size") && i+1<argc) {
            auto value = Path(argv[++i]).u8string();
            auto end = value.data()+value.size();
            auto parsed = std::from_chars(value.data(),end,arg=="--rays" ? rays : batch);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return {};
        } else if (arg.empty() || arg[0]=='-' || !input.empty()) return {};
        else input = argv[i];
    }
    if (input.empty()) return {};
    if (export_only && bench.empty()) throw std::invalid_argument("--export-only needs --bench OUTPUT.yaml");
    std::ifstream in(input, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot read prescription '" + input.u8string() + "'");
    std::string data(std::istreambuf_iterator<char>(in), {});
    auto spec = optomech::prescription(optomech::parse_yaml(data));
    auto report = optomech::fixed_report(spec,records,rays,batch,workers(),export_only);
    if (!bench.empty()) {
        auto text = spec.bench() + "\n"; // JSON is also a YAML document.
#ifdef _WIN32
        auto file = _wfopen(bench.c_str(),L"wbx");
#else
        auto file = std::fopen(bench.c_str(),"wbx");
#endif
        if (!file) throw std::runtime_error("choose a new writable path for --bench");
        bool written = std::fwrite(text.data(),1,text.size(),file) == text.size();
        if (std::fclose(file) || !written) throw std::runtime_error("could not write bench file");
        report.pop_back();
        report += ",\"bench\":" + optomech::quote(bench.u8string()) + "}";
    }
    return report;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        optomech::Records records(
            [](const std::string& name){ return lookup(parts, name, false); },
            [](const std::string& name){ return lookup(materials, name, true); });
        if (argc >= 2 && (Path(argv[1]) == "sequential" || Path(argv[1]) == "irradiance")) {
            const bool fixed = Path(argv[1]) == "sequential";
#ifdef OPTOMECH_COMPLETE_CLI
            if (!listing_current(true) || (!fixed && !listing_current())) return run_runtime(argv);
#endif
            std::optional<std::string> result;
            try {
                result = fixed ? sequential(argc,argv,records) : optomech::try_irradiance(argc,argv,records,workers());
            } catch (const std::invalid_argument&) {
#ifdef OPTOMECH_COMPLETE_CLI
                // Python also supports YAML aliases and tagged input.
                if (std::filesystem::exists(runtime_directory())) return run_runtime(argv);
#endif
                throw;
            }
            if (result) {
                std::cout << *result << '\n';
                return 0;
            }
#ifndef OPTOMECH_COMPLETE_CLI
            throw std::invalid_argument("unsupported native arguments");
#endif
        }
#ifdef OPTOMECH_COMPLETE_CLI
        if (argc >= 2 && Path(argv[1]) == "parts") return list_parts(argc, argv);
        if (argc < 2 || Path(argv[1]) != "geometric")
            return run_runtime(argv);
        constexpr auto usage = "Usage: optomech geometric SCENE.yaml [--hits] [--ghosts N] [--no-field]";
#else
        constexpr auto usage = "Usage: optomech-native trace SCENE.yaml [--hits] [--ghosts N] [--no-field]\n"
                               "       optomech-native sequential FILE [--rays N] [--batch-size N] [--bench FILE] [--export-only]\n"
                               "       optomech-native irradiance SCENE.yaml DETECTOR [--bins X Y] [--batch-size N]";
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
        auto scene = optomech::build_scene(optomech::parse_yaml(data), records);
        std::cout << optomech::geometric_report(std::move(scene), options, workers()) << '\n';
    } catch (const std::exception& e) {
        std::cout << "{\"error\":" << optomech::quote(e.what()) << "}\n";
        return 2;
    }
}
