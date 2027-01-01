#include "tolerance.h"
#include "geometric.h"
#include "bill.h"
#include "embedded.h"
#include "prescription.h"
#include "image_cli.h"
#include "report.h"
#include "stream_cli.h"
#include <cstdio>
#include <filesystem>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include "catalog_files.h"
#include <cstdint>
std::filesystem::path runtime_directory();
#ifdef _WIN32
int run_runtime(wchar_t** argv);
#else
int run_runtime(char** argv);
#endif

namespace optomech::inspect { int serve(const std::filesystem::path&,Records&,std::size_t,bool); }

namespace {
// Keep machine-readable stdout unchanged when auditing dispatch decisions.
template<class Char>
int fallback(Char** argv, const char* reason="command or options require the complete driver") {
    if (const auto* strict=std::getenv("OPTOMECH_REQUIRE_NATIVE"); strict && std::string_view(strict)=="1")
        throw std::invalid_argument(std::string("native execution required: ")+reason);
    if (const auto* debug=std::getenv("OPTOMECH_DEBUG_RUNTIME"); debug && std::string_view(debug)=="1")
        std::cerr<<"OptoMech: bundled runtime: "<<reason<<'\n';
    if (!std::filesystem::exists(runtime_directory()))
        throw std::invalid_argument(std::string(reason)+". Use the Tools package for editing, PNG and MCP, or CAD for solid checks and STEP");
    return run_runtime(argv);
}

bool core_only() {
    const auto home=runtime_directory();
    const auto tag=home.parent_path()/"share/optomech/runtime.id";
    if (!std::filesystem::exists(tag)) return !std::filesystem::exists(home);
    if (!std::filesystem::exists(home)) return true;
    std::string expected,actual;
    if (!(std::ifstream(tag)>>expected) || !(std::ifstream(home/"core.id")>>actual) ||
        expected.size()!=64 || expected!=actual)
        throw std::runtime_error("Install the matching OptoMech runtime archive or remove the mismatched runtime");
    return false;
}

std::filesystem::path runtime_site() {
#ifdef _WIN32
    return runtime_directory() / "Lib/site-packages";
#else
    return runtime_directory() / "lib/python3.12/site-packages";
#endif
}

// An audit can update an installed YAML file. On any change let the ordinary
// catalog loader validate the new records and recompute the audit summaries.
bool listing_current(bool glass = false) {
    try {
        if (!std::filesystem::exists(runtime_directory())) return true;  // standalone embedded catalog
        auto root = runtime_site() / "optomech/parts";
        Files files;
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
int audit_dimensions(int argc, Char** argv) {
    if (!listing_current()) return fallback(argv);
    std::vector<const Entry*> selection;
    std::set<std::string> seen;
    for (int i=2; i<argc; ++i) {
        auto key=std::filesystem::path(argv[i]).u8string();
        if (key.empty() || key.front()=='-') {
            return fallback(argv);
        }
        if (!seen.insert(key).second) continue;
        for (char& c : key) if (c>='a' && c<='z') c-='a'-'A';
        auto row=std::find_if(std::begin(dimensions),std::end(dimensions),
                              [&](const Entry& e){ return e.key==key; });
        if (row==std::end(dimensions)) {
            return fallback(argv);
        }
        selection.push_back(row);
    }
    if (argc==2) for (const auto& row : dimensions) selection.push_back(&row);
    std::map<std::string,std::size_t> counts;
    std::cout << R"({"parts":[)";
    bool first=true;
    for (auto row : selection) {
        ++counts[dimension_status[row-dimensions]];
        std::cout << (first ? "" : ",") << row->value;
        first=false;
    }
    std::cout << R"(],"summary":{)";
    first=true;
    for (const auto& [status,count] : counts) {
        std::cout << (first ? "" : ",") << optomech::quote(status) << ':' << count;
        first=false;
    }
    std::cout << "}," << (dimension_meta+1) << '\n';
    return 0;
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
        else return fallback(argv);
    }
    auto key = vendor;
    for (char& c : key) {
        if (c < 32 || c > 126) return fallback(argv);  // Unicode case folding
        if (c >= 'A' && c <= 'Z') c += 'a'-'A';
    }
    if (!listing_current()) return fallback(argv);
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
std::string tolerance_command(int argc, Char** argv, optomech::Records& records) {
    std::uint64_t samples=0, seed=0, first=0;
    Path output;
    std::string search;
    bool details=false, selected=false, compensate=false;
    for (int i=3; i<argc; ++i) {
        auto key=Path(argv[i]).u8string();
        auto number=[&]() {
            if (++i==argc) throw std::invalid_argument("missing value for "+key);
            auto text=Path(argv[i]).u8string();
            std::uint64_t n=0;
            auto end=text.data()+text.size();
            auto parsed=std::from_chars(text.data(),end,n);
            if (parsed.ec!=std::errc{} || parsed.ptr!=end)
                throw std::invalid_argument("expected a nonnegative integer for "+key);
            return n;
        };
        if (key=="--seed") seed=number();
        else if (key=="--report") {
            if (!output.empty() || ++i==argc) throw std::invalid_argument("choose one report path");
            output=argv[i];
            if (output.extension()!=".html" && output.extension()!=".csv")
                throw std::invalid_argument("choose an .html or .csv tolerance report");
        }
        else if (key=="--details") details=true;
        else if (key=="--compensate") compensate=true;
        else {
            if (selected) throw std::invalid_argument("select one tolerance method");
            selected=true;
            if (key=="--monte-carlo") {
                samples=number();
                if (!samples) throw std::invalid_argument("expected positive sample count");
            } else if (key=="--replay") {
                first=number();
                samples=1;
                details=true;
            } else if (key=="--worst-case") search="worst_case";
            else if (key=="--robust-design") search="robust_design";
            else if (key=="--allocate") search="allocation";
            else if (key!="--sensitivity") throw std::invalid_argument("unknown option "+key);
        }
    }
    std::ifstream in(Path(argv[2]),std::ios::binary);
    if (!in) throw std::invalid_argument("cannot open tolerance study");
    auto root=optomech::parse_scene_yaml(std::string(std::istreambuf_iterator<char>(in), {}));
    bool thermal=Path(argv[1])=="thermal";
    if (thermal && argc!=3) throw std::invalid_argument("expected thermal FILE");
    optomech::tolerance::Study study(std::move(root),records,thermal);
    if (thermal) return study.sweep();
    auto result=search.empty() ? study.run(samples,samples ? seed : 0,first,details,workers(),compensate)
                               : study.search(search,seed,workers(),compensate);
    if (!output.empty()) {
        optomech::NewOutput file(output);
        file.write(optomech::tolerance::render_report(result,output.extension()==".csv" ? "csv" : "html"));
        file.finish();
    }
    return result;
}

// A report with no collision option keeps the selected edition's full CAD
// policy. The small executable reserves plain trace for its geometric report.
template<class Char>
std::optional<std::string> bench_command(int argc, Char** argv, optomech::Records& records, bool optimize) {
    std::string mode;
    Path output;
    int rays=0, bounces=64, maximum=40, ghosts=-1;
    bool blocking=true, installed=false, allow_large=false;
    for (int i=3; i<argc; ++i) {
        auto key=Path(argv[i]).u8string();
        if (key=="--collisions" || key=="--no-cad" || key=="--no-collisions") {
            if (!mode.empty()) return {};
            mode=key=="--no-collisions" ? "skipped" : "primitives";
        } else if (!optimize && key=="--allow-large") {
            allow_large=true;
        } else if (optimize && (key=="-o" || key=="--output")) {
            if (!output.empty() || ++i==argc || argv[i][0]=='-') return {};
            output=argv[i];
            if (output.empty() || std::filesystem::exists(output)) return {};
        } else if ((optimize && key=="--installed") || (!optimize && key=="--no-blocking")) {
            if (optimize) installed=true;
            else blocking=false;
            continue;
        } else {
            if (++i==argc) return {};
            auto arg=Path(argv[i]).u8string();
            int value;
            auto end=arg.data()+arg.size();
            auto parsed=std::from_chars(arg.data(),end,value);
            if (parsed.ec!=std::errc{} || parsed.ptr!=end || value<0) return {};
            if (optimize && key=="--max-iterations" && value>0) maximum=value;
            else if (!optimize && key=="--rays" && value>0) rays=value;
            else if (!optimize && key=="--max-bounces") bounces=value;
            else if (!optimize && key=="--ghosts" && value<=8) ghosts=value;
            else return {};
        }
    }
    if (mode.empty()) mode="skipped";
    std::ifstream in(Path(argv[2]),std::ios::binary);
    if (!in) throw std::invalid_argument("cannot open scene file");
    std::string text(std::istreambuf_iterator<char>(in), {});
    auto root=optomech::parse_scene_yaml(text);
    const bool hardware=root.has("table") || root.has("mount_defaults") || root.has("cages");
    bool uses_catalog=hardware || optimize;
    if (!uses_catalog) {
        for (const auto& el : root.get("elements").list()) if (el.has("part")) {
            uses_catalog=true;
            break;
        }
    }
    if (uses_catalog && !listing_current()) return {};
    if (optimize) {
        auto report=optomech::inline_optimize(root,records,workers(),mode,maximum,output.empty()?nullptr:&text,installed);
        if (!output.empty()) {
            report.pop_back();
            report+=",\"solved_scene\":"+optomech::quote(output.u8string())+"}";
            optomech::save_scene(output,text);
        }
        return report;
    }
    return optomech::inline_report(std::move(root),records,workers(),mode=="primitives",rays,bounces,
                                   ghosts,{},allow_large,blocking);
}

template<class Char>
std::optional<std::string> sequential(int argc, Char** argv, optomech::Records& records) {
    std::size_t rays = 200, batch = 65536;
    bool export_only = false, imaging=false, geometry_only=false;
    optomech::ImagingOptions options;
    auto number=[](const Path& value,double& v) {
        std::istringstream parser(value.u8string());
        parser.imbue(std::locale::classic());
        return (parser >> v) && parser.eof() && std::isfinite(v);
    };
    Path input, bench, solved;
    using Strategy=optomech::SequentialStrategy;
    std::optional<Strategy> strategy;
    std::optional<std::size_t> draft;
    std::vector<std::array<double,2>> fields;
    for (int i=2; i<argc; ++i) {
        auto arg = Path(argv[i]).u8string();
        if (arg == "--export-only") export_only = true;
        else if (arg=="--imaging") imaging=true;
        else if (arg=="--geometry-only") geometry_only=true;
        else if (arg=="--weights" || arg=="--defocus-mm") {
            auto& values=arg=="--weights" ? options.weights : options.offsets;
            values.clear();
            double x;
            while (i+1<argc && number(Path(argv[i+1]),x)) {
                values.push_back(x);
                ++i;
            }
            if (values.empty()) return {};
            imaging=true;
        }
        else if ((arg=="--trace-field-deg" || arg=="--field-deg") && i+2<argc) {
            std::array<double,2> field;
            for (auto& angle : field) if (!number(Path(argv[++i]),angle)) return {};
            if (arg=="--trace-field-deg") fields.push_back(field);
            else {
                options.field=field;
                imaging=true;
            }
        }
        else if (arg == "--draft-rays" && i+1<argc) {
            const auto value=Path(argv[++i]).u8string();
            auto end=value.data()+value.size();
            auto parsed=std::from_chars(value.data(),end,draft.emplace());
            if (parsed.ec!=std::errc{} || parsed.ptr!=end || *draft<2)
                throw std::invalid_argument("--draft-rays requires an integer of at least 2");
        }
        else if (arg == "--strategy" && i+1<argc) {
            const auto name=Path(argv[++i]).u8string();
            if (name=="active-set" || name=="v") strategy=Strategy::active_set;
            else if (name=="projected" || name=="classic") strategy=Strategy::projected;
            else if (name=="trust-region") strategy=Strategy::trust_region;
            else throw std::invalid_argument("Expected --strategy active-set, trust-region or projected");
        }
        else if (arg == "--optimize" && i+1<argc) {
            solved = argv[++i];
            if (solved.empty() || solved.u8string().front()=='-') return {};
        }
        else if (arg == "--bench" && i+1<argc) {
            bench = argv[++i];
            if (bench.empty() || bench.u8string().front() == '-') return {};
        }
        else if ((arg == "--rays" || arg == "--batch-size" || arg == "--samples") && i+1<argc) {
            auto value = Path(argv[++i]).u8string();
            auto end = value.data()+value.size();
            auto parsed = std::from_chars(value.data(),end,arg=="--rays" ? rays : arg=="--samples" ? options.samples : batch);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return {};
        } else if (arg.empty() || arg[0]=='-' || !input.empty()) return {};
        else input = argv[i];
    }
    if (input.empty() || (export_only && imaging)) return {};
    if (draft && solved.empty()) throw std::invalid_argument("--draft-rays requires --optimize");
    if (strategy && solved.empty()) throw std::invalid_argument("--strategy requires --optimize");
    if (geometry_only && (export_only || imaging || !solved.empty()))
        throw std::invalid_argument("Geometry-only tracing cannot be combined with imaging, export-only or optimization");
    for (const auto& path : {solved,bench}) {
        if (!path.empty() && (std::filesystem::exists(path) ||
            (!path.parent_path().empty() && !std::filesystem::is_directory(path.parent_path()))))
            throw std::invalid_argument("choose a new writable path for output: "+path.u8string());
    }
    if (export_only && bench.empty()) throw std::invalid_argument("--export-only needs --bench OUTPUT.yaml");
    std::ifstream in(input, std::ios::binary);
    if (!in) throw std::invalid_argument("cannot read prescription '" + input.u8string() + "'");
    std::string data(std::istreambuf_iterator<char>(in), {});
    if (optomech::exchange_prescription(input,data)) return {};
    auto root = optomech::parse_scene_yaml(data);
    // Barrel::inputs already preserves the study. Other studies need the full driver.
    if (!solved.empty() && root.has("tolerancing") && !root.has("barrel"))
        throw std::invalid_argument("saving a tolerancing study with a solution requires the full Python or CAD driver");
    auto spec = optomech::prescription(root);
    if (!fields.empty()) {
        spec.fields=fields;
        spec.field_weights.assign(fields.size(),1.);
    } else if (!export_only) fields=spec.fields;
    std::string optimization;
    if (!solved.empty()) {
        if (export_only || (!bench.empty() && std::filesystem::absolute(bench).lexically_normal() ==
                                              std::filesystem::absolute(solved).lexically_normal())) return {};
        optimization=optomech::optimize_prescription(spec,records,rays,batch,workers(),fields,
                                                     strategy.value_or(Strategy::active_set),draft.value_or(0));
    }
    auto fixed=spec;
    if (!solved.empty()) {
        fixed.variables.clear();
        if (fixed.barrel) fixed.barrel->thermal_plan.clear();
    }
    auto report = optomech::fixed_report(fixed,records,rays,batch,workers(),export_only,fields,geometry_only);
    if (imaging) {
        report.pop_back();
        report+=R"(,"imaging":)"+optomech::image_prescription(spec,records,workers(),options)+"}";
    }
    // Reserve both names before writing. An existing output fails before
    // either file is retained, including aliases of the same path.
    std::optional<optomech::NewOutput> solution_file,bench_file;
    if (!solved.empty()) solution_file.emplace(solved);
    if (!bench.empty()) bench_file.emplace(bench);
    if (solution_file) {
        solution_file->write(spec.json()+"\n");
        report.pop_back();
        report+=R"(,"optimization":)"+optimization+R"(,"optimize":)"+optomech::quote(solved.u8string())+"}";
    }
    if (bench_file) {
        bench_file->write(spec.bench()+"\n");
        report.pop_back();
        report+=R"(,"bench":)"+optomech::quote(bench.u8string())+"}";
    }
    if (solution_file) solution_file->finish();
    if (bench_file) bench_file->finish();
    return report;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        const auto command = argc>=2 ? Path(argv[1]) : Path{};
        const bool basic=core_only();
        const bool help=argc==3 && (Path(argv[2])=="--help" || Path(argv[2])=="-h");
        if (argc==1 || command=="--help" || command=="-h" || (help && basic)) {
            std::cout << "OptoMech  |  Optical design and simulation\n"
                "Usage: optomech COMMAND [OPTIONS]\n"
                "  trace FILE [--collisions | --cad] [--rays N] [--ghosts N]  Optical report\n"
                "  detectors FILE [--hits] [--no-field] [--ghosts N]          Detector readings\n"
                "  optimize FILE [-o NEW.yaml] [--collisions | --cad]         Adjust a bench\n"
                "  thermal FILE\n"
                "  tolerance FILE [--sensitivity | --monte-carlo N | --replay INDEX | --worst-case | --robust-design | --allocate] [--seed N] [--details] [--compensate] [--report FILE.html|FILE.csv]\n"
                "  sequential FILE [--optimize NEW.yaml [--draft-rays N] [--strategy active-set|trust-region|projected]]\n"
                "  view FILE [--no-open]                                    Inspect a bench\n"
                "  parts [--vendor NAME] | bom FILE | audit-dimensions [PART ...]\n"
                "  stream FILE -o FILE | irradiance FILE DETECTOR | physical FILE DETECTOR --source NAME\n"
                "Hardware blocks light by default. Use --collisions for approximate overlaps, --cad for solids.\n";
            if (basic) std::cout << "Add the Tools package for editing, PNG, diffraction and MCP, or CAD for solid checks and STEP.\n";
            else {
                std::cout << "  edit FILE | beam | diffraction | fiber-scan | mcp\n";
                if (std::filesystem::is_directory(runtime_site()/"build123d")) std::cout << "  step FILE -o FILE  Export CAD assembly\n";
                else std::cout << "Add CAD for solid checks and STEP export.\n";
                std::cout << "Run optomech COMMAND --help for all options.\n";
            }
            return 0;
        }
        auto records=embedded_records();
        if (command=="view" && argc>=3 && argv[2][0]!='-') {
            bool inspect=true, open=true;
            for (int i=3;i<argc;++i) {
                if (Path(argv[i])=="--no-open") open=false;
                else if (Path(argv[i])!="--native") inspect=false;
            }
            if (inspect) {
                if (!listing_current() || !listing_current(true))
                    throw std::invalid_argument("Catalog changed. Use edit for local edits");
                return optomech::inspect::serve(Path(argv[2]),records,workers(),open);
            }
        }
        const bool summary=command=="detectors" || command=="geometric" ||
            (command=="trace" && argc>=4 && std::any_of(argv+2,argv+argc,[](const auto* arg){
                return Path(arg)=="--hits" || Path(arg)=="--no-field";
            }));
        const bool report = command=="trace" && !summary && argc>=3 && argv[2][0]!='-';
        const bool optimize = command=="optimize" && argc>=3 && argv[2][0]!='-';
        const bool stream = command=="stream";
        const bool fixed = command=="sequential";
        const bool tolerance = (command=="tolerance" || command=="thermal") && argc>=3 && argv[2][0]!='-';
        const bool bill = command=="bom" && argc==3 && argv[2][0]!='-';
        if (tolerance || report || optimize || stream || fixed || bill || command=="irradiance" || command=="physical") {
            if (!listing_current(true) || ((tolerance || stream || bill || command=="physical" || command=="irradiance") && !listing_current()))
                return fallback(argv,"installed materials or catalog differ from embedded records");
            std::optional<std::string> result;
            try {
                if (tolerance) result=tolerance_command(argc,argv,records);
                else if (bill) {
                    std::ifstream in(Path(argv[2]),std::ios::binary);
                    if (!in) throw std::invalid_argument("cannot open scene file");
                    auto root=optomech::parse_scene_yaml(std::string(std::istreambuf_iterator<char>(in), {}));
                    auto scene=optomech::build_scene(root,records,optomech::LaunchMode::Inventory);
                    if (root.has("optimize")) optomech::validate_plan(root,scene);
                    result=optomech::bill_json(scene,records);
                } else if (report || optimize) result=bench_command(argc,argv,records,optimize);
                else if (stream) result = optomech::try_stream(argc,argv,records,workers());
                else if (fixed) result = sequential(argc,argv,records);
                else result = optomech::try_image(argc,argv,records,workers());
            } catch (const std::invalid_argument& error) {
                // Python also supports YAML aliases and tagged input.
                if (std::filesystem::exists(runtime_directory())) return fallback(argv,error.what());
                throw;
            }
            if (result) {
                std::cout << *result << '\n';
                return 0;
            }
        }
        if (argc >= 2 && Path(argv[1]) == "parts") return list_parts(argc, argv);
        if (command=="audit-dimensions") return audit_dimensions(argc,argv);
        if (!summary) return fallback(argv);
        if (!listing_current() || !listing_current(true)) return fallback(argv,"catalog changed");
        constexpr auto usage="Usage: optomech detectors FILE [--hits] [--ghosts N] [--no-field]";
        if (help) {
            std::cout << usage << "\nDetector readings, polarization and Gaussian fields. No collision checks.\n";
            return 0;
        }
        if (argc<3) throw std::invalid_argument(usage);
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
