#pragma once
#include "tracing/geometric.h"
#include "tracing/launch_batches.h"
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace optomech {
// Both native exports use exclusive creation, including Unicode Windows paths.
// A failed or truncated trace cannot leave a plausible partial result.
class NewOutput {
    std::filesystem::path name;
    std::FILE* file;
    bool committed = false;
public:
    explicit NewOutput(const std::filesystem::path& path) : name(path) {
#ifdef _WIN32
        file = _wfopen(name.c_str(), L"wbx");
#else
        file = std::fopen(name.c_str(), "wbx");
#endif
        if (!file) throw std::runtime_error("choose a new writable path for output: "+name.u8string());
    }
    NewOutput(const NewOutput&) = delete;
    NewOutput& operator=(const NewOutput&) = delete;
    void write(const std::string& data) {
        if (std::fwrite(data.data(),1,data.size(),file)!=data.size())
            throw std::runtime_error("cannot write "+name.u8string());
    }
    void finish(const std::filesystem::path& publish = {}) {
        auto result = std::fclose(file);
        file = nullptr;
        if (result) throw std::runtime_error("cannot close "+name.u8string());
        if (publish.empty()) committed = true;
        else {
            // Atomically publish the staged file without replacing any file
            // created during the solve. The destructor unlinks the staging name.
            std::error_code ec;
            std::filesystem::create_hard_link(name,publish,ec);
            if (ec==std::errc::operation_not_supported || ec==std::errc::function_not_supported)
                throw std::invalid_argument("filesystem lacks atomic no-replace publication for "+publish.u8string());
            if (ec) throw std::runtime_error("cannot publish "+publish.u8string());
        }
    }
    ~NewOutput() {
        if (file) std::fclose(file);
        if (!committed) {
            std::error_code ec;
            std::filesystem::remove(name,ec);
        }
    }
};

inline void save_scene(const std::filesystem::path& target, const std::string& text) {
    const auto token=std::chrono::steady_clock::now().time_since_epoch().count();
    NewOutput stage(target.parent_path()/(".optomech-"+std::to_string(token)+".tmp"));
    stage.write(text);
    stage.finish(target);
}

inline void hit_columns(std::ostream& out, const std::vector<om::transport::Hit>& hits,
                        std::size_t first, bool ghosts, bool monitors) {
    using Hit = om::transport::Hit;
    std::map<std::string,std::vector<const Hit*>> groups;
    for (const auto& h : hits) groups[h.detector].push_back(&h);
    out << '{';
    bool first_group = true;
    for (const auto& group : groups) {
        const auto& rows = group.second;
        if (!first_group) out << ',';
        first_group = false;
        out << quote(group.first) << ":{";
        auto column = [&](const char* key, auto emit) {
            out << key << ":[";
            for (auto h : rows) {
                if (h!=rows.front()) out << ',';
                emit(*h);
            }
            out << ']';
        };
        column("\"x\"",[&](const Hit& h){out << h.x;});
        column(",\"y\"",[&](const Hit& h){out << h.y;});
        column(",\"dir\"",[&](const Hit& h){out << '[' << h.dir[0] << ',' << h.dir[1] << ',' << h.dir[2] << ']';});
        column(",\"opl\"",[&](const Hit& h){out << h.opl;});
        column(",\"power\"",[&](const Hit& h){out << h.power;});
        column(",\"ray\"",[&](const Hit& h){out << first+h.id;});
        column(",\"wavelength_nm\"",[&](const Hit& h){out << h.wavelength_nm;});
        column(",\"path\"",[&](const Hit& h){out << h.path;});
        if (monitors && !ghosts)
            column(",\"optical_path\"",[&](const Hit& h){out << h.optical_path;});
        if (ghosts) {
            column(",\"order\"",[&](const Hit& h){out << h.order;});
            column(",\"via\"",[&](const Hit& h){
                auto via = physics::unpack_via(h.via);
                out << '[' << via[0] << ',' << via[1] << ']';
            });
        }
        out << '}';
    }
    out << '}';
}

template<class Char>
std::optional<std::string> try_stream(int argc, Char** argv, Records& records, std::size_t workers) {
    namespace fs = std::filesystem;
    if (argc<5 || argv[2][0]=='-') return {};
    std::size_t batch=16384, rays=0, limit=5000000;
    bool large=false, blocking=true;
    std::optional<int> ghosts;
    fs::path target;
    for (int i=3; i<argc; ++i) {
        auto key = fs::path(argv[i]).u8string();
        if (key=="--no-blocking") blocking=false;
        else if (key=="--allow-large") large=true;
        else if (++i==argc) return {};
        else if (key=="-o" || key=="--output") {
            target=argv[i];
            if (target.empty() || argv[i][0]=='-') return {};
        } else {
            auto value = fs::path(argv[i]).u8string();
            unsigned n;
            auto end = value.data()+value.size();
            auto num = std::from_chars(value.data(),end,n);
            if (num.ec!=std::errc{} || num.ptr!=end) return {};
            if (key=="--ghosts" && n<=om::transport::max_ghost_order) ghosts=int(n);
            else if (!n) return {};
            else if (key=="--batch-size") batch=n;
            else if (key=="--max-rays") limit=n;
            else if (key=="--rays") rays=n;
            else return {};
        }
    }
    if (target.empty()) return {};
    std::ifstream in(fs::path(argv[2]),std::ios::binary);
    if (!in) return {};
    std::string text(std::istreambuf_iterator<char>(in), {});
    auto scene = build_scene(parse_scene_yaml(text),records,LaunchMode::Batched);
    bool monitors = false;
    for (std::size_t i=physics::I_KIND;i<scene.packed.si.size();i+=physics::NI)
        monitors |= scene.packed.si[i]==physics::KIND_MONITOR;
    for (std::size_t i=physics::I_SP; i<scene.packed.si.size(); i+=physics::NI)
        if (scene.packed.si[i]>1) return {};
    LaunchBatches batches(scene,rays,limit,large,blocking,workers);
    batches.params.ghost_order = ghosts.value_or(scene.ghost_order);
    NewOutput file(target);
    std::size_t count=0, primary=0, secondary=0;
    batches.run(scene,batch,[&](auto first, auto stop, const auto& inputs, const auto& params) {
        auto result = om::transport::trace(inputs,scene.packed,params);
        if (result.ray_limit || result.stopped_at_bounce_limit || result.ghost_budget_exceeded || result.ghost_dropped)
            throw std::invalid_argument("incomplete streamed trace");
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(17) << R"({"first":)" << first << R"(,"stop":)" << stop
            << R"(,"detector_hits":)";
        hit_columns(out,result.hits,first,false,monitors);
        out << R"(,"ghost_hits":)";
        hit_columns(out,result.ghost_hits,first,true,monitors);
        out << ",\"diagnostics\":[]}\n";
        file.write(out.str());
        ++count;
        primary += result.hits.size();
        secondary += result.ghost_hits.size();
    });
    file.finish();
    return "{\"output\":"+quote(target.u8string())+",\"batches\":"+std::to_string(count)+
           ",\"hits\":"+std::to_string(primary)+",\"ghost_hits\":"+std::to_string(secondary)+"}";
}
} // namespace optomech
