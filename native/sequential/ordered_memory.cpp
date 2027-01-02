#include "sequential/ordered_memory.h"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <fstream>
#include <unistd.h>
#endif

namespace om::ordered {
namespace {
constexpr std::size_t mib=1024*1024;

#if !defined(__EMSCRIPTEN__)
std::uint64_t physical_mib() {
#if defined(_WIN32)
    MEMORYSTATUSEX info{};
    info.dwLength=sizeof(info);
    if (GlobalMemoryStatusEx(&info)) return info.ullTotalPhys/mib;
#elif defined(__APPLE__)
    std::uint64_t bytes=0;
    std::size_t size=sizeof(bytes);
    if (!sysctlbyname("hw.memsize",&bytes,&size,nullptr,0)) return bytes/mib;
#elif defined(__linux__)
    const auto pages=sysconf(_SC_PHYS_PAGES), page=sysconf(_SC_PAGESIZE);
    if (pages>0 && page>0) {
        auto bytes=std::uint64_t(pages)*page;
        // Containers can expose the host's page count despite a lower limit.
        for (auto file:{"/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory/memory.limit_in_bytes"}) {
            std::uint64_t limit;
            if (std::ifstream(file)>>limit) bytes=std::min(bytes,limit);
        }
        return bytes/mib;
    }
#endif
    return 0;
}

std::size_t override_bytes(const char* name,std::size_t fallback,unsigned minimum) {
    const char* value=std::getenv(name);
    if (!value) return fallback;
    const auto end=value+std::strlen(value);
    unsigned count=0;
    const auto parsed=std::from_chars(value,end,count);
    if (parsed.ec!=std::errc{} || parsed.ptr!=end || count<minimum || count>8192)
        throw std::invalid_argument(std::string(name)+" must be an integer from "+
                                    std::to_string(minimum)+" to 8192 MiB");
    return count*mib;
}
#endif
} // namespace

MemoryBudget ordered_memory() {
    MemoryBudget limits{16*mib,32000000*sizeof(double)};
#if !defined(__EMSCRIPTEN__)
    if constexpr (sizeof(std::size_t)>=8) {
        static const auto ram=physical_mib();
        if (ram) {
            limits.workspace=std::clamp<std::uint64_t>(ram/32,8,512)*mib;
            limits.jacobian=std::clamp<std::uint64_t>(ram/8,1,2048)*mib;
        }
        limits.workspace=override_bytes("OPTOMECH_WORKSPACE_MIB",limits.workspace,8);
        limits.jacobian=override_bytes("OPTOMECH_JACOBIAN_MIB",limits.jacobian,1);
    }
#endif
    return limits;
}
} // namespace om::ordered
