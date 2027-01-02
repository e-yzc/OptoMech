#include "cli/embedded.h"
#include "tracing/viewer_session.h"
#include <emscripten.h>

// The worker copies the response once, before the next call invalidates it.
namespace {
std::uint32_t size;
}
extern "C" EMSCRIPTEN_KEEPALIVE const char* evaluate_scene(const char* yaml,std::uint32_t length,int preview) {
    static auto db=embedded_records();
    static optomech::inspect::Session session(db,1);
    static std::string error;
    try {
        const auto& result=session.evaluate(std::string(yaml,length),preview!=0);
        size=result.size();
        return result.data();
    } catch (const std::exception& e) {
        error=e.what();
        size=0;
        return error.c_str();
    }
}
extern "C" EMSCRIPTEN_KEEPALIVE std::uint32_t packet_size() { return size; }
