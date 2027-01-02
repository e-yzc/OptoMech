#include "sequential/ordered_dispatch.h"
#include <cstdlib>
#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace om::ordered {
namespace {
unsigned detect_width() {
    // CPUID alone cannot tell us whether the OS saves the vector registers.
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs,0,0);
    if (regs[0]<7) return 128;
    __cpuidex(regs,1,0);
    const unsigned features=regs[2];
#else
    unsigned a,b,features,d;
    if (__get_cpuid_max(0,nullptr)<7) return 128;
    __cpuid_count(1,0,a,b,features,d);
#endif
    constexpr unsigned avx=(1u<<27)|(1u<<28); // OSXSAVE and AVX
    if ((features&avx)!=avx) return 128;
#ifdef _MSC_VER
    const unsigned state=static_cast<unsigned>(_xgetbv(0));
    __cpuidex(regs,7,0);
    const unsigned extended=regs[1];
    // /arch:AVX2 also permits FMA, /arch:AVX512 permits DQ, CD, BW and VL.
    if (!(features&(1u<<12))) return 128;
    constexpr unsigned wide=(1u<<16)|(1u<<17)|(1u<<28)|(1u<<30)|(1u<<31);
#else
    unsigned state;
    __asm__ volatile("xgetbv" : "=a"(state), "=d"(d) : "c"(0));
    __cpuid_count(7,0,a,b,features,d);
    const unsigned extended=b;
    constexpr unsigned wide=1u<<16; // -mavx512f
#endif
    if ((state&0x6)!=0x6 || !(extended&(1u<<5))) return 128; // XMM, YMM and AVX2
    if ((state&0xe0)!=0xe0 || (extended&wide)!=wide) return 256; // opmask and ZMM
    return 512;
}

unsigned available_width() {
    static const unsigned bits=detect_width();
    return bits;
}
} // namespace

bool supported_width(unsigned bits) {
    return (bits==128 || bits==256 || bits==512) && bits<=available_width();
}

unsigned selected_width() {
    static const unsigned bits=[] {
        const char* option=std::getenv("OPTOMECH_SIMD_WIDTH");
        unsigned request=0;
        if (option && !std::strcmp(option,"128")) request=128;
        if (option && !std::strcmp(option,"512")) request=512;
        return select_width(available_width(),request);
    }();
    return bits;
}
} // namespace om::ordered
