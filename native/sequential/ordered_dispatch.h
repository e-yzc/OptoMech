#pragma once

#if defined(OM_ORDERED_DISPATCH) && !defined(OM_ORDERED_WIDTH)
#include <cstddef>

namespace om::ordered {
struct Face;
struct Columns;
using Kernel=bool(*)(const Face&,std::size_t,const Columns&,Columns&);

template<bool geometry_only> inline bool transmit_dense(const Face&,std::size_t,const Columns&,Columns&);
template<bool geometry_only> bool transmit_avx2(const Face&,std::size_t,const Columns&,Columns&);
template<bool geometry_only> bool transmit_avx512(const Face&,std::size_t,const Columns&,Columns&);

// Wider than 256 is opt-in. Clock frequency and throughput at 512 bits
// vary across processors, and all widths must respect the OS state limit.
constexpr unsigned select_width(unsigned available,unsigned requested) {
    const unsigned limit=requested==128 || requested==512 ? requested : 256;
    return available<limit ? available : limit;
}
bool supported_width(unsigned bits);
unsigned selected_width();

template<bool geometry_only>
inline Kernel kernel_for(unsigned bits) {
    if (bits==512) return transmit_avx512<geometry_only>;
    if (bits==256) return transmit_avx2<geometry_only>;
    return transmit_dense<geometry_only>;
}

template<bool geometry_only>
inline Kernel selected_kernel() {
    static const Kernel run=kernel_for<geometry_only>(selected_width());
    return run;
}

template<bool geometry_only>
inline bool dispatch(const Face& face,std::size_t n,const Columns& before,Columns& after) {
    return selected_kernel<geometry_only>()(face,n,before,after);
}
} // namespace om::ordered
#endif
