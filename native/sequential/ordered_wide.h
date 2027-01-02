// Included once per ISA translation unit. Only the scalar signature crosses
// the dispatch boundary. Keep the entry points visible in the release object.
#include "sequential/ordered.h"
#include "sequential/ordered_tangent.h"

namespace om::ordered {
template<bool geometry_only>
#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((noinline))
#endif
bool OM_ORDERED_KERNEL(const Face& face,std::size_t n,const Columns& before,Columns& after) {
    return transmit_wide<geometry_only>(face,n,before,after);
}

template bool OM_ORDERED_KERNEL<false>(const Face&,std::size_t,const Columns&,Columns&);
template bool OM_ORDERED_KERNEL<true>(const Face&,std::size_t,const Columns&,Columns&);
} // namespace om::ordered
