// Compare the production strip with the single-ray fallback in the same release build.
#include "ordered.h"
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace {
using namespace om::ordered;

// Keep the oracle scalar even when the compiler can vectorize a loop of advance calls.
template<bool geometry>
#if defined(_MSC_VER)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
Status scalar(const Face& face, const Columns& in, Columns& out, std::size_t i) {
    double z=in.z[i];
    Ray ray=advance<false,geometry>(face,0,false,z,in.read(i));
    out.write(i,ray,z);
    return ray.status;
}

// Columns need only double alignment. Exercise unaligned vector loads and stores.
struct alignas(64) Buffer { double pad; Columns rays; };
static_assert(sizeof(Columns)==8*strip*sizeof(double));

template<bool geometry>
bool compare(const Face& face, std::size_t n, const Columns& input, Status expected=detected) {
    Buffer before{0.,input}, after{0.,input};
    Columns reference=input;
    Status status=detected;
    for (std::size_t i=0;i<n;++i) {
        auto result=scalar<geometry>(face,input,reference,i);
        if (result!=detected) status=result;
    }
    bool accepted=transmit_strip<geometry>(face,n,before.rays,after.rays);
    // Rejected strips must restart from intact inputs. Accepted strips must
    // match all eight columns bit for bit, leaving the inactive tail untouched.
    if (status!=expected || accepted!=(status==detected) ||
        std::memcmp(&input,&before.rays,sizeof(input)) ||
        (accepted && std::memcmp(&reference,&after.rays,sizeof(input)))) {
        std::fprintf(stderr,"Strip mismatch: geometry=%d n=%zu curvature=%g expected=%d scalar=%d accepted=%d\n",
                     geometry,n,face.curvature,expected,status,accepted);
        if (accepted && status==detected) {
            auto* a=reinterpret_cast<const unsigned char*>(&reference);
            auto* b=reinterpret_cast<const unsigned char*>(&after.rays);
            auto j=(std::mismatch(a,a+sizeof(input),b).first-a)/sizeof(double);
            if (j<8*strip) std::fprintf(stderr,"Output differs in column %zu, lane %zu\n",j/strip,j%strip);
        }
        return false;
    }
    return true;
}

template<bool geometry>
bool check() {
    Columns in{};
    for (std::size_t i=0;i<strip;++i) {
        double dx=(int(i%7)-3)*.013, dy=(int(i%11)-5)*.009;
        in.write(i,{std::sin(i*.41),std::cos(i*.73),dx,dy,std::sqrt(1.-dx*dx-dy*dy),
                    1./(i+1),i*.123,0,detected},-10.-i*.03);
    }
    in.write(0,{-0.,0.,-0.,0.,1.,1.,-0.,0,detected},-10.);
    for (auto face : {Face{0,0,16,1,1.},Face{0,.05,16,1,1./1.5},Face{0,-.05,16,1.5,1.5}})
        for (std::size_t n=1;n<=strip;++n)
            if (!compare<geometry>(face,n,in)) return false;

    // One exceptional ray must reject the entire strip even at a vector
    // boundary or in the scalar tail. Probe the exact hit and rim cutoffs.
    Face plane{0,0,16,1,1./1.5};
    for (std::size_t i=0;i<strip;++i) {
        auto mixed=in;
        mixed.write(i,{4.,0.,0.,0.,1.,1.,0.,0,detected},-1e-9);
        if (!compare<geometry>(plane,strip,mixed,missed)) return false;
        mixed.z[i]=std::nextafter(-1e-9,-1.);
        if (!compare<geometry>(plane,strip,mixed)) return false;
        mixed.x[i]=std::nextafter(4.,5.);
        if (!compare<geometry>(plane,strip,mixed,clipped)) return false;
        mixed.x[i]=21.;
        if (!compare<geometry>({0,.05,16,1,1./1.5},strip,mixed,missed)) return false;
        // At sin(theta)=0.8 and index ratio 1.25 the exit ray is tangent.
        mixed.write(i,{0.,0.,.8,0.,.6,1.,0.,0,detected},-1.);
        Face exit{0,0,16,1.25,1.25};
        if (!compare<geometry>(exit,strip,mixed)) return false;
        mixed.dz[i]=std::nextafter(.6,0.);
        if (!compare<geometry>(exit,i+1,mixed,tir)) return false;
        mixed.write(i,{0.,0.,1.,0.,0.,1.,0.,0,detected},0.);
        if (!compare<geometry>(plane,strip,mixed,missed)) return false;
    }
    return true;
}
} // namespace

int main() {
    if (!check<false>() || !check<true>()) return 1;
    std::puts("Ordered full and geometry-only strips match scalar fallback bit for bit.");
}
