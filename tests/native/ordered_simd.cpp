// Compare the production strip with the single-ray fallback in the same release build.
#include "sequential/ordered_tangent.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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

Columns sample() {
    Columns in{};
    for (std::size_t i=0;i<strip;++i) {
        double dx=(int(i%7)-3)*.013, dy=(int(i%11)-5)*.009;
        in.write(i,{std::sin(i*.41),std::cos(i*.73),dx,dy,std::sqrt(1.-dx*dx-dy*dy),
                    1./(i+1),i*.123,0,detected},-10.-i*.03);
    }
    in.write(0,{-0.,0.,-0.,0.,1.,1.,-0.,0,detected},-10.);
    return in;
}

bool check_derivatives() {
    const auto in=sample();
    const Face face{0,.05,16,1,1./1.5};
    Columns out{};
    if (!transmit_strip<false>(face,strip,in,out)) return false;
    const std::vector<Variation> vars{{0,0,1},{0,1,0},{2,0,1},{3,0,1,0,.125}};
    Tangent expected[4]{};
    for (std::size_t i=0;i<strip;++i) {
        Columns a{},b{};
        a.write(0,in.read(i),in.z[i]);
        b.write(0,out.read(i),out.z[i]);
        Tangent lane[4]{}, actual[4]{};
        // Two passes exercise propagation of a nonzero incoming tangent.
        for (int pass=0;pass<2;++pass) {
            if (!differentiate_kernel<128>(face,0,1,a,b,vars,lane) ||
                !differentiate_face(face,0,i+1,in,out,vars,actual)) return false;
        }
        for (std::size_t j=0;j<vars.size();++j)
            for (auto field:{&Tangent::x,&Tangent::y,&Tangent::dx,&Tangent::dy,
                             &Tangent::dz,&Tangent::log_power})
                (expected[j].*field)[i]=(lane[j].*field)[0];
        if (std::memcmp(expected,actual,sizeof(actual))) return false;
    }
    return true;
}

template<bool geometry>
bool check() {
    const auto in=sample();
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

// Throughput is informational. Keep the twelve faces and all the input
// rays identical between processes, excluding startup and the warmup.
template<bool geometry>
void benchmark() {
    using Clock=std::chrono::steady_clock;
    Face faces[12]{};
    for (int i=0;i<12;++i)
        faces[i]={4.*i,i%2 ? -.002 : .002,100.,i%2 ? 1.5 : 1.,i%2 ? 1.5 : 1./1.5};
    const auto input=sample();
    constexpr int repeats=1024;
    double times[5];
    for (int trial=-1;trial<5;++trial) {
        auto start=Clock::now();
        for (int k=0;k<repeats;++k) {
            Columns rays[2];
            for (int i=0;i<12;++i)
                if (!transmit_strip<geometry>(faces[i],strip,i ? rays[(i-1)%2] : input,rays[i%2])) {
                    std::puts("Skipping timing due to scalar retry");
                    return;
                }
        }
        if (trial>=0) times[trial]=std::chrono::duration<double,std::nano>(Clock::now()-start).count();
    }
    std::sort(times,times+5);
    std::printf("%s median %.3f ns per ray per face (12 refracting surfaces, 1 worker)\n",
                geometry ? "Geometry only" : "Full",times[2]/(repeats*strip*12));
}

#ifdef OM_ORDERED_DISPATCH
template<bool geometry>
bool matches(unsigned bits) {
    const Kernel expected=bits==512 ? transmit_avx512<geometry> :
                          bits==256 ? transmit_avx2<geometry> : transmit_dense<geometry>;
    return selected_kernel<geometry>()==expected;
}
#endif
} // namespace

int main(int argc,char** argv) {
#ifdef OM_ORDERED_DISPATCH
    using namespace om::ordered;
    static_assert(select_width(128,512)==128 && select_width(256,512)==256);
    static_assert(select_width(512,128)==128 && select_width(512,256)==256);
    static_assert(select_width(512,0)==256 && select_width(128,0)==128);
    const unsigned available=supported_width(512) ? 512 : supported_width(256) ? 256 : 128;
    const unsigned requested=argc>1 ? std::atoi(argv[1]) : 0;
    const auto active=selected_width();
    std::printf("SIMD requested=%u available=%u selected=%u\n",requested,available,active);
    if (active!=select_width(available,requested) || !matches<false>(active) || !matches<true>(active))
        return 1;
#else
    if (argc>1) return 1; // The CI runner expected dispatch in this build.
#endif
    if (!check_derivatives() || !check<false>() || !check<true>()) return 1;
    std::puts("Ordered full and geometry-only strips match scalar fallback bit for bit.");
#ifdef OM_ORDERED_DISPATCH
    if (requested>available) {
        std::printf("Skipping unsupported %u-bit timing. Dispatch fallback verified.\n",requested);
        return 0;
    }
#endif
    benchmark<false>();
    benchmark<true>();
}
