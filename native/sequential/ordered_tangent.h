#pragma once
#include "sequential/ordered.h"

namespace om::ordered {
// A thickness or gap translates the entire suffix. In local coordinates
// this changes just one propagation distance. A radius changes c=1/R.
struct Variation {
    std::size_t face;
    double distance, curvature;
    std::size_t dependent=std::size_t(-1);
    double response=0;

    double dc(std::size_t k) const {
        return (face==k ? curvature : 0.)+(dependent==k ? response : 0.);
    }
};

// At the nominal ray's z, x and y describe the displacement of the ray
// line, not the moving intersection. The other entries differentiate
// the unit direction and the logarithm of the transmitted power.
struct Tangent {
    double x[strip], y[strip], dx[strip], dy[strip], dz[strip], log_power[strip];
};

template<unsigned width>
struct FaceFactors {
    // Factors shared by all active columns. The spherical surface normal
    // m = c*(x,y,h) - ez has unit length on the surface, including a plane.
    double travel[strip], sx[strip], sy[strip], tx[strip], ty[strip], inv_z[strip];
    double hit[strip], g[strip], dg[strip], dlog[strip];

    bool compute(const Face& face,std::size_t n,const Columns& a,const Columns& b) {
        const double c=face.curvature, mu=face.ratio;
        for (std::size_t i=0;i<n;++i) {
            const double mx=c*b.x[i], my=c*b.y[i], mz=c*(b.z[i]-face.vertex)-1.;
            const double u=-(mx*a.dx[i]+my*a.dy[i]+mz*a.dz[i]);
            const double v=-(mx*b.dx[i]+my*b.dy[i]+mz*b.dz[i]);
            if (!(u>1e-8 && v>1e-8 && a.dz[i]>1e-8 && b.dz[i]>1e-8)) return false;
            inv_z[i]=1./a.dz[i];
            travel[i]=(b.z[i]-a.z[i])*inv_z[i];
            sx[i]=a.dx[i]*inv_z[i]; sy[i]=a.dy[i]*inv_z[i];
            tx[i]=b.dx[i]/b.dz[i]; ty[i]=b.dy[i]/b.dz[i];
            hit[i]=a.dz[i]/u;
            g[i]=mu*u-v;
            dg[i]=mu-mu*mu*u/v;
            // v^2=1-mu^2*(1-u^2). Differentiate both Fresnel amplitudes
            // with respect to u before averaging the reflected powers.
            const double ds=mu*u+v, dp=u+mu*v;
            const double rs=g[i]/ds, rp=(u-mu*v)/dp;
            const double factor=2*mu*(1-mu*mu)/v;
            dlog[i]=-factor*(rs/(ds*ds)+rp/(dp*dp))/(1-.5*(rs*rs+rp*rp));
        }
        return true;
    }
};

template<unsigned width>
bool differentiate_kernel(const Face& face, std::size_t k, std::size_t n,
                               const Columns& a, const Columns& b,
                               const std::vector<Variation>& vars, Tangent* tangent) {
    const double c=face.curvature, mu=face.ratio;
    FaceFactors<width> factors;
    if (!factors.compute(face,n,a,b)) return false;
    const auto& [travel,sx,sy,tx,ty,inv_z,hit,g,dg,dlog]=factors;
    for (std::size_t j=0;j<vars.size();++j) {
        if (vars[j].face>k && vars[j].dependent>k) continue;
        const double dc=vars[j].dc(k);
        const double dl=vars[j].face==k ? vars[j].distance : 0.;
        auto& d=tangent[j];
        // Each lane reads immutable ray factors and updates only its own tangent.
#if defined(_OPENMP)
#pragma omp simd
#elif defined(__clang__)
#pragma clang loop vectorize(enable)
#elif defined(_MSC_VER)
#pragma loop(ivdep)
#elif defined(__GNUC__)
#pragma GCC ivdep
#endif
        for (std::size_t i=0;i<n;++i) {
            const double x=b.x[i], y=b.y[i], h=b.z[i]-face.vertex;
            const double px=d.x[i]+travel[i]*(d.dx[i]-sx[i]*d.dz[i])+sx[i]*dl;
            const double py=d.y[i]+travel[i]*(d.dy[i]-sy[i]*d.dz[i])+sy[i]*dl;
            // Implicit intersection c*(x^2+y^2+h^2)/2 = h.
            const double dh=hit[i]*(c*(x*px+y*py)+.5*dc*(x*x+y*y+h*h));
            const double nx=c*(px+sx[i]*dh)+dc*x, ny=c*(py+sy[i]*dh)+dc*y, nz=c*dh+dc*h;
            const double mx=c*x, my=c*y, mz=c*h-1.;
            const double du=-(nx*a.dx[i]+ny*a.dy[i]+nz*a.dz[i]+mx*d.dx[i]+my*d.dy[i]+mz*d.dz[i]);
            // Differentiate Snell's vector equation and return to the
            // fixed reference plane through the nominal intersection.
            d.dx[i]=mu*d.dx[i]+dg[i]*du*mx+g[i]*nx;
            d.dy[i]=mu*d.dy[i]+dg[i]*du*my+g[i]*ny;
            d.dz[i]=mu*d.dz[i]+dg[i]*du*mz+g[i]*nz;
            d.x[i]=px+(sx[i]-tx[i])*dh;
            d.y[i]=py+(sy[i]-ty[i])*dh;
            d.log_power[i]+=dlog[i]*du;
        }
    }
    return true;
}


// Compute two Gram entries together, sharing one column load. Keep the
// same eight lanes, recursive split and scalar tail as reduction::dot.
struct Products {
    double x=0.,y=0.;
    Products& operator+=(Products b) { x+=b.x; y+=b.y; return *this; }
    Products operator+(Products b) const { return {x+b.x,y+b.y}; }
};

template<unsigned width>
Products gram_pair(const double* a,const double* b,const double* c,std::size_t count) {
    return optomech::reduction::sum<Products>(0,count,[&](auto i){
        return Products{a[i]*b[i],a[i]*c[i]};
    });
}

#ifdef OM_ORDERED_WIDTH
template bool differentiate_kernel<OM_ORDERED_WIDTH>(const Face&,std::size_t,std::size_t,
    const Columns&,const Columns&,const std::vector<Variation>&,Tangent*);
template Products gram_pair<OM_ORDERED_WIDTH>(const double*,const double*,const double*,std::size_t);
#else
#ifdef OM_ORDERED_DISPATCH
#define OM_DECLARE_WIDTH(bits) \
    extern template bool differentiate_kernel<bits>(const Face&,std::size_t,std::size_t, \
        const Columns&,const Columns&,const std::vector<Variation>&,Tangent*); \
    extern template Products gram_pair<bits>(const double*,const double*,const double*,std::size_t);
OM_DECLARE_WIDTH(256)
OM_DECLARE_WIDTH(512)
#undef OM_DECLARE_WIDTH
inline const auto differentiate_face=selected_width()==512 ? differentiate_kernel<512> :
    selected_width()==256 ? differentiate_kernel<256> : differentiate_kernel<128>;
inline const auto dot_pair=selected_width()==512 ? gram_pair<512> :
    selected_width()==256 ? gram_pair<256> : gram_pair<128>;
#else
inline constexpr auto differentiate_face=differentiate_kernel<128>;
inline constexpr auto dot_pair=gram_pair<128>;
#endif
#endif
} // namespace om::ordered
