#pragma once

#include "scene/scene.h"
#include "tracing/intersection.h"
#include "tracing/interaction.h"
#include "sequential/ordered_simd.h"
#include "sequential/ordered_biconic.h"
#ifdef OM_ORDERED_DISPATCH
#include "sequential/ordered_dispatch.h"
#endif
#include "wave/irradiance.h"
#include "core/parallel.h"
#include "core/reduction.h"
#include <atomic>
#include <cstring>
#include <memory>

namespace om::ordered {
// A single bench surface in ray coordinates. Only non-spherical faces
// need the packed intersection and normal data.
struct Asphere {
    std::array<double,physics::NF+1> f{};
    std::array<physics::I,physics::NI> i{};
    std::vector<double> terms;

    Asphere(double c,double radius,const optomech::Profile& profile,double a2=0) : terms(profile.terms) {
        using namespace physics;
        f[R0]=f[R0+4]=f[R0+8]=1;
        f[C]=c;
        f[K1]=1+profile.conic;
        f[AP_COS]=f[WY]=1;
        f[APRAD]=radius;
        f[NF]=a2;
        // Select the polynomial intersection and normal code even with A2 alone.
        if (a2 && terms.empty()) terms.push_back(0.);
        if (!terms.empty()) {
            const double reach=profile.bound(c,2*radius)+std::abs(a2)*square(2*radius);
            f[BR2]=square(std::hypot(2*radius,reach)*(1+1e-9)+1e-6);
            if (!std::isfinite(f[BR2])) throw std::invalid_argument("Polynomial surface needs a finite aperture and sag");
        }
        i[I_SHAPE]=-1;
        i[I_NASPH]=I(terms.size());
    }
    physics::View<const double,2> sf() const { return {f.data(),{1,physics::NF+1}}; }
    physics::View<const physics::I,2> si() const { return {i.data(),{1,physics::NI}}; }
    physics::View<const double,2> sa() const { return {terms.data(),{1,physics::I(terms.size())}}; }
};

// Absolute vertex and local x, y, z axes expressed in prescription coordinates.
using Pose = std::array<double,12>;

struct Obscuration {
    double inner_sq, half_width, x, y;
    std::vector<std::array<double,2>> arms;

    bool blocks(double u,double v) const {
        if (u*u+v*v<inner_sq) return true;
        u-=x;
        v-=y;
        for (auto [c,s]:arms)
            if (u*c+v*s>=0 && std::abs(v*c-u*s)<=half_width) return true;
        return false;
    }
};

// The image plane is the final row. If no frame is supplied all faces
// share a local frame with the nominal optical axis along +z.
struct Face {
    double vertex, curvature, radius_sq, index, ratio;
    std::shared_ptr<const Asphere> profile{};

    bool direct=false, mirror=false, reverse=false;
    double throughput=-1.;
    std::shared_ptr<const Pose> pose{};
    std::shared_ptr<const Obscuration> obscuration{};
    std::shared_ptr<const Biconic> biconic{};

    void shape(const optomech::Profile& p, double a2=0) {
        if (!p.spherical() || a2) profile=std::make_shared<const Asphere>(curvature,std::sqrt(radius_sq),p,a2);
    }
};

// Propagate height and slope from the first vertex to the stop. The ray
// passing through its centre satisfies A*x+B*slope=0, so crosses the
// unperturbed axis a distance B/A from the first vertex.
inline double pupil_z(const std::vector<Face>& faces, std::size_t stop, double* height_scale=nullptr,
                      bool y_axis=false) {
    if (faces.size()<2 || stop>=faces.size()-1)
        throw std::invalid_argument("Expected an optical surface as aperture stop");
    double a=1., b=0., c=0., d=1.;
    for (std::size_t j=0; j<stop; ++j) {
        const auto& f=faces[j];
        const double mu=f.mirror ? -1. : f.ratio;
        const double curvature=y_axis && f.biconic ? f.biconic->y.c :
                               f.curvature+(f.profile ? 2*f.profile->f[physics::NF] : 0.);
        const double bend=(mu-1.)*curvature;
        c=mu*c+bend*a;
        d=mu*d+bend*b;
        const double gap=faces[j+1].vertex-f.vertex;
        a+=gap*c;
        b+=gap*d;
    }
    if (!(std::abs(a)>1e-14) || !std::isfinite(b/a))
        throw std::invalid_argument("Stop has no finite paraxial entrance pupil");
    if (height_scale) *height_scale=a;
    return faces.front().vertex+b/a;
}

enum Status { detected, clipped, missed, tir, aim_failed };
template<typename T> struct RayState {
    T x, y, dx, dy, dz, power, opl;
    std::size_t surface;
    // Packed lanes need only flag a retry. The scalar pass classifies losses.
    std::conditional_t<std::is_same_v<T,double>, Status, decltype(T{} > 0.)> status;
};
using Ray = RayState<double>;

// Inline the shared surface math so the compiler can vectorize transmitted rays.
template<bool dense = false, bool geometry_only = false, typename T>
OM_RAY_INLINE RayState<T> advance(const Face& f, std::size_t k, bool image, T& z, RayState<T> r) {
    using namespace physics;
    using std::sqrt;
    using Mask = decltype(T{} > 0.);
    auto [x, y, dx, dy, dz, power, opl, surface, status] = r;
    const double c = f.curvature;
    const double vertex = !dense && f.pose ? 0. : f.vertex;
    const T lz = z - vertex;
    T t = Infinity;
    Mask crosses{};
    if (dense || (!f.profile && !f.biconic)) {
        auto [a, b, disc] = quadric_roots(x, y, lz, dx, dy, dz, c, 1., 1.);
        // A sphere also has a far sheet. Choose the first forward crossing
        // of the vertex sheet inside the physical aperture.
        if constexpr (dense) {
            // Common transmitted path. Test both roots because the stable
            // quadratic can return them in either order.
            const Mask use_a = (a > 1e-9) & (c * (lz + a * dz) <= 1.000001);
            const Mask use_b = (b > 1e-9) & (c * (lz + b * dz) <= 1.000001);
            // Mask the second root before comparing. This keeps GCC's
            // predicates at the same width as the ray coordinates.
            const T candidate = choose(use_b, b, Infinity);
            t = choose(use_a & (a <= candidate), a, candidate);
        } else {
            bool outside = false;
            for (double d : {a, b}) {
                // Explicit sequential rows may coincide (e.g. stop and first face).
                if (disc < 0 || !(d > (f.direct ? -1e-10 : 1e-9) && d < t) || c * (lz + d * dz) > 1.000001) continue;
                if (square(x + d * dx) + square(y + d * dy) <= f.radius_sq) t = d;
                else outside = true;
            }
            if (!std::isfinite(t))
                return {x, y, dx, dy, dz, 0, opl, k, outside ? clipped : missed};
        }
        crosses = (disc >= 0) & (t < Infinity);
        if constexpr (dense) t = choose(crosses, t, 0.);
    } else if constexpr (!dense) {
        if (f.biconic) {
            t=f.biconic->intersect(x,y,lz,dx,dy,dz);
            if (!std::isfinite(t)) return {x,y,dx,dy,dz,0,opl,k,missed};
            if (square(x+t*dx)+square(y+t*dy)>f.radius_sq) return {x,y,dx,dy,dz,0,opl,k,clipped};
        } else {
            const auto& p=*f.profile;
            const auto [hit,clip]=physics::surface(0,x,y,lz,dx,dy,dz,f.direct ? -1e-10 : 1e-9,p.sf(),p.si(),p.sa(),{});
            if (!std::isfinite(hit))
                return {x,y,dx,dy,dz,0,opl,k,std::isfinite(clip) ? clipped : missed};
            t=hit;
        }
    }
    if constexpr (!dense) t=std::max(0.,t);
    x = x + t * dx;
    y = y + t * dy;
    z = z + t * dz;
    if constexpr (!geometry_only) opl = opl + t * f.index;
    if constexpr (!dense) {
        if (f.obscuration && f.obscuration->blocks(x,y)) return {x,y,dx,dy,dz,0,opl,k,clipped};
        if (image) return {x, y, dx, dy, dz, power, opl, k, detected};
    }

    T mx,my,mz;
    if (dense || (!f.profile && !f.biconic)) {
        // Incident-facing unit normal of the spherical cap (also a plane at c=0).
        mx = c * x; my = c * y; mz = c * (z - vertex) - 1.;
        const T norm = sqrt(mx * mx + my * my + mz * mz);
        mx = mx / norm;
        my = my / norm;
        mz = mz / norm;
    } else if constexpr (!dense) {
        if (f.biconic) {
            mx=f.biconic->x.slope(x);
            my=f.biconic->y.slope(y);
            mz=-1.;
            const double norm=sqrt(mx*mx+my*my+1.);
            mx/=norm; my/=norm; mz/=norm;
        } else {
            const auto& p=*f.profile;
            const auto [nx,ny,nz]=normal_world(0,x,y,z-vertex,p.sf(),p.si(),p.sa());
            mx=-nx; my=-ny; mz=-nz;
        }
    }
    if constexpr (!dense) {
        if (f.pose ? dz<0 : f.reverse) {mx=-mx; my=-my; mz=-mz;}
    }
    const T cosi = -(dz * mz + dx * mx + dy * my);
    if constexpr (!dense) {
        if (cosi <= 0) return {x, y, dx, dy, dz, 0, opl, k, missed};
        if (f.mirror) {
            dx+=2*cosi*mx;
            dy+=2*cosi*my;
            dz+=2*cosi*mz;
            const double norm=sqrt(dx*dx+dy*dy+dz*dz);
            if constexpr (!geometry_only) if (f.throughput>=0) power*=f.throughput;
            return {x,y,dx/norm,dy/norm,dz/norm,power,opl,k,detected};
        }
    }
    const T sin2 = transmitted_sine_sq(f.ratio, cosi);
    if constexpr (!dense) {
        if (sin2 > 1.) return {x, y, dx, dy, dz, 0, opl, k, tir};
    }
    const T cos2 = 1. - sin2;
    const T cost = sqrt(choose(cos2 > 0., cos2, 0.));
    if constexpr (!geometry_only)
        power = power * (!dense && f.throughput>=0. ? f.throughput : 1. - reflectance(cosi, cost, f.ratio, -1.));
    std::tie(dx, dy, dz) = transmit(dx, dy, dz, mx, my, mz, f.ratio, cosi, cost);
    const T length = sqrt(dz * dz + dx * dx + dy * dy);
    dx = dx / length;
    dy = dy / length;
    dz = dz / length;
    const Mask ok = crosses & (x*x + y*y <= f.radius_sq) & (cosi > 0.) & (sin2 <= 1.);
    if constexpr (std::is_same_v<T,double>)
        return {x, y, dx, dy, dz, power, opl, k, dense && !ok ? missed : detected};
    else
        return {x, y, dx, dy, dz, power, opl, k, !ok};
}

struct Summary {
    std::size_t counts[4]{};
    std::size_t failed=0, max_iterations=0, recovered=0;
    double max_residual=0.;
    double chief_x=0, chief_y=0;
    optomech::reduction::Accumulator weight, sx, sy, sr2, sopl;

    void merge(const Summary& s) {
        for (std::size_t i=0; i<4; ++i) counts[i] += s.counts[i];
        failed+=s.failed;
        recovered+=s.recovered;
        max_iterations=std::max(max_iterations,s.max_iterations);
        max_residual=std::max(max_residual,s.max_residual);
        weight.add(s.weight.value());
        sx.add(s.sx.value());
        sy.add(s.sy.value());
        sr2.add(s.sr2.value());
        sopl.add(s.sopl.value());
    }

    std::array<double, 5> metrics() const {
        const double w = weight.value();
        if (!w) return {};
        const double x = sx.value()/w, y = sy.value()/w;
        return {w, x+chief_x, y+chief_y, std::sqrt(std::max(0., sr2.value()/w - x*x - y*y)), sopl.value()/w};
    }

    void record(const Ray& r) {
        ++counts[r.status==aim_failed ? missed : r.status];
        if (r.status != detected) return;
        weight.add(r.power);
        sx.add(r.power * r.x);
        sy.add(r.power * r.y);
        // Centred on-axis pupils have the chief at (0,0). Compute moments
        // about that fixed origin so batch boundaries cannot move the spot.
        sr2.add(r.power * (r.x*r.x + r.y*r.y));
        sopl.add(r.power * r.opl);
    }
};

// Surface-local columns keep contiguous lanes in the same cache. Keep the
// previous face until the entire strip has passed the transmission checks.
inline constexpr std::size_t strip = 64;
inline constexpr std::size_t parallel_threshold = 512;
struct Columns {
    double x[strip], y[strip], z[strip], dx[strip], dy[strip], dz[strip], w[strip], opl[strip];

    Ray read(std::size_t i) const {
        return {x[i], y[i], dx[i], dy[i], dz[i], w[i], opl[i], 0, detected};
    }

    void write(std::size_t i, const Ray& r, double depth) {
        x[i] = r.x; y[i] = r.y; z[i] = depth;
        dx[i] = r.dx; dy[i] = r.dy; dz[i] = r.dz;
        w[i] = r.power; opl[i] = r.opl;
    }
};

#ifdef OM_ORDERED_WIDTH
template<bool geometry_only>
static OM_RAY_INLINE bool transmit_wide(const Face& face, std::size_t n, const Columns& before, Columns& after) {
#else
// A stable function boundary for inspection of the production machine code.
template<bool geometry_only>
#ifdef _MSC_VER
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline bool transmit_dense(const Face& face, std::size_t n, const Columns& before, Columns& after) {
#endif
    std::size_t i=0;
#ifdef OM_ORDERED_PACKED
    using simd::Pack;
    simd::Mask retry{};
    constexpr auto lanes = sizeof(Pack)/sizeof(double);
    for (; i+lanes<=n; i+=lanes) {
        const RayState<Pack> ray{Pack::load(before.x+i), Pack::load(before.y+i),
                                 Pack::load(before.dx+i), Pack::load(before.dy+i), Pack::load(before.dz+i),
                                 Pack::load(before.w+i), Pack::load(before.opl+i), 0, {}};
        Pack z=Pack::load(before.z+i);
        const auto r=advance<true,geometry_only>(face,0,false,z,ray);
        r.x.store(after.x+i); r.y.store(after.y+i); z.store(after.z+i);
        r.dx.store(after.dx+i); r.dy.store(after.dy+i); r.dz.store(after.dz+i);
        r.power.store(after.w+i); r.opl.store(after.opl+i);
        retry=retry|r.status;
    }
    unsigned bad = retry.any();
#ifdef OM_ORDERED_WIDTH
    for (; i<n; ++i)
#else
    if (i<n) // A partial pair has exactly one scalar lane.
#endif
#else
    unsigned bad = 0;
#if defined(__clang__) && defined(__aarch64__)
    // Four independent vector groups hide the long dependency chain from
    // the intersection through the two normalizations. No reassociation.
#pragma clang loop interleave_count(4)
#endif
    for (; i<n; ++i)
#endif
    {
        double z = before.z[i];
        const auto r = advance<true,geometry_only>(face, 0, false, z, before.read(i));
        after.write(i, r, z);
        bad |= r.status;
    }
    return !bad;
}

#ifndef OM_ORDERED_WIDTH
// Intersect in the physical surface frame. Return to prescription coordinates
// after each interaction, except for the detector's local readout.
template<bool geometry_only>
inline Ray step(const Face& face, std::size_t k, bool image, double& z, Ray r) {
    if (!face.pose) return advance<false,geometry_only>(face,k,image,z,r);
    const auto& p=*face.pose;
    auto local=[&](double x,double y,double z) {
        return std::make_tuple(x*p[3]+y*p[4]+z*p[5],x*p[6]+y*p[7]+z*p[8],x*p[9]+y*p[10]+z*p[11]);
    };
    auto global=[&](double u,double v,double w) {
        return std::make_tuple(u*p[3]+v*p[6]+w*p[9],u*p[4]+v*p[7]+w*p[10],u*p[5]+v*p[8]+w*p[11]);
    };
    std::tie(r.x,r.y,z)=local(r.x-p[0],r.y-p[1],z-p[2]);
    std::tie(r.dx,r.dy,r.dz)=local(r.dx,r.dy,r.dz);
    r=advance<false,geometry_only>(face,k,image,z,r);
    if (!image) {
        std::tie(r.x,r.y,z)=global(r.x,r.y,z);
        r.x+=p[0];
        r.y+=p[1];
        z+=p[2];
        std::tie(r.dx,r.dy,r.dz)=global(r.dx,r.dy,r.dz);
    }
    return r;
}

template<bool geometry_only>
inline bool transmit_strip(const Face& face, std::size_t n, const Columns& before, Columns& after) {
    if (face.pose || face.mirror || face.reverse || face.throughput>=0.) return false;
    if (face.profile || face.biconic || face.obscuration) {
        for (std::size_t i=0; i<n; ++i) {
            double z=before.z[i];
            const auto r=advance<false,geometry_only>(face,0,false,z,before.read(i));
            if (r.status!=detected) return false;
            after.write(i,r,z);
        }
        return true;
    }
#ifdef OM_ORDERED_DISPATCH
    return dispatch<geometry_only>(face,n,before,after);
#else
    return transmit_dense<geometry_only>(face,n,before,after);
#endif
}
#endif // !OM_ORDERED_WIDTH
} // namespace om::ordered
