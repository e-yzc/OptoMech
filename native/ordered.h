#pragma once

#include "scene.h"
#include "intersection.h"
#include "interaction.h"
#include "ordered_simd.h"
#include "ordered_biconic.h"
#ifdef OM_ORDERED_DISPATCH
#include "ordered_dispatch.h"
#endif
#include "irradiance.h"
#include "parallel.h"
#include "reduction.h"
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

struct MeritSample {
    double x, y, weight;
};

// Pixel lookup is independent per ray. Keep only the destination and power
// until we can add in launch order, including hits outside the image window.
struct Contribution {
    std::size_t pixel;
    double power;
};

// Field angles are independent slopes in the entrance pupil's XY axes.
// A tilted plane wave has a linear optical path across the launch plane.
struct Illumination {
    double x=0, y=0, dx=0, dy=0, dz=1;
    bool tilted, finite;
    double distance, distance_y, index;
    Illumination(std::array<double,2> field, double depth, bool finite_object=false, double n=1.,
                 std::optional<double> depth_y={})
        : tilted(field[0]!=0 || field[1]!=0), finite(finite_object), distance(-depth),
          distance_y(-depth_y.value_or(depth)), index(n) {
        if (finite && (!std::isfinite(distance) || std::abs(distance)<1e-12 ||
                       !std::isfinite(distance_y) || std::abs(distance_y)<1e-12))
            throw std::invalid_argument("Object and entrance pupil cannot coincide");
        if (!tilted) return;
        if (!(std::abs(field[0]) < 90 && std::abs(field[1]) < 90))
            throw std::invalid_argument("Field angles must lie strictly between -90 and 90 degrees");
        constexpr double rad=3.14159265358979323846/180.;
        const double tx=std::tan(field[0]*rad), ty=std::tan(field[1]*rad);
        dz=1./std::sqrt(1.+tx*tx+ty*ty);
        dx=tx*dz;
        dy=ty*dz;
        x=depth*tx;
        y=-distance_y*ty;
    }

    Ray start(double u, double v, double power) const {
        if (finite) {
            // All rays in a finite angular field leave the same object point.
            // A virtual entrance pupil can be behind that point.
            const double tx=(u-x)/distance, ty=(v-y)/distance_y;
            const double norm=std::sqrt(1.+tx*tx+ty*ty);
            return {x,y,tx/norm,ty/norm,1./norm,power,0.,0,detected};
        }
        if (!tilted) return {u,v,0.,0.,1.,power,0.,0,detected};
        return {x+u,y+v,dx,dy,dz,power,index*(u*dx+v*dy),0,detected};
    }
};

using Coordinates = std::array<double,2>;

// Solve in entrance-pupil coordinates. At infinity these translate the
// incident plane wave, while at finite conjugates they change only direction.
// Trial intersections ignore vignetting. The final trace reapplies every
// aperture and coating, even when an earlier face clips an aimed ray.
struct StopAimer {
    std::vector<Face> path;
    Illumination beam;
    double launch, radius, scale, scale_y, tolerance, initial_path=0.;

    StopAimer(const std::vector<Face>& faces,std::size_t stop,const Illumination& beam,
              double launch,double radius,double scale,std::optional<double> y_scale={})
        : path(faces.begin(),faces.begin()+stop+1),beam(beam),launch(launch),radius(radius),
          scale(scale),scale_y(y_scale.value_or(scale)),tolerance(1e-12*std::max(1.,radius)) {
        if (!(radius>0 && std::isfinite(radius)))
            throw std::invalid_argument("Iterative aiming requires a finite stop radius");
        for (auto& f:path) {
            f.radius_sq=physics::Infinity;
            f.obscuration.reset();
            if (f.profile) {
                auto p=std::make_shared<Asphere>(*f.profile);
                // The polynomial root search is bounded over twice the
                // nominal radius. Stay within that validated sag domain.
                p->f[physics::APRAD]=p->terms.empty() ? physics::Infinity : 2*p->f[physics::APRAD];
                f.profile=p;
            }
        }
        // Near grazing incidence a distant launch plane loses precision
        // twice, in the first sphere discriminant and in x + t*dx. A
        // centred convex cap is entirely downstream of its vertex. Start
        // there, preserving both the wavefront and absolute optical path.
        const auto& first=path.front();
        if (!beam.finite && beam.dz<.5 && first.direct && !first.pose && !first.profile && !first.biconic &&
            first.curvature>=0 && first.vertex>launch) {
            const double gap=first.vertex-launch;
            this->launch=first.vertex;
            this->beam.distance-=gap;
            this->beam.distance_y-=gap;
            this->beam.x=-this->beam.distance*beam.dx/beam.dz;
            this->beam.y=-this->beam.distance_y*beam.dy/beam.dz;
            initial_path=gap*beam.index/beam.dz;
        }
        chief=solve_chief();
    }

    Ray start(Coordinates input,double power,double& z) const {
        z=launch;
        Ray r=beam.start(input[0],input[1],power);
        r.opl+=initial_path;
        return r;
    }

    // Intersect the last row in local coordinates, before its refraction.
    bool project(const Illumination& light,double u,double v,Coordinates& xy,
                 std::size_t* failed_surface=nullptr) const {
        double z=launch;
        Ray r=light.start(u,v,1.);
        for (std::size_t j=0; j<path.size(); ++j) {
            r=step<true>(path[j],j,j+1==path.size(),z,r);
            if (r.status!=detected) {
                if (failed_surface && !*failed_surface) *failed_surface=j+1;
                return false;
            }
        }
        xy={r.x,r.y};
        return std::isfinite(r.x) && std::isfinite(r.y);
    }

    enum Status { success, invalid_launch, probe_failed, singular, stalled, iteration_limit };
    struct Solution {
        Coordinates input{}, hit{};
        double residual=physics::Infinity;
        std::size_t iterations=0;
        bool converged=false, recovered=false;
        Status status=invalid_launch, initial_status=invalid_launch;
        std::size_t failed_surface=0;
    };
    Solution chief;

    Solution refine(const Illumination& light,Coordinates target,Coordinates seed) const {
        Solution s;
        s.input=seed;
        auto trial=[&](double u,double v,Coordinates& hit) {
            return project(light,u,v,hit,&s.failed_surface);
        };
        if (!trial(seed[0],seed[1],s.hit)) return s;
        s.status=iteration_limit;
        auto error=[&](Coordinates hit) { return std::hypot(hit[0]-target[0],hit[1]-target[1]); };
        s.residual=error(s.hit);
        while (s.residual>tolerance && s.iterations<16) {
            ++s.iterations;
            const auto [u,v]=s.input;
            const double h=1e-6*std::max({1.,std::abs(u),std::abs(v)});
            Coordinates xp,xm,yp,ym;
            if (!trial(u+h,v,xp) || !trial(u-h,v,xm) ||
                !trial(u,v+h,yp) || !trial(u,v-h,ym)) { s.status=probe_failed; break; }
            const double a=xp[0]-xm[0], b=yp[0]-ym[0], c=xp[1]-xm[1], d=yp[1]-ym[1];
            const double det=a*d-b*c;
            if (!(std::abs(det)>1e-13*(a*a+b*b+c*c+d*d))) { s.status=singular; break; }
            const double x=target[0]-s.hit[0], y=target[1]-s.hit[1];
            const double du=2*h*(d*x-b*y)/det, dv=2*h*(a*y-c*x)/det;
            bool improved=false;
            for (double alpha=1.; alpha>=1./256; alpha*=.5) {
                Coordinates next;
                if (trial(u+alpha*du,v+alpha*dv,next) && error(next)<s.residual) {
                    s.input={u+alpha*du,v+alpha*dv};
                    s.hit=next;
                    s.residual=error(next);
                    improved=true;
                    break;
                }
            }
            if (!improved) { s.status=stalled; break; }
        }
        s.converged=s.residual<=tolerance;
        if (s.converged) {
            s.status=success;
            s.failed_surface=0;
        }
        s.initial_status=s.status;
        return s;
    }

    // Follow the chief ray out from the axis only if the direct solve fails.
    // Keep the transverse distance from the ray to the paraxial pupil
    // approximately fixed between steps, avoiding a tan(field) singularity.
    // This seed is computed once before worker threads start tracing.
    Solution solve_chief() const {
        auto direct=refine(beam,{},{});
        if (direct.converged || !beam.tilted) return direct;
        const double sine=std::hypot(beam.dx,beam.dy);
        const double angle=std::atan2(sine,beam.dz);
        double at=0., step=angle/4, cosine=1.;
        Coordinates seed{};
        for (int attempt=0; attempt<128 && step>1e-8; ++attempt) {
            const double next=std::min(angle,at+step);
            auto light=beam;
            if (next<angle) {
                light.dz=std::cos(next);
                light.dx*=std::sin(next)/sine;
                light.dy*=std::sin(next)/sine;
                light.x=-light.distance*light.dx/light.dz;
                light.y=-light.distance_y*light.dy/light.dz;
            }
            const double factor=cosine/light.dz;
            auto result=refine(light,{}, {factor*seed[0],factor*seed[1]});
            direct.iterations+=result.iterations;
            if (!result.converged) {
                step*=.5;
                continue;
            }
            if (next==angle) {
                result.iterations=direct.iterations;
                result.recovered=true;
                result.initial_status=direct.status;
                result.failed_surface=direct.failed_surface;
                return result;
            }
            seed=result.input;
            cosine=light.dz;
            at=next;
            step*=1.5;
        }
        return direct;
    }

    Solution solve(Coordinates target) const {
        for (auto& t:target) t*=radius;
        if (target==Coordinates{}) return chief;
        // Retain the original paraxial start on ordinary fields. At large
        // field angles it may miss the first face or encounter TIR.
        auto s=refine(beam,target,{target[0]/scale,target[1]/scale_y});
        if (s.converged) return s;
        auto retry=refine(beam,target,chief.converged ? chief.input : Coordinates{});
        retry.iterations+=s.iterations;
        retry.recovered=retry.converged;
        retry.initial_status=s.status;
        retry.failed_surface=s.failed_surface;
        if (retry.residual>s.residual) {
            s.iterations=retry.iterations;
            return s;
        }
        return retry;
    }
};

template<bool geometry_only>
inline void centre_on_chief(Summary& result, const Illumination& beam, const std::vector<Face>& faces,
                            double launch, double incident, const std::optional<StopAimer>& aimer = {}) {
    // Compute moments about the chief to avoid subtracting the square of
    // a large image height from a nearly identical second moment.
    if (beam.tilted || faces.front().pose) {
        if (aimer && !aimer->chief.converged) return;
        double z=launch;
        Ray chief=aimer ? aimer->start(aimer->chief.input,incident,z) : beam.start(0.,0.,incident);
        for (std::size_t j=0; j<faces.size() && chief.status==detected; ++j)
            chief=step<geometry_only>(faces[j],j,j+1==faces.size(),z,chief);
        if (chief.status==detected) {
            result.chief_x=chief.x;
            result.chief_y=chief.y;
        }
    }
}

inline void launch_strip(Columns& out, const Illumination& beam, double launch, double pupil,
                         double incident, const Coordinates* points, std::size_t count,
                         std::size_t first, std::size_t n) {
    for (std::size_t i=0; i<n; ++i) {
        const auto [u,v] = points ? points[first+i] : optomech::sunflower(first+i,count);
        out.write(i,beam.start(u*pupil/2,v*pupil/2,incident),launch);
    }
}

// Saved pupil strips at the entrance to a perturbation's first untraced face.
struct Resume {
    const Columns* columns=nullptr;
    std::size_t face=0;
};

// Balance the final group over all batches, keeping the strip merge order
// and respecting the user's limit. Cap image scratch per active worker.
inline std::size_t batch_limit(std::size_t count,std::size_t limit,std::size_t workers,bool image) {
    auto cap=std::min(limit,std::size_t(262144));
    if (image && workers>1) cap=std::min(cap,std::min(workers,std::size_t(16))*16384);
    if (cap<strip || count<=cap) return std::min(count,cap);
    cap-=cap%strip;
    const auto groups=1+(count-1)/cap;
    const auto balanced=1+(count-1)/groups;
    return ((balanced+strip-1)/strip)*strip;
}

template<bool geometry_only=false>
inline Summary trace(const std::vector<Face>& faces, double launch, double pupil, double power,
                     double wavelength_nm, std::size_t count, std::size_t batch_size, std::size_t workers,
                     double* output = nullptr, optomech::Image* image = nullptr, std::size_t offset = 0,
                     double* sphere = nullptr, MeritSample* merit = nullptr,
                     std::array<double,2> field_deg = {}, const Coordinates* pupil_cache=nullptr,
                     Resume saved={}, std::optional<double> object_distance={}, std::size_t stop_index=0,
                     double stop_radius=0., double* aim_detail=nullptr) {
    if (faces.empty() || !count || !batch_size || !workers)
        throw std::invalid_argument("Expected ordered faces and positive ray, batch and worker counts");
    if (geometry_only && (output || image || sphere || merit))
        throw std::invalid_argument("Geometry-only tracing supports summaries only");
    batch_size=batch_limit(count,batch_size,workers,image!=nullptr);
    // Merge in fixed global groups even when a user batch ends inside a group.
    const bool collect = batch_size >= strip;
    std::vector<Summary> partial(collect ? (batch_size+strip-1)/strip : 0);
    // A single task already visits pixels in launch order.
    const bool buffered = image && batch_size >= parallel_threshold && workers > 1;
    std::vector<Contribution> hits(buffered ? batch_size : 0);
    Summary pending;
    Summary result;
    const double incident = geometry_only ? 1. : power * (1. / count);
    const bool finite=object_distance && std::isfinite(*object_distance);
    if (finite) launch=faces.front().vertex-*object_distance;
    double height_scale=1.;
    const double entrance=object_distance ? pupil_z(faces,stop_index,&height_scale) : faces.front().vertex;
    double scale_y=height_scale;
    const bool split=object_distance && std::any_of(faces.begin(),faces.begin()+stop_index,
                                                     [](const Face& f){return bool(f.biconic);});
    const double entrance_y=split ? pupil_z(faces,stop_index,&scale_y,true) : entrance;
    const Illumination beam(field_deg, launch-entrance,finite,faces.front().index,launch-entrance_y);
    std::optional<StopAimer> aimer;
    if (stop_radius) {
        if (!object_distance || saved.columns) throw std::invalid_argument("Invalid aiming prescription");
        aimer.emplace(faces,stop_index,beam,launch,stop_radius,height_scale,scale_y);
    }
    const bool off_axis=beam.tilted || bool(faces.front().pose);
    if (off_axis) centre_on_chief<geometry_only>(result,beam,faces,launch,incident,aimer);
    transport::for_launch_batches(count, batch_size, [&](std::size_t first, std::size_t last) {
        std::atomic<std::size_t> next{0};
        const auto stop = last-first;
        parallel_for(stop, stop < parallel_threshold ? 1 : workers, [&](auto, auto) {
            Columns lanes[2];
            for (;;) {
                const auto base = next.fetch_add(strip, std::memory_order_relaxed);
                if (base >= stop) break;
                const auto n = std::min(strip, stop-base);
                std::size_t k = saved.face;
                if (saved.columns)
                    std::memcpy(&lanes[k%2],saved.columns+base/strip,sizeof(Columns));
                else if (!aimer)
                    launch_strip(lanes[0],beam,launch,pupil,incident,pupil_cache,count,first+base,n);
                // If any lane is exceptional, restart just this face from
                // intact input columns and classify each crossing separately.
                while (!aimer && k+1 < faces.size() && transmit_strip<geometry_only>(faces[k], n, lanes[k%2], lanes[1-k%2])) ++k;
                const auto& input = lanes[k%2];
                Summary local;
                for (std::size_t i=0; i<n; ++i) {
                    double z=launch;
                    Ray r;
                    if (aimer) {
                        const auto index=first+base+i;
                        const auto [u,v]=pupil_cache ? pupil_cache[index] : optomech::sunflower(index,count);
                        const auto aim=aimer->solve({u,v});
                        auto& stats=collect ? local : pending;
                        stats.max_iterations=std::max(stats.max_iterations,aim.iterations);
                        if (aim.converged) {
                            stats.recovered+=aim.recovered;
                            stats.max_residual=std::max(stats.max_residual,aim.residual);
                            r=aimer->start(aim.input,incident,z);
                        } else {
                            ++stats.failed;
                            r={0.,0.,0.,0.,0.,0.,0.,stop_index,aim_failed};
                        }
                        if (aim_detail) {
                            const double row[]={aim.input[0],aim.input[1],aim.hit[0],aim.hit[1],
                                                aim.residual,double(aim.iterations),double(aim.status),
                                                double(aim.initial_status),double(aim.failed_surface)};
                            std::copy_n(row,9,aim_detail+index*9);
                        }
                    } else {
                        z=input.z[i];
                        r=input.read(i);
                    }
                    for (auto j=k; j<faces.size() && r.status == detected; ++j) {
                        if (sphere && j+1 == faces.size()) {
                            // Reference sphere centred on the chief image point in air.
                            const double d = faces[j].vertex-z;
                            const double x=r.x-result.chief_x, y=r.y-result.chief_y;
                            sphere[first+base+i] = r.opl + std::sqrt(d*d + x*x + y*y);
                        }
                        r = step<geometry_only>(faces[j], j, j+1 == faces.size(), z, r);
                    }
                    auto relative=r;
                    if (off_axis) {
                        relative.x-=result.chief_x;
                        relative.y-=result.chief_y;
                    }
                    if (collect) local.record(relative);
                    else {
                        // Sub-strip batches run on one thread and can straddle a global strip.
                        pending.record(relative);
                        if ((first+base+i+1)%strip == 0 || first+base+i+1 == count) {
                            result.merge(pending);
                            pending = {};
                        }
                    }
                    if (image) {
                        auto index = optomech::Image::skipped;
                        if (r.status == detected && physics::I(r.surface) == image->surface)
                            index = image->pixel(offset+first+base+i, wavelength_nm, r.dz, r.x, r.y);
                        if (buffered) hits[base+i] = {index, r.power};
                        else image->accumulate(index, r.power);
                    }
                    if (merit) merit[first+base+i] = {r.x, r.y, r.power};
                    if (output) {
                        double* row = output + (first+base+i)*9;
                        const double values[]{r.x,r.y,r.dx,r.dy,r.dz,r.power,r.opl,double(r.surface),double(r.status)};
                        std::copy_n(values, 9, row);
                    }
                }
                if (collect) partial[base/strip] = local;
            }
        });
        if (collect) {
            for (std::size_t i=0; i<stop; i+=strip) result.merge(partial[i/strip]);
        }
        if (buffered) {
            for (std::size_t i=0; i<stop; ++i) image->accumulate(hits[i].pixel, hits[i].power);
        }
    });
    return result;
}
#endif // !OM_ORDERED_WIDTH
} // namespace om::ordered
