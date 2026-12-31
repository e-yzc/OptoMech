#pragma once

#include "scene.h"
#include "intersection.h"
#include "interaction.h"
#include "ordered_simd.h"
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
    std::array<double,physics::NF> f{};
    std::array<physics::I,physics::NI> i{};
    std::vector<double> terms;

    Asphere(double c,double radius,const optomech::Profile& profile) : terms(profile.terms) {
        using namespace physics;
        f[R0]=f[R0+4]=f[R0+8]=1;
        f[C]=c;
        f[K1]=1+profile.conic;
        f[AP_COS]=f[WY]=1;
        f[APRAD]=radius;
        f[BR2]=square(std::hypot(2*radius,profile.bound(c,2*radius))*(1+1e-9)+1e-6);
        i[I_SHAPE]=-1;
        i[I_NASPH]=I(terms.size());
    }
    physics::View<const double,2> sf() const { return {f.data(),{1,physics::NF}}; }
    physics::View<const physics::I,2> si() const { return {i.data(),{1,physics::NI}}; }
    physics::View<const double,2> sa() const { return {terms.data(),{1,physics::I(terms.size())}}; }
};

// All centred faces share the local frame (world Y, Z, X). The image plane
// is the final row. Its diameter is the same as in the converted bench.
struct Face {
    double vertex, curvature, radius_sq, index, ratio;
    std::shared_ptr<const Asphere> profile{};

    void shape(const optomech::Profile& p) {
        if (!p.spherical()) profile=std::make_shared<const Asphere>(curvature,std::sqrt(radius_sq),p);
    }
};

enum Status { detected, clipped, missed, tir };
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
    const T lz = z - f.vertex;
    T t = Infinity;
    Mask crosses{};
    if (dense || !f.profile) {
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
                if (disc < 0 || !(d > 1e-9 && d < t) || c * (lz + d * dz) > 1.000001) continue;
                if (square(x + d * dx) + square(y + d * dy) <= f.radius_sq) t = d;
                else outside = true;
            }
            if (!std::isfinite(t))
                return {x, y, dx, dy, dz, 0, opl, k, outside ? clipped : missed};
        }
        crosses = (disc >= 0) & (t < Infinity);
        if constexpr (dense) t = choose(crosses, t, 0.);
    } else if constexpr (!dense) {
        const auto& p=*f.profile;
        const auto [hit,clip]=physics::surface(0,x,y,lz,dx,dy,dz,1e-9,p.sf(),p.si(),p.sa(),{});
        if (!std::isfinite(hit))
            return {x,y,dx,dy,dz,0,opl,k,std::isfinite(clip) ? clipped : missed};
        t=hit;
    }
    x = x + t * dx;
    y = y + t * dy;
    z = z + t * dz;
    if constexpr (!geometry_only) opl = opl + t * f.index;
    if constexpr (!dense) {
        if (image) return {x, y, dx, dy, dz, power, opl, k, detected};
    }

    T mx,my,mz;
    if (dense || !f.profile) {
        // Incident-facing unit normal of the spherical cap (also a plane at c=0).
        mx = c * x; my = c * y; mz = c * (z - f.vertex) - 1.;
        const T norm = sqrt(mx * mx + my * my + mz * mz);
        mx = mx / norm;
        my = my / norm;
        mz = mz / norm;
    } else if constexpr (!dense) {
        const auto& p=*f.profile;
        const auto [nx,ny,nz]=normal_world(0,x,y,z-f.vertex,p.sf(),p.si(),p.sa());
        mx=-nx; my=-ny; mz=-nz;
    }
    const T cosi = -(dz * mz + dx * mx + dy * my);
    const T sin2 = transmitted_sine_sq(f.ratio, cosi);
    if constexpr (!dense) {
        if (cosi <= 0) return {x, y, dx, dy, dz, 0, opl, k, missed};
        if (sin2 > 1.) return {x, y, dx, dy, dz, 0, opl, k, tir};
    }
    const T cos2 = 1. - sin2;
    const T cost = sqrt(choose(cos2 > 0., cos2, 0.));
    if constexpr (!geometry_only) power = power * (1. - reflectance(cosi, cost, f.ratio, -1.));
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
    double chief_x=0, chief_y=0;
    optomech::reduction::Accumulator weight, sx, sy, sr2, sopl;

    void merge(const Summary& s) {
        for (std::size_t i=0; i<4; ++i) counts[i] += s.counts[i];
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
        ++counts[r.status];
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
template<bool geometry_only>
inline bool transmit_strip(const Face& face, std::size_t n, const Columns& before, Columns& after) {
    if (face.profile) {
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

// Field angles are independent slopes in the detector-local XY axes.
// Aim each plane wave at the centre of the first vertex plane. The
// launch phase varies across that plane even though its depth is fixed.
struct Illumination {
    double x=0, y=0, dx=0, dy=0, dz=1;
    bool tilted;
    Illumination(std::array<double,2> field, double depth) : tilted(field[0]!=0 || field[1]!=0) {
        if (!tilted) return;
        if (!(std::abs(field[0]) < 90 && std::abs(field[1]) < 90))
            throw std::invalid_argument("Field angles must lie strictly between -90 and 90 degrees");
        constexpr double rad=3.14159265358979323846/180.;
        const double tx=std::tan(field[0]*rad), ty=std::tan(field[1]*rad);
        dz=1./std::sqrt(1.+tx*tx+ty*ty);
        dx=tx*dz;
        dy=ty*dz;
        x=depth*tx;
        y=depth*ty;
    }

    Ray start(double u, double v, double power) const {
        if (!tilted) return {u,v,0.,0.,1.,power,0.,0,detected};
        return {x+u,y+v,dx,dy,dz,power,u*dx+v*dy,0,detected};
    }
};

template<bool geometry_only>
inline void centre_on_chief(Summary& result, const Illumination& beam, const std::vector<Face>& faces,
                            double launch, double incident) {
    // Compute moments about the chief to avoid subtracting the square of
    // a large image height from a nearly identical second moment.
    if (beam.tilted) {
        Ray chief=beam.start(0.,0.,incident);
        double z=launch;
        for (std::size_t j=0; j<faces.size() && chief.status==detected; ++j)
            chief=advance<false,geometry_only>(faces[j],j,j+1==faces.size(),z,chief);
        if (chief.status==detected) {
            result.chief_x=chief.x;
            result.chief_y=chief.y;
        }
    }
}

using Coordinates = std::array<double,2>;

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
                     Resume saved={}) {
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
    const Illumination beam(field_deg, launch-faces.front().vertex);
    centre_on_chief<geometry_only>(result,beam,faces,launch,incident);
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
                else
                    launch_strip(lanes[0],beam,launch,pupil,incident,pupil_cache,count,first+base,n);
                // If any lane is exceptional, restart just this face from
                // intact input columns and classify each crossing separately.
                while (k+1 < faces.size() && transmit_strip<geometry_only>(faces[k], n, lanes[k%2], lanes[1-k%2])) ++k;
                const auto& input = lanes[k%2];
                Summary local;
                for (std::size_t i=0; i<n; ++i) {
                    double z = input.z[i];
                    Ray r = input.read(i);
                    for (auto j=k; j<faces.size() && r.status == detected; ++j) {
                        if (sphere && j+1 == faces.size()) {
                            // Reference sphere centred on the chief image point in air.
                            const double d = faces[j].vertex-z;
                            const double x=r.x-result.chief_x, y=r.y-result.chief_y;
                            sphere[first+base+i] = r.opl + std::sqrt(d*d + x*x + y*y);
                        }
                        r = advance<false,geometry_only>(faces[j], j, j+1 == faces.size(), z, r);
                    }
                    auto relative=r;
                    if (beam.tilted) {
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
