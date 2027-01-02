#include "mechanics/mechanics.h"

#include <algorithm>
#include <cmath>

namespace optomech::mech {
constexpr double pi = 3.14159265358979323846;

namespace {
// A unit axis can be one ulp short in libm hypot. That changes a
// grazing contact into a gap. Correct the root with the discarded bits
// of both products and their sum, as in Python's compensated norm.
double horizontal(XYZ axis) {
    double x=std::abs(axis[0]), y=std::abs(axis[1]);
    if (x<y) std::swap(x,y);
    if (x<1e-150) return std::hypot(x,y);
    const double xx=x*x, yy=y*y, sum=xx+yy;
    const double tail=((xx-sum)+yy) + (std::fma(x,x,-xx)+std::fma(y,y,-yy));
    const double h=std::sqrt(sum);
    return h + (std::fma(-h,h,sum)+tail)/(2*h);
}
} // namespace

// Signed minimum separation of two upright cylinders or boxes. Positive is penetration.
template<class Visitor>
static bool box_projections(const Body& a, const Body& b, Visitor visit) {
    auto ca = corners(a), cb = corners(b);
    for (double yaw : {a.yaw, a.yaw + pi/2, b.yaw, b.yaw + pi/2}) {
        const double c = std::cos(yaw), s = std::sin(yaw);
        auto extent = [&](const auto& points) {
            auto proj = [&](XY p) { return c*p[0] + s*p[1]; };
            double lo = proj(points[0]), hi = lo;
            for (auto p : points) {
                lo = std::min(lo, proj(p));
                hi = std::max(hi, proj(p));
            }
            return XY{lo, hi};
        };
        auto pa = extent(ca), pb = extent(cb);
        if (!visit(pa,pb)) return false;
    }
    return true;
}

// The CAD envelope is a box even for a round part. Preserve the order of
// additions at touching faces, including the strict comparison on Z.
bool bounds_overlap(const Body& a, const Body& b, double tol) {
    double za = a.size[2]/2, zb = b.size[2]/2;
    if (!(a.center[2]-za < b.center[2]+zb-tol && b.center[2]-zb < a.center[2]+za-tol))
        return false;
    return box_projections(a,b,[tol](XY pa, XY pb) {
        if (!tol) return pa[1] > pb[0] && pb[1] > pa[0];
        return pa[1] >= pb[0]+tol && pb[1] >= pa[0]+tol;
    });
}

double penetration(const Body& a, const Body& b) {
    double za = a.size[2]/2, zb = b.size[2]/2;
    double d = std::min(a.center[2]+za - (b.center[2]-zb), b.center[2]+zb - (a.center[2]-za));
    if (d <= 0) return d;
    if (a.round && b.round)
        return std::min(d, a.size[0]/2 + b.size[0]/2 - std::hypot(a.center[0]-b.center[0], a.center[1]-b.center[1]));
    if (a.round || b.round) {
        const Body &box = a.round ? b : a, &disc = a.round ? a : b;
        double c = std::cos(box.yaw), s = std::sin(box.yaw);
        double dx = disc.center[0]-box.center[0], dy = disc.center[1]-box.center[1];
        double x = std::abs(c*dx + s*dy) - box.size[0]/2, y = std::abs(-s*dx + c*dy) - box.size[1]/2;
        double gap = x <= 0 && y <= 0 ? std::max(x, y) : std::hypot(std::max(0., x), std::max(0., y));
        return std::min(d, disc.size[0]/2 - gap);
    }
    box_projections(a,b,[&](XY pa, XY pb) {
        d = std::min({d, pa[1] - pb[0], pb[1] - pa[0]});
        return true;
    });
    return d;
}

Body axial_box(XYZ position, XYZ axis, double radius, double z0, double z1) {
    // Exact extent of the cylinder in its yawed frame, where the axial
    // direction lies in the xz plane even for a vertical cylinder.
    const double flat = horizontal(axis), up = std::abs(axis[2]);
    const double half = (z1-z0)/2, mid = (z0+z1)/2;
    for (int k=0; k<3; ++k) position[k] += axis[k]*mid;
    return {position, {2*(flat*half+radius*up), 2*radius, 2*(up*half+radius*flat)},
            flat > 1e-9 ? std::atan2(axis[1], axis[0]) : 0.};
}

Body upright_body(Body b) {
    if (b.pitch != 0.) {
        const double c = std::abs(std::cos(b.pitch)), s = std::abs(std::sin(b.pitch));
        b.size = {c*b.size[0] + s*b.size[2], b.size[1], s*b.size[0] + c*b.size[2]};
        b.pitch = 0.;
    }
    return b;
}

bool checked_pair(const std::string& owner_a, const std::string& a,
                  const std::string& owner_b, const std::string& b) {
    if (owner_a != owner_b) return true;
    if (a == "adapter" || b == "adapter") return false;
    for (auto& roles : mated_roles)
        if ((a == roles[0] && b == roles[1]) || (a == roles[1] && b == roles[0])) return false;
    return true;
}

namespace {
// Bound arithmetic can lose a few ulps on a metre-scale bench. The slack
// only widens this prefilter. The signed depth test uses the exact tolerance.
constexpr double slack = 1e-6;

template<class Visit>
void nearby(const std::vector<Component>& bodies, double tolerance, Visit visit) {
    struct Range { double lo, hi, radius; };
    std::vector<Range> span;
    span.reserve(bodies.size());
    for (const auto& component : bodies) {
        const auto& b=component.body;
        span.push_back({b.center[2]-b.size[2]/2, b.center[2]+b.size[2]/2,
                        b.round ? b.size[0]/2 : std::hypot(b.size[0]/2,b.size[1]/2)});
    }
    for (std::size_t i=0; i<bodies.size(); ++i) {
        for (std::size_t j=i+1; j<bodies.size(); ++j) {
            if (std::min(span[i].hi-span[j].lo, span[j].hi-span[i].lo) <= tolerance-slack) continue;
            if (tolerance >= 0.) { // negative thresholds also request near misses
                auto& a=bodies[i].body.center;
                auto& b=bodies[j].body.center;
                const double dx=a[0]-b[0], dy=a[1]-b[1], reach=span[i].radius+span[j].radius+slack;
                if (dx*dx+dy*dy > reach*reach) continue;
            }
            visit(i,j);
        }
    }
}
} // namespace

std::vector<std::array<std::size_t, 2>> near_pairs(const std::vector<Component>& bodies, double tolerance) {
    std::vector<std::array<std::size_t, 2>> pairs;
    nearby(bodies,tolerance,[&](auto i, auto j) { pairs.push_back({i,j}); });
    return pairs;
}

std::vector<Collision> primitive_collisions(const std::vector<Component>& bodies,
                                           const std::optional<Body>& slab, double tolerance) {
    std::vector<Collision> result;
    nearby(bodies,tolerance,[&](auto i, auto j) {
        auto& a=bodies[i];
        auto& b=bodies[j];
        if (a.role=="obstacle" && b.role=="obstacle") return;
        if (!checked_pair(a.owner,a.role,b.owner,b.role)) return;
        const double depth=penetration(a.body,b.body);
        if (depth>tolerance) result.push_back({i,j,depth});
    });
    if (slab) {
        const double top=slab->center[2]+slab->size[2]/2;
        for (std::size_t i=0; i<bodies.size(); ++i) {
            auto& a=bodies[i].body;
            if (bodies[i].role=="obstacle" || a.center[2]-a.size[2]/2 > top-tolerance+slack) continue;
            const double depth=penetration(a,*slab);
            if (depth>tolerance) result.push_back({i,bodies.size(),depth});
        }
    }
    return result;
}

} // namespace optomech::mech
