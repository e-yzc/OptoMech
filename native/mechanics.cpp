// Geometry shared by standalone traces and Python hardware assembly.
#include "mechanics.h"
#include "physics.h"
#include "report_format.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>

namespace optomech::mech {
constexpr double pi = 3.14159265358979323846;

namespace {
// Match the compensated three-term sum used by Python for bore height and reach.
double sum3(XYZ values) {
    double sum = 0., error = 0.;
    for (double x : values) {
        double t = sum+x;
        error += std::abs(sum) >= std::abs(x) ? (sum-t)+x : (x-t)+sum;
        sum = t;
    }
    return sum + error;
}

// Python's **2 calls libm. Constant-folding to x*x differs by an ulp on some libms.
double square(double x) {
    const volatile double exponent = 2.;
    return std::pow(x, exponent);
}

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

// Python rounds the input value, not the possibly rounded product at a half step.
static double rounded(double x, int digits) {
    const double scale = digits == 6 ? 1e6 : digits == 3 ? 1000 : 10;
    const double y = x * scale;
    if (std::abs(y) >= 0x1p52) return x;
    double n = std::nearbyint(y);
    if (std::abs(y - n) == 0.5) {
        double error = std::fma(x, scale, -y);
        if (error > 0) n = std::ceil(y);
        if (error < 0) n = std::floor(y);
    }
    return n / scale;
}

double base_angle(double angle) {
    double d = std::fmod(angle * (180./pi), 360.);
    double degrees = rounded(d < 0 ? d+360. : d, 1);
    return degrees >= 360. || degrees == 0. ? 0. : degrees;
}

Table table(XY corner, XY size, double pitch, double inset) {
    Table t{corner, size, {}, pitch, 0., {}};
    for (int i = 0; i < 2; ++i) {
        t.first[i] = corner[i] + inset;
        // Python's // removes the division remainder before rounding the quotient.
        double span = size[i] - 2 * inset;
        double q = std::nearbyint((span - std::fmod(span, pitch)) / pitch);
        if (!(q >= 0 && q < 2147483646)) throw std::invalid_argument("Invalid breadboard hole grid");
        t.count[i] = int(q) + 1;
    }
    return t;
}

Body slab(const Table& t, double h) {
    return {{t.corner[0] + t.size[0]/2, t.corner[1] + t.size[1]/2, t.top - h/2}, {t.size[0], t.size[1], h}};
}

// Clearance advice uses the original local box, including a pitched or
// articulated placement. The ray transport separately models bores.
bool segment_hits(XYZ center, XYZ size, const Axes& axes, XYZ from, XYZ to) {
    double enter=0, leave=1;
    for (int i=0;i<3;++i) {
        auto project=[&](const XYZ& p) {
            double result=0;
            for (int j=0;j<3;++j) result+=axes[i][j]*(p[j]-center[j]);
            return result;
        };
        double a=project(from),delta=project(to)-a,half=size[i]/2;
        if (std::abs(delta)<1e-12) {
            if (std::abs(a)>half) return false;
            continue;
        }
        double lo=(-half-a)/delta,hi=(half-a)/delta;
        if (lo>hi) std::swap(lo,hi);
        enter=std::max(enter,lo);
        leave=std::min(leave,hi);
        if (enter>leave) return false;
    }
    return true;
}

Axes frame(double yaw, double pitch) {
    const double c = std::cos(yaw), s = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
    return {{{cp*c, cp*s, sp}, {-s, c, 0}, {-sp*c, -sp*s, cp}}};
}

std::array<XY, 4> corners(const Body& b) {
    double c = std::cos(b.yaw), s = std::sin(b.yaw), x = b.size[0]/2, y = b.size[1]/2;
    auto corner = [&](double u, double v) {
        return XY{b.center[0] + c*u - s*v, b.center[1] + s*u + c*v};
    };
    return {corner(x, y), corner(x, -y), corner(-x, -y), corner(-x, y)};
}

// A rectangular lattice separates by axis. Ties go to the first hole in
// table order, including the case of a post midway between four holes.
XY nearest_hole(const Table& t, XY post) {
    XY result;
    for (int i=0;i<2;++i) {
        if (t.count[i]<1 || !(t.pitch>0)) throw std::invalid_argument("Invalid table hole grid");
        double j=std::clamp(std::floor((post[i]-t.first[i])/t.pitch),0.,t.count[i]-1.);
        double lo=t.first[i]+j*t.pitch, hi=t.first[i]+std::min(j+1,t.count[i]-1.)*t.pitch;
        result[i]=std::abs(post[i]-lo)<=std::abs(post[i]-hi) ? lo : hi;
    }
    return result;
}

double overrun(const Body& b, const Table& t) {
    double out = 0;
    for (auto p : corners(b))
        for (int i = 0; i < 2; ++i)
            out = std::max({out, t.corner[i] - p[i], p[i] - t.corner[i] - t.size[i]});
    return out;
}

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

XY along(XYZ axis) {
    const double flat = std::hypot(axis[0], axis[1]);
    return flat > 1e-9 ? XY{axis[0]/flat, axis[1]/flat} : XY{1., 0.};
}

XY shift(XYZ position, XY direction, double offset) {
    return {position[0] + direction[0]*offset, position[1] + direction[1]*offset};
}

XY offsets(double thickness, double seat, double post, double tap, double body, double optic) {
    if (!std::isnan(tap)) return {body, tap};
    if (std::isnan(seat)) return {0., 0.};
    double recess = optic ? std::max(0., seat - optic) : 0.;
    return {recess - thickness/2, recess - post};
}

std::vector<std::string> alternatives(double height,double top,double base_t,double axis_height,
                                      const Stock& holders,const Stock& posts) {
    std::vector<std::pair<double,std::string>> choices;
    for (const auto& [h,length,bore]:holders) for (const auto& post:posts) {
        auto [lo,hi]=height_range(top,base_t,length,bore,std::get<1>(post),axis_height);
        if (lo<=height && height<=hi)
            choices.emplace_back(std::abs((lo+hi)/2-height),h+" with "+std::get<0>(post));
    }
    std::sort(choices.begin(),choices.end());
    std::vector<std::string> result;
    for (auto& choice:choices) {
        if (result.size()==3) break;
        result.push_back(std::move(choice.second));
    }
    return result;
}

XY height_range(double top, double base_t, double height, double bore, double length, double axis_height) {
    double z = top + base_t + height + length + axis_height;
    return {z - std::min(bore, length), z - engagement};
}

Body base_body(const Base& b, XY p, double top, double yaw) {
    double off = b.size[0]/2 - b.hole_from_end;
    return {{p[0] + off*std::cos(yaw), p[1] + off*std::sin(yaw), top + b.size[2]/2},
            b.size, yaw, false, {p[0], p[1], top}};
}

Body holder_body(const Support& s, double top, double yaw) {
    double z = top + (s.base ? s.base->size[2] : 0.);
    auto [x, y] = s.post;
    return {{x, y, z + s.holder_height/2}, {s.holder_diameter, s.holder_diameter, s.holder_height},
            yaw + pi/2, true, {x, y, z}};
}

Body post_body(XY p, double bottom, double diameter, double length) {
    return {{p[0], p[1], bottom - length/2}, {diameter, diameter, length}, 0, true,
            {p[0], p[1], bottom - length}};
}

Body mount_body(const Mount& m, XYZ pos, XY center, double yaw, double offset) {
    XYZ size = m.size;
    if (!m.camera && !m.platform) size[2] = m.axis_height + size[1]/2;
    Body b{{center[0], center[1], pos[2] - m.axis_height + size[2]/2}, size, yaw, false, pos};
    if (!m.platform) {
        b.bore = m.aperture/2;
        if (m.camera) b.end = .05 - offset;
        else b.anchor = {center[0], center[1], pos[2]};
    }
    return b;
}

// Rotate the moving plate, including its bore, about the optic centre. The
// rear plate stays aligned to the post. Clearance is a recess in that plate.
std::array<Body, 2> kinematic_plates(const Body& whole, double front, double pitch, XYZ pivot, double clearance) {
    auto base = frame(whole.yaw, 0.), tilted = frame(whole.yaw, pitch);
    auto translate = [&](double d) {
        XYZ p = whole.center;
        for (int i = 0; i < 3; ++i) p[i] += d*base[0][i];
        return p;
    };
    auto turn = [&](XYZ p) {
        XYZ result = pivot;
        for (int j = 0; j < 3; ++j) {
            double d = sum3({(p[0]-pivot[0])*base[j][0], (p[1]-pivot[1])*base[j][1],
                             (p[2]-pivot[2])*base[j][2]});
            for (int i = 0; i < 3; ++i) result[i] += d*tilted[j][i];
        }
        return result;
    };
    Body back = whole, moving = whole;
    back.size[0] -= front + clearance;
    back.center = translate(-(front+clearance)/2);
    moving.size[0] = front;
    moving.center = turn(translate((whole.size[0]-front)/2));
    moving.anchor = turn(whole.anchor);
    moving.pitch = pitch;
    return {back, moving};
}

// The support post goes under the area centroid of the prism outline,
// whose coordinates are given in the top end's local plane.
XY prism_center(XYZ position, const std::vector<XY>& outline, const Axes& top) {
    double area = 0, x = 0, y = 0;
    for (size_t i = 0; i < outline.size(); ++i) {
        const auto& a = outline[i];
        const auto& b = outline[(i+1)%outline.size()];
        double w = a[0]*b[1] - b[0]*a[1];
        area += w;
        x += (a[0]+b[0])*w;
        y += (a[1]+b[1])*w;
    }
    if (!area) throw std::invalid_argument("Prism has zero base area");
    x /= 3*area;
    y /= 3*area;
    return {position[0] + x*top[0][0] + y*top[1][0], position[1] + x*top[0][1] + y*top[1][1]};
}

std::array<Body, 5> cage_frame(XY center) {
    constexpr double pitch = 36, rod = 4;
    std::array<Body, 5> bodies;
    bodies[0] = {{center[0], center[1], cage_base/2}, {cage_width, cage_width, cage_base}};
    int i = 1;
    for (double dx : {-pitch/2, pitch/2})
        for (double dy : {-pitch/2, pitch/2})
            bodies[i++] = {{center[0]+dx, center[1]+dy, (cage_top+cage_base)/2},
                            {rod, rod, cage_top-cage_base}, 0, true};
    return bodies;
}

std::array<Body, 2> cage_clamps(XY center, XYZ axis, double z, double radius) {
    std::array<Body, 2> bodies;
    for (int i = 0; i < 2; ++i) {
        double sign = i ? 1 : -1;
        Body& jaw = bodies[i];
        jaw.center = {center[0], center[1], z};
        if (std::abs(axis[2]) <= 1e-8) {
            jaw.center[2] += sign*(radius+cage_jaw/2);
            jaw.size = {cage_width, cage_width, cage_jaw};
        } else {
            // Side rails leave a clear path for the vertical beam.
            int side = std::abs(axis[0]) > .5 ? 1 : 0;
            jaw.center[side] += sign*(cage_width/2+radius)/2;
            jaw.size = {cage_width, cage_width, 8};
            jaw.size[side] = cage_width/2-radius;
        }
    }
    return bodies;
}

// The clamp anchor is on the post axis at the lower resting face. The
// two arms and guide rods use the same transforms in tracing, CAD and STEP.
std::array<Body,3> clamp_bodies(const Clamp& m,XYZ pos,XYZ axis,double across,double up,double bottom) {
    auto dir=along(axis);
    auto world=[&](double x,double y,double z) {
        x-=m.seat_x;
        y-=m.seat_y+across/2;
        return XYZ{pos[0]+x*dir[0]-y*dir[1],pos[1]+x*dir[1]+y*dir[0],z};
    };
    const double rest=pos[2]-up/2, top=rest+up, yaw=std::atan2(dir[1],dir[0]);
    const auto anchor=world(0,0,rest);
    auto body=[&](XY x,XY y,double mid,double height) {
        return Body{world((x[0]+x[1])/2,(y[0]+y[1])/2,mid),{x[1]-x[0],y[1]-y[0],height},yaw,false,anchor};
    };
    return {body(m.body_x,m.body_y,(bottom+rest)/2,rest-bottom),
            body(m.body_x,m.body_y,top+m.top_height/2,m.top_height),
            body(m.rods_x,m.rods_y,rest+up/2,up)};
}

Body laser_body(XYZ position, XYZ axis, XYZ size) {
    XY dir = along(axis);
    double n = std::sqrt(sum3({axis[0]*axis[0], axis[1]*axis[1], axis[2]*axis[2]}));
    XYZ center = position;
    for (int i = 0; i < 3; ++i) center[i] -= axis[i]/n * size[0]/2;
    return {center, size, std::atan2(dir[1], dir[0]), false, position, 0., none,
            std::asin(std::clamp(axis[2]/n, -1., 1.))};
}

std::optional<Body> stand(const Body& laser, const Table& t, const std::string& name,
                          std::vector<std::string>& notes) {
    const auto envelope=upright_body(laser);
    double top=t.top, bottom=laser.center[2]-envelope.size[2]/2;
    for (const auto& p:corners(envelope)) {
        if (t.corner[0]<=p[0] && p[0]<=t.corner[0]+t.size[0] &&
            t.corner[1]<=p[1] && p[1]<=t.corner[1]+t.size[1]) continue;
        auto text=report_format::stream();
        text << "'" << name << "': its " << laser.size[0] << " mm long laser box reaches past the edge of the table. "
             << "Move the source onto the table or shorten 'body'.";
        notes.push_back(text.str());
        break;
    }
    if (bottom<top-touch) {
        auto text=report_format::stream();
        text << "'" << name << "': its laser box is " << laser.size[2] << " mm tall, so at a beam height of "
             << laser.anchor[2]-top << " mm it reaches " << top-bottom
             << " mm below the table top. Raise the beam or reduce the box height.";
        notes.push_back(text.str());
    }
    if (bottom <= top + touch) return {};
    double x = laser.center[0], y = laser.center[1];
    return Body{{x, y, (top+bottom)/2}, {laser.size[0]/2, laser.size[1]/2, bottom-top},
                laser.yaw, false, {x, y, top}};
}

void pack_body(double *r, const Body& b, const Axes& axes) {
    using namespace physics;
    XYZ r2, bore_z;
    for (int i = 0; i < 3; ++i) {
        r[B_C+i] = b.center[i];
        std::copy(axes[i].begin(), axes[i].end(), r+B_AX+3*i);
        r[B_H+i] = b.size[i]/2;
        r2[i] = square(r[B_H+i]);
        bore_z[i] = (b.anchor[i] - b.center[i])*axes[2][i];
    }
    r[B_ROUND] = b.round;
    r[B_BORE] = b.bore;
    r[B_BOREZ] = sum3(bore_z);
    r[B_BOREEND] = b.end;
    r[B_BR2] = square(std::sqrt(sum3(r2))*(1 + 1e-9) + 1e-6);
}

namespace {
struct Candidate {
    XY hole;
    double distance, angle, total, worst;
    int obstacle = -1;
    bool other_base = false;
    bool bad() const { return total > touch; }
};

// Restrict to a square one pitch larger than the slot reach. Keep the same
// coordinates and tie order as a complete scan of the breadboard.
template<class F>
void holes(const Table& t, XY post, double radius, bool exhaustive, F visit) {
    std::array<int, 2> lo{}, hi = t.count;
    if (!exhaustive) for (int i = 0; i < 2; ++i) {
        double a = std::floor((post[i] - radius - t.first[i]) / t.pitch) - 1;
        double b = std::ceil((post[i] + radius - t.first[i]) / t.pitch) + 2;
        if (std::isfinite(a) && std::isfinite(b)) {
            lo[i] = int(std::clamp(a, 0., double(hi[i])));
            hi[i] = int(std::clamp(b, 0., double(hi[i])));
        }
    }
    for (int i = lo[0]; i < hi[0]; ++i)
        for (int j = lo[1]; j < hi[1]; ++j)
            visit(XY{t.first[0]+i*t.pitch, t.first[1]+j*t.pitch});
}
} // namespace

std::vector<Placement> place(const Table& t, const std::vector<Support>& supports, const std::vector<Body>& fixed,
                             bool exhaustive) {
    std::vector<Placement> result(supports.size());
    std::vector<Body> obstacles = fixed, placed;
    std::vector<size_t> order;
    std::set<XY> claimed;
    for (size_t i = 0; i < supports.size(); ++i) {
        const auto& s = supports[i];
        obstacles.push_back(holder_body(s, t.top, 0));
        if (s.base) order.push_back(i);
        else {
            double nearest = std::numeric_limits<double>::infinity();
            holes(t, s.post, touch, exhaustive, [&](XY h) {
                double d = std::hypot(h[0]-s.post[0], h[1]-s.post[1]);
                if (d <= touch && d < nearest) {
                    nearest = d;
                    result[i].hole = h;
                }
            });
            if (result[i].hole) claimed.insert(*result[i].hole);
        }
    }
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) { return supports[i].name < supports[j].name; });
    for (size_t i : order) {
        const auto& s = supports[i];
        const Base& base = *s.base;
        auto& out = result[i];
        XY u = along(s.axis);
        double want = s.base_deg * (pi/180);
        const bool manual = !std::isnan(want);
        const double reach = std::abs(base.size[0]/2 - base.hole_from_end)
                            + std::hypot(base.size[0], base.size[1])/2 + 1e-6;
        auto nearby = [&](const Body& b) {
            if (exhaustive) return true;
            double r = b.round ? b.size[0]/2 : std::hypot(b.size[0], b.size[1])/2;
            return std::hypot(b.center[0]-s.post[0], b.center[1]-s.post[1]) < reach + r;
        };
        std::vector<size_t> check;
        for (size_t j = 0; j < obstacles.size(); ++j)
            if (j != fixed.size()+i && nearby(obstacles[j])) check.push_back(j);
        std::vector<Candidate> candidates;
        holes(t, s.post, base.reach_max, exhaustive, [&](XY h) {
            double dx = h[0]-s.post[0], dy = h[1]-s.post[1], d = std::hypot(dx, dy);
            if (!(base.reach_min <= d && d <= base.reach_max)) return;
            double angle = std::atan2(dy, dx);
            Body body = base_body(base, s.post, t.top, angle);
            double edge = overrun(body, t);
            Candidate c{h, d, angle, edge, edge};
            for (size_t j : check) {
                double depth = penetration(body, obstacles[j]);
                if (depth > touch) {
                    c.total += depth;
                    if (depth > c.worst) { c.worst = depth; c.obstacle = int(j); }
                }
            }
            for (const auto& b : placed)
                if (nearby(b) && penetration(body, b) > touch) { c.other_base = true; break; }
            candidates.push_back(c);
        });
        // Manual directions select the closest angle. Automatic choices prefer clear
        // holes, then unclaimed holes, clear bases, transverse directions and short slots.
        auto score = [&](const Candidate& c) {
            double dx = c.hole[0]-s.post[0], dy = c.hole[1]-s.post[1];
            double along_beam = std::abs(dx*u[0] + dy*u[1])/c.distance;
            return std::make_tuple(c.bad(), c.bad() ? rounded(c.total, 3) : 0., claimed.count(c.hole),
                                   c.other_base, rounded(along_beam, 3), rounded(c.distance, 3), c.hole);
        };
        auto angular = [&](const Candidate& c) {
            double d = std::abs(std::remainder(c.angle-want, 2*pi));
            return std::make_tuple(rounded(d, 6), rounded(c.distance, 6), c.hole);
        };
        if (candidates.empty()) out.angle = manual ? want : std::atan2(u[1], u[0]) + pi/2;
        else {
            auto best = std::min_element(candidates.begin(), candidates.end(), [&](const auto& a, const auto& b) {
                return manual ? angular(a) < angular(b) : score(a) < score(b);
            });
            out.hole = best->hole;
            out.angle = best->angle;
            claimed.insert(*out.hole);
            if (best->bad()) {
                out.depth = best->worst;
                out.obstacle = best->obstacle;
                for (const auto& c : candidates) if (!c.bad()) out.clear.push_back(c.angle);
            }
        }
        placed.push_back(base_body(base, s.post, t.top, out.angle));
    }
    return result;
}
} // namespace optomech::mech
