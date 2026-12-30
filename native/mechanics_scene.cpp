// The native scene adapter decodes only supported mount styles. Placement,
// envelope construction and ray blocker packing are shared with the Python API.
#include "mechanics.h"
#include "intersection.h"
#include "records.h"
#include "scene.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace optomech {
// Axial range over the annulus in contact with a retaining ring. The
// profile can turn between its endpoints, especially on a cylindrical
// asphere where even a thin annulus sees every x from zero to the rim.
std::array<double,2> Profile::span(double c, double inner, double outer, std::optional<double> sweep) const {
    if (!(0 <= inner && inner <= outer)) throw std::invalid_argument("Invalid retaining annulus");
    const double cy=sweep.value_or(0.);
    if (sweep && !cy) inner=0;
    auto a=height(c,inner), b=height(c,outer);
    double low=std::min(a,b), high=std::max(a,b);
    if (terms.empty() && !cy) return {low,high};
    // For a toroid, at a fixed x the sweep is monotone in y². Thus
    // extrema occur on the x axis or one of the two bounding circles.
    auto k=[&](double z){return cy/(1.-cy*z);};
    auto turn=[&](double z,double y2) {
        if (!y2) return z;
        const double kap=k(z), q=1.-kap*kap*y2;
        if (!(q>=0 && 1.>cy*z)) throw std::invalid_argument("Invalid toroid at the retaining ring");
        return z+kap*y2/(1.+std::sqrt(q));
    };
    auto include=[&](double z) {low=std::min(low,z); high=std::max(high,z);};
    // Reuse the ray solver's interval derivatives. On a circle of fixed
    // radius r, d(sag)/d(x²) has the sign of dz/d(x²)-k(z)/2.
    int subdivisions=4096; // bound work even for a nearly flat derivative
    auto refine=[&](auto&& self,double l,double h,double r2,int depth) -> void {
        auto [zl,zh,gl,gh,ok]=physics::profile_range(l,h,c,1.+conic,terms.size(),
                                                    [&](auto i){return terms[i];},0.);
        if (!ok) throw std::invalid_argument("Invalid contact profile");
        if (r2) {
            if (std::max(cy*zl,cy*zh)>=1.) { gl=-1; gh=1; }
            else {gl-=k(zh)/2; gh-=k(zl)/2;}
        }
        if (gl>=0 || gh<=0) return; // both endpoints already included
        const double mid=(l+h)/2;
        if (depth==0 || mid==l || mid==h || !subdivisions) {
            include(turn(zl,r2 ? r2-(cy>0 ? h : l) : 0.));
            include(turn(zh,r2 ? r2-(cy>0 ? l : h) : 0.));
            return;
        }
        --subdivisions;
        include(turn(height(c,std::sqrt(mid)),r2 ? r2-mid : 0.));
        self(self,l,mid,r2,depth-1);
        self(self,mid,h,r2,depth-1);
    };
    if (!terms.empty()) refine(refine,inner*inner,outer*outer,0.,32);
    if (cy) for (double r : {inner,outer}) {
        include(turn(0.,r*r));
        // Circular profiles attain both extremes on the principal axes.
        if (r && (conic || !terms.empty())) refine(refine,0.,r*r,r*r,32);
    }
    return {low,high};
}

namespace {
using namespace mech;

const Value& mechanical(Records& records, const std::string& pn, const std::string& kind) {
    const auto& record = records.part(pn);
    if (record.get("kind").text() != kind)
        throw std::invalid_argument(pn + ": expected a " + kind);
    return record.get("mechanical");
}

XY pair(const Value& value) {
    const auto& items = value.list();
    if (items.size() != 2) throw std::invalid_argument("expected a pair of coordinates");
    return {items[0].number(), items[1].number()};
}

double dimension(const Value& m, const std::string& key) { return m.get(key).number(true); }

using Labels = std::vector<std::pair<std::string, std::string>>;

void add_cages(Scene& scene, const std::optional<Table>& table, std::vector<Body>& fixed, Labels& labels) {
    if (scene.cages.is_null()) return;
    if (!table || !scene.cages.is_map()) throw std::invalid_argument("cages require a table and a mapping");
    std::map<std::string, const Element*> elements;
    for (const auto& e : scene.elements) elements.emplace(e.name, &e);
    std::set<std::string> used{"table"};
    for (const auto& src : scene.sources) used.insert(src.name);
    for (const auto& [name, entry] : scene.cages.fields) {
        if (elements.count(name) || !used.insert(name).second || name.find_first_not_of(" \t\n\r") == std::string::npos)
            throw std::invalid_argument("invalid cage name: " + name);
        const bool explicit_center = entry.is_map();
        if (explicit_center) entry.keys({"members", "center"});
        const auto& members = (explicit_center ? entry.get("members") : entry).list();
        if (members.empty()) throw std::invalid_argument(name + ": empty cage");
        XY xy{};
        bool first = true;
        for (const auto& item : members) {
            const auto member = item.text();
            if (!elements.count(member) || !used.insert(member).second)
                throw std::invalid_argument(name + ": missing or repeated member " + member);
            const auto& e = *elements.at(member);
            const bool sensor = e.sensor_half_height > 0 && e.part.empty();
            const bool mirror = e.type == "mirror" && !e.curvature_front;
            if (!e.mount.is_null() || !(sensor || ((mirror || e.type == "lens") && std::abs(e.diameter-25.4) <= 2e-7)))
                throw std::invalid_argument(member + ": expected an unmounted cage optic or rectangular sensor");
            if (first) {
                first = false;
                xy = explicit_center ? pair(entry.get("center")) : XY{e.position[0], e.position[1]};
                XY delta;
                for (int i = 0; i < 2; ++i) {
                    double at = std::round((xy[i]-table->first[i])/table->pitch);
                    delta[i] = xy[i] - (table->first[i] + table->pitch*std::clamp(at, 0., table->count[i]-1.));
                }
                if (std::hypot(delta[0], delta[1]) > 10)
                    throw std::invalid_argument(name + ": cage centre must be within 10 mm of a table hole");
                scene.cage_anchors[name] = {xy, XY{xy[0]-delta[0], xy[1]-delta[1]}};
                auto bodies = cage_frame(xy);
                for (size_t i = 0; i < bodies.size(); ++i) {
                    fixed.push_back(bodies[i]);
                    labels.emplace_back(name, i ? "cage_rod" : "cage_base");
                }
            }
            const double tilt = std::abs(e.axis[2]);
            const double distance = std::hypot(xy[0]-e.position[0], xy[1]-e.position[1]);
            const double r = sensor ? e.sensor_half_height : e.diameter/2;
            const double reach = tilt > 1e-8 ? 4 : r + cage_jaw;
            if ((tilt > 1e-8 && (!mirror || std::abs(tilt-std::sqrt(.5)) > 1e-8 ||
                 std::min(std::abs(e.axis[0]), std::abs(e.axis[1])) > 1e-8)) ||
                distance > (explicit_center && tilt <= 1e-8 ? (cage_width-e.diameter)/2 : 1e-7) ||
                e.position[2] < cage_base+reach || e.position[2] > cage_top-reach)
                throw std::invalid_argument(member + ": invalid cage position or tilt");
            for (const auto& jaw : cage_clamps(xy, e.axis, e.position[2], r)) {
                fixed.push_back(jaw);
                labels.emplace_back(name, "cage_clamp");
            }
        }
    }
}

struct Stack {
    const Element& el;
    std::string part;
    double yaw, offset, length, diameter, bore_depth;
    XY center;
    Mount mount;
    double pitch = 0, front = 0;
    bool placeholder = false;
    std::optional<std::array<Body,3>> clamp;
};

Stack resolve(const Element& e, Records& records, std::vector<Support>& supports) {
    const auto& spec = e.mount;
    spec.keys({"post", "post_holder", "base", "adapter", "optic_mount"});
    auto part = spec.str("optic_mount", e.part);
    const bool direct = !spec.has("optic_mount");
    const bool placeholder = direct && e.type == "grating" && !part.empty();
    const bool camera = direct && !placeholder;
    if (camera && (e.type != "detector" || part.empty()))
        throw std::invalid_argument(e.name + ": expected an optic mount or a self-mounted camera");
    const auto& m = mechanical(records, part, direct ? e.type : "mount");
    const auto& post = mechanical(records, spec.get("post").text(), "post");
    const auto& holder = mechanical(records, spec.get("post_holder").text(), "post_holder");
    if (spec.has("adapter")) mechanical(records, spec.str("adapter"), "adapter");
    auto style = m.str("style");
    const bool platform = style == "platform";
    const bool clamp=style=="clamp";
    if (clamp!=bool(e.lens_half_size[0]))
        throw std::invalid_argument(e.name + ": rectangular lenses need a clamp mount");
    if (camera && !m.has("tap_offset"))
        throw std::invalid_argument(e.name + ": missing self-mounted camera geometry");
    const double pitch = std::asin(std::clamp(e.axis[2], -1., 1.));
    const bool tilted = std::abs(pitch) > 1e-12;
    const double adjust = m.num("adjust_range_deg", 0);
    if (m.has("xy_travel") || m.has("axial_travel") || (!style.empty() && !platform && !clamp) ||
        (tilted && (!m.has("front_plate_thickness") || std::abs(pitch)*180/3.14159265358979323846 > adjust + 1e-6)))
        throw std::invalid_argument(e.name + ": unsupported mount style or tilt");
    const bool prism = e.type == "prism";
    if (platform != (e.cube_side > 0. || prism))
        throw std::invalid_argument(e.name + ": the platform must carry a cube or prism");
    double diameter = direct || clamp ? 0. : dimension(m, "optic_diameter");
    double aperture = m.num("clear_aperture", diameter);
    if (!direct && !prism && !clamp) {
        bool fits = std::abs(e.diameter - diameter) <= .1;
        if (m.has("also_holds"))
            for (const auto& d : m.get("also_holds").list()) fits |= std::abs(e.diameter - d.number(true)) <= .1;
        if (!fits) throw std::invalid_argument(e.name + ": wrong mount diameter");
        if (!platform && e.type != "ideal_lens" && m.has("max_optic_thickness")) {
            double held = e.thickness;
            if (e.type == "lens") {
                double outer = e.diameter/2, inner = std::min(outer, aperture/2);
                if (e.cylinder) inner=0;
                held += e.back.span(e.curvature_back,inner,outer)[1] -
                        e.front.span(e.curvature_front,inner,outer)[0];
            }
            if (!(held > 0 && held <= dimension(m, "max_optic_thickness") + .05))
                throw std::invalid_argument(e.name + ": mount thickness fit cannot be confirmed");
        }
    }
    Mount mount{};
    std::optional<std::array<Body,3>> parts;
    if (clamp) {
        const auto [hx,hy]=e.lens_half_size;
        const auto& x=e.lens_frame[0];
        const auto& y=e.lens_frame[1];
        const auto up=2*(hx*std::abs(x[2])+hy*std::abs(y[2]));
        const auto across=2*(hx*std::hypot(x[0],x[1])+hy*std::hypot(y[0],y[1]));
        if (std::min(std::abs(x[2]),std::abs(y[2]))>1e-6 || up>dimension(m,"max_optic_height")+touch)
            throw std::invalid_argument(e.name+": rectangular lens does not fit clamp");
        mount.axis_height=dimension(m,"base_height")+up/2;
        const auto& rods=m.get("rods");
        Clamp layout{pair(m.get("body_x")),pair(m.get("body_y")),pair(rods.get("x")),pair(rods.get("y")),
                     m.get("seat_x").number(),m.get("seat_y").number(),dimension(m,"top_height")};
        parts=clamp_bodies(layout,e.position,e.axis,across,up,e.position[2]-mount.axis_height);
    } else if (placeholder) {
        // A rectangular grating has no circular mount. Sit its enclosing
        // cylinder on a support block at the substrate midpoint.
        const auto& optical = records.part(part).get("optical");
        if (!optical.has("size") || m.has("axis_height"))
            throw std::invalid_argument(e.name + ": unsupported grating holder");
        mount = {{dimension(m, "thickness"), e.diameter, placeholder_height},
                 placeholder_height + e.diameter/2, 0, false, true};
    } else {
        mount = {{dimension(m, "thickness"), dimension(m, "width"),
                  (camera || platform) ? dimension(m, "height") : 0.},
                 dimension(m, "axis_height"), aperture, camera, platform};
    }
    auto [body_off, post_off] = offsets(mount.size[0], m.num("seat_depth", none),
                                        m.num("post_offset", mount.size[0]/2), m.num("tap_offset", none),
                                        m.num("body_offset", 0), e.type == "lens" ? 0. : e.thickness);
    if (placeholder) {
        const bool reflects = records.part(part).get("optical").get("reflects").boolean();
        body_off = post_off = (reflects ? -.5 : .5)*mount.size[0];
        part.clear();
    }
    XY u = along(e.axis), center = shift(e.position, u, body_off);
    Support s{e.name, shift(e.position, u, post_off), e.axis, dimension(holder, "diameter"),
              dimension(holder, "height"), {}, e.base_deg};
    if (parts) s.post={parts->front().anchor[0],parts->front().anchor[1]};
    if (prism) {
        s.post = center = prism_center(e.position, e.prism_outline, e.prism_frame);
        double low = e.position[2];
        for (const auto& p : e.prism_corners) low = std::min(low, p[2]);
        mount.axis_height = mount.size[2] + e.position[2] - low;
    }
    if (spec.has("base")) {
        const auto& b = mechanical(records, spec.str("base"), "base");
        double width = dimension(b, "width");
        s.base = Base{{dimension(b, "length"), width, dimension(b, "thickness")},
                      b.num("hole_from_end", width/2), dimension(b, "reach_min"), dimension(b, "reach_max")};
    } else if (!std::isnan(e.base_deg)) {
        throw std::invalid_argument(e.name + ": base_deg requires a base");
    }
    supports.push_back(s);
    return {e, part, std::atan2(u[1], u[0]), body_off, dimension(post, "length"), dimension(post, "diameter"),
            dimension(holder, "bore_depth"), center, mount, pitch,
            tilted ? dimension(m, "front_plate_thickness") : 0, placeholder,parts};
}
} // namespace

std::vector<Assembly> pack_mechanics(Scene& scene, Records& records, om::transport::Packed& packed) {
    using namespace mech;
    auto& t = scene.board;
    double slab_height = 0;
    if (!scene.table.is_null()) {
        scene.table.keys({"part", "corner"});
        const auto& m = mechanical(records, scene.table.get("part").text(), "breadboard");
        XY corner = scene.table.has("corner") ? pair(scene.table.get("corner")) : XY{};
        if (std::abs(corner[0]) > 1e9 || std::abs(corner[1]) > 1e9)
            throw std::invalid_argument("invalid breadboard corner");
        t = table(corner, pair(m.get("size")), dimension(m, "pitch"), dimension(m, "hole_inset"));
        slab_height = dimension(m, "thickness");
    }
    std::vector<Body> fixed;
    Labels labels;
    for (const auto& [name, body] : scene.obstacles) {
        fixed.push_back(body);
        labels.emplace_back(name, "obstacle");
    }
    add_cages(scene, t, fixed, labels);
    const size_t upfront = fixed.size();
    scene.support_notes.clear();
    for (const auto& source : scene.sources) {
        if (source.body.is_null()) continue;
        source.body.keys({"size"});
        XYZ size = source.body.get("size").vec();
        if (std::any_of(size.begin(), size.end(), [](double d) { return !(d > 0 && d <= 1e9); }))
            throw std::invalid_argument(source.name + ": invalid body dimensions");
        Body laser = laser_body(source.position, source.axis, size);
        fixed.push_back(laser);
        labels.emplace_back(source.name, "laser");
        if (t) {
            if (auto base = stand(laser,*t,source.name,scene.support_notes)) {
                fixed.push_back(*base);
                labels.emplace_back(source.name, "stand");
            }
        }
    }
    std::vector<Stack> stacks;
    std::vector<Support> supports;
    for (const auto& e : scene.elements) {
        if (e.mount.is_null()) {
            if (!std::isnan(e.base_deg)) throw std::invalid_argument(e.name + ": base_deg requires a mount");
            continue;
        }
        if (!t) throw std::invalid_argument(e.name + ": mounts require a table");
        if (std::abs(e.base_deg) > 1e9) throw std::invalid_argument(e.name + ": invalid base_deg");
        stacks.push_back(resolve(e, records, supports));
    }
    auto append = [&](const std::string& owner, const std::string& role, const std::string& part, const Body& body) {
        auto offset = packed.bf.size();
        packed.bf.resize(offset + physics::NB);
        pack_body(packed.bf.data()+offset, body, frame(body.yaw, body.pitch));
        scene.hardware.push_back(body);
        packed.body_names.push_back(owner);
        packed.body_roles.push_back(role);
        packed.body_parts.push_back(part);
    };
    packed.body_stride = physics::NB;
    for (size_t i = 0; i < upfront; ++i) append(labels[i].first, labels[i].second, "", fixed[i]);
    std::vector<Assembly> out;
    if (t) {
        auto placement=fixed;
        for (auto& b:placement) b=upright_body(b);
        auto bases = place(*t, supports, placement);
        for (size_t i = 0; i < stacks.size(); ++i) {
            const auto& stack = stacks[i];
            const auto& e = stack.el;
            const auto& s = supports[i];
            const auto& m = stack.mount;
            double height = e.position[2], bottom = height - m.axis_height;
            double bt = s.base ? s.base->size[2] : 0.;
            auto [lo, hi] = height_range(t->top, bt, s.holder_height, stack.bore_depth, stack.length, m.axis_height);
            Assembly a{e.name, s.post, bases[i].hole, {}, lo-1e-6 <= height && height <= hi+1e-6,
                       t->top + bt + s.holder_height - (bottom - stack.length), lo, hi};
            a.holder_top=t->top+bt+s.holder_height;
            a.mount_bottom=bottom;
            a.base_thickness=bt;
            a.axis_height=m.axis_height;
            a.placement_clear=!bases[i].depth;
            if (s.base) {
                double angle = bases[i].angle;
                append(e.name, "base", e.mount.str("base"), base_body(*s.base, s.post, t->top, angle));
                a.base_deg = base_angle(angle);
            }
            append(e.name, "post_holder", e.mount.str("post_holder"), holder_body(s, t->top, stack.yaw));
            append(e.name, "post", e.mount.str("post"), post_body(s.post, bottom, stack.diameter, stack.length));
            double yaw = stack.yaw + (e.cube_side ? 3.14159265358979323846/4 : 0.);
            auto body = mount_body(m, e.position, stack.center, yaw, stack.offset);
            if (stack.clamp) {
                for (const auto& piece:*stack.clamp) append(e.name,"mount",stack.part,piece);
            } else if (stack.front) {
                for (const auto& plate : kinematic_plates(body, stack.front, stack.pitch, e.position, 0))
                    append(e.name, "mount", stack.part, plate);
            } else {
                append(e.name, stack.placeholder ? "placeholder" : m.camera ? "camera" : "mount", stack.part, body);
            }
            out.push_back(a);
        }
    }
    for (size_t i = upfront; i < fixed.size(); ++i) append(labels[i].first, labels[i].second, "", fixed[i]);
    if (t) append("table", "table", scene.table.str("part"), slab(*t, slab_height));
    return out;
}
} // namespace optomech
