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

void add_cages(Scene& scene, Records& records, const std::optional<Table>& table, std::vector<Body>& fixed, Labels& labels) {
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
            if (e.type == "lens" && !e.part.empty() && mechanical(records,e.part,"lens").has("cell_thread"))
                throw std::invalid_argument(member + ": the lens is supplied in a cell");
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
    double ring_face = none;
    CellFit fit{};
    std::optional<Shoulder> shoulder;
};

Stack resolve(const Element& e, Records& records, std::vector<Support>& supports, Scene& scene) {
    // Match parts/interfaces.py. Published ranges and measured bores allow one micrometre of rounding.
    constexpr double rounding = .001 + 1e-9;
    constexpr double nominal = .1 + 1e-9;
    const auto& spec = e.mount;
    spec.keys({"post", "post_holder", "base", "adapter", "optic_mount", "objective_adapter", "cell_adapter"});
    const bool cell=e.type=="lens" && !e.part.empty() && mechanical(records,e.part,"lens").has("cell");
    if (!cell && spec.has("cell_adapter"))
        throw std::invalid_argument(e.name + ": cell_adapter requires a threaded lens cell");
    if (!e.objective && spec.has("objective_adapter"))
        throw std::invalid_argument(e.name + ": objective_adapter requires a catalog objective");
    auto part = spec.str("optic_mount", e.part);
    const bool direct = !spec.has("optic_mount");
    const bool placeholder = direct && e.type == "grating" && !part.empty();
    const bool camera = direct && !placeholder;
    if (camera && (e.type != "detector" || part.empty()))
        throw std::invalid_argument(e.name + ": expected an optic mount or a self-mounted camera");
    const auto& m = mechanical(records, part, direct ? e.type : "mount");
    const auto& post = mechanical(records, spec.get("post").text(), "post");
    const auto& holder = mechanical(records, spec.get("post_holder").text(), "post_holder");
    const auto board_name = scene.table.get("part").text();
    const auto& board = mechanical(records, board_name, "breadboard");
    auto compatible = [&](const std::string& a, const std::string& b) {
        if (!a.empty() && !b.empty() && a != b)
            throw std::invalid_argument(e.name + ": incompatible threads (" + a + " and " + b + ")");
    };
    if (spec.has("adapter")) {
        const auto& adapter = mechanical(records, spec.str("adapter"), "adapter");
        compatible(adapter.str("external_thread"), m.str("post_thread"));
        compatible(adapter.str("internal_thread"), post.str("stud_thread"));
    } else compatible(m.str("post_thread"), post.str("stud_thread"));
    if (spec.has("base")) {
        const auto& base = mechanical(records, spec.str("base"), "base");
        compatible(holder.str("base_thread"), base.str("holder_thread"));
        compatible(board.str("table_thread"), base.str("table_thread"));
    } else compatible(holder.str("base_thread"), board.str("table_thread"));
    double d = dimension(post, "diameter");
    if (holder.has("post_diameter") && std::abs(d - dimension(holder,"post_diameter")) > rounding)
        throw std::invalid_argument(e.name + ": wrong nominal post diameter");
    if (holder.has("bore_diameter")) {
        double gap = dimension(holder,"bore_diameter") - d;
        if (gap < -rounding || gap > .5 + 1e-9)
            throw std::invalid_argument(e.name + ": post does not fit holder bore");
        if (gap <= 0) scene.support_notes.push_back("'" + e.name +
            "': no positive nominal post clearance. Measure the bore and post before assembly.");
    }
    std::set<std::string> vendors{records.part(board_name).str("vendor")};
    if (!e.part.empty()) vendors.insert(records.part(e.part).str("vendor"));
    for (const auto* role : {"post","post_holder","optic_mount","base","adapter","objective_adapter","cell_adapter"})
        if (spec.has(role)) vendors.insert(records.part(spec.str(role)).str("vendor"));
    if (vendors.size() > 1) {
        std::string names;
        for (const auto& v : vendors) names += (names.empty() ? "" : ", ") + v;
        scene.support_notes.push_back("'" + e.name + "': mixed hardware (" + names +
            "). Verify seating, threads and fastener engagement before assembly.");
    }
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
    std::optional<Shoulder> shoulder;
    double front_contact = 0, rear_contact = 0;
    if (e.type == "lens" && !clamp && !direct && !cell) {
        const double rim = e.part.empty() ? 0. : mechanical(records,e.part,"lens").num("flat_rim_width",0.);
        const double outer = e.diameter / 2 - rim;
        auto inner = [&](const char* field) {
            return e.cylinder ? 0. : std::min(outer, m.num(field, aperture) / 2);
        };
        front_contact = e.front.span(e.curvature_front, inner("shoulder_aperture"), outer)[0] - e.thickness / 2;
        if (m.has("shoulder_x")) shoulder=Shoulder{front_contact,inner("shoulder_aperture"),outer,
            inner("ring_aperture"),m.num("max_optic_thickness",std::numeric_limits<double>::infinity())};
        rear_contact = e.back.span(e.curvature_back, inner("ring_aperture"), outer)[1] + e.thickness / 2;
        if (m.has("screw_tip_diameter")) {
            const double r = e.cylinder ? 0. : outer;
            const double left = e.front.span(e.curvature_front,r,outer)[0] - e.thickness/2;
            const double right = e.back.span(e.curvature_back,r,outer)[1] + e.thickness/2;
            const double centre = front_contact + dimension(m,"screw_from_shoulder");
            double margin = std::min(centre-left, right-centre);
            if (!e.part.empty()) {
                const auto& glass = mechanical(records,e.part,"lens");
                if (glass.has("rim_lands")) {
                    // Measure against each cylindrical section separately, excluding cement-line bevel gaps.
                    const double station = e.lens_flipped ? -centre : centre;
                    margin = -std::numeric_limits<double>::infinity();
                    for (const auto& land : glass.get("rim_lands").list()) {
                        auto [lo,hi] = pair(land);
                        margin = std::max(margin, std::min(station-lo,hi-station));
                    }
                }
            }
            const auto prefix = "'" + e.name + "': " + part + ". ";
            if (margin + dimension(m,"screw_tip_diameter")/2 <= 0)
                scene.support_notes.push_back(prefix + "The set screw has no overlap with the lens rim. Use a different carrier.");
            else if (margin < -rounding)
                scene.support_notes.push_back(prefix + "The set screw centre misses the lens rim. Choose another carrier or verify retention.");
            else if (margin < dimension(m,"screw_tip_diameter")/2 - rounding)
                scene.support_notes.push_back(prefix + "The set screw tip only partly covers the lens rim. Check bevel clearance.");
        }
    }
    const bool fc = e.type == "detector" && !e.part.empty() && records.part(e.part).str("kind") == "fiber_mount";
    if (fc) {
        scene.support_notes.push_back("'" + e.name + "': remove the retaining ring for " + e.part +
            ". Verify thread engagement, connector key and fibre tip position.");
        const auto& plate = mechanical(records,e.part,"fiber_mount");
        if (!m.has("thread_ring_thickness") || !m.has("thread_seat_x") || plate.str("external_thread") != m.str("internal_thread") ||
            dimension(plate,"plate_thickness") > dimension(m,"thickness")/2 - m.get("thread_seat_x").number() + rounding)
            throw std::invalid_argument(e.name + ": fibre adapter requires a matching verified thread and seat");
    }
    if (!direct && !prism && !clamp && !fc && !e.objective && !cell) {
        bool fits = std::abs(e.diameter - diameter) <= nominal;
        if (m.has("optic_diameter_range")) {
            auto [lo,hi] = pair(m.get("optic_diameter_range"));
            fits = e.diameter >= lo - rounding && e.diameter <= hi + rounding;
        } else if (m.has("also_holds"))
            for (const auto& size : m.get("also_holds").list()) fits |= std::abs(e.diameter - size.number(true)) <= nominal;
        if (!fits) throw std::invalid_argument(e.name + ": wrong mount diameter");
        if (!platform && m.has("min_optic_thickness")) {
            double minimum = dimension(m, "min_optic_thickness");
            double contact = e.thickness;
            if (e.type == "lens") contact = e.part.empty() ? 0 : mechanical(records,e.part,"lens").num("edge_thickness",0);
            if (e.type == "ideal_lens" || !(contact > 0))
                scene.support_notes.push_back("'" + e.name + "': verify minimum thickness at the contact points of " + part + ".");
            else if (contact < minimum - rounding)
                throw std::invalid_argument(e.name + ": optic below minimum mount thickness");
        }
        if (!platform && e.type != "ideal_lens" && m.has("max_optic_thickness")) {
            const double held = e.type == "lens" ? rear_contact - front_contact : e.thickness;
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
    if (e.objective) {
        const auto& a = mechanical(records,spec.str("objective_adapter"),"objective_adapter");
        const auto& barrel = records.part(e.part).get("mechanical");
        if (m.has("fit_note")) scene.support_notes.push_back("'" + e.name + "': " + m.str("fit_note"));
        const bool internal = a.str("carrier_seat") == "internal";
        if (e.objective->thread_length > a.get("thread_depth").number() + rounding ||
            a.str("internal_thread") != barrel.str("external_thread") ||
            a.str("external_thread") != m.str("internal_thread") || !m.has("thread_seat_x") ||
            !m.has("thread_front_x") || !m.has("thread_diameter") || std::abs(e.axis[2]) > 1e-12)
            throw std::invalid_argument(e.name + ": incompatible objective thread or carrier orientation");
        const double seat = m.get(internal ? "thread_seat_x" : "thread_front_x").number();
        if (seat + a.get("body_front_z").number() < m.get("thread_seat_x").number() - rounding ||
            (seat + a.get("shoulder_to_seat").number() < m.get("thread_front_x").number() &&
             e.objective->diameter > m.get("thread_diameter").number() + rounding))
            throw std::invalid_argument(e.name + ": objective cannot reach the carrier seat");
        body_off = *e.objective->seat - seat;
        post_off = body_off + mount.size[0]/2 - m.num("post_offset", mount.size[0]/2);
    }
    if (fc) {
        body_off = mechanical(records,e.part,"fiber_mount").get("plate_front_x").number() - m.get("thread_seat_x").number();
        post_off = body_off + mount.size[0]/2 - m.num("post_offset", mount.size[0]/2);
    }
    double ring_face = none;
    CellFit fit;
    if (cell) {
        if (!m.has("cell_socket") || tilted)
            throw std::invalid_argument(e.name + ": lens supplied in a cell needs a horizontal threaded carrier");
        const auto& lens = mechanical(records,e.part,"lens");
        const auto& c = lens.get("cell");
        const auto& socket = m.get("cell_socket");
        const double front = socket.num("front",0), stop = socket.num("seat",0);
        const Value* tap = &socket;
        auto thread = lens.str("cell_thread");
        double depth = front-stop;
        fit.seat = front;
        mount.aperture = socket.get("aperture").number();
        fit.aperture = std::min({mount.aperture,dimension(c,"ring_bore"),dimension(c,"exit_bore")});
        if (spec.has("cell_adapter")) {
            const auto& a = mechanical(records,spec.str("cell_adapter"),"cell_adapter");
            const bool inner = a.str("carrier_seat")=="internal";
            fit.seat = inner ? stop : front;
            fit.offset = a.get("shoulder_to_seat").number();
            const double z = a.get("body_front_z").number();
            if (thread != a.str("internal_thread") || fit.seat+z < stop-rounding ||
                (inner && fit.seat+fit.offset<front && dimension(c,"diameter") > dimension(socket,"tap_diameter")+rounding) ||
                (a.num("recess_depth",0)>0 && dimension(c,"diameter") > dimension(a,"recess_diameter")+rounding))
                throw std::invalid_argument(e.name + ": cell cannot seat in adapter");
            const double base = inner ? stop+z : front, sign = inner ? 1 : -1;
            const double x = base+sign*a.get("male_first").number(), y = base+sign*a.get("male_last").number();
            fit.adapter = std::min(std::max(x,y),front-socket.num("tap_first",0)) -
                          std::max(std::min(x,y),front-socket.num("tap_last",0));
            if (fit.adapter<=0) throw std::invalid_argument(e.name + ": no adapter engagement");
            fit.aperture = std::min(fit.aperture,dimension(a,"clear_aperture"));
            tap = &a;
            depth = dimension(a,"thread_depth");
            thread = a.str("external_thread");
        }
        fit.engagement = std::min(c.num("male_last",0),tap->num("tap_last",0)) -
                         std::max(c.num("male_first",0),tap->num("tap_first",0));
        fit.margin = depth - (c.num("back",0)-c.num("thread_start",0));
        if (thread!=socket.str("thread") || fit.margin < -rounding || fit.engagement<=0)
            throw std::invalid_argument(e.name + ": incompatible cell thread or seating depth");
        body_off = post_off = (e.lens_flipped ? -1 : 1)*(c.num("thread_start",0)+fit.offset+fit.seat);
        scene.support_notes.push_back(e.name+": remove only the carrier retaining ring. Check thread engagement and seating.");
        if (std::abs(c.num("step_major",0)-c.num("thread_diameter",0))>.001)
            scene.support_notes.push_back(e.name+": STEP major diameter conflicts with the SM1 drawing. Verify before use.");
    } else if (e.type == "lens" && m.has("shoulder_x")) {
        body_off = front_contact - m.get("shoulder_x").number();
        post_off = body_off + mount.size[0]/2 - m.num("post_offset", mount.size[0]/2);
        if (m.has("ring_thickness")) {
            ring_face = rear_contact - body_off;
            if (ring_face + dimension(m,"ring_thickness") > mount.size[0]/2 + rounding)
                scene.support_notes.push_back("'" + e.name + "': " + part + ". The retaining ring projects beyond the mount. Verify thread engagement.");
        }
    }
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
    return {e, part, cell && !e.lens_flipped ? std::atan2(-u[1],-u[0]) : std::atan2(u[1], u[0]), body_off, dimension(post, "length"), dimension(post, "diameter"),
            dimension(holder, "bore_depth"), center, mount, pitch,
            tilted ? dimension(m, "front_plate_thickness") : 0, placeholder,parts,ring_face,fit,shoulder};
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
    scene.support_notes.clear();
    std::map<std::string,std::string> attachments;
    const auto bench = scene.bench_elements();
    for (const auto* el : bench)
        if (el->type == "lens" && !el->part.empty()) {
            const auto& lens = records.part(el->part);
            if (lens.get("mechanical").has("cell_thread")) {
                if (!el->mount.is_null() && (!lens.get("mechanical").has("cell") || !el->mount.has("optic_mount")))
                    throw std::invalid_argument(el->name + ": the lens is supplied in a cell");
                const auto& m = lens.get("mechanical");
                if (m.has("cell")) {
                    const auto& c = m.get("cell");
                    const auto& u = el->axis;
                    auto section = [&](const char* lo, const char* hi, const char* od, const char* id) {
                        double a = c.get(lo).number(), b = c.get(hi).number(), d = c.get(od).number();
                        Body body{el->position, {b-a,d,d}, std::atan2(u[1],u[0])};
                        for (int j=0;j<3;++j)
                            body.center[j] += u[j]*(el->lens_flipped ? -.5 : .5)*(a+b);
                        body.anchor = body.center;
                        body.pitch = std::atan2(u[2],std::hypot(u[0],u[1]));
                        body.bore = c.get(id).number()/2;
                        fixed.push_back(body);
                        labels.emplace_back(el->name,"lens_cell");
                    };
                    section("front","ring_front","diameter","thread_diameter");
                    section("ring_front","ring_back","diameter","ring_bore");
                    section("ring_back","seat","diameter","thread_diameter");
                    section("seat","thread_start","diameter","exit_bore");
                    section("thread_start","back","thread_diameter","exit_bore");
                    if (el->mount.has("cell_adapter")) {
                        auto pn=el->mount.str("cell_adapter");
                        const auto& a=mechanical(records,pn,"cell_adapter");
                        const double sign=el->lens_flipped ? -1 : 1;
                        const double z=sign*(c.num("thread_start",0)+a.num("shoulder_to_seat",0));
                        const double mid=z-sign*(a.num("body_front_z",0)+a.num("length",0)/2);
                        const double d=dimension(a,"diameter");
                        Body sleeve{el->position,{dimension(a,"length"),d,d},std::atan2(-sign*u[1],-sign*u[0])};
                        for(int j=0;j<3;++j) sleeve.center[j]+=mid*u[j];
                        sleeve.anchor=sleeve.center;
                        sleeve.bore=dimension(a,"clear_aperture")/2;
                        fixed.push_back(sleeve);
                        labels.emplace_back(el->name,"cell_adapter");
                        attachments[el->name]=pn;
                    }
                    if (lens.get("source").has("cell_review"))
                        scene.support_notes.push_back(el->part + ": cell review: " + lens.get("source").str("cell_review"));
                    continue;
                }
                scene.support_notes.push_back("'" + el->name + "': " + el->part +
                    " models glass only. The threaded cell, its clipping and its clearances are omitted.");
            } else if (lens.has("lens_check")) {
                scene.support_notes.push_back("'" + el->name + "': " + el->part +
                    " has no verified STEP geometry. Check rim dimensions and retention before assembly.");
            }
            if (lens.get("source").has("published_bfl"))
                scene.support_notes.push_back(el->part + ": published BFL conflicts with EFL. Check focus using the traced prescription.");
            if (lens.get("source").has("geometry_from"))
                scene.support_notes.push_back("'" + el->name + "': prescription inferred from related SKUs. Check the target drawing.");
        }
    for (const auto* el : bench) if (el->objective) {
        scene.support_notes.push_back("'" + el->name +
            "': ideal objective pupil. Position is the thin lens plane. Aberrations and internal barrel clipping are omitted.");
        const auto& barrel = records.part(el->part).get("mechanical");
        if (barrel.has("fit_note")) scene.support_notes.push_back("'" + el->name + "': " + barrel.str("fit_note"));
        if (!el->objective->seat) continue;
        const auto pn = el->mount.str("objective_adapter");
        const auto& a = mechanical(records,pn,"objective_adapter");
        if (a.has("fit_note")) scene.support_notes.push_back("'" + el->name + "': " + a.str("fit_note"));
        scene.support_notes.push_back("'" + el->name + "': remove the retaining ring and verify both threaded seats.");
        const double seat = *el->objective->seat, start = seat + a.get("body_front_z").number();
        auto b = axial_box(el->position,el->axis,a.get("diameter").number()/2,start,start+a.get("length").number());
        for (int j=0;j<3;++j) b.anchor[j] = el->position[j]+seat*el->axis[j];
        b.bore = a.get("clear_aperture").number()/2;
        fixed.push_back(b);
        labels.emplace_back(el->name,"objective_adapter");
        attachments[el->name] = pn;
    }
    for (const auto* el : bench) if (!el->cable.empty()) {
        const auto& m = mechanical(records,el->cable,"fiber_cable");
        if (m.has("fit_note")) scene.support_notes.push_back("'" + el->name + "': " + m.str("fit_note"));
        attachments[el->name] = el->cable;
        for (size_t i=0; i<el->cable_bodies.size(); ++i) {
            fixed.push_back(el->cable_bodies[i]);
            labels.emplace_back(el->name,i ? "fiber_cable" : "fiber_plug");
        }
    }
    add_cages(scene, records, t, fixed, labels);
    const size_t upfront = fixed.size();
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
    for (const auto* item : bench) {
        const auto& e = *item;
        if (e.mount.is_null()) {
            if (!std::isnan(e.base_deg)) throw std::invalid_argument(e.name + ": base_deg requires a mount");
            continue;
        }
        if (!t) throw std::invalid_argument(e.name + ": mounts require a table");
        if (std::abs(e.base_deg) > 1e9) throw std::invalid_argument(e.name + ": invalid base_deg");
        stacks.push_back(resolve(e, records, supports, scene));
    }
    auto append = [&](const std::string& owner, const std::string& role, const std::string& part, const Body& body) {
        auto offset = packed.bf.size();
        packed.bf.resize(offset + physics::NB);
        pack_body(packed.bf.data()+offset, body, frame(body.yaw, body.pitch));
        if (role == "lens_cell") packed.bf[offset+physics::B_ROUND] = 2.;
        scene.hardware.push_back(body);
        packed.body_names.push_back(owner);
        packed.body_roles.push_back(role);
        packed.body_parts.push_back(part);
    };
    packed.body_stride = physics::NB;
    for (size_t i = 0; i < upfront; ++i) {
        const auto& [name,role] = labels[i];
        const bool cable = role=="cell_adapter" || role=="objective_adapter" || role=="fiber_plug" || role=="fiber_cable";
        append(name,role,cable ? attachments.at(name) : "",fixed[i]);
    }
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
            a.cell_fit = stack.fit;
            if (stack.fit.engagement>0 || e.objective || (e.type=="lens" && !stack.part.empty() && records.part(stack.part).get("mechanical").has("shoulder_x"))
                || (e.type=="detector" && !e.part.empty() && records.part(e.part).str("kind")=="fiber_mount"))
                a.mount_offset=stack.offset;
            a.ring_face=stack.ring_face;
            a.shoulder=stack.shoulder;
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
