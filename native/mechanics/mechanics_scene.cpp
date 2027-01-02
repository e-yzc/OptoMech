// The native scene adapter decodes only supported mount styles. Placement,
// envelope construction and ray blocker packing are shared with the Python API.
#include "mechanics/mount_stack.h"

namespace optomech {
using namespace mount_stack;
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
