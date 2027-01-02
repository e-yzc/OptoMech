#include "mechanics/mount_stack.h"

namespace optomech::mount_stack {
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
} // namespace optomech::mount_stack
