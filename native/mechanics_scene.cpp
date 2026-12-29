// The native scene adapter decodes only supported mount styles. Placement,
// envelope construction and ray blocker packing are shared with the Python API.
#include "mechanics.h"
#include "records.h"
#include "scene.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace optomech {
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

struct Stack {
    const Element& el;
    std::string part;
    double yaw, offset, length, diameter, bore_depth;
    XY center;
    Mount mount;
};

Stack resolve(const Element& e, Records& records, std::vector<Support>& supports) {
    const auto& spec = e.mount;
    spec.keys({"post", "post_holder", "base", "adapter", "optic_mount"});
    auto part = spec.str("optic_mount", e.part);
    const bool camera = !spec.has("optic_mount");
    if (camera && (e.type != "detector" || part.empty()))
        throw std::invalid_argument(e.name + ": expected an optic mount or a self-mounted camera");
    const auto& m = mechanical(records, part, camera ? "detector" : "mount");
    const auto& post = mechanical(records, spec.get("post").text(), "post");
    const auto& holder = mechanical(records, spec.get("post_holder").text(), "post_holder");
    if (spec.has("adapter")) mechanical(records, spec.str("adapter"), "adapter");
    auto style = m.str("style");
    const bool platform = style == "platform";
    if (camera && !m.has("tap_offset"))
        throw std::invalid_argument(e.name + ": missing self-mounted camera geometry");
    if (m.has("xy_travel") || m.has("axial_travel") || (!style.empty() && !platform) || e.axis[2] != 0.)
        throw std::invalid_argument(e.name + ": unsupported mount style or tilt");
    if (platform != (e.cube_side > 0.) || (platform && e.type != "beamsplitter"))
        throw std::invalid_argument(e.name + ": the platform must carry a cube");
    double diameter = camera ? 0. : dimension(m, "optic_diameter");
    double aperture = m.num("clear_aperture", diameter);
    if (!camera) {
        bool fits = std::abs(e.diameter - diameter) <= .1;
        if (m.has("also_holds"))
            for (const auto& d : m.get("also_holds").list()) fits |= std::abs(e.diameter - d.number(true)) <= .1;
        if (!fits) throw std::invalid_argument(e.name + ": wrong mount diameter");
        if (!platform && m.has("max_optic_thickness")) {
            double held = e.thickness;
            if (e.type == "lens") {
                double outer = e.diameter/2, inner = std::min(outer, aperture/2);
                double front = std::numeric_limits<double>::infinity(), back = -std::numeric_limits<double>::infinity();
                for (int i = 0; i <= 16 + int(e.cylinder); ++i) {
                    double r = i == 17 ? 0. : inner + (outer-inner)*i/16;
                    front = std::min(front, e.front.height(e.curvature_front, r));
                    back = std::max(back, e.back.height(e.curvature_back, r));
                }
                held += back - front;
            }
            if (!(held > 0 && held <= dimension(m, "max_optic_thickness") + .05))
                throw std::invalid_argument(e.name + ": mount thickness fit cannot be confirmed");
        }
    }
    Mount mount{{dimension(m, "thickness"), dimension(m, "width"),
                 (camera || platform) ? dimension(m, "height") : 0.},
                dimension(m, "axis_height"), aperture, camera, platform};
    auto [body_off, post_off] = offsets(mount.size[0], m.num("seat_depth", none),
                                        m.num("post_offset", mount.size[0]/2), m.num("tap_offset", none),
                                        m.num("body_offset", 0), e.type == "lens" ? 0. : e.thickness);
    XY u = along(e.axis);
    Support s{e.name, shift(e.position, u, post_off), e.axis, dimension(holder, "diameter"),
              dimension(holder, "height"), {}, e.base_deg};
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
            dimension(holder, "bore_depth"), shift(e.position, u, body_off), mount};
}
} // namespace

std::vector<Assembly> pack_mechanics(const Scene& scene, Records& records, om::transport::Packed& packed) {
    using namespace mech;
    std::optional<Table> t;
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
    std::vector<std::pair<std::string, std::string>> labels;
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
            if (laser.pitch != 0.) throw std::invalid_argument("unsupported pitched laser stand");
            if (auto base = stand(laser, laser.center[2]-size[2]/2, t->top)) {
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
        packed.body_names.push_back(owner);
        packed.body_roles.push_back(role);
        packed.body_parts.push_back(part);
    };
    packed.body_stride = physics::NB;
    std::vector<Assembly> out;
    if (t) {
        auto bases = place(*t, supports, fixed);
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
            if (s.base) {
                double angle = bases[i].angle;
                append(e.name, "base", e.mount.str("base"), base_body(*s.base, s.post, t->top, angle));
                a.base_deg = base_angle(angle);
            }
            append(e.name, "post_holder", e.mount.str("post_holder"), holder_body(s, t->top, stack.yaw));
            append(e.name, "post", e.mount.str("post"), post_body(s.post, bottom, stack.diameter, stack.length));
            double yaw = stack.yaw + (m.platform ? 3.14159265358979323846/4 : 0.);
            append(e.name, m.camera ? "camera" : "mount", stack.part,
                   mount_body(m, e.position, stack.center, yaw, stack.offset));
            out.push_back(a);
        }
    }
    for (size_t i = 0; i < fixed.size(); ++i) append(labels[i].first, labels[i].second, "", fixed[i]);
    if (t) append("table", "table", scene.table.str("part"), slab(*t, slab_height));
    return out;
}
} // namespace optomech
