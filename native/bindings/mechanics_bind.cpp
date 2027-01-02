#include "mechanics/mechanics.h"
#include "reports/bill.h"
#include "scene/scene.h"
#include "bindings/owned.h"
#include "core/physics.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
namespace {
using namespace optomech::mech;

nb::tuple vec(XYZ v) { return nb::make_tuple(v[0], v[1], v[2]); }

nb::tuple shape(const Body& b) {
    return nb::make_tuple(vec(b.center), vec(b.size), b.yaw, b.round, vec(b.anchor), b.bore,
                          std::isnan(b.end) ? nb::none() : nb::cast(b.end), b.pitch);
}

Body box(nb::handle s) {
    return {nb::cast<XYZ>(s.attr("center")), nb::cast<XYZ>(s.attr("size")),
            nb::cast<double>(s.attr("yaw")), nb::cast<bool>(s.attr("round"))};
}

std::vector<Component> components(nb::list shapes) {
    std::vector<Component> result;
    result.reserve(shapes.size());
    for (auto s : shapes)
        result.push_back({box(s), nb::cast<std::string>(s.attr("owner")), nb::cast<std::string>(s.attr("role"))});
    return result;
}

struct Bounds {
    Body body;
    bool optic;
    explicit Bounds(nb::handle shape)
        : body(box(shape)), optic(nb::cast<std::string>(shape.attr("role"))=="optic") {}
    bool overlaps(const Bounds& b) const {
        // A sub-tolerance penetration across a lens face can exceed
        // the solid volume threshold. Retain these pairs for OpenCascade.
        return bounds_overlap(body,b.body,optic || b.optic ? 0. : touch);
    }
};

// Keep only one row of candidate indices live even for dense layouts.
struct CollisionSchedule {
    struct Candidate : Bounds {
        std::string owner,role;
        explicit Candidate(nb::handle item) : Bounds(item.attr("bounds")),
            owner(nb::cast<std::string>(item.attr("owner"))),role(nb::cast<std::string>(item.attr("role"))) {}
    };
    std::vector<Candidate> boxes;
    explicit CollisionSchedule(nb::list items) {
        boxes.reserve(nb::len(items));
        for (auto item : items) boxes.emplace_back(item);
    }
    std::vector<std::size_t> against(nb::handle slab) const {
        Bounds table(slab);
        std::vector<std::size_t> result;
        for (std::size_t i=0;i<boxes.size();++i)
            if (boxes[i].overlaps(table)) result.push_back(i);
        return result;
    }
    std::vector<std::size_t> following(std::size_t i) const {
        const auto& a = boxes.at(i);
        std::vector<std::size_t> result;
        for (auto j=i+1; j<boxes.size(); ++j)
            if (a.overlaps(boxes[j]) && checked_pair(a.owner,a.role,boxes[j].owner,boxes[j].role))
                result.push_back(j);
        return result;
    }
};

Table board(nb::dict t) {
    return {nb::cast<XY>(t["corner"]), nb::cast<XY>(t["size"]), nb::cast<XY>(t["first_hole"]),
            nb::cast<double>(t["pitch"]), nb::cast<double>(t["top_z"]), nb::cast<std::array<int, 2>>(t["holes"])};
}

Base base(nb::dict b) {
    double width = nb::cast<double>(b["width"]);
    return {{nb::cast<double>(b["length"]), width, nb::cast<double>(b["thickness"])},
            b.contains("hole_from_end") ? nb::cast<double>(b["hole_from_end"]) : width/2,
            nb::cast<double>(b["reach_min"]), nb::cast<double>(b["reach_max"])};
}

nb::list bases(nb::dict table, nb::list rows, nb::list fixed, bool exhaustive) {
    std::vector<Support> supports;
    std::vector<Body> obstacles;
    for (auto row : rows) {
        auto r = nb::cast<nb::tuple>(row);
        if (r.size() != 7) throw nb::value_error("Invalid support");
        Support s{nb::cast<std::string>(r[0]), nb::cast<XY>(r[1]), nb::cast<XYZ>(r[2]),
                  nb::cast<double>(r[3]), nb::cast<double>(r[4]), {}, none};
        if (!r[5].is_none()) s.base = base(nb::cast<nb::dict>(r[5]));
        if (!r[6].is_none()) s.base_deg = nb::cast<double>(r[6]);
        supports.push_back(std::move(s));
    }
    for (auto body : fixed) obstacles.push_back(box(body));
    nb::list result;
    for (const auto& p : place(board(table), supports, obstacles, exhaustive))
        result.append(nb::make_tuple(p.hole, p.angle, p.depth, p.obstacle, p.clear));
    return result;
}

auto pack(nb::list bodies, size_t width) {
    if (width < physics::NB) throw nb::value_error("Invalid blocker width");
    om::Owned<double> result(bodies.size(), width);
    std::fill_n(result.data(), bodies.size() * width, 0.);
    size_t j = 0;
    for (auto obj : bodies) {
        Body b = box(obj);
        b.anchor = nb::cast<XYZ>(obj.attr("anchor"));
        b.bore = nb::cast<double>(obj.attr("bore_radius"));
        if (!obj.attr("bore_end").is_none()) b.end = nb::cast<double>(obj.attr("bore_end"));
        auto axes = nb::hasattr(obj, "axes") ? nb::cast<Axes>(obj.attr("axes"))
                                             : frame(b.yaw, nb::cast<double>(obj.attr("pitch")));
        pack_body(result.data()+j*width, b, axes);
        if (nb::hasattr(obj, "role") && nb::cast<std::string>(obj.attr("role")) == "lens_cell")
            result.data()[j*width+physics::B_ROUND] = 2.;
        ++j;
    }
    return result.array();
}
} // namespace

void bind_mechanics(nb::module_& m) {
    m.def("parts_bill", [](nb::list items,nb::list missing) {
        optomech::Bill bill;
        for (auto item : items) {
            auto names=nb::cast<nb::list>(item["used_by"]);
            auto kind=nb::cast<std::string>(item["kind"]);
            std::string users;
            if (kind=="fiber") for (auto name : names) {
                if (!users.empty()) users+=", ";
                users+=nb::cast<std::string>(nb::repr(name));
            }
            bill.add(nb::cast<std::string>(item["part_number"]),kind,nb::len(names),
                     nb::cast<std::optional<double>>(item["price_usd"]),nb::cast<bool>(item["orderable"]),users);
        }
        bill.finish(!nb::len(missing));
        nb::list ordered;
        for (const auto& line : bill.lines) {
            auto row=nb::cast<nb::dict>(items[line.index]);
            row["quantity"]=nb::len(nb::cast<nb::list>(row["used_by"]));
            row["cost_usd"]=line.cost;
            row["unit"]=line.note.empty() ? "piece" : "m";
            if (!line.note.empty()) row["note"]=line.note;
            ordered.append(row);
        }
        nb::dict result;
        result["items"]=ordered;
        result["total_parts"]=bill.count;
        result["not_in_catalog"]=missing;
        result["not_orderable"]=bill.not_orderable;
        result["priced_subtotal_usd"]=bill.subtotal;
        result["total_cost_usd"]=bill.total;
        result["unpriced"]=bill.unpriced;
        result["assumptions"]=bill.assumptions;
        return result;
    });
    using namespace optomech::mech;
    m.def("profile_span", [](double c, double conic, const std::vector<double>& terms,
                             double inner, double outer, std::optional<double> sweep) {
        return optomech::Profile{conic,terms}.span(c,inner,outer,sweep);
    });
    m.def("pack_bodies", &pack);
    m.def("place_bases", &bases);
    m.def("table_holes", [](XY corner, XY size, double pitch, double inset) {
        auto t = table(corner, size, pitch, inset);
        return nb::make_tuple(t.first, t.count);
    });
    m.def("table_slab", [](nb::dict t) { return shape(slab(board(t), nb::cast<double>(t["thickness"]))); });
    nb::class_<CollisionSchedule>(m, "CollisionSchedule")
        .def(nb::init<nb::list>())
        .def("against",&CollisionSchedule::against)
        .def("following", &CollisionSchedule::following, nb::call_guard<nb::gil_scoped_release>());
    m.def("bounds_overlap", [](nb::handle a, nb::handle b) { return Bounds(a).overlaps(Bounds(b)); });
    m.def("segment_hits", &segment_hits);
    m.def("body_corners", [](nb::handle s) { return corners(box(s)); });
    m.def("body_overrun", [](nb::handle s, nb::dict t) { return overrun(box(s), board(t)); });
    nb::list mated;
    for (auto& roles : mated_roles) mated.append(nb::make_tuple(roles[0],roles[1]));
    m.attr("MATED_ROLES") = nb::tuple(mated);
    m.def("checked_pair", &checked_pair);
    m.def("axial_box", [](XYZ pos, XYZ axis, double radius, double z0, double z1) {
        return shape(axial_box(pos,axis,radius,z0,z1));
    });
    m.def("upright_size", [](XYZ size, double pitch) {
        Body b{{},size};
        b.pitch = pitch;
        return vec(upright_body(b).size);
    });
    m.def("primitive_pairs", [](nb::list shapes, double tolerance) {
        nb::list pairs;
        for (auto pair : near_pairs(components(shapes),tolerance)) pairs.append(nb::make_tuple(pair[0],pair[1]));
        return pairs;
    });
    m.def("primitive_collisions", [](nb::list shapes, nb::handle table, double tolerance) {
        auto bodies = components(shapes);
        std::optional<Body> slab;
        if (!table.is_none()) slab = box(table);
        std::vector<Collision> contacts;
        {
            nb::gil_scoped_release release;
            contacts = primitive_collisions(bodies,slab,tolerance);
        }
        nb::list result;
        for (auto c : contacts) result.append(nb::make_tuple(c.first,c.second,c.depth));
        return result;
    }, nb::arg("shapes"), nb::arg("table").none(), nb::arg("tolerance"));
    m.def("body_penetration", [](nb::handle a, nb::handle b) { return penetration(box(a), box(b)); });
    m.def("body_frame", [](double yaw, double pitch) {
        auto axes = frame(yaw, pitch);
        return nb::make_tuple(vec(axes[0]), vec(axes[1]), vec(axes[2]));
    });
    m.def("base_angle", &base_angle);
    m.def("mount_offsets", &offsets);
    m.def("mount_pose", [](XYZ position, XYZ axis, double body, double post) {
        auto u = along(axis);
        return nb::make_tuple(std::atan2(u[1], u[0]), shift(position, u, post), shift(position, u, body));
    });
    m.attr("PLACEHOLDER_HEIGHT_MM") = placeholder_height;
    m.attr("CAGE_DIMENSIONS") = nb::make_tuple(cage_width, cage_base, cage_top, cage_jaw);
    m.def("cage_frame", [](XY center) {
        nb::list result;
        for (const auto& b : cage_frame(center)) result.append(shape(b));
        return result;
    });
    m.def("cage_clamps", [](XY center, XYZ axis, double z, double radius) {
        auto b = cage_clamps(center, axis, z, radius);
        return nb::make_tuple(shape(b[0]), shape(b[1]));
    });
    m.def("prism_center", &prism_center);
    m.def("kinematic_plates", [](nb::handle whole, double front, double pitch, XYZ pivot, double clearance) {
        Body b = box(whole);
        b.anchor = nb::cast<XYZ>(whole.attr("anchor"));
        b.bore = nb::cast<double>(whole.attr("bore_radius"));
        if (!whole.attr("bore_end").is_none()) b.end = nb::cast<double>(whole.attr("bore_end"));
        auto plates = kinematic_plates(b, front, pitch, pivot, clearance);
        return nb::make_tuple(shape(plates[0]), shape(plates[1]));
    });
    m.def("support_alternatives", &alternatives);
    m.def("height_range", &height_range);
    m.def("base_body", [](nb::dict b, XY p, double top, double angle) {
        return shape(base_body(base(b), p, top, angle));
    });
    m.def("support_bodies", [](XY p, double top, double yaw, double bottom, double hd, double hh, double pd, double pl) {
        Support s{"", p, {}, hd, hh, {}};
        return nb::make_tuple(shape(holder_body(s, top, yaw)), shape(post_body(p, bottom, pd, pl)));
    });
    m.def("mount_body", [](XYZ size, double height, double aperture, bool camera, bool platform,
                            XYZ position, XY center, double yaw, double offset) {
        return shape(mount_body({size, height, aperture, camera, platform}, position, center, yaw, offset));
    });
    m.def("clamp_bodies", [](nb::dict m,XYZ pos,XYZ axis,double across,double up,double bottom) {
        auto rods=nb::cast<nb::dict>(m["rods"]);
        Clamp clamp{nb::cast<XY>(m["body_x"]),nb::cast<XY>(m["body_y"]),nb::cast<XY>(rods["x"]),
                    nb::cast<XY>(rods["y"]),nb::cast<double>(m["seat_x"]),nb::cast<double>(m["seat_y"]),
                    nb::cast<double>(m["top_height"])};
        const auto bodies=clamp_bodies(clamp,pos,axis,across,up,bottom);
        return nb::make_tuple(shape(bodies[0]),shape(bodies[1]),shape(bodies[2]));
    });
    m.def("nearest_hole", [](nb::dict t, XY post) { return nearest_hole(board(t), post); });
    m.def("laser_support", [](const std::string& name, XYZ position, XYZ axis, XYZ size, std::optional<nb::dict> table) {
        auto laser=laser_body(position,axis,size);
        std::vector<std::string> notes;
        nb::object support=nb::none();
        if (table) {
            auto base=stand(laser,board(*table),name,notes);
            if (base) support=shape(*base);
        }
        return nb::make_tuple(shape(laser),support,notes);
    }, nb::arg("name"), nb::arg("position"), nb::arg("axis"), nb::arg("size"), nb::arg("table").none());
}
