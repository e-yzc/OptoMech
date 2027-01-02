#pragma once

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#include <tuple>

namespace om::transport { struct Packed; }

namespace optomech {
struct Scene;
class Records;
struct CellFit {
    double seat=0, offset=0, engagement=0, adapter=0, margin=0, aperture=0;
};
// Contact coordinates resolved by the same placement used for blockers.
struct Shoulder {
    double contact, inner, outer, ring_inner, max_thickness;
};
struct Assembly {
    std::string name;
    std::array<double, 2> post;
    std::optional<std::array<double, 2>> bolt;
    std::optional<double> base_deg;
    bool reachable;
    double inserted, lo, hi;
    double holder_top = 0, mount_bottom = 0;
    bool placement_clear = true;
    double base_thickness = 0, axis_height = 0;
    CellFit cell_fit{};
    std::optional<Shoulder> shoulder;
    double mount_offset = std::numeric_limits<double>::quiet_NaN(), ring_face = std::numeric_limits<double>::quiet_NaN();
};
std::vector<Assembly> pack_mechanics(Scene&, Records&, om::transport::Packed&);

namespace mech {
using XY = std::array<double, 2>;
using XYZ = std::array<double, 3>;
using Axes = std::array<XYZ, 3>;
constexpr double none = std::numeric_limits<double>::quiet_NaN();
constexpr double touch = 0.05;
constexpr double engagement = 10.0;

struct Body {
    XYZ center, size;
    double yaw = 0;
    bool round = false;
    XYZ anchor{};
    double bore = 0, end = none, pitch = 0;
};
struct Component {
    Body body;
    std::string owner, role;
};
struct Collision {
    std::size_t first, second; // second == bodies.size() is the breadboard
    double depth;
};
// One assembly may include interlocking parts or a two-plate mount.
inline constexpr std::array<const char*, 2> mated_roles[] = {
    {"cage_rod","cage_clamp"}, {"optic","mount"}, {"optic","camera"}, {"post","mount"}, {"post","camera"},
    {"optic","axial_carriage"}, {"post","axial_rail"}, {"axial_rail","axial_carriage"}, {"xyz_back","xy_foot"},
    {"optic","xy_carriage"}, {"post","xy_foot"}, {"xy_back","xy_foot"}, {"post","post_holder"},
    {"post_holder","base"}, {"laser","stand"}, {"mount","mount"}, {"optic","placeholder"}, {"post","placeholder"},
    {"lens_cell","mount"}, {"lens_cell","cell_adapter"}, {"cell_adapter","mount"}, {"cell_adapter","optic"},
    {"lens_cell","optic"}, {"lens_cell","lens_cell"},
    {"objective_adapter","mount"}, {"objective_adapter","optic"},
    {"fiber_plug","optic"}, {"fiber_plug","mount"}, {"fiber_plug","fiber_cable"}, {"fiber_cable","fiber_cable"}
};
std::vector<std::array<std::size_t, 2>> near_pairs(const std::vector<Component>&, double tolerance);
bool checked_pair(const std::string& owner_a, const std::string& role_a,
                  const std::string& owner_b, const std::string& role_b);
Body axial_box(XYZ position, XYZ axis, double radius, double z0, double z1);
Body upright_body(Body);
std::vector<Collision> primitive_collisions(const std::vector<Component>& bodies,
                                           const std::optional<Body>& slab, double tolerance=touch);
struct Table {
    XY corner, size, first;
    double pitch, top;
    std::array<int, 2> count;
};
struct Base {
    XYZ size;
    double hole_from_end, reach_min, reach_max;
};
struct Support {
    std::string name;
    XY post;
    XYZ axis;
    double holder_diameter, holder_height;
    std::optional<Base> base;
    double base_deg = none;
};
struct Placement {
    std::optional<XY> hole;
    double angle = 0;
    double depth = 0;
    int obstacle = -1; // Table edge, else index into fixed bodies then holders.
    std::vector<double> clear;
};
struct Mount {
    XYZ size; // thickness, width, height
    double axis_height, aperture;
    bool camera, platform;
};

Table table(XY corner, XY size, double pitch, double inset);
Body slab(const Table&, double thickness);
Axes frame(double yaw, double pitch);
bool segment_hits(XYZ center, XYZ size, const Axes& axes, XYZ from, XYZ to);
std::array<XY, 4> corners(const Body&);
bool bounds_overlap(const Body&, const Body&, double tolerance);
double penetration(const Body&, const Body&);
XY nearest_hole(const Table&, XY);
double overrun(const Body&, const Table&);
XY offsets(double thickness, double seat, double post, double tap, double body, double optic);
XY along(XYZ axis);
XY shift(XYZ position, XY direction, double offset);
using Stock = std::vector<std::tuple<std::string,double,double>>;
std::vector<std::string> alternatives(double height,double top,double base_t,double axis_height,
                                      const Stock& holders,const Stock& posts);
XY height_range(double top, double base_t, double height, double bore, double length, double axis_height);
Body base_body(const Base&, XY post, double top, double angle);
Body holder_body(const Support&, double top, double yaw);
Body post_body(XY post, double bottom, double diameter, double length);
Body mount_body(const Mount&, XYZ position, XY center, double yaw, double offset);
std::array<Body, 2> kinematic_plates(const Body&, double front, double pitch, XYZ pivot, double clearance);
XY prism_center(XYZ position, const std::vector<XY>& outline, const Axes& top);
inline constexpr double cage_width = 44, cage_base = 6, cage_top = 150, cage_jaw = 4;
std::array<Body, 5> cage_frame(XY center);
std::array<Body, 2> cage_clamps(XY center, XYZ axis, double z, double radius);
inline constexpr double placeholder_height = 10;
struct Clamp {
    XY body_x, body_y, rods_x, rods_y;
    double seat_x, seat_y, top_height;
};
std::array<Body,3> clamp_bodies(const Clamp&,XYZ position,XYZ axis,double across,double up,double bottom);
Body laser_body(XYZ position, XYZ axis, XYZ size);
std::optional<Body> stand(const Body& laser, const Table& t, const std::string& name,
                          std::vector<std::string>& notes);
std::vector<Placement> place(const Table&, const std::vector<Support>&, const std::vector<Body>& fixed,
                             bool exhaustive = false);
void pack_body(double *row, const Body&, const Axes&);
double base_angle(double angle);
} // namespace mech
} // namespace optomech
