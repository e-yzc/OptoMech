#pragma once
#include "scene/scene.h"
#include "wave/polarization.h"
#include <cmath>
#include <stdexcept>

namespace optomech::glass {
using Point = std::array<double, 2>;
using Outline = std::vector<Point>;

struct Face {
    Vec origin;
    Frame frame;
    Point size{}; // rectangle half sizes for sides
    Outline polygon{}; // profile of each end in its local plane
};

// The profile's (a,b) coordinates are axial and transverse. Every face
// points into the glass, independent of the winding of the outline.
inline std::vector<Face> prism_faces(const Outline& points, double height) {
    const auto n = points.size();
    if (n < 3 || !(height > 0)) throw std::invalid_argument("expected at least three corners and a positive height");
    double area = 0;
    std::size_t positive = 0, negative = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto [a,b] = points[i];
        const auto [c,d] = points[(i+1)%n];
        const auto [e,f] = points[(i+2)%n];
        if (std::hypot(c-a,d-b) < 1e-6)
            throw std::invalid_argument("adjacent profile corners are the same point");
        const double turn = (c-a)*(f-d) - (d-b)*(e-c);
        positive += turn >= 1e-12;
        negative += turn <= -1e-12;
        area += a*d - b*c;
    }
    if (std::abs(area) < 2e-9 || (positive && negative) || positive + negative < 3)
        throw std::invalid_argument("expected a convex outline enclosing an area, in order around the profile");
    const double sense = area > 0 ? 1. : -1.;
    const double half = height/2;
    std::vector<Face> faces;
    faces.reserve(n+2);
    for (std::size_t i = 0; i < n; ++i) {
        const auto [a,b] = points[i];
        const auto [c,d] = points[(i+1)%n];
        // Correct the last bit of the norm before dividing both components.
        // A rounded face normal can otherwise move a differential ray.
        const double x = c-a, y = d-b;
        const double h = std::hypot(x,y);
        const double large = std::max(std::abs(x),std::abs(y));
        const double small = std::min(std::abs(x),std::abs(y));
        const double residual = std::fma(small,small,std::fma(large,large,-h*h)) - std::fma(h,h,-h*h);
        const double length = h + residual/(2*h);
        const Vec z{sense*((c-a)/length), 0., -sense*((d-b)/length)};
        const Vec up{0.,1.,0.};
        faces.push_back({{(b+d)/2,0.,(a+c)/2}, {cross(up,z),up,z}, {length/2,half}});
    }
    for (double side : {1.,-1.}) {
        Face end{{0.,side*half,0.}, {{{1.,0.,0.},{0.,0.,side},{0.,-side,0.}}}};
        for (auto [a,b] : points) end.polygon.push_back({b,side*a});
        faces.push_back(std::move(end));
    }
    return faces;
}

inline std::pair<Vec,Frame> place_face(Vec position, const Frame& frame, const Vec& origin, const Frame& rows) {
    const auto shift = world_vector(frame, origin);
    for (int i = 0; i < 3; ++i) position[i] += shift[i];
    return {position, {world_vector(frame,rows[0]),world_vector(frame,rows[1]),world_vector(frame,rows[2])}};
}

inline Frame turned(const Frame& frame, double degrees) {
    auto [c,s] = phase_components(degrees);
    Frame out = frame;
    for (int i = 0; i < 3; ++i) {
        out[0][i] = c*frame[0][i] + s*frame[1][i];
        out[1][i] = c*frame[1][i] - s*frame[0][i];
    }
    return out;
}

// Rear face relative to the coating datum. The two slopes give the
// intersection of the tilted plane with the cylindrical rim.
inline std::pair<Frame,Point> wedge(double z, double angle_deg, double azimuth_deg) {
    const double tilt = (z > 0 ? angle_deg : -angle_deg)*(3.14159265358979323846/180);
    const double c = std::cos(tilt), s = std::sin(tilt);
    auto [x,y] = phase_components(azimuth_deg);
    return {Frame{{{c*x,c*y,s},{-y,x,0.},{-s*x,-s*y,c}}}, {std::tan(tilt)*x,std::tan(tilt)*y}};
}
} // namespace optomech::glass
