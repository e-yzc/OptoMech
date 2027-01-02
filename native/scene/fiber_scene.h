// Included inside the native scene reader. Geometry matches optomech/mechanics/fiber.py.
#pragma once

double mode_radius(const Value& part, double nm) {
    require(part.get("kind").text() == "fiber", "expected a catalog fibre");
    const auto& fit = part.get("mode_fit");
    const auto& band = part.get("optical").get("wavelength_range_nm").list();
    require(nm >= band.at(0).number() && nm <= band.at(1).number(), "source outside fibre band");
    const double v = fit.get("v_nm").number()/nm;
    double ratio = 0;
    for (const auto& term : fit.get("terms").list())
        ratio += term.list().at(0).number()*std::pow(v, term.list().at(1).number());
    return fit.get("scale_mm").number()*ratio;
}

Vec reverse(const Vec& v) { return {-v[0], -v[1], -v[2]}; }

// A plug starts at the fibre tip. The rear of the boot anchors a sequence of
// tangent straights and circular bends whose true arc lengths consume stock.
void cable_geometry(Element& e, const Value& cable, const Value& m, double aperture) {
    constexpr double epsilon = 1e-6;
    const auto& tip = e.facet->position;
    Vec axis = reverse(e.facet->outward);
    const double front = m.get("plug_front_x").number(), rear = positive(m.get("plug_length"));
    const double plug = positive(m.get("plug_diameter")), jacket = positive(m.get("jacket_diameter"));
    const double middle = (front+rear)/2;
    auto norm = [](Vec v) { return std::hypot(v[0],v[1],v[2]); };
    auto dot = [](Vec a, Vec b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
    auto box = [&](Vec anchor, Vec center, Vec dir, double length, double width) -> mech::Body& {
        const auto yaw = std::atan2(dir[1],dir[0]), pitch = std::atan2(dir[2],std::hypot(dir[0],dir[1]));
        e.cable_bodies.push_back({center,{length,width,width},yaw,false,anchor,0,mech::none,pitch});
        return e.cable_bodies.back();
    };
    auto& connector = box(tip,offset(tip,axis,middle),axis,rear-front,plug);
    connector.bore = aperture;
    connector.end = .5-middle;

    double available = positive(m.get("length")) - 2*rear;
    Vec start = offset(tip,axis,rear);
    auto segment = [&](Vec end, double length, double radius=0, double sweep=0) {
        available -= length;
        require(available >= -epsilon, "exposed jacket exceeds cable length after allowing for both plugs");
        const auto chord = offset(end,start,-1);
        box(start,offset(start,chord,.5),chord,norm(chord)+jacket*std::sin(sweep/2),
            jacket+2*radius*(1-std::cos(sweep/2)));
        start = end;
    };
    require(cable.has("length_mm") != cable.has("route_mm"), "give exactly one cable length_mm or route_mm");
    if (cable.has("length_mm")) {
        require(!cable.has("bend_radius_mm"), "bend_radius_mm requires route_mm");
        const double length = positive(cable.get("length_mm"));
        segment(offset(start,axis,length),length);
        return;
    }
    const double radius = cable.has("bend_radius_mm") ? positive(cable.get("bend_radius_mm")) : 30;
    require(radius > jacket/2, "bend_radius_mm must exceed the cable radius");
    const auto& points = cable.get("route_mm").list();
    require(!points.empty(), "route_mm needs a world point after the boot");
    Vec corner = points.front().vec();
    const double first = dot(offset(corner,start,-1),axis);
    require(first > epsilon && norm(offset(offset(corner,start,-1),axis,-first)) <= .001,
            "route_mm must start on the forward cable axis beyond the boot");
    corner = offset(start,axis,first);
    for (size_t j=1; j<points.size(); ++j) {
        const auto next = points[j].vec();
        const Vec span = offset(next,corner,-1);
        require(norm(span) > epsilon, "duplicate cable waypoints");
        const auto outgoing = unit(span);
        const auto plane = cross(axis,outgoing);
        const double angle = std::atan2(norm(plane),dot(axis,outgoing));
        require(pi-angle >= 1e-7, "route_mm cannot reverse at a waypoint");
        if (angle >= 1e-7) {
            const auto tangent = offset(corner,axis,-radius*std::tan(angle/2));
            const auto length = dot(offset(tangent,start,-1),axis);
            require(length >= -epsilon, "insufficient room for bend_radius_mm");
            if (length > epsilon) segment(tangent,length);
            start = tangent;
            const auto inward = cross(unit(plane),axis);
            // Bound the arc by padded chords of at most 15 degrees.
            const int count = std::max(1,int(std::ceil(angle/(pi/12) - 1e-10)));
            const double sweep = angle/count;
            for (int k=1; k<=count; ++k) {
                const double theta = k*sweep;
                const auto end = offset(offset(tangent,axis,radius*std::sin(theta)),inward,radius*(1-std::cos(theta)));
                segment(end,radius*sweep,radius,sweep);
            }
            axis = outgoing;
        }
        corner = next;
    }
    const double length = dot(offset(corner,start,-1),axis);
    require(length >= -epsilon, "route_mm ends before last bend finishes");
    if (length > epsilon) segment(corner,length);
}

// The plate axis points into the connector. The ferrule tilts toward local up going in.
// Keep the stop datum and the plate frame for hardware, independently of the optical face.
void fiber_adapter(Element& e, const Value& spec, Records& records) {
    const auto& plate = records.part(e.part);
    require(plate.str("kind") == "fiber_mount", "expected a fibre adapter");
    const auto& m = plate.get("mechanical");
    e.diameter = positive(m.get("diameter"));
    e.thickness = positive(m.get("thickness"));
    e.fiber = spec.get("fiber").text();
    if (!spec.has("fiber_end")) {
        require(!spec.has("cable"), "a cable needs fiber_end");
        return;
    }
    const auto& end = spec.get("fiber_end");
    end.keys({"fiber_index", "angle_deg", "clock_deg", "tip_offset_mm"});
    const double index = positive(end.get("fiber_index"));
    require(index >= 1, "fiber_index must be at least one");
    const double angle = end.num("angle_deg",0);
    require((m.str("connector") == "FC/PC" && angle == 0) ||
            (m.str("connector") == "FC/APC" && angle > 0 && angle < 90),
            "PC requires angle_deg=0, APC requires 0 < angle_deg < 90");
    const double clock = dimension(end.num("clock_deg",-90));
    const auto frame = frame_from_axis(e.axis);
    const double tilt = m.get("ferrule_angle_deg").number() * (pi/180);
    const auto outward = unit(world_vector(frame, {0,-std::sin(tilt),-std::cos(tilt)}));
    const auto clocked = glass::turned(frame_from_axis(outward),clock);
    const double alpha = angle * (pi/180), sine = index * std::sin(alpha);
    require(sine < 1, "fibre end at or above the critical angle");
    const double beta = std::asin(sine), delta = alpha-beta;
    const auto launch = unit(world_vector(clocked,{std::sin(delta),0,std::cos(delta)}));
    const double ci = std::cos(alpha), ct = std::cos(beta);
    const double s = index*ci + ct, p = ci + index*ct;
    const double transmission = 2*index*ci*ct*(1/(s*s) + 1/(p*p));
    const auto normal = world_vector(clocked,{std::sin(alpha),0,ci});
    e.facet = FiberFacet{e.position, outward, launch, normal, std::sqrt(ct/ci), transmission};
    const auto tip = [&](double fallback) {
        return offset(e.position,outward,dimension(end.num("tip_offset_mm",fallback)));
    };
    if (spec.has("cable")) {
        const auto& cable = spec.get("cable");
        cable.keys({"part", "length_mm", "route_mm", "bend_radius_mm"});
        e.cable = cable.get("part").text();
        const auto& part = records.part(e.cable);
        require(part.str("kind") == "fiber_cable", "expected a fibre cable");
        const auto& body = part.get("mechanical");
        require(body.str("connector") == m.str("connector"), "incompatible cable connector");
        require(positive(body.get("key_width")) <= positive(m.get("key_width")), "cable key too wide");
        const auto& optical = part.get("optical");
        require(optical.str("fiber") == records.part(e.fiber).str("part_number"), "incompatible cable fibre");
        require(optical.get("polish_angle_deg").number() == angle, "incompatible cable polish angle");
        e.facet->position = tip(-body.get("tip_from_stop").number());
        cable_geometry(e,cable,body,positive(m.get("clear_aperture"))/2);
    } else e.facet->position = tip(0);
}

double adapter_radius(const Element& e, Records& records, double nm) {
    if (!e.cable.empty()) {
        const auto& band = records.part(e.cable).get("optical").get("wavelength_range_nm").list();
        require(nm >= band.at(0).number() && nm <= band.at(1).number(), "source outside cable band");
    }
    return mode_radius(records.part(e.fiber),nm)*(e.facet ? e.facet->diameter_scale : 1);
}
