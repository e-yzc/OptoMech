// Scene adapter for glass substrates. Prism faces and wedge geometry are
// shared with the Python scene reader through glass_geometry.h.
void exterior_coating(Surface& face, const Value& spec) {
    if (!spec.has("ar_reflectance")) return;
    face.coating = fraction(spec.get("ar_reflectance").number());
    require(face.coating < 1, "ar_reflectance must be less than one");
    if (spec.has("ar_band_nm")) {
        const auto& values = spec.get("ar_band_nm").list();
        require(values.size() == 2, "expected a coating band");
        face.lo_nm = positive(values[0]);
        face.hi_nm = positive(values[1]);
        require(face.lo_nm < face.hi_nm, "invalid coating band");
    }
}

void prism(Element& e, const Value& spec, std::vector<Surface>& faces) {
    const bool cube = e.cube_side > 0;
    const Medium medium(spec.get(cube ? "substrate" : "material"));
    glass::Outline points;
    std::set<std::size_t> ground;
    const double height = cube ? e.cube_side : positive(spec.get("height"));
    const Frame frame = glass::turned(frame_from_axis(e.axis), dimension(spec.num("roll_deg", 0.)));
    if (cube) {
        const double d = height/std::sqrt(2.);
        points = {{d,0.},{0.,d},{-d,0.},{0.,-d}};
        faces.back().before = faces.back().after = medium; // diagonal
    } else {
        for (const auto& pair : spec.get("profile").list()) {
            const auto& p = pair.list();
            require(p.size() == 2, "expected a prism profile corner");
            points.push_back({dimension(p[0].number()), dimension(p[1].number())});
        }
        if (spec.has("ground_faces"))
            for (const auto& face : spec.get("ground_faces").list()) {
                const double k = positive(face);
                require(k <= points.size() && face.scalar.find_first_of(".eE") == string::npos,
                        "invalid ground face number");
                ground.insert(std::size_t(k));
            }
        require(ground.size() < points.size(), "a prism needs a polished face");
    }
    const auto n = points.size();
    auto local = glass::prism_faces(points,height);
    for (std::size_t i = 0; i < local.size(); ++i) {
        auto& piece = local[i];
        const bool frosted = i >= n || ground.count(i+1);
        Surface s(e, frosted ? KIND_ABSORBER : KIND_REFRACT, std::hypot(piece.size[0],piece.size[1]), 0.);
        std::tie(s.origin,s.frame) = glass::place_face(e.position,frame,piece.origin,piece.frame);
        if (i < n) {
            s.name += ".s" + std::to_string(i+1);
            s.half_width = piece.size[0];
            s.half_height = piece.size[1];
            if (!frosted) {
                s.after = medium;
                if (cube) {
                    s.coating = fraction(spec.num("face_ar_reflectance",0.));
                    require(s.coating < 1, "face_ar_reflectance must be less than one");
                } else exterior_coating(s,spec);
            }
        } else {
            s.name += i == n ? ".top" : ".bottom";
            s.polygon = std::move(piece.polygon);
            for (auto [x,y] : s.polygon) {
                s.radius = std::max(s.radius,std::hypot(x,y));
                if (!cube) e.prism_corners.push_back(offset(offset(s.origin,s.frame[0],x),s.frame[1],y));
            }
            if (!cube && i == n) {
                e.prism_outline = s.polygon;
                e.prism_frame = s.frame;
            }
        }
        faces.push_back(std::move(s));
    }
}

void substrate(Element& e, const Value& spec, std::vector<Surface>& faces, std::vector<Surface>& edges) {
    const bool plate = spec.has("substrate") && !e.cube_side;
    require(!spec.has("face_ar_reflectance") || (e.cube_side && spec.has("substrate")),
            "face_ar_reflectance requires a glass cube");
    require(!spec.has("wedge_azimuth_deg") || spec.has("wedge_deg"), "wedge azimuth requires a wedge");
    require(plate || (!spec.has("wedge_deg") && !spec.has("rear_ar_reflectance")),
            "a wedge or rear coating requires a glass plate");
    if (!spec.has("substrate")) return;
    if (e.cube_side) return prism(e,spec,faces);
    auto& front = faces.back();
    require(e.thickness > 0 && !front.half_width && front.polygon.empty() && front.kind != KIND_PBS &&
            !front.filter_radius, "a substrate needs a round plate with positive thickness");
    const bool filter = e.type == "filter";
    const double z = filter ? e.thickness : -e.thickness;
    (filter ? front.after : front.before) = Medium(spec.get("substrate"));
    Surface rear(e,KIND_REFRACT,front.radius,front.stop);
    rear.name += ".rear";
    rear.origin = offset(e.position,e.axis,z);
    rear.before = front.after;
    rear.after = front.before;
    rear.coating = fraction(spec.num("rear_ar_reflectance",0.));
    require(rear.coating < 1,"rear_ar_reflectance must be less than one");
    Surface edge(e,KIND_EDGE,e.diameter/2,0.);
    edge.name += ".edge";
    edge.edge_start = std::min(0.,z);
    edge.edge_end = std::max(0.,z);
    const double angle = dimension(spec.num("wedge_deg",0.));
    const double azimuth = dimension(spec.num("wedge_azimuth_deg",0.));
    if (angle != 0.) {
        require(std::abs(angle) < std::atan2(e.thickness,edge.radius)*(180/pi), "wedge closes at the rim");
        auto [frame,slope] = glass::wedge(z,angle,azimuth);
        edge.edge_slope = slope;
        rear.aperture_cos = frame[2][2];
        std::tie(rear.origin,rear.frame) = glass::place_face(e.position,front.frame,{0.,0.,z},frame);
    }
    faces.push_back(std::move(rear));
    edges.push_back(std::move(edge));
}
