// Element and lens construction in the native scene reader.
#pragma once

void lens(const Value& spec, Element& e, bool flip, double opening, double stop,
          std::vector<Surface>& faces, std::vector<Surface>& edges) {
    std::vector<double> cs, ts;
    std::vector<Medium> media;
    if (spec.has("radii")) {
        require(!spec.has("r1") && !spec.has("r2") && !spec.has("material") && !spec.has("thickness"),
                "mixed lens prescriptions");
        for (auto& r : spec.get("radii").list()) cs.push_back(curvature(r));
        for (auto& t : spec.get("thicknesses").list()) ts.push_back(positive(t));
        for (auto& m : spec.get("materials").list()) media.emplace_back(m);
        require(!ts.empty() && cs.size() == ts.size()+1 && media.size() == ts.size(),
                "inconsistent lens prescription");
    } else {
        require(!spec.has("materials") && !spec.has("thicknesses"), "missing radii");
        cs = {curvature(spec.get("r1")), curvature(spec.get("r2"))};
        ts = {positive(spec.get("thickness"))};
        media.emplace_back(spec.get("material"));
    }
    if (media.size()==1) e.glass=media.front().name.empty() ? "numeric" : media.front().name;
    std::vector<Profile> profiles(cs.size());
    if (spec.has("radii")) {
        require(!spec.has("conic1") && !spec.has("conic2") && !spec.has("asphere1") && !spec.has("asphere2"),
                "asphere requires a single lens");
    } else {
        profiles = {Profile::parse(spec, "1"), Profile::parse(spec, "2")};
    }
    if (flip) {
        std::reverse(profiles.begin(), profiles.end());
        for (auto& p : profiles) for (double& a : p.terms) a = -a;
        std::reverse(cs.begin(), cs.end());
        for (auto& c : cs) c = -c;
        std::reverse(ts.begin(), ts.end());
        std::reverse(media.begin(), media.end());
    }
    e.front = profiles.front();
    e.back = profiles.back();
    e.cylinder = spec.has("cylinder_deg");
    e.curvature_front = cs.front();
    e.curvature_back = cs.back();
    const auto [hx,hy]=e.lens_half_size;
    const double radius=e.diameter/2, reach=e.cylinder && hx ? hx : radius;
    e.lens_frame=frame_from_axis(e.axis);
    if (e.cylinder) e.lens_frame=glass::turned(e.lens_frame,dimension(spec.get("cylinder_deg").number()));
    for (std::size_t i = 0; i < ts.size(); ++i) {
        for (int j=1; j<=64; ++j) {
            double r = reach*j/64;
            require(ts[i] - profiles[i].height(cs[i], r) + profiles[i+1].height(cs[i+1], r) > 0,
                    "nonpositive lens thickness");
        }
    }
    auto [total, vertices] = lens_vertices(ts);
    e.thickness = total;
    for (std::size_t i = 0; i < cs.size(); ++i) {
        Surface face(e, KIND_REFRACT, opening, stop);
        face.name += ".s" + std::to_string(i + 1);
        face.origin = offset(e.position, e.axis, vertices[i]);
        face.curvature = cs[i];
        face.profile = profiles[i];
        face.cylinder = e.cylinder;
        face.frame=e.lens_frame;
        face.half_width=hx;
        face.half_height=hy;
        if (i) face.before = media[i-1];
        if (i < ts.size()) face.after = media[i];
        if (i == 0 || i == ts.size()) exterior_coating(face,spec);
        faces.push_back(std::move(face));
    }
    Surface edge(e, KIND_EDGE, radius, 0);
    edge.name += ".edge";
    edge.frame=e.lens_frame;
    edge.half_width=hx;
    edge.half_height=hy;
    const double inner=e.cylinder ? 0 : hx ? std::min(hx,hy) : radius;
    edge.edge_start=Infinity;
    edge.edge_end=-Infinity;
    for (int j=inner==reach ? 32 : 0;j<=32;++j) {
        const double r=inner+(reach-inner)*j/32;
        edge.edge_start=std::min(edge.edge_start,-e.thickness/2+e.front.height(cs.front(),r));
        edge.edge_end=std::max(edge.edge_end,e.thickness/2+e.back.height(cs.back(),r));
    }
    edges.push_back(std::move(edge));
}

void element(Scene& scene, Records& records, const Value& spec, std::vector<Surface>& faces,
             std::vector<Surface>& edges) {
    Element e{};
    e.name = spec.get("name").text();
    e.position = spec.get("position").vec();
    e.axis = axis_of(spec);
    mounting(scene,e,spec);

    Value params;
    if (spec.has("part")) {
        spec.keys({"name", "position", "axis", "yaw_deg", "pitch_deg", "mount", "base_deg", "part", "type", "flip",
                   "transmission_axis_deg", "fast_axis_deg", "rf_mhz", "order", "orders", "sound_deg", "groove_deg",
                   "trace_substrate", "wedge_azimuth_deg", "roll_deg", "fiber", "fiber_end", "cable"});
        e.part = spec.get("part").text();
        const auto& part = records.part(e.part);
        e.type = part.get("kind").text();
        const bool objective = e.type == "objective";
        if (objective) {
            require(!spec.has("fiber") && !spec.has("fiber_end") && !spec.has("cable"), "invalid objective fields");
            e.type = "ideal_lens";
            const auto& optical = part.get("optical");
            params.kind = Value::Mapping;
            const auto& barrel = part.get("mechanical");
            const double f = optical.get("focal_length").number();
            const double s = f - optical.get("parfocal_length").number();
            e.objective = Objective{s, s + barrel.get("shoulder_to_nose").number(),
                barrel.get("thread_length").number(), barrel.get("diameter").number(),
                f, optical.get("working_distance").number(), {}};
            if (spec.has("mount")) {
                require(e.mount.has("objective_adapter") && e.mount.has("optic_mount"),
                        "objective thread requires objective_adapter and optic_mount");
                const auto& a = records.part(e.mount.str("objective_adapter"));
                require(a.str("kind") == "objective_adapter", "expected objective adapter");
                e.objective->seat = s - a.get("mechanical").get("shoulder_to_seat").number();
            }
            params.fields["focal_length"] = optical.get("focal_length");
            params.fields["housing_diameter"] = part.get("mechanical").get("diameter");
        } else if (e.type == "fiber_mount") {
            require(spec.has("fiber"), "a fibre mount needs a catalog fiber");
            fiber_adapter(e,spec,records);
            e.type = "detector";
            params.kind = Value::Mapping;
            params.fields["fiber"] = spec.get("fiber");
            params.fields["clear_aperture"] = part.get("mechanical").get("clear_aperture");
        } else {
            require(!spec.has("fiber") && !spec.has("fiber_end") && !spec.has("cable"),
                    "fiber requires a fibre mount or inline detector");
            params = part.get("optical");
        }
        require(spec.str("type", e.type) == e.type, "part and type disagree");
        if (spec.has("roll_deg")) params.fields["roll_deg"] = spec.get("roll_deg");
        if (spec.has("trace_substrate")) {
            require(e.type == "beamsplitter", "trace_substrate requires a catalog splitter");
            if (spec.get("trace_substrate").boolean()) {
                require(part.has("substrate_model"), "no catalog substrate model for " + e.part);
                const auto& model = part.get("substrate_model");
                params.fields.insert(model.fields.begin(), model.fields.end());
                if (model.has("wedge_deg")) {
                    params.fields["wedge_azimuth_deg"] = spec.get("wedge_azimuth_deg");
                }
            }
        }
        require(!spec.has("wedge_azimuth_deg") || params.has("wedge_deg"), "unexpected wedge azimuth");
        require(!spec.has("order") || e.type == "aom" || e.type == "grating", "unsupported order override");
        for (const char* key : {"transmission_axis_deg", "fast_axis_deg", "rf_mhz", "order", "orders", "sound_deg", "groove_deg"})
            if (spec.has(key)) params.fields[key] = spec.get(key);
        const auto& mech = part.get("mechanical");
        for (const char* key : {"diameter", "cube_side"})
            if (mech.has(key)) params.fields[key] = mech.get(key);
        if (objective) params.fields["diameter"] = part.get("optical").get("pupil_diameter");
        params.fields.erase("coating");
        params.fields.erase("coating_lines_nm");
        if ((e.type == "lens" || e.type == "prism") && params.has("ar_reflectance") &&
            params.has("wavelength_range_nm"))
            params.fields["ar_band_nm"] = params.get("wavelength_range_nm");
        params.fields.erase("wavelength_range_nm");
        if (e.type != "lens") e.thickness = mech.num("thickness", 0);
    } else {
        e.type = spec.get("type").text();
        params = spec;
        for (const char* key : {"name", "position", "axis", "yaw_deg", "pitch_deg", "mount", "base_deg", "type", "flip"})
            params.fields.erase(key);
    }
    require(!spec.has("flip") || e.type == "lens", "only a lens can be flipped");
    if (e.type == "prism") {
        params.keys({"profile", "height", "material", "roll_deg", "ar_reflectance", "ar_band_nm", "ground_faces"});
        require(!params.has("ar_band_nm") || params.has("ar_reflectance"), "missing ar_reflectance");
        prism(e,params,faces);
        scene.elements.push_back(std::move(e));
        return;
    }
    Value aperture;
    if (params.has("aperture")) {
        require(e.type == "block" || e.type == "mirror" || e.type == "monitor" ||
                e.type == "detector" || e.type == "filter" || e.type == "beamsplitter",
                "unsupported shaped aperture on " + e.type);
        require(!params.has("size") && !params.has("diameter") && !params.has("clear_aperture"),
                "specify one aperture");
        aperture = std::move(params.fields.at("aperture"));
        params.fields.erase("aperture");
        require(aperture.is_map() && aperture.fields.size() == 1, "expected one aperture shape");
    }
    if (e.type == "lens") {
        params.keys({"diameter", "size", "clear_aperture", "r1", "r2", "thickness", "material", "ar_reflectance",
                     "cylinder_deg", "asphere1", "asphere2", "conic1", "conic2", "ar_band_nm", "radii", "thicknesses", "materials"});
        require(!params.has("ar_band_nm") || params.has("ar_reflectance"), "missing ar_reflectance");
    } else if (e.type == "mirror") {
        params.keys({"diameter", "clear_aperture", "reflectance", "radius", "thickness", "sp_phase_deg", "conic", "asphere"});
    } else if (e.type == "beamsplitter") {
        params.keys({"diameter", "clear_aperture", "reflectance", "transmittance", "cube_side", "thickness",
                     "polarizing", "extinction_ratio", "reflected_extinction_ratio", "sp_phase_deg", "substrate",
                     "rear_ar_reflectance", "face_ar_reflectance", "wedge_deg", "wedge_azimuth_deg"});
    } else if (e.type == "polarizer") {
        params.keys({"diameter", "clear_aperture", "size", "transmission_axis_deg", "extinction_ratio",
                     "transmittance", "thickness"});
    } else if (e.type == "waveplate") {
        params.keys({"diameter", "clear_aperture", "size", "fast_axis_deg", "retardance", "order",
                     "design_wavelength_nm", "thickness"});
    } else if (e.type == "grating") {
        params.keys({"diameter", "size", "clear_aperture", "lines_per_mm", "period_um", "reflects",
                     "order", "orders", "second_order", "efficiency", "groove_deg", "blaze"});
    } else if (e.type == "aom") {
        params.keys({"diameter", "size", "clear_aperture", "rf_mhz", "rf_band_mhz", "acoustic_velocity_m_s",
                     "crystal_index", "interaction_length", "order", "efficiency", "sound_deg"});
    } else if (e.type == "phase_plate") {
        params.keys({"diameter", "size", "clear_aperture", "phase", "design_wavelength_nm", "dispersion",
                     "reflects", "order", "orders", "second_order", "efficiency"});
    } else if (e.type == "faraday_rotator") {
        params.keys({"diameter", "clear_aperture", "rotation_deg", "transmittance", "thickness"});
    } else if (e.type == "monitor") {
        params.keys({"diameter","size","direction"});
        require(e.part.empty() && e.mount.is_null(), "a monitor cannot have a mount");
    } else if (e.type == "block") {
        params.keys({"diameter","size","hole_diameter"});
    } else if (e.type == "ideal_lens") {
        params.keys({"diameter","focal_length","housing_diameter"});
    } else if (e.type == "filter") {
        params.keys({"diameter","size","clear_aperture","thickness","transmittance","transmission_profile",
                     "substrate","rear_ar_reflectance","wedge_deg","wedge_azimuth_deg"});
    } else if (e.type == "detector") {
        params.keys({"diameter", "clear_aperture", "size", "pixel_um", "mode_field_diameter", "fiber"});
        if (params.has("fiber")) {
            require(!params.has("mode_field_diameter"), "specify either fiber or mode_field_diameter");
            e.fiber=params.get("fiber").text();
            for (const auto& s : scene.sources)
                e.mode_radii[s.wavelength_nm] = adapter_radius(e,records,s.wavelength_nm);
        } else if (params.has("mode_field_diameter")) {
            double radius = positive(params.get("mode_field_diameter"))/2;
            for (const auto& s : scene.sources) e.mode_radii[s.wavelength_nm] = radius;
        }
        if (params.has("pixel_um")) positive(params.get("pixel_um"));
    } else {
        throw std::invalid_argument("unsupported optical element: " + e.type);
    }

    const bool rectangular = params.has("size");
    require(!aperture.is_null() || rectangular != params.has("diameter"), "specify size, aperture or diameter");
    double width = 0, height = 0;
    I shape = -1;
    std::vector<std::array<double,2>> polygon;
    if (aperture.has("polygon")) {
        const auto& points = aperture.get("polygon").list();
        require(points.size() >= 3, "polygon requires three or more vertices");
        for (const auto& point : points) {
            const auto& xy = point.list();
            require(xy.size() == 2, "expected local x and y");
            const double x = dimension(xy[0].number()), y = dimension(xy[1].number());
            polygon.push_back({x,y});
            e.diameter = std::max(e.diameter, 2*std::hypot(x,y));
        }
        double area = 0;
        for (std::size_t j = 0; j < polygon.size(); ++j) {
            const auto& a = polygon[j];
            const auto& b = polygon[(j+1)%polygon.size()];
            area += a[0]*b[1] - a[1]*b[0];
        }
        require(std::abs(area) > 2e-9, "degenerate polygon");
    } else if (!aperture.is_null()) {
        aperture.keys({"rectangle","ellipse","annulus"});
        const auto& size = aperture.fields.begin()->second.list();
        require(size.size() == 2, "expected a pair of aperture dimensions");
        width = positive(size[0])/2;
        height = positive(size[1])/2;
        shape = aperture.has("annulus") ? 3 : aperture.has("ellipse") ? 1 : 0;
        require(shape != 3 || width < height, "annulus hole must fit inside the opening");
        e.diameter = 2*(shape == 0 ? std::hypot(width,height) : std::max(width,height));
        if (shape == 0 && e.type == "detector") e.sensor_half_height = height;
    } else if (rectangular) {
        const auto& size = params.get("size").list();
        require(size.size() == 2, "expected rectangular dimensions");
        width = positive(size[0]) / 2;
        height = positive(size[1]) / 2;
        e.diameter = 2 * std::hypot(width, height);
        if (e.type == "detector") e.sensor_half_height = height;
    } else {
        e.diameter = positive(params.get("diameter"));
    }
    if (params.has("hole_diameter")) {
        require(!e.part.empty(), "hole_diameter requires a catalog pinhole");
        shape = 3;
        width = positive(params.get("hole_diameter"))/2;
        height = e.diameter/2;
        require(width < height, "invalid hole diameter");
    }
    double opening = e.diameter / 2, stop = 0;
    if (params.has("clear_aperture")) {
        double clear = positive(params.get("clear_aperture"));
        require(!rectangular && !params.has("cube_side") && clear <= e.diameter + 1e-9, "invalid clear aperture");
        if (clear < e.diameter - 1e-9) {
            stop = opening;
            opening = clear / 2;
        }
    }
    if (e.type == "lens") {
        if (rectangular) e.lens_half_size={width,height};
        e.lens_flipped = spec.has("flip") && spec.get("flip").boolean();
        lens(params, e, e.lens_flipped, opening, stop, faces, edges);
    } else {
        if (params.has("thickness")) e.thickness = positive(params.get("thickness"));
        if (params.has("cube_side")) {
            require(!params.has("thickness"), "cube cannot specify thickness");
            e.cube_side = positive(params.get("cube_side"));
            width = e.cube_side / std::sqrt(2.);
            height = e.cube_side / 2;
        }
        const bool pbs = params.has("polarizing") && params.get("polarizing").boolean();
        const I kind = e.type == "aom" ? KIND_PHASE :
                       (e.type == "grating" || e.type == "phase_plate") ?
                           (params.get("reflects").boolean() ? KIND_PHASE_R : KIND_PHASE) :
                       e.type == "ideal_lens" ? KIND_IDEAL :
                       e.type == "monitor" ? KIND_MONITOR : e.type == "block" ? KIND_ABSORBER :
                       e.type == "filter" ? KIND_FILTER : e.type == "mirror" ? KIND_MIRROR :
                       e.type == "beamsplitter" ? (pbs ? KIND_PBS : KIND_SPLIT) :
                       e.type == "polarizer" ? KIND_POLARIZER : e.type == "waveplate" ? KIND_WAVEPLATE :
                       e.type == "faraday_rotator" ? KIND_FARADAY : KIND_DETECTOR;
        Surface face(e, kind, opening, stop);
        if (e.facet) {
            face.origin = e.facet->position;
            face.frame = frame_from_axis(reverse(e.facet->launch));
        }
        if (kind == KIND_MONITOR) {
            auto direction = params.str("direction","both");
            require(direction == "forward" || direction == "backward" || direction == "both",
                    "monitor direction must be forward, backward or both");
            face.monitor_direction = direction == "forward" ? 1 : direction == "backward" ? -1 : 0;
        }
        face.shape = shape;
        face.polygon = std::move(polygon);
        face.half_width = width;
        face.half_height = height;
        if (params.has("radius")) {
            face.curvature = curvature(params.get("radius"));
            e.curvature_front = face.curvature;
        }
        if (kind == KIND_MIRROR) {
            face.profile = Profile::parse(params, "");
            e.front = face.profile;
            require(face.curvature || !face.profile.conic, "conic requires a curved mirror");
            face.profile.height(face.curvature, e.diameter/2);
        }
        if (kind == KIND_IDEAL) {
            face.focal = dimension(params.get("focal_length").number());
            require(face.focal != 0, "focal_length cannot be zero");
            if (params.has("housing_diameter")) {
                face.stop = positive(params.get("housing_diameter"))/2;
                require(face.stop > opening, "housing must be larger than the aperture");
            }
        }
        if (kind == KIND_PHASE || kind == KIND_PHASE_R) {
            diffraction(face, params, e, records);
        } else if (kind == KIND_FILTER) {
            require(params.has("transmittance"), "filter needs transmittance");
            transmission(face, params, !e.part.empty());
            if (params.has("transmission_profile")) {
                const auto& p = params.get("transmission_profile");
                p.keys({"gaussian"});
                p.get("gaussian").keys({"radius"});
                face.filter_radius = positive(p.get("gaussian").get("radius"));
            }
        } else transmission(face, params, !e.part.empty());
        scene.polarized |= face.sp || kind == KIND_PBS || kind == KIND_POLARIZER ||
                           kind == KIND_WAVEPLATE || kind == KIND_FARADAY;
        faces.push_back(std::move(face));
        if (e.type == "beamsplitter" || e.type == "filter") substrate(e,params,faces,edges);
    }
    scene.elements.push_back(std::move(e));
}
