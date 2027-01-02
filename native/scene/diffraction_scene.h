// Included inside scene.cpp. Convert the prescription to the same phase,
// order and efficiency tables consumed by interaction.h in both frontends.
void phase_orders(Diffraction& phase, const Value& p, const Element& e) {
    const bool blazed = p.has("blaze");
    const bool catalog_efficiency = e.type == "grating" && !e.part.empty() && p.has("efficiency");
    double total = 0;
    auto append = [&](const Value& spec, double m) {
        require(std::floor(m) == m, "diffraction order must be an integer");
        for (const auto& previous : phase.orders)
            require(previous.first != m, "duplicate diffraction order");
        require(!blazed || !spec.has("efficiency"), "blaze sets the order efficiency");
        const Value* source = &spec;
        if (catalog_efficiency && p.has("orders") && std::abs(m)==1) {
            require(!spec.has("efficiency"), "catalog sets the first order efficiency");
            source = &p;
        }
        const double efficiency = fraction(source->num("efficiency",1));
        total += efficiency;
        phase.orders.emplace_back(m, efficiency);
    };
    auto item = [&](const Value& spec) {
        spec.keys({"order","efficiency"});
        append(spec,spec.get("order").number());
    };
    if (p.has("orders")) {
        require(!p.has("order") && !p.has("second_order") && (catalog_efficiency || !p.has("efficiency")),
                "specify either orders or order with optional second_order");
        const auto& orders = p.get("orders").list();
        require(!orders.empty() && orders.size() <= NORD_MAX, "invalid diffraction order count");
        for (const auto& spec : orders) {
            if (spec.is_scalar()) append(Value{},spec.number());
            else item(spec);
        }
    } else {
        const double first = e.type == "grating" ? p.get("order").number() : p.num("order",1);
        require(!catalog_efficiency || std::abs(first) == 1, "catalog efficiency only applies to first orders");
        append(p, first);
        if (p.has("second_order")) item(p.get("second_order"));
    }
    require(blazed || total <= 1 + 1e-9, "diffraction efficiencies exceed one");
}

void diffraction(Surface& s, const Value& p, const Element& e, Records& records) {
    auto& phase = s.phase;
    if (e.type == "aom") {
        const double rf = positive(p.get("rf_mhz"));
        if (p.has("rf_band_mhz")) {
            const auto& band = p.get("rf_band_mhz").list();
            require(band.size()==2 && positive(band[0]) <= rf && rf <= positive(band[1]) &&
                    band[0].number() < band[1].number(), "invalid or out-of-band RF drive");
        }
        const double m = p.num("order",1), index = p.get("crystal_index").number();
        require(std::abs(m)==1 && index >= 1 && index < 10, "invalid Bragg order or crystal index");
        s.frame = glass::turned(s.frame, dimension(p.num("sound_deg",0)));
        phase.response = BRAGG;
        phase.parameters = {positive(p.get("interaction_length")), fraction(p.num("efficiency",1)), index};
        phase.gx = TwoPi / phase::acoustic_period(positive(p.get("acoustic_velocity_m_s")),rf);
        phase.orders = {{m,1.}, {0.,1.}};
        return;
    }
    phase_orders(phase, p, e);
    if (e.type == "grating") {
        require(p.has("lines_per_mm") != p.has("period_um"), "specify either line density or period");
        const double period = p.has("lines_per_mm") ? 1/positive(p.get("lines_per_mm")) :
                                                       positive(p.get("period_um"))/1000;
        s.frame = glass::turned(s.frame, dimension(p.num("groove_deg",0)));
        phase.gx = TwoPi / period;
        if (p.has("blaze")) {
            const auto& blaze = p.get("blaze");
            blaze.keys({"wavelength_nm", "order", "peak"});
            require(s.kind == KIND_PHASE_R, "unsupported transmission blaze");
            double sign = 1;
            for (const auto& item : phase.orders)
                if (item.first != 0) { sign = std::copysign(1.,item.first); break; }
            const double m = blaze.num("order",sign);
            require(std::floor(m)==m && m!=0, "invalid Littrow order");
            const auto tangent = phase::littrow_tangent(m, positive(blaze.get("wavelength_nm")), period);
            const double peak = fraction(blaze.num("peak",1));
            phase.response = 1;
            phase.parameters = {tangent,peak,peak};
        }
        return;
    }
    const auto& terms = p.get("phase");
    terms.keys({"ramp", "axicon"});
    require(!terms.fields.empty(), "empty phase");
    const auto mode = p.str("dispersion","diffractive");
    require(mode=="diffractive" || mode=="refractive", "unknown phase dispersion");
    const double design = p.has("design_wavelength_nm") ? positive(p.get("design_wavelength_nm")) : 0;
    require(design || (mode=="diffractive" && !terms.has("axicon")), "missing design wavelength");
    if (mode=="refractive") s.design_nm = design;
    if (terms.has("ramp")) {
        const auto& ramp = terms.get("ramp");
        ramp.keys({"period_um", "angle_deg"});
        const double period = positive(ramp.get("period_um"))/1000;
        auto gradient = phase::ramp(period, dimension(ramp.num("angle_deg",0)));
        phase.gx = gradient[0];
        phase.gy = gradient[1];
    }
    if (terms.has("axicon")) {
        const auto& spec = terms.get("axicon");
        double angle;
        if (spec.has("angle_deg")) {
            spec.keys({"angle_deg"});
            angle = spec.get("angle_deg").number();
            require(angle && std::abs(angle)<90, "invalid axicon deflection");
        } else {
            spec.keys({"cone_deg", "material"});
            angle = phase::cone_deflection(positive(spec.get("cone_deg")),
                                           records.index(spec.get("material").text(),design));
        }
        phase.axicon = phase::axicon_slope(angle,design);
    }
}

void pack_phase(const Surface& s, double* f, I* ints, double* terms) {
    const auto& phase = s.phase;
    ints[I_NORD] = I(phase.orders.size());
    for (I i=0; i<ints[I_NORD]; ++i) f[PH_M+i] = phase.orders[i].first;
    ints[I_BLAZE] = phase.response;
    if (phase.response)
        std::copy(phase.parameters.begin(),phase.parameters.end(),f+BL_TAN);
    f[PH_AXICON] = phase.axicon;
    f[PH_WL0] = s.design_nm*1e-6;
    if (phase.gx || phase.gy) {
        ints[I_NPHASE] = 2;
        terms[1] = phase.gy;
        terms[2] = phase.gx;
    }
}
