// Surface properties and spectral response in the native scene reader.
#pragma once

struct Medium {
    string name;
    double constant = 1;

    Medium() = default;
    explicit Medium(const Value& v) {
        if (v.plain && v.scalar.find_first_not_of("0123456789.+-eE") == string::npos)
            constant = positive(v);
        else
            name = v.text();
    }
    double index(Records& records, double nm) const {
        return name.empty() ? constant : records.index(name, nm);
    }
};

// The kernel expects optical faces in scene order followed by all lens rims.
struct Diffraction {
    std::vector<std::pair<double, double>> orders; // order, efficiency
    double gx = 0, gy = 0, axicon = 0;
    I response = 0;
    std::array<double,3> parameters{}; // blaze tangent and peaks, or Bragg length, efficiency and index
};

double fraction(double x) {
    require(x >= 0 && x <= 1, "power fraction must lie between 0 and 1");
    return x;
}

#include "scene/coating_scene.h"

struct Surface {
    Coating response;
    string name;
    I kind;
    Vec origin;
    Frame frame;
    double radius, stop;
    double curvature = 0, half_width = 0, half_height = 0;
    double reflectance = 1, transmittance = 0, edge_start = 0, edge_end = 0;
    double coating = BARE, lo_nm = 0, hi_nm = Infinity;
    std::array<double, 4> shares{};
    double axis = 0, pol_x = 0, design_nm = 0;
    double refl_p = 0, trans_p = 0, sp_phase = 0;
    bool sp = false;
    Medium before, after;
    double aperture_cos = 1;
    glass::Point edge_slope{};
    Profile profile;
    I shape = -1;
    std::vector<std::array<double,2>> polygon;
    bool cylinder = false;
    double focal = 0, filter_radius = 0;
    std::int8_t monitor_direction = 0;
    Diffraction phase;

    Surface(const Element& e, I type, double opening, double bezel)
        : name(e.name), kind(type), origin(e.position), frame(frame_from_axis(e.axis)),
          radius(opening), stop(bezel) {}
};

double curvature(const Value& r) {
    if (r.is_null()) return 0;
    string s = r.scalar;
    for (char& c : s) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    if (!s.empty() && (s.front() == '-' || s.front() == '+')) s.erase(0, 1);
    if (s == ".inf" || s == "inf" || s == "infinity") return 0;
    const double radius = dimension(r.number());
    if (radius == 0) return 0;
    require(std::abs(radius) >= 1e-9, "invalid surface radius");
    return 1 / radius;
}

double ratio(const Value& spec, const string& key, double fallback = Infinity) {
    if (!spec.has(key)) return fallback;
    const auto& v = spec.get(key);
    if (v.scalar == ".inf" || v.scalar == "inf" || v.scalar == "infinity") return Infinity;
    double x = positive(v);
    require(x > 1, "extinction ratio must exceed one");
    return x;
}

void transmission(Surface& s, const Value& params, bool catalog) {
    if (s.kind == KIND_POLARIZER || s.kind == KIND_FARADAY || s.kind == KIND_WAVEPLATE) {
        s.reflectance = 0;
        s.transmittance = fraction(params.num("transmittance", 1));
        require(s.transmittance > 0, "transmittance must be positive");
        const auto key = s.kind == KIND_POLARIZER ? "transmission_axis_deg" :
                         s.kind == KIND_FARADAY ? "rotation_deg" : "fast_axis_deg";
        s.axis = dimension(params.get(key).number()) * (pi / 180);
        if (s.kind == KIND_POLARIZER) s.pol_x = 1 / ratio(params, "extinction_ratio");
        if (s.kind == KIND_WAVEPLATE) {
            auto& ret = params.get("retardance");
            const double waves = ret.scalar == "half" ? .5 : ret.scalar == "quarter" ? .25 : positive(ret);
            double order = dimension(params.num("order", 0));
            require(order >= 0 && std::floor(order) == order && (!params.has("order") ||
                    params.get("order").scalar.find_first_of(".eE") == string::npos), "invalid waveplate order");
            s.pol_x = order + waves;
            if (params.has("design_wavelength_nm") || catalog)
                s.design_nm = positive(params.get("design_wavelength_nm"));
        }
        return;
    }
    if (s.kind == KIND_PBS) {
        require(!params.has("reflectance") && !params.has("transmittance") && !params.has("sp_phase_deg"),
                "a polarizing splitter requires extinction ratios instead of optical fractions");
        s.shares = pbs_shares(ratio(params, "extinction_ratio", 1000), ratio(params, "reflected_extinction_ratio"));
        s.reflectance = (s.shares[2] + s.shares[3])/2;
        s.transmittance = (s.shares[0] + s.shares[1])/2;
        return;
    }
    require(!params.has("extinction_ratio") && !params.has("reflected_extinction_ratio"),
            "extinction ratios require a polarizing beamsplitter");
    bool separate = false;
    auto amount = [&](const string& key, int j, double fallback) {
        if (!params.has(key)) return fallback;
        const auto& spec = params.get(key);
        const bool sp = spec.has("s") || spec.has("p");
        if (sp) {
            spec.keys({"s","p"});
            separate = true;
        }
        const auto& v = sp ? spec.get(j < 2 ? "s" : "p") : spec;
        if (!v.is_map()) return fraction(v.number());
        s.response.curves[j] = spectrum_curve(v, s.kind == KIND_FILTER ? 0 : 45);
        return s.response.curves[j].samples.second.front();
    };
    auto split = [&](int j, double& r, double& t) {
        r = amount("reflectance", j, s.kind == KIND_FILTER ? 0 : s.kind == KIND_SPLIT ? .5 : 1.);
        t = amount("transmittance", j+1, 1-r);
        auto& rc = s.response.curves[j];
        auto& tc = s.response.curves[j+1];
        if (s.kind == KIND_SPLIT && !params.has("transmittance")) {
            tc = rc;
            for (auto& y : tc.samples.second) y = 1-y;
        }
        if (!rc.samples.first.empty() && !tc.samples.first.empty())
            require(rc.index == tc.index && rc.aoi == tc.aoi, "inconsistent angular response");
        // The sum of two linear curves is bounded by its values at their knots.
        require(r+t <= 1+1e-9, "reflectance + transmittance exceeds one");
        for (const auto* curve : {&rc, &tc})
            for (double nm : curve->samples.first)
                require(rc.at(nm,r,false) + tc.at(nm,t,false) <= 1+1e-9,
                        "reflectance + transmittance exceeds one");
    };
    split(0, s.reflectance, s.transmittance);
    if (separate) split(2, s.refl_p, s.trans_p);
    else {
        s.refl_p = s.reflectance;
        s.trans_p = s.transmittance;
    }
    s.sp_phase = dimension(params.num("sp_phase_deg", 0));
    // A nonzero p phase changes the splitter passivity bound. Only the
    // full scene validator currently checks this at both polarizations.
    require(s.kind != KIND_SPLIT || !s.sp_phase, "unsupported splitter sp_phase_deg");
    s.sp = separate || s.sp_phase != 0;
    if (s.sp && !separate) {
        s.response.curves[2] = s.response.curves[0];
        s.response.curves[3] = s.response.curves[1];
    }
}

#include "scene/substrate_scene.h"
#include "scene/diffraction_scene.h"
