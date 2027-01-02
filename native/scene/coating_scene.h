// Scene adapter for the packed coating tables read by physics::spectral.
struct Curve {
    Samples samples;
    double index = 0, aoi = 0;
    bool table = false;
    std::size_t width() const { return index ? samples.first.size() : 0; }

    double at(double nm, double fallback, bool check = true) const {
        const auto& x = samples.first;
        const auto& y = samples.second;
        if (x.empty()) return fallback;
        if (check && table)
            require(nm >= x.front() && nm <= x.back(), "source outside coating table");
        if (nm <= x.front()) return y.front();
        if (nm >= x.back()) return y.back();
        auto hi = std::upper_bound(x.begin(), x.end(), nm) - x.begin();
        auto lo = hi-1;
        return y[lo] + (y[hi]-y[lo]) * ((nm-x[lo])/(x[hi]-x[lo]));
    }
};

Curve spectrum_curve(const Value& spec, double aoi) {
    Curve curve;
    curve.index = spec.has("n_eff") && spec.get("n_eff").is_null() ? 0 : spec.num("n_eff", 2);
    curve.aoi = spec.num("aoi_deg", aoi);
    require((curve.index >= 1 || (spec.has("n_eff") && spec.get("n_eff").is_null())) &&
            curve.aoi >= 0 && curve.aoi < 90, "invalid coating index or angle");
    if (spec.has("wavelengths_nm")) {
        spec.keys({"wavelengths_nm","values","aoi_deg","n_eff"});
        curve.table = true;
        auto& x = curve.samples.first;
        auto& y = curve.samples.second;
        for (const auto& node : spec.get("wavelengths_nm").list()) {
            const double nm = positive(node);
            require(x.empty() || x.back() < nm, "wavelengths must increase");
            x.push_back(nm);
        }
        for (const auto& v : spec.get("values").list()) y.push_back(fraction(v.number()));
        require(x.size() >= 2 && x.size() == y.size(), "invalid coating table");
    } else {
        double lo, hi = 0, a, b;
        if (spec.has("edge_nm")) {
            spec.keys({"edge_nm","below","above","width_nm","aoi_deg","n_eff"});
            lo = positive(spec.get("edge_nm"));
            a = fraction(spec.get("below").number());
            b = fraction(spec.get("above").number());
        } else {
            spec.keys({"band_nm","inside","outside","width_nm","aoi_deg","n_eff"});
            const auto& band = spec.get("band_nm").list();
            require(band.size() == 2, "expected band limits");
            lo = positive(band[0]);
            hi = positive(band[1]);
            a = fraction(spec.get("inside").number());
            b = fraction(spec.get("outside").number());
        }
        const double width = spec.num("width_nm",0);
        require(width >= 0 && width < 2*lo && (!hi || (hi > lo && width <= hi-lo)), "invalid coating band or width");
        curve.samples = coating_samples(lo,hi,a,b,width);
    }
    return curve;
}

struct Coating {
    std::array<Curve,4> curves;
    std::size_t width() const {
        std::size_t width = 0;
        for (const auto& c : curves) width = std::max(width,c.width());
        return width;
    }
    void pack(om::transport::Packed& p, I offset, double* f, I* ints) const {
        ints[I_SPEC_OFFSET] = offset;
        for (int j = 0; j < 4; ++j) {
            const auto& c = curves[j];
            if (!c.width()) continue;
            const auto shift = coating_shift(c.index,c.aoi);
            std::copy_n(shift.begin(),2,f+(j < 2 ? SPEC+2*j : SPEC_P+2*(j-2)));
            ints[j < 2 ? I_NSPEC+j : I_NSPEC_P+j-2] = I(c.width());
            auto* row = p.ss.data() + 2*j*p.n_spectrum + offset;
            for (std::size_t i=0; i<c.width(); ++i) {
                row[i] = c.samples.first[i]*1e-6;
                row[p.n_spectrum+i] = c.samples.second[i];
            }
        }
    }
};
