#include "thermal/thermal.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace optomech::thermal {
namespace {
// NIST Cryogenic Material Properties. Integrated strain in units of 1e-5,
// relative to 293 K. See docs/reference/thermal.md for data sheets and fit errors.
struct Fit {
    const char* name;
    double a,b,c,d,e,low,plateau;
    double length(double t) const {
        return 1+1e-5*(t<low ? plateau : a+t*(b+t*(c+t*(d+t*e))));
    }
};
constexpr Fit fits[]={
    {"aluminum_6061_t6",-412.77,-.30389,.0087696,-9.9821e-6,0,18,-415.45},
    {"stainless_304",-295.54,-.39811,.0092683,-2.0261e-5,1.7127e-8,23,-300.04},
    // NIST publishes identical integrated-strain fits for 5083 and
    // 6061-T6 aluminum, and likewise for 316 and 304 stainless.
    {"aluminum_5083",-412.77,-.30389,.0087696,-9.9821e-6,0,18,-415.45},
    {"stainless_316",-295.54,-.39811,.0092683,-2.0261e-5,1.7127e-8,23,-300.04},
    {"titanium_grade_5",-171.1,-.214,.004807,-7.111e-6,0,24,-173.61},
    {"inconel_718",-236.8,-.212,.005497,-6.882e-6,0,20,-238.87},
    {"beryllium_copper",-311.50,-.44498,.010133,-2.4718e-5,2.6277e-8,24,-316.68},
    {"invar_36",-52.65,.1009,.0008395,-1.973e-6,8.794e-11,80,-40}
};

// NBS Monograph 29, Table 2.1, titanium column. Positive entries
// represent contraction from 293 K. Interpolate length, not local CTE.
double titanium_length(double t) {
    struct Node { double kelvin, contraction; };
    static constexpr Node table[]={
        {4,151},{20,151},{30,151},{40,150},{50,149},{60,148},
        {70,145},{80,142},{90,139},{100,134},{120,125},{140,113},
        {160,101},{180,87.4},{200,73.2},{220,58.3},{240,42.9},
        {260,27},{273,16.5},{280,10.8},{293,0},{300,-5.9}
    };
    const auto* hi=std::lower_bound(std::begin(table)+1,std::end(table),t,
        [](const Node& n,double temperature){return n.kelvin<temperature;});
    const auto& lo=*(hi-1);
    double fraction=(t-lo.kelvin)/(hi->kelvin-lo.kelvin);
    return 1-1e-5*(lo.contraction+fraction*(hi->contraction-lo.contraction));
}
}

const char* Model::expansion_name() const {
    if (expansion==Expansion::nist) return "NIST integrated strain";
    if (expansion==Expansion::cp_titanium) return "Pure titanium proxy, linear interpolation of tabulated strain";
    return name=="fixed" ? "fixed" : "constant CTE";
}

Model material(const std::string& name,const Value& custom,bool optical) {
    if (name=="fixed") return {name,"Explicit invariant assumption",0,1e6};
    if (custom.has(name)) {
        const auto& v=custom.get(name);
        v.keys({"source","range_k","cte_ppm_per_k","dn_dt_per_k"});
        const auto& range=v.get("range_k").list();
        if (range.size()!=2 || range[0].number(true)>=range[1].number(true))
            throw std::invalid_argument("thermal: invalid range_k for "+name);
        return {name,v.get("source").text(),range[0].number(),range[1].number(),
                v.get("cte_ppm_per_k").number()*1e-6,optical ? v.get("dn_dt_per_k").number() : 0};
    }
    if (name=="N-BK7") return {name,"SCHOTT N-BK7 2014, TIE-19",243.15,343.15,7.1e-6,0,true};
    if (!optical && name=="titanium_grade_2")
        return {name,"NBS Monograph 29, Table 2.1, ungraded titanium",4,300,0,0,false,Expansion::cp_titanium};
    if (!optical) for (const auto& fit:fits) if (name==fit.name)
        return {name,"NIST Cryogenic Material Properties",4,300,0,0,false,Expansion::nist};
    throw std::invalid_argument("thermal: no "+std::string(optical ? "optical" : "expansion")+" model for "+name);
}

double Model::scale(double ref,double t) const {
    if (std::min(ref,t)<low || std::max(ref,t)>high)
        throw std::invalid_argument("thermal: "+name+" outside valid range "+
            std::to_string(low)+" to "+std::to_string(high)+" K");
    if (expansion==Expansion::cp_titanium) return titanium_length(t)/titanium_length(ref);
    if (expansion==Expansion::nist) {
        for (const auto& f:fits) if (name==f.name) return f.length(t)/f.length(ref);
        throw std::logic_error("missing NIST expansion curve for "+name);
    }
    double s=1+cte*(t-ref);
    if (!(s>0 && std::isfinite(s))) throw std::invalid_argument("thermal: invalid scale for "+name);
    return s;
}

double Model::shift(double ref,double t,double nm,double n) const {
    if (!schott) return dn*(t-ref);
    if (nm<365 || nm>2000 || ref!=293.15)
        throw std::invalid_argument("thermal: N-BK7 requires 293.15 K reference and 365 to 2000 nm");
    // Convert the catalog relative index to absolute at 20 C, apply
    // TIE-19, then return to dry normal air at the operating temperature.
    double w2=nm*nm*1e-6;
    auto air=[&](double k) {
        return 1+1e-8*(6432.8+2949810/(146-1/w2)+25540/(41-1/w2))/(1+.0034785*(k-288.15));
    };
    if (t==ref) return 0;
    double a=n*air(ref), d=t-ref;
    double change=(a*a-1)/(2*a)*d*(1.86e-6+d*(1.31e-8-1.37e-11*d)
                                      +(4.34e-7+6.27e-10*d)/(w2-.17*.17));
    return (a+change)/air(t)-n;
}

void expand(Profile& profile,double scale) {
    // A4, A6, ... have dimensions length^-3, length^-5, ...
    double factor=1/(scale*scale*scale);
    for (auto& a:profile.terms) {
        a*=factor;
        factor/=scale*scale;
    }
}
} // namespace optomech::thermal
