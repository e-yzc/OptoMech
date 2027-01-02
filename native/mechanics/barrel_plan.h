#pragma once
#include "tolerancing/tolerance.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>

namespace optomech::barrel_design {
using std::string;
using Numbers=std::vector<double>;
inline void require(bool ok,const string& message) {
    if (!ok) throw std::invalid_argument("thermal design: "+message);
}
inline std::ostringstream stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::setprecision(17)<<std::boolalpha;
    return out;
}
inline Value number(double v) {
    auto out=stream();
    out<<v;
    Value result;
    result.kind=Value::Scalar;
    result.plain=true;
    result.scalar=out.str();
    return result;
}
struct Knob {
    string of,after,key;
    size_t lens=0;
    double lo=0,hi=0,initial=0;
    std::vector<string> choices;
    std::map<string,double> costs;
    string label() const { return of+(after.empty() ? "" : "["+after+"]")+"."+key; }
    template<class T> T& part(T& b) const {
        if (of=="barrel") return b;
        if (of=="spacer") return b.fields.at("spacers").fields.at(after);
        return b.fields.at(of);
    }
};
// All prices are user inputs per attempted assembly in a single cost unit.
// Scale the four losses before weighting to keep units out of the ranking.
struct Manufacturing {
    size_t samples,validation,batch=0;
    double half_width=0;
    std::uint64_t seed;
    bool compensate;
    double fixed,cost_scale,rms_scale,radial_target,axial_target;
    double yield_weight,thermal_weight,margin_weight,cost_weight;
    string unit;
    explicit Manufacturing(const Value& v) {
        v.keys({"samples","validation_samples","seed","compensate","weights","fixed_cost","cost_unit",
                "cost_scale","rms_scale_mm","radial_target_mm","axial_target_mm","processes","adaptive"});
        auto integer=[&](const string& key,double lo,double hi) {
            double x=v.get(key).number();
            require(x>=lo && x<=hi && x==std::floor(x),"invalid "+key);
            return size_t(x);
        };
        samples=integer("samples",1,100000);
        validation=integer("validation_samples",1,100000);
        if (v.has("adaptive")) {
            const auto& a=v.get("adaptive");
            a.keys({"batch","validation_half_width"});
            double n=a.get("batch").number();
            require(n>=1 && n<=std::min(samples,validation) && n==std::floor(n),
                    "adaptive batch must be an integer within both budgets");
            batch=size_t(n);
            half_width=a.get("validation_half_width").number();
            require(half_width>0 && half_width<.5,"validation_half_width must be between 0 and 0.5");
        }
        seed=integer("seed",0,4294967295.);
        compensate=v.has("compensate") && v.get("compensate").boolean();
        fixed=v.num("fixed_cost",0);
        unit=v.get("cost_unit").text();
        require(fixed>=0 && fixed<=1e15,"invalid fixed_cost");
        cost_scale=v.get("cost_scale").number(true);
        rms_scale=v.get("rms_scale_mm").number();
        require(rms_scale>0,"rms_scale_mm must be positive");
        radial_target=v.get("radial_target_mm").number(true);
        axial_target=v.get("axial_target_mm").number(true);
        const auto& w=v.get("weights");
        w.keys({"yield","thermal","margins","cost"});
        yield_weight=w.get("yield").number();
        thermal_weight=w.get("thermal").number();
        margin_weight=w.get("margins").number();
        cost_weight=w.get("cost").number();
        require(std::min({yield_weight,thermal_weight,margin_weight,cost_weight})>=0 &&
                total()>0 && std::isfinite(total()),"weights must be nonnegative with a positive sum");
    }
    double total() const { return yield_weight+thermal_weight+margin_weight+cost_weight; }
};
// Invert the uniform beta mixture likelihood ratio against Bernoulli(q).
// Under q its expectation is at most one even at a bounded stopping time.
// Keep the outer bisection endpoints, including exact all-pass/fail edges.
inline std::pair<double,double> yield_interval(size_t passed,size_t n) {
    const double k=passed,f=n-passed;
    const double cutoff=std::lgamma(k+1)+std::lgamma(f+1)-std::lgamma(n+2.)-std::log(20.);
    auto endpoint=[&](double outer) {
        double inner=k/n;
        for (int i=0;i<55;++i) {
            double q=(outer+inner)/2;
            if (q==inner || q==outer) break;
            if (k*std::log(q)+f*std::log1p(-q)<cutoff) outer=q;
            else inner=q;
        }
        return outer;
    };
    return {endpoint(0),endpoint(1)};
}

struct ProductionScore {
    double cost=0,margin=0,thermal=0,scrap=0,expense=0;
    size_t passed=0,invalid=0;
    double score(const Manufacturing& m,double rms,double radial,double axial) {
        thermal=rms/m.rms_scale;
        margin=.5*(std::max(0.,1-radial/m.radial_target)+std::max(0.,1-axial/m.axial_target));
        scrap=1-double(passed)/m.samples;
        expense=cost/m.cost_scale;
        double merit=(m.yield_weight*scrap+m.thermal_weight*thermal+
                      m.margin_weight*margin+m.cost_weight*expense)/m.total();
        require(std::isfinite(merit),"nonfinite manufacturing merit");
        return merit;
    }
};


struct BarrelPlan {
    std::optional<Manufacturing> production;
    std::vector<Knob> dimensions,materials;
    double radial,axial;
    size_t combinations=1;
    explicit BarrelPlan(const Value& root,const Prescription& p) {
        const auto& plan=root.get("optimize").get("thermal");
        plan.keys({"variables","min_radial_clearance_mm","min_axial_clearance_mm","manufacturing"});
        bool processes=false;
        if (plan.has("manufacturing")) {
            const auto& cfg=plan.get("manufacturing");
            production.emplace(cfg);
            processes=cfg.has("processes") && !cfg.get("processes").list().empty();
        }
        radial=plan.num("min_radial_clearance_mm",0);
        axial=plan.num("min_axial_clearance_mm",0);
        require(radial>=0 && axial>=0,"clearance limits must be nonnegative");
        auto index=[&](const string& name) {
            for (size_t i=0;i<p.lenses.size();++i) if (p.lenses[i].name==name) return i;
            throw std::invalid_argument("thermal design: unknown lens "+name);
        };
        std::set<size_t> gap;
        for (const auto& [name,key,lo,hi]:p.variables) {
            auto i=index(name);
            auto l=p.lenses[i];
            dimensions.push_back({name,"",key,i,lo,hi,l.variable(key),{}});
            if (key=="gap_after") gap.insert(i);
        }
        const auto& b=root.get("barrel");
        std::set<string> used;
        for (const auto& row:plan.get("variables").list()) {
            row.keys({"of","after","vary","bounds","choices","costs"});
            require(!row.has("costs") || (production && row.str("vary")=="material"),
                    "costs require a manufacturing objective and a material variable");
            Knob k{row.get("of").text(),row.str("after"),row.get("vary").text()};
            require(used.insert(k.label()).second,"duplicate "+k.label());
            require(row.has("after")==(k.of=="spacer"),"only spacers require after");
            if (k.of=="spacer") {
                k.lens=index(k.after);
                require(k.lens+1<p.lenses.size(),"no spacer after "+k.after);
            } else require(k.of=="barrel" || k.of=="retainer" || k.of=="detector","unknown part "+k.of);
            const auto& target=k.part(b);
            if (k.key=="material") {
                require(!row.has("bounds"),"materials require choices only");
                auto current=target.str("material");
                k.choices.push_back(current);
                std::set<string> unique;
                for (const auto& item:row.get("choices").list()) {
                    auto name=item.text();
                    require(unique.insert(name).second,"duplicate material "+name);
                    if (name!=current) k.choices.push_back(name);
                }
                require(unique.count(current) && unique.size()>=2,"include the installed material and an alternative");
                require(unique.size()<=256/combinations,"at most 256 material combinations");
                if (production) {
                    const auto& prices=row.get("costs");
                    require(prices.is_map() && prices.fields.size()==unique.size(),"price every choice for "+k.label());
                    for (const auto& name:unique) {
                        double price=prices.get(name).number();
                        require(price>=0 && price<=1e15,"invalid cost for "+name);
                        k.costs.emplace(name,price);
                    }
                }
                combinations*=unique.size();
                materials.push_back(k);
                continue;
            }
            require(!row.has("choices"),"dimensions require bounds only");
            if ((k.of=="spacer" && k.key=="length_mm") || (k.of=="detector" && k.key=="flange_mm")) {
                if (k.of=="detector") k.lens=p.lenses.size()-1;
                require(gap.insert(k.lens).second,"gap_after and "+k.label()+" control the same gap");
                k.initial=k.of=="detector" ? p.barrel->flange : p.barrel->lengths[k.lens];
            } else {
                require(target.has(k.key) && target.get(k.key).is_scalar(),"unknown dimension "+k.label());
                k.initial=target.get(k.key).number();
            }
            const auto& bounds=row.get("bounds").list();
            require(bounds.size()==2,"expected two bounds for "+k.label());
            k.lo=bounds[0].number();
            k.hi=bounds[1].number();
            bool zero=k.key=="clearance_mm" || k.key=="flange_to_sensor_mm";
            require((zero ? k.lo>=0 : k.lo>0) && k.lo<k.hi && k.hi<=1e9 &&
                    k.lo<=k.initial+1e-12 && k.initial<=k.hi+1e-12,"invalid bounds for "+k.label());
            k.initial=std::clamp(k.initial,k.lo,k.hi);
            dimensions.push_back(k);
        }
        require(!dimensions.empty() || !materials.empty() || processes,"no variables");
    }
};
struct Score {
    bool valid=false;
    double deficit=0,loss=0,worst=0,merit=0;
    ProductionScore production;
    double radial=1e100,axial=1e100;
    string limiting;
    size_t channel=0;
    Numbers cases;
    bool feasible() const { return valid && deficit==0 && loss==0; }
    bool better(const Score& other) const {
        // While restoring fit, both points use the same geometric tie-breaker.
        // The initial merit can be available even when a clearance floor fails.
        auto rank=[](const Score& s) {
            return std::make_tuple(s.deficit,s.loss,s.feasible() ? s.merit : s.worst,s.worst);
        };
        return valid && (!other.valid || rank(*this)<rank(other));
    }
};
} // namespace optomech::barrel_design
