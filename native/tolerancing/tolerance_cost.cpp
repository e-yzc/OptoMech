#include "tolerancing/tolerance.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace optomech::tolerance {
namespace {
void check(bool ok, const std::string& message) {
    if (!ok) throw std::invalid_argument("tolerancing allocation: "+message);
}
}

void Study::Plan::configure_cost(const Value& cfg) {
    cfg.keys({"variables","samples","validation_samples","max_evaluations","objective",
              "target_yield","criterion","cost_budget","fixed_cost","cost_unit"});
    objective=cfg.str("objective","minimize_cost");
    check(objective=="minimize_cost" || objective=="maximize_yield" ||
          objective=="minimize_cost_per_good","unknown objective");
    const auto criterion=cfg.str("criterion","empirical");
    check(criterion=="empirical" || criterion=="wilson_lower","invalid yield criterion");
    conservative=criterion=="wilson_lower";
    if (cfg.has("target_yield")) {
        target=cfg.get("target_yield").number(true);
        check(target<=1,"invalid target_yield");
    }
    if (cfg.has("cost_budget")) cost_budget=cfg.get("cost_budget").number(true);
    check(objective!="minimize_cost" || target>0,"minimize_cost requires target_yield");
    check(objective!="maximize_yield" || cost_budget,"maximize_yield requires cost_budget");
    check(!cfg.has("criterion") || target>0,"criterion requires target_yield");

    // Never add relative proxy weights to quoted prices.
    const auto& rows=cfg.get("variables").list();
    priced=!rows.empty() && (rows.front().has("grades") || rows.front().has("cost"));
    for (const auto& row : rows)
        check(priced==(row.has("grades") || row.has("cost")),"supply prices for all variables or none");
    check(priced || (!cfg.has("cost_unit") && !cfg.has("fixed_cost")),
          "cost_unit and fixed_cost require explicit prices");
    unit=cfg.str("cost_unit",priced ? "units" : "relative");
    fixed=cfg.num("fixed_cost",0);
    check(!unit.empty() && fixed>=0 && fixed<=1e15,"invalid cost unit or fixed cost");
}

Study::Variable Study::price_variable(const Value& row, std::size_t i) const {
    Variable v;
    v.row=i;
    const auto& e=errors[i];
    if (row.has("grades")) {
        row.keys({"error","grades"});
        const auto& grades=row.get("grades").list();
        check(grades.size()>=2 && grades.size()<=10000,"expected 2 to 10000 grades");
        for (const auto& g : grades) {
            g.keys({"scale","cost"});
            double width=g.get("scale").number(true), price=g.get("cost").number(true);
            check(width>=1e-15 && width<=1e6 && price<=1e15,"grade out of range");
            check(v.scales.empty() || (width>v.scales.back() && price<=v.prices.back()),
                  "grades need increasing scales and nonincreasing costs");
            v.scales.push_back(width);
            v.prices.push_back(price);
        }
        check(std::binary_search(v.scales.begin(),v.scales.end(),e.scale),
              "grades must include initial scale of "+e.name);
        return v;
    }
    v.lo=row.get("min").number(true);
    v.hi=row.get("max").number(true);
    check(v.lo>=1e-15 && v.lo<v.hi && v.hi<=1e6 && v.lo<=e.scale && e.scale<=v.hi,
          "bounds must contain initial value of "+e.name);
    if (row.has("cost")) {
        row.keys({"error","min","max","cost"});
        const auto& curve=row.get("cost");
        curve.keys({"reference_scale","reference_cost","exponent"});
        v.reference=curve.get("reference_scale").number(true);
        v.price=curve.get("reference_cost").number(true);
        v.exponent=curve.num("exponent",1);
        check(v.reference>=1e-15 && v.reference<=1e6 && v.price<=1e15 &&
              v.exponent>0 && v.exponent<=10 && v.cost(1,e.scale)>0,"invalid cost curve");
    } else {
        row.keys({"error","min","max","weight"});
        v.price=row.num("weight",1);
        v.reference=e.scale;
        check(v.price>0 && v.price<=1e6,"invalid allocation weight");
    }
    return v;
}

// A grade coordinate is an index, so large gaps between quoted widths
// cannot hide an intermediate process choice from a normalized poll.
double Study::Variable::coordinate(double initial) const {
    if (scales.empty()) return (initial-lo)/(hi-lo);
    auto k=std::lower_bound(scales.begin(),scales.end(),initial)-scales.begin();
    return double(k)/(scales.size()-1);
}

double Study::Variable::scale(double x,double initial) const {
    if (!scales.empty()) return scales[std::lround(x*(scales.size()-1))];
    if (x==coordinate(initial)) return initial;
    return x==1 ? hi : lo+x*(hi-lo);
}

double Study::Variable::cost(double x,double initial) const {
    if (!prices.empty()) return prices[std::lround(x*(prices.size()-1))];
    double width=scale(x,initial);
    if (exponent==1) return price*reference/width;
    return price*std::pow(reference/width,exponent);
}

// Only announce enumeration when every combination fits the trace budget.
std::size_t Study::Plan::combinations() const {
    std::size_t n=1;
    for (const auto& v : variables) {
        if (v.scales.empty() || n>budget/v.scales.size()) return 0;
        n*=v.scales.size();
    }
    return n;
}
}
