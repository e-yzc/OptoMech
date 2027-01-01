#include "tolerance.h"
#include "geometric.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <set>
#include <sstream>

namespace optomech {
namespace {
using std::string;
using Numbers=std::vector<double>;
void require(bool ok,const string& message) {
    if (!ok) throw std::invalid_argument("thermal design: "+message);
}
std::ostringstream stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::setprecision(17)<<std::boolalpha;
    return out;
}
Value number(double v) {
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
    string label() const { return of+(after.empty() ? "" : "["+after+"]")+"."+key; }
    template<class T> T& part(T& b) const {
        if (of=="barrel") return b;
        if (of=="spacer") return b.fields.at("spacers").fields.at(after);
        return b.fields.at(of);
    }
};
struct BarrelPlan {
    std::vector<Knob> dimensions,materials;
    double radial,axial;
    size_t combinations=1;
    explicit BarrelPlan(const Value& root,const Prescription& p) {
        const auto& plan=root.get("optimize").get("thermal");
        plan.keys({"variables","min_radial_clearance_mm","min_axial_clearance_mm"});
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
            row.keys({"of","after","vary","bounds","choices"});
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
        require(!dimensions.empty() || !materials.empty(),"no variables");
    }
};
struct Score {
    bool valid=false;
    double deficit=0,loss=0,worst=0;
    double radial=1e100,axial=1e100;
    string limiting;
    size_t channel=0;
    Numbers cases;
    bool feasible() const { return valid && deficit==0 && loss==0; }
    bool better(const Score& other) const {
        return valid && (!other.valid || std::tie(deficit,loss,worst)<std::tie(other.deficit,other.loss,other.worst));
    }
};
}

void validate_barrel_design(const Value& root,const Prescription& p) {
    (void)BarrelPlan(root,p);
}

std::string tolerance::Study::design_barrel(Prescription& p,Records& records,size_t count,
                                           const std::vector<std::array<double,2>>& angles) {
    require(count>=2 && count<=1000000,"RMS search needs 2 to 1000000 rays per wavelength");
    const auto original=parse_yaml(p.json());
    require(original.has("thermal"),"a thermal block is required");
    const BarrelPlan plan(original,p);
    // The design merit uses all channels. Validate the actual study as well,
    // including any limits and compensators that will survive export.
    auto validate=[&](const Value& data) {
        bool errors=data.has("tolerancing") && data.get("tolerancing").has("errors");
        return Study(data,records,!errors);
    };
    auto sampled=validate(original).fields;
    if (!angles.empty() && !(original.has("tolerancing") && original.get("tolerancing").has("fields_deg")))
        sampled.clear();
    for (auto xy:angles)
        if (std::find(sampled.begin(),sampled.end(),xy)==sampled.end()) sampled.push_back(xy);
    const auto initial=p;
    Numbers start;
    for (const auto& k:plan.dimensions) start.push_back(k.initial);
    Score best,baseline;
    Numbers selected;
    size_t evaluations=0,iterations=0;
    bool converged=false;
    auto table=stream(),chosen=stream();
    for (size_t combo=0;combo<plan.combinations;++combo) {
        auto root=original;
        auto labels=stream();
        labels<<'{';
        size_t code=combo;
        auto& barrel=root.fields.at("barrel");
        for (const auto& k:plan.materials) {
            auto name=k.choices[code%k.choices.size()];
            code/=k.choices.size();
            auto& v=k.part(barrel).fields.at("material");
            v.scalar=name;
            v.plain=false;
            if (&k!=&plan.materials.front()) labels<<',';
            labels<<quote(k.label())<<':'<<quote(name);
        }
        labels<<'}';
        // Reuse dispersion, pupil, field and temperature tables within a
        // material combination. Dimensions never change the glass identity.
        auto input=root;
        auto& spec=input.fields["tolerancing"];
        if (spec.is_null()) spec.kind=Value::Mapping;
        spec.fields["rays_per_wavelength"]=number(double(count));
        if (!angles.empty()) {
            auto& rows=spec.fields["fields_deg"];
            rows=Value{};
            rows.kind=Value::Sequence;
            for (auto xy:sampled) {
                Value pair;
                pair.kind=Value::Sequence;
                pair.items={number(xy[0]),number(xy[1])};
                rows.items.push_back(pair);
            }
        }
        Study study(std::move(input),records,true);
        auto candidate=[&](const Numbers& x) {
            Prescription trial=initial;
            Numbers lengths(trial.lenses.size()-1);
            double flange=0;
            for (size_t i=0;i<x.size();++i) {
                const auto& k=plan.dimensions[i];
                if (i<trial.variables.size()) trial.lenses[k.lens].variable(k.key)=x[i];
                else if (k.key=="length_mm") lengths[k.lens]=x[i];
                else if (k.key=="flange_mm") flange=x[i];
                else k.part(barrel).fields.at(k.key)=number(x[i]);
            }
            trial.barrel=Barrel::parse(root,trial.lenses,false);
            auto& b=*trial.barrel;
            b.set_dimensions(trial.lenses,lengths,flange);
            trial.check_clearance();
            b.size_for(trial.lenses);
            b.apply(trial.lenses,{},{},0,0);
            for (size_t i=0;i<trial.lenses.size();++i) trial.lenses[i].gap=b.gaps[i];
            return trial;
        };
        auto evaluate=[&](const Numbers& x) {
            ++evaluations;
            try { study.ordered=candidate(x); }
            catch (const std::invalid_argument&) { return Score{}; }
            Score s;
            auto test=[&](const Condition* condition) {
                BarrelFit fit;
                auto readings=study.trace_ordered({},{},condition,&fit);
                if (readings.front().invalid) return false;
                s.radial=std::min(s.radial,fit.radial);
                s.axial=std::min(s.axial,fit.axial);
                double peak=0;
                for (size_t i=0;i<readings.size();++i) {
                    const auto& v=readings[i];
                    if (!std::isfinite(v.rms) || v.throughput<=0) return false;
                    s.loss=std::max(s.loss,1-v.coverage);
                    if (!condition) continue;
                    peak=std::max(peak,v.rms);
                    if (v.rms>s.worst || s.limiting.empty()) {
                        s.worst=v.rms;
                        s.limiting=condition->name;
                        s.channel=i;
                    }
                }
                if (condition) s.cases.push_back(peak);
                return true;
            };
            if (!test(nullptr)) return Score{};
            for (const auto& c:study.conditions) if (!test(&c)) return Score{};
            s.deficit=std::max(0.,plan.radial-s.radial-1e-12)+std::max(0.,plan.axial-s.axial-1e-12);
            s.valid=true;
            return s;
        };

        // Deterministic bounded coordinate search. Poll both signs from the
        // same point and retain a passing incumbent on a tie.
        Numbers x=start;
        Score score=evaluate(x);
        if (!combo) baseline=score;
        // More than one clearance may fail simultaneously. A single-axis
        // move then has no valid score. Try joint seeds before polling.
        if (!score.valid && !x.empty()) {
            auto seed=start;
            for (size_t first:{initial.variables.size(),size_t(0)}) {
                for (size_t j=first;j<seed.size();++j) {
                    const auto& k=plan.dimensions[j];
                    seed[j]=(k.lo+k.hi)/2;
                }
                if (seed!=start) {
                    auto next=evaluate(seed);
                    if (next.valid) {
                        score=next;
                        x=seed;
                        break;
                    }
                }
                if (!first) break;
            }
        }
        double step=.5;
        int it=0;
        for (;!x.empty() && it<p.max_iterations && step>1e-6;++it) {
            bool improved=false;
            for (size_t j=0;j<x.size();++j) {
                const auto& k=plan.dimensions[j];
                auto origin=x[j],winner=origin;
                for (int sign:{-1,1}) {
                    x[j]=std::clamp(origin+sign*step*(k.hi-k.lo),k.lo,k.hi);
                    if (x[j]==origin) continue;
                    auto next=evaluate(x);
                    if (next.better(score)) {
                        improved=true;
                        score=next;
                        winner=x[j];
                    }
                }
                x[j]=winner;
            }
            if (!improved) step/=2;
        }
        if (combo) table<<',';
        table<<R"({"materials":)"<<labels.str()<<R"(,"feasible":)"<<score.feasible();
        if (score.feasible()) table<<R"(,"worst_rms_radius_mm":)"<<score.worst;
        table<<'}';
        if (!score.feasible() || !score.better(best)) continue;
        best=score;
        selected=x;
        p=candidate(x);
        iterations=it;
        converged=x.empty() || step<=1e-6;
        chosen.str("");
        chosen<<R"("materials":)"<<labels.str()<<R"(,"cases":[)";
        for (size_t i=0;i<score.cases.size();++i) {
            if (i) chosen<<',';
            chosen<<R"({"name":)"<<quote(study.conditions[i].name)<<R"(,"worst_rms_radius_mm":)"<<score.cases[i]<<'}';
        }
        auto field=study.fields[score.channel/study.bench.sources.size()];
        chosen<<R"(],"limiting_case":)"<<quote(score.limiting)<<R"(,"field_deg":[)"<<field[0]<<','<<field[1]
              <<R"(],"wavelength_nm":)"<<study.bench.sources[score.channel%study.bench.sources.size()].wavelength_nm;
    }
    require(best.feasible(),"no feasible design found with full pupil coverage and required clearances");
    (void)validate(parse_yaml(p.json()));
    auto out=stream();
    out<<R"({"strategy":"thermal","objective":"worst_rms_radius_mm","feasible":true,"converged":)"<<converged
       <<R"(,"iterations":)"<<iterations<<R"(,"evaluations":)"<<evaluations<<R"(,"merit":)"<<best.worst
       <<R"(,"initial_feasible":)"<<baseline.feasible();
    if (baseline.valid && baseline.loss==0) out<<R"(,"initial_merit":)"<<baseline.worst;
    out<<R"(,"rays_per_wavelength":)"<<count<<R"(,"fields_deg":[)";
    for (size_t i=0;i<sampled.size();++i)
        out<<(i ? "," : "")<<'['<<sampled[i][0]<<','<<sampled[i][1]<<']';
    out<<']';
    out<<R"(,"min_radial_clearance_mm":)"<<best.radial<<R"(,"min_axial_clearance_mm":)"<<best.axial
       <<','<<chosen.str()<<R"(,"combinations":[)"<<table.str()<<R"(],"variables":[)";
    for (size_t i=0;i<selected.size();++i) {
        if (i) out<<',';
        out<<R"({"name":)"<<quote(plan.dimensions[i].label())<<R"(,"initial":)"<<start[i]
           <<R"(,"value":)"<<selected[i]<<'}';
    }
    return out.str()+"]}";
}
} // namespace optomech
