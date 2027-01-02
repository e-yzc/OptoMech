#include "mechanics/barrel_plan.h"
#include "tracing/geometric.h"

namespace optomech {
using namespace barrel_design;

void validate_barrel_design(const Value& root,const Prescription& p) {
    (void)BarrelPlan(root,p);
}

std::string tolerance::Study::design_barrel(Prescription& p,Records& records,size_t count,
                                           const std::vector<std::array<double,2>>& angles,size_t workers) {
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
    auto reference_study=validate(original);
    auto sampled=reference_study.fields;
    auto production=plan.production ? &*plan.production : nullptr;
    size_t combinations=plan.combinations;
    std::vector<Variable> grades;
    if (production) {
        require(!reference_study.errors.empty(),"manufacturing requires tolerancing errors");
        require(!production->compensate || !reference_study.controls.empty(),"missing compensator");
        require(reference_study.rays>=2,"manufacturing requires at least two rays per wavelength");
        const auto& cfg=original.get("optimize").get("thermal").get("manufacturing");
        std::set<size_t> used;
        if (cfg.has("processes")) for (const auto& row:cfg.get("processes").list()) {
            const auto name=row.get("error").text();
            const auto& errors=reference_study.errors;
            size_t i=0;
            while (i<errors.size() && errors[i].name!=name) ++i;
            require(i<errors.size() && used.insert(i).second,"unknown or repeated process "+name);
            require(row.has("grades"),"manufacturing processes require priced grades");
            auto v=reference_study.price_variable(row,i);
            require(v.scales.size()<=256/combinations,"at most 256 material and process combinations");
            combinations*=v.scales.size();
            // Always visit the installed grade first, including after reload.
            auto current=std::find(v.scales.begin(),v.scales.end(),errors[i].scale)-v.scales.begin();
            std::swap(v.scales[0],v.scales[current]);
            std::swap(v.prices[0],v.prices[current]);
            grades.push_back(std::move(v));
        }
    }
    if (!angles.empty() && !(original.has("tolerancing") && original.get("tolerancing").has("fields_deg")))
        sampled.clear();
    for (auto xy:angles)
        if (std::find(sampled.begin(),sampled.end(),xy)==sampled.end()) sampled.push_back(xy);
    const auto initial=p;
    auto population=[&](std::ostream& out,size_t n,size_t passed,size_t invalid,std::uint64_t seed) {
        auto [low,high]=wilson(passed,n);
        out<<R"({"seed":)"<<seed<<R"(,"samples":)"<<n<<R"(,"passed":)"<<passed
           <<R"(,"yield":)"<<double(passed)/n<<R"(,"invalid_geometry":)"<<invalid
           <<R"(,"wilson_95":[)"<<low<<','<<high<<"]}";
    };
    auto metrics=[&](std::ostream& out,const Score& s) {
        const auto& m=*production;
        const auto& v=s.production;
        out<<R"(,"cost":)"<<v.cost<<R"(,"losses":{"yield":)"<<v.scrap<<R"(,"thermal":)"<<v.thermal
           <<R"(,"margins":)"<<v.margin<<R"(,"cost":)"<<v.expense<<R"(},"search":)";
        population(out,m.samples,v.passed,v.invalid,m.seed);
    };
    Numbers start;
    for (const auto& k:plan.dimensions) start.push_back(k.initial);
    Score best,baseline;
    Numbers selected;
    size_t evaluations=0,iterations=0;
    size_t search_draws=0,pruned=0,screened=0;
    bool converged=false;
    auto table=stream(),chosen=stream();
    for (size_t combo=0;combo<combinations;++combo) {
        auto root=original;
        auto labels=stream();
        double cost=production ? production->fixed : 0;
        labels<<'{';
        size_t code=combo;
        auto& barrel=root.fields.at("barrel");
        for (const auto& k:plan.materials) {
            auto name=k.choices[code%k.choices.size()];
            code/=k.choices.size();
            auto& v=k.part(barrel).fields.at("material");
            v.scalar=name;
            v.plain=false;
            if (production) cost+=k.costs.at(name);
            if (&k!=&plan.materials.front()) labels<<',';
            labels<<quote(k.label())<<':'<<quote(name);
        }
        labels<<'}';
        if (production) {
            labels<<R"(,"process_scales":{)";
            for (const auto& v:grades) {
                const auto& e=reference_study.errors[v.row];
                size_t index=code%v.scales.size();
                code/=v.scales.size();
                auto& error=root.fields.at("tolerancing").fields.at("errors").items.at(v.row);
                for (auto& [key,value]:error.fields)
                    if (key.rfind("sigma_",0)==0 || key.rfind("half_width_",0)==0)
                        value=number(v.scales[index]);
                cost+=v.prices[index];
                if (&v!=&grades.front()) labels<<',';
                labels<<quote(e.name)<<':'<<v.scales[index];
            }
            labels<<'}';
        }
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
        // Persist any additional fields used for yield so a saved design
        // replays the exact manufacturing population in the ordinary CLI.
        if (production && !angles.empty())
            root.fields.at("tolerancing").fields["fields_deg"]=spec.get("fields_deg");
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
        auto evaluate=[&](const Numbers& x,const Score* incumbent=nullptr) {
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
            s.merit=s.worst;
            if (production && s.loss==0 && (s.feasible() || evaluations==1)) {
                const auto& m=*production;
                auto& v=s.production;
                v.cost=cost;
                // At each prefix give the challenger every remaining pass.
                // Use exactly the fixed-budget arithmetic and RMS tie-break.
                auto cannot_win=[&](size_t failures) {
                    if (!m.batch || !incumbent || !incumbent->feasible()) return false;
                    v.passed=m.samples-failures;
                    s.merit=v.score(m,s.worst,s.radial,s.axial);
                    if (s.better(*incumbent)) return false;
                    ++pruned;
                    return true;
                };
                auto trial=parse_yaml(study.ordered->json());
                std::optional<Study> installed;
                try { installed.emplace(std::move(trial),records); }
                catch (const std::invalid_argument&) { return Score{}; }
                ++screened;
                if (cannot_win(0)) return Score{};
                Yield result{};
                size_t target=m.batch && incumbent && incumbent->feasible() ? m.batch : m.samples;
                for (;;) {
                    auto part=installed->manufacturing_yield(target-result.samples,m.seed,result.samples,
                                                             workers,m.compensate);
                    search_draws+=part.samples;
                    result.samples+=part.samples;
                    result.passed+=part.passed;
                    result.invalid+=part.invalid;
                    if (target==m.samples) break;
                    if (cannot_win(result.samples-result.passed)) return Score{};
                    target=std::min(m.samples,2*target);
                }
                v.passed=result.passed;
                v.invalid=result.invalid;
                s.merit=v.score(m,s.worst,s.radial,s.axial);
            }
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
                    auto next=evaluate(x,&score);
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
        if (production && score.feasible()) {
            table<<R"(,"merit":)"<<score.merit;
            metrics(table,score);
        }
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
    auto final_study=validate(parse_yaml(p.json()));
    auto out=stream();
    out<<R"({"strategy":"thermal","objective":)"<<quote(production ? "manufacturing" : "worst_rms_radius_mm")
       <<R"(,"feasible":true,"converged":)"<<converged
       <<R"(,"iterations":)"<<iterations<<R"(,"evaluations":)"<<evaluations<<R"(,"merit":)"<<best.merit
       <<R"(,"initial_feasible":)"<<baseline.feasible();
    if (baseline.valid && baseline.loss==0) out<<R"(,"initial_merit":)"<<baseline.merit;
    if (production) {
        const auto& m=*production;
        // Never use the independent seed to select or re-rank candidates.
        const auto seed=m.seed+1;
        out<<R"(,"worst_rms_radius_mm":)"<<best.worst<<R"(,"cost_unit":)"<<quote(m.unit)
           <<R"(,"compensated":)"<<m.compensate<<R"(,"manufacturing_rays_per_wavelength":)"<<final_study.rays;
        metrics(out,best);
        out<<R"(,"validation":)";
        if (!m.batch) {
            auto check=final_study.manufacturing_yield(m.validation,seed,0,workers,m.compensate);
            population(out,check.samples,check.passed,check.invalid,seed);
        } else {
            Yield check{};
            for (size_t target=m.batch;;target=std::min(m.validation,2*target)) {
                auto part=final_study.manufacturing_yield(target-check.samples,seed,check.samples,
                                                         workers,m.compensate);
                check.samples+=part.samples;
                check.passed+=part.passed;
                check.invalid+=part.invalid;
                auto [lo,hi]=yield_interval(check.passed,check.samples);
                bool precise=(hi-lo)/2<=m.half_width;
                if (!precise && target<m.validation) continue;
                out<<R"({"seed":)"<<seed<<R"(,"samples":)"<<check.samples<<R"(,"passed":)"<<check.passed
                   <<R"(,"yield":)"<<double(check.passed)/check.samples
                   <<R"(,"invalid_geometry":)"<<check.invalid<<R"(,"confidence_sequence_95":[)"<<lo<<','<<hi
                   <<R"(],"precision_reached":)"<<precise<<'}'
                   <<R"(,"adaptive":{"batch":)"<<m.batch<<R"(,"validation_half_width":)"<<m.half_width
                   <<R"(,"validation_cap":)"<<m.validation<<R"(,"search_draws":)"<<search_draws
                   <<R"(,"search_budget":)"<<screened*m.samples<<R"(,"pruned":)"<<pruned<<'}';
                break;
            }
        }
    }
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
