#include "reports/report_internal.h"
#include "optimization/bench_design.h"
#include "mechanics/bench_collision.h"
#include "reports/fiber_report.h"
#include "core/differentials.h"
#include "scene/records.h"
#include "tracing/geometric.h"
#include "core/reduction.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace optomech {
using namespace report_detail;
using namespace report_format;
namespace {
using reduction::sum;
using namespace optimization;

#include "optimization/bench_plan.h"
#include "optimization/bench_alignment.h"

string optimize_targets(const Value& root,Records& records,size_t workers,const string& mode,int maximum,
                        string* solved,bool installed) {
    supported(mode!="cad" && maximum>0);
    auto copy=root;
    auto scene=inline_scene(copy,records,0,true);
    Plan plan(root,scene);
    TargetBench bench(plan,root,scene,records,workers,installed);
    bench.solve(maximum);
    auto& fit=bench.fit;
    auto final=bench.evaluate(fit.x,true,true);
    supported(!final.blocks.empty());
    auto values=bench.place(fit.x,true);
    // Verify the rounded, reloaded scene, including blockers and diagnostics.
    const auto checked=parse_yaml(inline_report(bench.root,records,workers,mode=="primitives"));
    auto out=stream();
    const auto& history=fit.history;
    const bool success=fit.status=="converged";
    std::vector<string> diagnostics;
    if (fit.status=="iteration_limit")
        diagnostics.push_back("The search stopped at its limit of "+std::to_string(maximum)+
             " iterations while still improving; run it again on the solved scene or raise the limit.");
    else if (fit.status=="no_slope")
        diagnostics.push_back("A target outside tolerance does not respond to the available adjustments.");
    else if (fit.status=="collision_limit")
        diagnostics.push_back("All trial placements overlapped another body.");
    else supported(success);
    out << std::setprecision(17) << R"({"scene":)" << quote(scene.name)
        << R"(,"converged":)" << success << R"(,"status":)" << quote(fit.status)
        << R"(,"iterations":)" << history.size()-1 << R"(,"traces":)" << bench.traces
        << R"(,"rays_traced":)" << bench.rays << R"(,"collision_mode":)" << quote(mode)
        << R"(,"merit":{"start":)" << rounded(history.front()) << R"(,"end":)" << rounded(final.merit())
        << R"(,"history":[)";
    for (size_t i=0;i<history.size();++i) out << (i?",":"") << rounded(history[i]);
    out << R"txt(],"meaning":"root sum of squares of the target errors, each in units of its tolerance (a coupling or a visibility wanted at 1 adds ln(measure) / ln(1 - tolerance) to the sum of squares, a dark port its power / tolerance)"})txt"
        << R"(,"variables":[)";
    auto describe=[&](size_t i) {
        const auto& v=plan.variables[i];
        out << (i?",":"") << R"({"of":[)";
        for (size_t k=0;k<v.elements.size();++k)
            out << (k?",":"") << quote(scene.elements[v.elements[k]].name);
        out << R"(],"vary":)" << quote(v.axis)
            << R"(,"unit":)" << quote(v.axis=="yaw_deg" || v.axis=="pitch_deg" ? "deg":"mm");
    };
    for (size_t i=0;i<fit.x.size();++i) {
        const auto& v=plan.variables[i];
        describe(i);
        const bool limit=fit.x[i]<=v.lo+1e-6 || fit.x[i]>=v.hi-1e-6;
        out << R"(,"change":)" << rounded(fit.x[i]) << R"(,"allowed":[)" << rounded(v.lo) << ',' << rounded(v.hi)
            << R"(],"at_limit":)" << limit;
        if (v.elements.size()==1 && v.axis!="along_axis") {
            const auto j=bench.first[i];
            out << R"(,"start":)" << bench.moves[j].initial << R"(,"value":)" << values[j];
        }
        if (limit) diagnostics.push_back(scene.elements[v.elements[0]].name+"."+v.axis+" stopped at its limit.");
        out << '}';
    }
    auto show=[](const Point& numbers) {
        if (numbers.size()==1) return rounded(numbers[0],9);
        return "["+rounded(numbers[0],9)+","+rounded(numbers[1],9)+"]";
    };
    out << R"(],"targets":[)";
    bool all=true;
    for (size_t i=0;i<plan.targets.size();++i) {
        const auto& t=plan.targets[i];
        const auto& start=fit.initial.blocks[i];
        const auto& end=final.blocks[i];
        bool met=true;
        for (size_t k=0;k<t.wanted.size();++k) met&=std::abs(end.values.at(k)-t.wanted[k])<=t.tolerance;
        all&=met;
        out << (i?",":"") << R"({"at":)" << quote(t.at) << R"(,"measure":)" << quote(t.measure)
            << R"(,"target":)" << show(t.wanted) << R"(,"tolerance":)" << t.tolerance
            << R"(,"start":)" << show(start.values) << R"(,"value":)" << show(end.values) << R"(,"met":)" << met;
        if (!t.source.empty()) out << R"(,"source":)" << quote(t.source);
        if (!t.reference.empty()) out << R"(,"reference":)" << quote(t.reference);
        if (t.measure=="coupling") out << R"(,"model":"paraxial")";
        out << '}';
        if (!met) diagnostics.push_back("Target "+t.measure+" at '"+t.at+"' is outside its tolerance.");
        if (t.measure!="power" && end.power<.99*start.power) {
            auto msg=stream();
            msg << std::setprecision(4) << "The power on '" << t.at << "' fell from " << start.power << " to "
                << end.power << " (" << std::fixed << std::setprecision(1) << (100*(end.power/start.power-1))
                << "%): light is being cut on the way (scene_diagnostics says where). A 'power' target at '"
                << t.at << "' would hold it.";
            if (std::find(diagnostics.begin(),diagnostics.end(),msg.str())==diagnostics.end()) diagnostics.push_back(msg.str());
        }
    }
    out << R"(],"all_targets_met":)" << all
        << R"(,"sensitivity":{"meaning":"for each variable at the solution, with the others held: 'slopes_per_unit' is the change of each measure per mm or degree (spreads at a zero target have none: they grow both ways), 'holds_targets' is how far it may move [down, up] before a target leaves its tolerance, and 'limited_by' names that target. null where a target is not met at all; a linear estimate.","variables":[)";
    out << std::setprecision(9);
    for (size_t j=0;j<fit.x.size();++j) {
        describe(j);
        out << R"(,"slopes_per_unit":{)";
        double high=std::numeric_limits<double>::infinity(),low=-high;
        string left="null",right="null";
        auto column=fit.jacobian[j];
        for (double& v:column) v/=fit.scale[j];
        bool comma=false;
        size_t offset=0;
        std::set<string> labels;
        for (size_t i=0;i<plan.targets.size();++i) {
            const auto& t=plan.targets[i];
            const auto& b=fit.current.blocks[i];
            const auto& r=b.errors;
            const auto* g=column.data()+offset;
            const auto label=quote(t.measure+" at '"+t.at+"'"+(t.source.empty()?"":" ("+t.source+")"));
            if (!b.quadratic) {
                supported(labels.insert(label).second);
                out << (comma?",":"") << label << ':';
                if (r.size()==1) out << g[0]*t.tolerance;
                else out << '[' << g[0]*t.tolerance << ',' << g[1]*t.tolerance << ']';
                comma=true;
            }
            auto [lo,hi]=holds_target(r.data(),g,r.size(),b.quadratic);
            if (std::isnan(lo)) {low=high=lo;}
            if (lo>low) {low=lo;left=label;}
            if (hi<high) {high=hi;right=label;}
            offset+=r.size();
        }
        if (std::isnan(low)) out << R"(},"holds_targets":null,"limited_by":null})";
        else {
            out << R"(},"holds_targets":[)";
            if (std::isfinite(low)) out << low; else out << "null";
            out << ',';
            if (std::isfinite(high)) out << high; else out << "null";
            out << R"(],"limited_by":[)" << left << ',' << right << "]}";
        }
    }
    out << R"(]},"diagnostics":[)";
    for (size_t i=0;i<diagnostics.size();++i) out << (i?",":"") << quote(diagnostics[i]);
    out << R"(],"scene_diagnostics":[)";
    const auto& notes=checked.get("diagnostics").list();
    for (size_t i=0;i<notes.size();++i) out << (i?",":"") << quote(notes[i].text());
    if (solved) write_positions(*solved,bench.moves,values);
    return out.str()+"]}";
}
}

void validate_plan(const Value& root,const Scene& scene) {
    if (root.has("optimize")) (void)Plan(root,scene);
}

// The inline path has one detector, no hardware or polarization and no
// branching. Every source has one field. Express each translation as the
// original centre plus fixed vertex offsets, never as cumulative movement.
std::string inline_optimize(Value& root, Records& records, size_t workers, const string& mode, int maximum,
                            string* solved, bool installed) {
    if (root.get("optimize").has("targets"))
        return optimize_targets(root,records,workers,mode,maximum,solved,installed);
    root.keys({"name","sources","elements","optimize"});
    const auto& elements=root.get("elements").list();
    supported(!elements.empty() && maximum>0);
    for (size_t i=0; i+1<elements.size(); ++i) {
        auto type=elements[i].str("type");
        supported(type=="lens" || type=="ideal_lens" || type=="filter" || type=="mirror");
    }
    const auto& detector=elements.back();
    detector.keys({"name","type","position","axis","size","diameter","yaw_deg","pitch_deg"});
    supported(detector.str("type")=="detector");
    auto scene=inline_scene(root,records,0);
    Plan plan(root,scene);
    supported(!plan.rules.empty());
    auto& packed=scene.packed;
    std::vector<Translation> moves;
    Point start;
    double travel=0;
    const auto& variables=plan.variables;
    for (const auto& var:variables) {
        const auto& axis=var.axis;
        const bool along=axis=="along_axis";
        const auto coord=string("xyz").find(axis);
        supported(along || (axis.size()==1 && coord<3));
        const double lo=var.lo, hi=var.hi;
        for (auto index:var.elements) {
            const auto* it=&scene.elements.at(index);
            const auto& name=it->name;
            const auto& spec=elements.at(index);
            supported(!installed || it->mount.is_null());
            const auto& raw=root.get("optimize").get("variables").list()[start.size()];
            if (!raw.has("range")) {
                for (const auto* key:{"min","max"}) {
                    double value=raw.get(key).number();
                    supported(grid(value)==value);
                }
            }
            // Expand one solver variable into all affected YAML coordinates.
            // Overlapping variables need additive rounding in the complete driver.
            for (size_t k=0; k<3; ++k) {
                const double factor=along?it->axis[k]:double(k==coord);
                if (!factor) continue;
                const double initial=it->position[k];
                supported(grid(initial)==initial && std::abs(initial)+std::max(-lo,hi)<=1e9);
                const auto* token=&spec.get("position").list().at(k);
                for (const auto& m : moves) supported(m.token!=token);
                Translation m{name,axis,token,initial,lo,hi,{},start.size(),factor};
                auto add=[&](const string& face,double offset) {
                    const auto f=std::find(packed.names.begin(),packed.names.end(),face);
                    supported(f!=packed.names.end() && std::count(packed.names.begin(),packed.names.end(),face)==1);
                    const size_t j=(f-packed.names.begin())*physics::NF+physics::O+k;
                    supported(packed.sf.at(j)==initial+offset);
                    m.origins.emplace_back(j,offset);
                };
                if (it->type=="lens") {
                    Point thickness;
                    if (spec.has("thicknesses"))
                        for (const auto& v : spec.get("thicknesses").list()) thickness.push_back(v.number());
                    else thickness.push_back(it->thickness);
                    if (spec.has("flip") && spec.get("flip").boolean()) std::reverse(thickness.begin(),thickness.end());
                    const auto vertices=lens_vertices(thickness).second;
                    for (size_t j=0;j<vertices.size();++j) add(name+".s"+std::to_string(j+1),vertices[j]*it->axis[k]);
                    add(name+".edge",0);
                } else add(name,0);
                moves.push_back(std::move(m));
            }
        }
        start.push_back(-lo/(hi-lo));
        travel+=std::max(-lo,hi);
    }
    if (elements.size()>1) require_disjoint(scene,elements,travel);
    const auto count=scene.rays_launched;
    const auto& rules=plan.rules;
    bool need[2]{};
    for (const auto& r : rules) if (!r.coverage) need[r.uniform]=true;
    om::transport::Params params;
    params.workers=workers;
    size_t evaluations=0;
    Point positions;
    auto coordinates=[&](const Point& point) {
        Point values;
        for (const auto& m:moves)
            values.push_back(point==start ? m.initial : m.position(point[m.variable]));
        return values;
    };
    auto evaluate=[&](const Point& point,bool verify=false) {
        ++evaluations;
        positions=coordinates(point);
        for (size_t i=0;i<moves.size();++i) {
            const auto& m=moves[i];
            const double p=positions[i];
            for (auto [index,offset] : m.origins) packed.sf[index]=p+offset;
        }
        auto result=om::transport::trace(scene.rays,packed,params);
        supported(!result.ray_limit && !result.stopped_at_bounce_limit && !result.total_internal_reflections &&
                  !result.blocked);
        Score score;
        if (verify) for (size_t i=0; i<packed.names.size(); ++i) {
            supported(!result.surface_wrong_medium[i] && !result.surface_stopped[i] && !result.surface_from_behind[i]);
            const auto kind=packed.si[i*physics::NI+physics::I_KIND];
            supported(kind==physics::KIND_EDGE ? !result.surface_hits[i] : result.surface_hits[i]>0);
            if (result.surface_clipped[i]) {
                supported(kind==physics::KIND_DETECTOR);
                double power=0;
                for (const auto& s:scene.sources) power+=s.power;
                const auto& e=scene.elements.back();
                score.diagnostic=clipped_message(e.name,opening(detector,e),result.surface_clipped[i],
                                                  result.clipped_power[i],power);
            }
        }
        std::vector<const Hit*> hits(count);
        for (const auto& hit : result.hits) {
            supported(!hits.at(hit.id));
            hits[hit.id]=&hit;
        }
        std::vector<Group> groups;
        for (const auto& src : scene.sources) {
            Point x,y,w;
            x.reserve(src.count); y.reserve(src.count); w.reserve(src.count);
            for (size_t i=0; i<src.count; ++i) {
                const auto* hit=hits.at(src.first_ray+i);
                if (!hit) continue;
                x.push_back(hit->x); y.push_back(hit->y); w.push_back(hit->power);
            }
            Group group{double(x.size())/src.count,bool(hits[src.first_ray]),{}};
            for (int uniform : {0,1}) if (need[uniform] && !x.empty()) {
                if (uniform) std::fill(w.begin(),w.end(),1.);
                auto spot=measure_position(x.size(),x.data(),y.data(),w.data(),true);
                if (std::isfinite(spot.rms) && spot.power>1e-300) group.radius[uniform]=spot.rms;
            }
            groups.push_back(group);
        }
        score.measure(rules,groups);
        return score;
    };
    std::map<Point,Score> cache;
    auto first=evaluate(start);
    cache[coordinates(start)]=first;
    auto probe=[&](const Point& p) {
        auto [it,fresh]=cache.try_emplace(coordinates(p));
        if (fresh) it->second=evaluate(p);
        return std::make_pair(it->second.rank,string{});
    };
    auto measures=[&](const Point& p) {
        const auto& s=cache.at(coordinates(p));
        if (s.rank.front()>=2 || rules.size()<2) return Point{};
        auto values=s.values;
        for (size_t i=1;i<rules.size();++i) values[i]=rules[i].margin(values[i]);
        return values;
    };
    size_t rotations=0;
    auto result=poll(start,first.rank,first.rank.front()<2,maximum,1e-5,probe,
                     [&]{return placement_basis(start.size(),rotations++);},measures,[](const auto&){},rules.size()>1);
    auto final=evaluate(result.x,true);
    supported(final.rank.front()<2);
    auto label=[&](size_t i) {return R"({"source":)"+quote(scene.sources[final.limiting[i]].name)+R"(,"field":null})";};
    auto out=stream();
    out << std::setprecision(17) << R"({"objective":)" << final.values.front() << R"(,"objective_limiting_field":)"
        << label(0) << R"(,"constraints":[)";
    for (size_t i=1;i<rules.size();++i) {
        const auto& r=rules[i];
        const double value=final.values[i], margin=r.margin(value);
        out << (i>1?",":"") << R"({"name":)" << quote(r.name) << R"(,"value":)" << value
            << R"(,"bound":)" << quote(r.minimum?"min":"max") << R"(,"limit":)" << r.bound
            << R"(,"margin":)" << margin << R"(,"met":)" << (margin>=0)
            << R"(,"limiting_field":)" << label(i) << R"(,"reason":null})";
    }
    out << R"(],"feasible":)" << (final.rank.front()==0) << R"(,"geometry_valid":true,"valid":true,"reason":null,"initial_objective":)";
    if (first.objective) out << *first.objective;
    else out << "null";
    out << R"(,"converged":)" << (result.status=="converged") << R"(,"status":)" << quote(result.status)
        << R"(,"iterations":)" << result.iterations << R"(,"evaluations":)" << evaluations
        << R"(,"rays_traced":)" << evaluations*count << R"(,"collision_rejections":0,"scene":)" << quote(scene.name)
        << R"(,"variables":[)";
    for (size_t i=0,j=0;i<variables.size();++i) {
        const auto& m=moves.at(j);
        const double shift=m.axis=="along_axis" ? m.displacement(result.x[i]) : positions[j]-m.initial;
        out << (i?",":"") << R"({"of":[)";
        for (size_t first=j; j<moves.size() && moves[j].variable==i; ++j)
            if (j==first || moves[j].name!=moves[j-1].name)
                out << (j==first?"":",") << quote(moves[j].name);
        out << R"(],"vary":)" << quote(m.axis) << R"(,"shift":)" << shift << '}';
    }
    out << R"(],"scene_diagnostics":[)";
    if (final.diagnostic) out << quote(*final.diagnostic);
    out << R"(],"collisions":)" << (mode=="skipped" ? "null" : "[]");
    if (mode!="cad") out << R"(,"collision_mode":)" << quote(mode);
    if (solved) write_positions(*solved,moves,positions);
    return out.str()+"}";
}
}
