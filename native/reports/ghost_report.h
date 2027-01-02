#pragma once
#include "tracing/geometric.h"
#include "core/reduction.h"
#include "reports/report_format.h"
#include "tracing/spot.h"
#include <algorithm>
#include <map>
#include <set>

namespace optomech {
// Keep the detector's original crossing order within each reflection pair.
// A dim but concentrated path may merit a warning outside the displayed five.
struct GhostPaths {
    using Pair=std::array<physics::I,2>;
    struct Group {
        std::vector<double> x,y,w;
        std::set<physics::I> orders;
        double power=0,display=0;
    };
    std::map<Pair,Group> paths;
    std::vector<double> weights;
    void add(double x,double y,double power,physics::I order,Pair via) {
        auto& g=paths[via];
        g.x.push_back(x);
        g.y.push_back(y);
        g.w.push_back(power);
        g.orders.insert(order);
        weights.push_back(power);
    }
    static std::string significant(double x,int digits=4) {
        report_format::supported(std::isfinite(x));
        auto out=report_format::stream();
        out<<std::setprecision(digits)<<x;
        return out.str();
    }
    static double irradiance(double p,double radius) {
        double r=std::max(radius,.001);
        return p/(3.14159265358979323846*r*r);
    }
    std::string report(int order,const std::vector<std::string>& surfaces,const Spot& signal,
                       const std::string& detector,std::vector<std::string>* diagnostics,
                       std::vector<std::string>* alerts=nullptr) {
        using namespace report_format;
        auto out=stream();
        out<<R"({"order_traced":)"<<order;
        auto total=[](const auto& w) { return reduction::sum(0,w.size(),[&](auto i){return w[i];}); };
        const double power=total(weights);
        if (!(power>1e-300)) return out.str()+R"(,"rays":0,"power":0.0,"paths":[]})";
        auto share=[&](double p) {return signal.power>1e-300 ? significant(p/signal.power) : "null";};
        const double ref=signal.power>1e-300 ? irradiance(signal.power,signal.rms) : 0;
        out<<R"(,"rays":)"<<weights.size()<<R"(,"power":)"<<significant(power)
           <<R"(,"share_of_signal":)"<<share(power)<<R"(,"paths":[)";
        std::vector<decltype(paths)::value_type*> ranked;
        for (auto& row:paths) {
            auto& g=row.second;
            g.power=total(g.w);
            if (!(g.power>0)) continue;
            g.display=reported_value(significant(g.power));
            ranked.push_back(&row);
        }
        std::stable_sort(ranked.begin(),ranked.end(),[](auto a,auto b){return a->second.display>b->second.display;});
        constexpr std::size_t limit=5;
        double other=0;
        for (std::size_t i=0;i<ranked.size();++i) {
            const auto& [via,g]=*ranked[i];
            const bool compare=ref>0 && g.w.size()>=10;
            if (i>=limit) {
                other+=g.display;
                if (!compare || !(diagnostics || alerts)) continue;
            }
            const auto s=measure_position(g.w.size(),g.x.data(),g.y.data(),g.w.data(),true);
            const double ratio=compare ? irradiance(g.power,s.rms)/ref : 0;
            const bool warn=ratio>=.01;
            if (i>=limit && !warn) continue;
            auto path=stream();
            path<<R"({"reflections":[)";
            std::string names;
            for (auto index:via) if (index>=0) {
                supported(std::size_t(index)<surfaces.size());
                if (!names.empty()) {path<<',';names+=" then ";}
                path<<quote(surfaces[index]);
                names+="'"+surfaces[index]+"'";
            }
            path<<R"(],"orders":[)";
            for (auto o:g.orders) path<<(o==*g.orders.begin() ? "" : ",")<<o;
            path<<R"(],"rays":)"<<g.w.size()<<R"(,"power":)"<<significant(g.power)
                <<R"(,"share_of_signal":)"<<share(g.power)<<R"(,"centroid_mm":[)"<<rounded(s.x)<<','<<rounded(s.y)
                <<R"(],"rms_radius_mm":)"<<significant(s.rms);
            if (compare) path<<R"(,"irradiance_vs_signal":)"<<significant(ratio);
            path<<'}';
            if (i<limit) out<<(i ? "," : "")<<path.str();
            if (warn && alerts) alerts->push_back(path.str());
            if (warn && diagnostics)
                diagnostics->push_back("A ghost reaches '"+detector+"' (reflected at "+names+"): "+
                  significant(reported_value(share(g.power)),2)+" of the signal's power in "+significant(reported_value(significant(s.rms)),6)+
                  " mm RMS, "+significant(reported_value(significant(ratio)),2)+" of the signal's irradiance. An AR-coated lens "
                  "for the wavelength (-A, -B, -C), a few degrees of tilt on one of those surfaces, or a different spacing "
                  "moves or weakens it.");
        }
        out<<']';
        if (ranked.size()>limit)
            out<<R"(,"other_paths":{"count":)"<<(ranked.size()-limit)<<R"(,"power":)"<<significant(other)<<'}';
        return out.str()+"}";
    }
};
}
