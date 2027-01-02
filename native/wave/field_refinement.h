#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace optomech::physical {
using Measurements=std::map<std::string,double>;
struct GridSample {
    std::string solver;
    Measurements values;
    double input=0,pitch=0;
    bool spot=false,unresolved=false;
    std::array<double,2> centroid{},width{};
};

// The same stopping test for the standalone and Python field drivers.
// Power differences are absolute relative to launch to handle a dark port.
// Normalize lengths to the measured spot with a one-pixel floor.
struct Refinement {
    double tolerance,error=0;
    std::size_t limit,next=0;
    std::vector<std::size_t> history;
    GridSample previous;
    Measurements changes;
    bool converged=false;
    static constexpr const char* failure="Physical grid refinement did not converge. Check the window, pitch and padding.";
    static constexpr const char* powers[]={"sampled_power","power","pupil_power","coupled_power","reciprocal_power","coupling"};
    static constexpr const char* coupling[]={"coupling","coupled_power","reciprocal_power","overlap_disagreement"};

    Refinement(double tolerance,std::size_t limit):tolerance(tolerance),limit(limit) {}

    // Return zero when a final report is ready.
    std::size_t step(std::size_t n,const GridSample& grid) {
        history.push_back(n);
        if (history.size()>1) {
            changes.clear();
            for (auto key:powers) {
                const auto a=previous.values.find(key);
                const auto b=grid.values.find(key);
                if (a!=previous.values.end() && b!=grid.values.end()) {
                    double scale=b->first=="coupling" ? 1. : std::max(grid.input,1e-300);
                    changes[key]=std::abs(a->second-b->second)/scale;
                } else if (a!=previous.values.end() || b!=grid.values.end()) changes[key]=1.;
            }
            if (previous.spot && grid.spot) {
                for (int i=0;i<2;++i) {
                    const double scale=std::max({previous.width[i],grid.width[i],grid.pitch});
                    auto& center=changes["centroid_mm"];
                    auto& size=changes["d4sigma_mm"];
                    center=std::max(center,std::abs(previous.centroid[i]-grid.centroid[i])/scale);
                    size=std::max(size,std::abs(previous.width[i]-grid.width[i])/scale);
                }
            } else if (previous.spot!=grid.spot) changes["centroid_mm"]=changes["d4sigma_mm"]=1.;
            error=0;
            for (const auto& item:changes) error=std::max(error,item.second);
            converged=error<=tolerance && grid.solver==previous.solver && !grid.unresolved &&
                      (!grid.spot || std::min(grid.width[0],grid.width[1])>=6*grid.pitch);
            if (converged || n>=limit) return next=0;
        }
        previous=grid;
        return next=std::min(limit,2*n);
    }
};
}
