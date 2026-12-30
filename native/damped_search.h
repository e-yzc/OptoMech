#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace optomech::optimization {
struct TrialResult {
    bool accepted=false, limited=false;
    int trials=0, finite=0;
    double damping, score;
    TrialResult(double d, double merit): damping(d), score(merit) {}
};

// One trust-region search along the current linear model. Keep the
// established policies distinct: in a prescription we test the slopes
// of an improving point before accepting it, while a bench has a fixed
// trace budget, and reserves enough rays for the final sensitivity.
template<class Solve, class Evaluate, class Affordable>
TrialResult search(std::size_t n, const double* x, const double* lo, const double* hi,
                   const double* scale, const bool* free, double damping, double merit,
                   bool prescription, Solve solve, Evaluate evaluate, Affordable affordable) {
    if (!(damping>0 && std::isfinite(damping))) throw std::invalid_argument("Invalid search damping");
    std::vector<std::size_t> active;
    for (std::size_t i=0; i<n; ++i) if (free[i]) active.push_back(i);
    TrialResult result(damping,merit);
    if (active.empty()) return result;
    std::vector<double> trial(x,x+n);
    while (prescription ? result.trials<12 : result.damping<1e12) {
        if (!affordable()) {
            result.limited=true;
            break;
        }
        const auto step=solve(result.damping);
        if (step.size()!=active.size()) throw std::invalid_argument("Expected one step per free variable");
        double moved=0;
        for (std::size_t k=0; k<active.size(); ++k) {
            const auto i=active[k];
            if (!(lo[i]<=hi[i] && scale[i]>0)) throw std::invalid_argument("Invalid variable bounds");
            trial[i]=std::clamp(x[i]+step[k]*scale[i],lo[i],hi[i]);
            moved=std::max(moved,std::abs((trial[i]-x[i])/scale[i]));
        }
        if (moved<(prescription ? 1e-10 : 1e-9)) break;
        ++result.trials;
        const double score=evaluate(trial);
        result.finite+=std::isfinite(score);
        if (score<merit) {
            result.accepted=true;
            result.score=score;
            result.damping=prescription ? std::max(1e-12,result.damping/3) : std::max(1e-9,result.damping/5);
            break;
        }
        result.damping*=prescription ? 10 : 5;
    }
    return result;
}
}
