#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include <string>
#include <cstdint>
#include <memory>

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

// Bench convergence policy for both prepared native trials and custom
// evaluator callbacks. A failed trial must never advance the accepted model.
template<class Linearize,class Step,class Score,class Budget,class Accept,class Rejected>
std::pair<std::vector<double>,std::string> placement_search(std::vector<double> x,const double* lo,
        const double* hi,const double* scale,double merit,std::int64_t maximum,
        Linearize linearize,Step step,Score score,Budget affordable,Accept accept,Rejected rejected) {
    const auto n=x.size();
    std::vector<double> history{merit},candidate;
    auto free=std::make_unique<bool[]>(n);
    double damping=1e-3;
    double predicted=0;
    auto propose=[&](double d) {
        auto proposal=step(d);
        predicted=proposal.second;
        return std::move(proposal.first);
    };
    std::string status="iteration_limit";
    auto evaluate=[&](const auto& trial) {candidate=trial;return score(trial);};
    for (std::int64_t i=0;i<maximum;++i) {
        if (history.back()<1e-12) {status="converged";break;}
        if (!affordable(0)) {status="ray_limit";break;}
        auto stop=linearize(history.back(),free.get());
        if (!stop.empty()) {status=stop;break;}
        auto result=search(n,x.data(),lo,hi,scale,free.get(),damping,history.back(),false,
                           propose,evaluate,[&]{return affordable(1);});
        if (!result.accepted) {
            if (result.limited) status="ray_limit";
            else if (result.trials && rejected()==result.trials) status="collision_limit";
            else status=result.trials && !result.finite ? "numerical_error" : "converged";
            break;
        }
        accept();
        x.swap(candidate);
        damping=result.damping;
        const double gain=history.back()-result.score;
        // Predicted drop in half the squared residual norm, at the
        // bounded step actually tested. A negative sentinel selects legacy LM.
        if (predicted>=0) {
            const double actual=.5*gain*(history.back()+result.score);
            if (actual<.25*predicted) damping=std::min(1e11,damping*25);
            else if (actual<.65*predicted) damping*=5;
        }
        history.push_back(result.score);
        if (gain<1e-9*std::max(result.score,1e-9)) {status="converged";break;}
    }
    return {std::move(history),status};
}
}
