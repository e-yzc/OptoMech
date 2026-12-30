#pragma once
#include <algorithm>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>

namespace optomech::optimization {
using Point = std::vector<double>;
using Rank = std::vector<double>;

struct Poll {
    Point x;
    std::string status="iteration_limit";
    int iterations=0;
};

// Poll +/- the coordinate directions, then a rotated basis before halving
// the step. A budget stop retains any improvement found earlier in the poll.
template<class Evaluate, class Rotate>
Poll poll(Point x, Rank best, bool valid, int maximum, double tolerance, Evaluate evaluate, Rotate rotate) {
    Poll result{x};
    double step=valid ? .25 : 1.;
    bool rotated=false;
    const auto n=x.size();
    while (result.iterations<maximum) {
        ++result.iterations;
        const auto basis=rotated ? rotate() : Point{};
        if (rotated && basis.size()!=n*n) throw std::invalid_argument("Inconsistent poll basis");
        bool improved=false;
        for (std::size_t j=0; j<2*n; ++j) {
            Point probe=x;
            const double delta=j<n ? step : -step;
            for (std::size_t k=0; k<n; ++k) {
                const double direction=rotated ? basis[k*n+(j%n)] : double(k==j%n);
                probe[k]=std::clamp(x[k]+delta*direction,0.,1.);
            }
            auto [rank, stop]=evaluate(probe);
            if (!stop.empty()) {
                result.status=stop;
                return result;
            }
            if (rank<best) {
                result.x=std::move(probe);
                best=std::move(rank);
                improved=true;
            }
        }
        if (improved) x=result.x;
        else if (rotated || n==1) {
            step*=.5;
            rotated=false;
        } else rotated=true;
        if (step<=tolerance) {
            result.status=best.at(0)<2 ? "converged" : "no_valid_candidate";
            break;
        }
    }
    return result;
}
}
