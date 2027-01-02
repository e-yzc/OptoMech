#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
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

// Fit directional derivatives from the coordinate poll. Project a descent
// step into the local half spaces and the current trust box. Only a fresh
// nonlinear score can accept this point. Missing probes leave polling intact.
template<class Measures>
std::vector<Point> proposals(const Point& x,double radius,const std::vector<Point>& probes,Measures measures) {
    const auto center=measures(x);
    const auto n=x.size();
    if (center.size()<2 || n<2) return {};
    std::vector<Point> slopes(center.size(),Point(n));
    std::vector<Point> extra, samples(2*n);
    for (std::size_t j=0;j<n;++j) {
        const auto& a=probes[j];
        const auto& b=probes[j+n];
        const auto& plus=samples[j]=measures(a);
        const auto& minus=samples[j+n]=measures(b);
        if (plus.size()!=center.size() || minus.size()!=center.size()) return {};
        for (std::size_t i=0;i<center.size();++i)
            slopes[i][j]=(plus[i]-minus[i])/(a[j]-b[j]);
    }
    auto norm=[](const Point& v) {
        double m=0;
        for (auto t:v) m=std::max(m,std::abs(t));
        return m;
    };
    Point p=slopes.front();
    const double scale=norm(p);
    if (!(scale>0 && std::isfinite(scale))) return {};
    for (std::size_t j=0;j<n;++j)
        p[j]=std::clamp(-radius*(p[j]/scale),-x[j],1.-x[j]);
    for (std::size_t i=1;i<center.size();++i) {
        // At the ridge of an absolute-value constraint both sides
        // can lose equal margin. Try both signs of a paired tangent.
        if (norm(slopes[i])>1e-12 || !extra.empty()) continue;
        const auto j=std::size_t(std::max_element(p.begin(),p.end(),[](double a,double b){
            return std::abs(a)<std::abs(b);})-p.begin());
        auto loss=[&](std::size_t k) {
            const auto& q=probes[k];
            return q[k%n]==x[k%n] ? 0. : (center[i]-samples[k][i])/std::abs(q[k%n]-x[k%n]);
        };
        const double a=loss(j+(p[j]<0?n:0));
        if (!(a>0)) continue;
        for (std::size_t k=0;k<2*n;++k) if (k%n!=j) {
            const double b=loss(k);
            if (!(b>0)) continue;
            auto q=x;
            q[j]=std::clamp(x[j]+p[j]*(b/std::max(a,b)),0.,1.);
            q[k%n]=std::clamp(x[k%n]+(k<n?1.:-1.)*std::abs(p[j])*(a/std::max(a,b)),0.,1.);
            extra.push_back(std::move(q));
        }
    }
    for (int pass=0;pass<12;++pass) {
        for (std::size_t i=1;i<center.size();++i) {
            // Leave a few ulps on the feasible side when projecting
            // onto a tight inequality. Never shrink an exact equality.
            const double guard=std::min(.5*std::max(0.,center[i]),
                                        64*std::numeric_limits<double>::epsilon()*norm(slopes[i]));
            double margin=center[i]-guard,squared=0;
            for (std::size_t j=0;j<n;++j) {
                margin+=slopes[i][j]*p[j];
                squared+=slopes[i][j]*slopes[i][j];
            }
            if (margin<0 && squared>0)
                for (std::size_t j=0;j<n;++j) p[j]-=margin*slopes[i][j]/squared;
        }
        for (std::size_t j=0;j<n;++j)
            p[j]=std::clamp(p[j],std::max(-radius,-x[j]),std::min(radius,1.-x[j]));
    }
    for (std::size_t j=0;j<n;++j) p[j]+=x[j];
    if (std::all_of(p.begin(),p.end(),[](double t){return std::isfinite(t);}))
        extra.push_back(std::move(p));
    return extra;
}

// Poll +/- the coordinate directions, then a rotated basis before halving
// the step. A budget stop retains any improvement found earlier in the poll.
template<class Evaluate, class Rotate, class Measures, class Batch>
Poll poll(Point x, Rank best, bool valid, int maximum, double tolerance, Evaluate evaluate, Rotate rotate,
          Measures measures, Batch batch, bool model) {
    Poll result{x};
    double step=valid ? .25 : 1.;
    bool rotated=false;
    const auto n=x.size();
    while (result.iterations<maximum) {
        ++result.iterations;
        const auto basis=rotated ? rotate() : Point{};
        if (rotated && basis.size()!=n*n) throw std::invalid_argument("Inconsistent poll basis");
        bool improved=false;
        std::vector<Point> probes;
        for (std::size_t j=0; j<2*n; ++j) {
            Point probe=x;
            const double delta=j<n ? step : -step;
            for (std::size_t k=0; k<n; ++k) {
                const double direction=rotated ? basis[k*n+(j%n)] : double(k==j%n);
                probe[k]=std::clamp(x[k]+delta*direction,0.,1.);
            }
            probes.push_back(std::move(probe));
        }
        auto scan=[&](const std::vector<Point>& points) {
            batch(points);
            for (const auto& probe:points) {
                auto [rank,stop]=evaluate(probe);
                if (!stop.empty()) {
                    result.status=stop;
                    return false;
                }
                if (rank<best) {
                    result.x=probe;
                    best=std::move(rank);
                    improved=true;
                }
            }
            return true;
        };
        if (!scan(probes)) return result;
        if (model && !rotated && n>1) {
            const auto before=best;
            const auto candidates=proposals(x,step,probes,measures);
            if (!scan(candidates)) return result;
            // Expand after a successful model step. The ordinary poll
            // contracts the radius when both bases fail to improve.
            if (best<before) step=std::min(.25,2*step);
        }
        if (improved) {
            x=result.x;
            if (model && n>1) rotated=false;
        }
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

// Tolerance searches score probes individually and have no local constraint model.
template<class Evaluate, class Rotate>
Poll poll(Point x, Rank best, bool valid, int maximum, double tolerance, Evaluate evaluate, Rotate rotate) {
    return poll(std::move(x), std::move(best), valid, maximum, tolerance,
                std::move(evaluate), std::move(rotate),
                [](const Point&) { return Point{}; }, [](const std::vector<Point>&) {}, false);
}
}
