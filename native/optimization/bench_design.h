#pragma once
#include "sequential/ordered_box.h"
#include "optimization/damped_search.h"
#include "bindings/poll.h"
#include "core/reduction.h"
#include <tuple>

namespace optomech::optimization {
// Displacement interval that leaves a target in tolerance. A spread,
// coupling or dark port uses a norm, other targets bound each component.
inline std::pair<double,double> holds_target(const double* r,const double* g,std::size_t n,bool quadratic) {
    const auto inf=std::numeric_limits<double>::infinity(),nan=std::numeric_limits<double>::quiet_NaN();
    if (quadratic) {
        auto dot=[&](auto x,auto y) {return reduction::sum(0,n,[&](auto j){return x[j]*y[j];});};
        const double a=dot(g,g),b=dot(r,g),c=dot(r,r)-1;
        if (c>0) return {nan,nan};
        if (a<1e-30) return {-inf,inf};
        const double root=std::sqrt(b*b-a*c);
        return {(-b-root)/a,(-b+root)/a};
    }
    double lo=-inf,hi=inf;
    for (std::size_t i=0;i<n;++i) {
        if (std::abs(r[i])>1) return {nan,nan};
        if (std::abs(g[i])<=1e-30) continue;
        const double a=(-1-r[i])/g[i],b=(1-r[i])/g[i];
        lo=std::max(lo,std::min(a,b));
        hi=std::min(hi,std::max(a,b));
    }
    return {lo,hi};
}

// Reuse the prescription active set, including release of variables
// whose multiplier changed sign after a neighbour hit its stop.
inline std::pair<Point,double> bench_step(const Point& h,const Point& g,const Point& lo,
                                          const Point& hi,double damping) {
    const auto n=g.size();
    if (!n || n>4096 || h.size()!=n*n || lo.size()!=n || hi.size()!=n)
        throw std::invalid_argument("Inconsistent bench model");
    Point diagonal(n);
    for (std::size_t i=0;i<n;++i) {
        if (!(lo[i]<=0 && hi[i]>=0)) throw std::invalid_argument("Invalid bench step bounds");
        diagonal[i]=std::max(h[i*n+i],1e-12);
    }
    auto p=om::ordered::box_step(h,diagonal,g,lo,hi,damping,true);
    double predicted=0;
    for (std::size_t i=0;i<n;++i) {
        double row=0;
        for (std::size_t j=0;j<n;++j) row+=h[i*n+j]*p[j];
        predicted-=p[i]*(g[i]+.5*row);
    }
    return {std::move(p),std::max(0.,predicted)};
}

struct Residual {
    Point values,errors;
    double power=0;
    bool quadratic=false;

    static double dot(const Point& a,const Point& b) {
        return reduction::sum(0,a.size(),[&](auto k){return a[k]*b[k];});
    }
    bool met(const Point& r) const {
        return quadratic ? dot(r,r)<=1 : std::all_of(r.begin(),r.end(),[](double x){return std::abs(x)<=1;});
    }
};

struct Trial {
    std::vector<Residual> blocks;
    double merit() const {
        double total=0;
        for (const auto& b:blocks) total+=Residual::dot(b.errors,b.errors);
        return blocks.empty() ? std::numeric_limits<double>::infinity() : std::sqrt(total);
    }
};

template<class Observation>
struct Alignment {
    Point x,scale,lo,hi,history;
    std::string status;
    Trial initial;
    Observation current;
    std::vector<Point> jacobian;

    // The evaluator owns the ray matching policy. Columns may use fewer
    // common samples than a complete trial, but retain the base row layout.
    template<class Evaluate,class Derivative,class Rejected>
    void solve(int maximum,Evaluate evaluate,Derivative derivative,Rejected rejected) {
        const auto n=x.size();
        initial=current=evaluate(x,true);
        Observation candidate;
        Point next,h,g;
        if (!std::isfinite(initial.merit())) throw std::invalid_argument("No finite initial merit");
        auto slopes=[&] {
            jacobian.clear();
            for (std::size_t i=0;i<n;++i) {
                auto probe=x;
                const double room=hi[i]-x[i],back=x[i]-lo[i];
                const double step=room>=1e-5 || room>=back ? std::min(room,1e-5) : -std::min(back,1e-5);
                probe[i]=std::clamp(x[i]+step,lo[i],hi[i]);
                const double delta=probe[i]-x[i];
                if (!delta) throw std::invalid_argument("No representable probe inside the bench bounds");
                auto& column=jacobian.emplace_back(derivative(current,probe));
                for (auto& a:column) {
                    a=(a/delta)*scale[i];
                    if (!std::isfinite(a)) throw std::invalid_argument("Unresolved derivative");
                }
            }
        };
        auto linearize=[&](double merit,bool* free) -> std::string {
            slopes();
            Point r;
            for (const auto& b:current.blocks) r.insert(r.end(),b.errors.begin(),b.errors.end());
            double max_slope=0;
            g.clear();
            for (std::size_t i=0;i<n;++i) {
                if (jacobian[i].size()!=r.size()) throw std::invalid_argument("Inconsistent merit rows");
                for (auto a:jacobian[i]) max_slope=std::max(max_slope,std::abs(a));
                const double d=Residual::dot(jacobian[i],r);
                free[i]=true;
                g.push_back(d);
            }
            if (max_slope<1e-9) return "no_slope";
            const auto m=n;
            h.resize(m*m);
            for (std::size_t i=0;i<m;++i) for (std::size_t j=0;j<=i;++j)
                h[i*m+j]=h[j*m+i]=Residual::dot(jacobian[i],jacobian[j]);
            const auto step=damped_step(h,g,0.);
            double change=Residual::dot(g,step);
            for (std::size_t i=0;i<m;++i)
                change+=.5*step[i]*reduction::sum(0,m,[&](auto j){return h[i*m+j]*step[j];});
            const double gain=std::max(0.,-change);
            if (gain>=1e-4*merit*merit) return {};
            if (gain<1e-7*merit*merit) return "converged";
            std::size_t start=0;
            for (const auto& b:current.blocks) {
                if (!b.met(b.errors)) {
                    auto predicted=b.errors;
                    for (std::size_t i=0;i<m;++i) for (std::size_t j=0;j<predicted.size();++j)
                        predicted[j]+=step[i]*jacobian[i][start+j];
                    if (b.met(predicted)) return {};
                }
                start+=b.errors.size();
            }
            return "converged";
        };
        auto score=[&](const Point& trial) {
            next=trial;
            candidate=evaluate(trial,true);
            return candidate.merit();
        };
        auto accept=[&] { x=next;current=std::move(candidate);jacobian.clear(); };
        auto step=[&](double damping) {
            Point lower(n),upper(n);
            for (std::size_t i=0;i<n;++i) {
                lower[i]=(lo[i]-x[i])/scale[i];
                upper[i]=(hi[i]-x[i])/scale[i];
            }
            return bench_step(h,g,lower,upper,damping);
        };
        std::tie(history,status)=placement_search(x,lo.data(),hi.data(),scale.data(),initial.merit(),maximum,
                                                 linearize,step,score,[](int){return true;},accept,rejected);
        if (jacobian.empty()) slopes();
        std::size_t offset=0;
        for (const auto& b:current.blocks) {
            if (status=="converged" && !b.met(b.errors)) {
                double largest=0;
                for (const auto& column:jacobian) for (std::size_t i=0;i<b.errors.size();++i)
                    largest=std::max(largest,std::abs(column.at(offset+i)));
                if (largest<1e-9) status="no_slope";
            }
            offset+=b.errors.size();
        }
    }
};
}
