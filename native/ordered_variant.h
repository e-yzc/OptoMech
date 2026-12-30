#pragma once
#include "ordered_box.h"
#include "parallel.h"
#include "reduction.h"
#include <optional>
#include <string>

namespace om::ordered {
namespace variant {
constexpr double missing=std::numeric_limits<double>::quiet_NaN();
struct Attempt {
    int attempt=0;
    double damping=0, pred=missing, raw=missing, corrected=missing, secant=missing, rho=missing;
    bool accepted=false;
};
struct State : Attempt {
    int iteration=0, trigger=0;
    double gate=missing;
    bool low=false, used=false, converged=false;
    const char* status="budget";
};

inline double checked(double value) {
    if (!std::isfinite(value)) throw std::invalid_argument("Non-finite sequential least-squares model");
    return value;
}

using optomech::reduction::dot;

inline double squared(const Column& a) {
    return checked(dot(a.data(),a.data(),a.size()));
}

// One model per accepted point. The first column is the residual. The remaining
// columns are scaled in place exactly once, and remain fixed through retries.
struct Model {
    const Column& lo;
    const Column& hi;
    const Column& scale;
    const double* r;
    std::size_t n,rows,workers;
    Column g,a,b,H,D;
    double gradient=0;

    const double* jac(std::size_t i) const {return r+(i+1)*rows;}

    template<class Design>
    Model(const Design& design, const Column& x, Column& data):
        lo(design.lo),hi(design.hi),scale(design.scale),r(data.data()),
        n(x.size()),rows(design.rows),workers(design.workers),g(n),a(n),b(n) {
        if (!n || n>4096) throw std::invalid_argument("Invalid sequential model dimension");
        for (std::size_t i=0;i<n;++i) {
            if (!(scale[i]>0 && std::isfinite(scale[i])))
                throw std::invalid_argument("Invalid sequential variable range");
            auto col=data.data()+(i+1)*rows;
            for (std::size_t j=0;j<rows;++j) col[j]*=scale[i];
            g[i]=checked(dot(col,r,rows));
            a[i]=(lo[i]-x[i])/scale[i];
            b[i]=(hi[i]-x[i])/scale[i];
            if (!((x[i]==lo[i] && g[i]>0) || (x[i]==hi[i] && g[i]<0)))
                gradient=std::max(gradient,std::abs(g[i]));
        }
        if (gradient<=1e-14) return;
        H.resize(n*n);
        D.resize(n);
        // Pair long and short rows of the triangle to balance workers without
        // changing any dot product's reduction order.
        auto row=[&](std::size_t i) {
            for (std::size_t j=0;j<=i;++j)
                H[i*n+j]=H[j*n+i]=dot(jac(i),jac(j),rows);
        };
        parallel_for((n+1)/2,n*n*rows<262144 ? 1 : workers,[&](std::size_t first,std::size_t end) {
            for (auto i=first;i<end;++i) {
                row(i);
                if (i!=n-1-i) row(n-1-i);
            }
        });
        for (std::size_t i=0;i<n;++i) D[i]=std::max(checked(H[i*n+i]),1e-12);
    }

    Column step(double damping) const {return box_step(H,D,g,a,b,damping);}

    Column apply(const Column& p) const {
        Column out(rows);
        for (std::size_t i=0;i<n;++i) {
            const auto* col=jac(i);
            for (std::size_t j=0;j<rows;++j) out[j]+=p[i]*col[j];
        }
        return out;
    }

    double remainder(const Column& p) const {
        auto out=apply(p);
        for (std::size_t j=0;j<rows;++j) out[j]+=r[j];
        return squared(out);
    }

    double prediction(const Column& p) const {
        double linear=-2*dot(g.data(),p.data(),n);
        double quadratic=optomech::reduction::sum(0,n,[&](auto i){
            return p[i]*dot(H.data()+i*n,p.data(),n);
        });
        return checked(linear-quadratic);
    }

    Column correction(const Column& y,const Column& raw,const Column& p,double pred) const {
        auto error=apply(p);
        for (std::size_t j=0;j<rows;++j) error[j]=raw[j]-r[j]-error[j];
        if (std::sqrt(squared(error))<=1e-5*std::sqrt(pred)) return {};
        Column d(n);
        for (std::size_t i=0;i<n;++i) {
            d[i]=-dot(jac(i),error.data(),rows)/D[i];
            if ((y[i]==lo[i] && d[i]<0) || (y[i]==hi[i] && d[i]>0)) d[i]=0;
        }
        auto h=apply(d);
        const auto den=squared(h);
        if (den<=0) return {};
        const double factor=-dot(error.data(),h.data(),rows)/den;
        for (auto& v:d) v*=factor;
        if (std::sqrt(squared(d))>.5*std::sqrt(squared(p))) return {};
        for (std::size_t i=0;i<n;++i) d[i]=std::clamp(y[i]+scale[i]*d[i],lo[i],hi[i]);
        return d;
    }

    Column secant(const Column& y,const Column& z,const Column& raw,const Column& corrected,
                  double score,double pred) const {
        Column diff(rows);
        for (std::size_t j=0;j<rows;++j) diff[j]=corrected[j]-raw[j];
        const double den=squared(diff);
        if (den<=1e-30 || den<=std::numeric_limits<double>::epsilon()*score) return {};
        const double t=-dot(corrected.data(),diff.data(),rows)/den;
        if (!(0<std::abs(t) && std::abs(t)<=.5 && den*t*t>.01*pred)) return {};
        Column probe(n);
        for (std::size_t i=0;i<n;++i) probe[i]=std::clamp(z[i]+t*(z[i]-y[i]),lo[i],hi[i]);
        return probe;
    }
};
}

// The optional observer borrows coordinates only during the call. Production
// callers compile out observation and retain no trial history.
struct VariantEvent : variant::State {
    const char* kind;
    const Column& x;
    double merit;
};
struct IgnoreVariant { void operator()(const VariantEvent&) const {} };

template<class Design, class Observer=IgnoreVariant>
std::pair<Column,std::string> solve_variant(const Design& design,Observer&& observe={}) {
    auto x=design.initial;
    auto block=design.start_search();
    using Block=decltype(block);
    auto score=[&](const Block& v){
        return variant::checked(variant::dot(v.data.data(),v.data.data(),design.rows));
    };
    double merit=score(block), damping=1e-3;
    const double initial=merit;
    int rejected=0;
    variant::State s;
    auto emit=[&](const char* kind,const Column& point,double value) {
        observe(VariantEvent{s,kind,point,value});
    };
    auto probe=[&](const char* kind,const Column& point,double& value) -> std::optional<Block> {
        if (point.empty()) return {};
        try {
            auto trial=design.evaluate(point,false);
            value=score(trial);
            emit(kind,point,value);
            return trial;
        } catch (const std::invalid_argument&) {
            ++rejected;
            return {};
        }
    };
    emit("initial",x,merit);
    const int cap=design.spec.max_iterations;
    for (int cycle=1;cycle<=cap && !design.target_met(block.measured);++cycle) {
        s.iteration=cycle;
        if (merit<=1e-24) {s.converged=true; s.status="merit"; break;}
        if (cycle==3 && !s.trigger) damping/=30;
        const variant::Model model(design,x,block.data);
        if (model.gradient<=1e-14) {s.converged=true; s.status="gradient"; break;}
        std::optional<double> restore;
        if (!s.trigger && x.size()>=3) {
            const auto target=spectral_target(model.H,model.D,model.g,merit);
            if (target<damping) {
                restore=damping;
                damping=target;
                s.trigger=cycle;
            }
        }
        // Cache both comparisons. The speculative first attempt supersedes
        // the spectral restore point, never the adjusted ordinary step.
        Column regular,low;
        const double ordinary=damping;
        if (cycle==1) {
            try {
                regular=model.step(ordinary);
                low=model.step(1e-10);
                s.gate=model.remainder(low)/std::max(1e-30,model.remainder(regular));
                if (s.gate<.5) {
                    s.low=true;
                    restore=ordinary;
                    damping=1e-10;
                }
            } catch (const std::invalid_argument&) {
                if (regular.empty() && !restore) throw;
            }
        }
        bool stop=false;
        for (int k=1;k<=12;++k) {
            if (k==2 && restore) damping=*restore;
            static_cast<variant::Attempt&>(s)={k,damping};
            const bool fallback=k==1 && restore.has_value();
            const bool special=cycle==1 && s.low && k==1;
            auto attempt=[&]() {
                Column p;
                try {
                    if (special) p=std::move(low);
                    else if (damping==ordinary && !regular.empty()) p=std::move(regular);
                    else p=model.step(damping);
                } catch (const std::invalid_argument&) {
                    if (fallback) return;
                    throw;
                }
                Column y(x.size());
                double largest=0;
                for (std::size_t i=0;i<x.size();++i) {
                    y[i]=std::clamp(x[i]+model.scale[i]*p[i],model.lo[i],model.hi[i]);
                    if (p[i]==model.a[i]) y[i]=model.lo[i];
                    if (p[i]==model.b[i]) y[i]=model.hi[i];
                    p[i]=(y[i]-x[i])/model.scale[i];
                    largest=std::max(largest,std::abs(p[i]));
                }
                if (largest<1e-10) {
                    if (!fallback) {stop=true; s.converged=k==1; s.status="step";}
                    return;
                }
                s.pred=model.prediction(p);
                if (s.pred<=0) return;
                auto winner=probe("raw",y,s.raw);
                if (!winner) return;
                double best=s.raw;
                if (special) {
                    if ((merit-best)/s.pred<=.75) return;
                } else {
                    auto z=model.correction(y,winner->data,p,s.pred);
                    auto alt=probe("corrected",z,s.corrected);
                    if (alt && s.corrected<best) {
                        auto q=model.secant(y,z,winner->data,alt->data,best,s.pred);
                        y=std::move(z);
                        winner=std::move(alt);
                        best=s.corrected;
                        auto sec=probe("secant",q,s.secant);
                        if (sec && s.secant<best) {
                            y=std::move(q);
                            winner=std::move(sec);
                            best=s.secant;
                        }
                    }
                }
                s.rho=(merit-best)/s.pred;
                if (best>=merit) return;
                const bool done=merit-best<1e-10*merit || best<=1e-24;
                if (!done && cycle<cap && !design.target_met(winner->measured)) {
                    try { *winner=design.evaluate(y,true,std::move(*winner)); }
                    catch (const std::invalid_argument&) {++rejected; return;}
                }
                // The accepted point is immutable until its derivatives validate.
                x=std::move(y);
                block=std::move(*winner);
                merit=best;
                s.used|=special;
                s.accepted=true;
                s.converged=done;
                if (done) s.status="decrease";
                emit("accepted",x,merit);
                if (s.rho>.75) damping=std::max(1e-12,damping/3);
                else if (s.rho<.25) damping*=4;
            };
            attempt();
            emit("attempt",x,merit);
            if (s.accepted || stop) break;
            damping*=10;
        }
        if (!s.accepted && !stop) s.status="failed search";
        if (!s.accepted || s.converged) break;
    }
    if (design.target_met(block.measured)) s.status="target";
    emit("stop",x,merit);
    return {x,design.report(x,block.measured,s.converged,s.iteration,rejected,initial,merit)};
}
}
