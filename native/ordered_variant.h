#pragma once
#include "ordered_box.h"
#include "ordered_normal.h"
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
    Replay replay;
    double gradient=0;

    const double* jac(std::size_t i) const {return r+(i+1)*rows;}

    template<class Design,class Block>
    Model(const Design& design, const Column& x, Block& block):
        lo(design.lo),hi(design.hi),scale(design.scale),r(block.data.data()),
        n(x.size()),rows(design.rows),workers(design.workers),g(n),a(n),b(n),replay(block.replay) {
        if (!n || n>4096) throw std::invalid_argument("Invalid sequential model dimension");
        for (auto v:scale) if (!(v>0 && std::isfinite(v)))
            throw std::invalid_argument("Invalid sequential variable range");
        auto products=std::move(block.normal);
        if (!replay) {
            auto& data=block.data;
            const bool tiled=n>=24 && n<=256 && rows>=8192;
            parallel_for(n,tiled ? workers : 1,[&](auto first,auto last) {
                for (auto i=first;i<last;++i) {
                    auto col=data.data()+(i+1)*rows;
                    for (std::size_t j=0;j<rows;++j) col[j]*=scale[i];
                    if (!tiled) g[i]=dot(col,r,rows);
                }
            });
            if (tiled) {
                NormalTree tree(rows,n,workers,true);
                tree.add(data.data(),rows);
                products=tree.finish();
            }
        }
        if (!products.empty()) H.assign(products.begin()+n,products.end());
        for (std::size_t i=0;i<n;++i) {
            g[i]=checked(products.empty() ? g[i] : products[i]);
            a[i]=(lo[i]-x[i])/scale[i];
            b[i]=(hi[i]-x[i])/scale[i];
            if (!((x[i]==lo[i] && g[i]>0) || (x[i]==hi[i] && g[i]<0)))
                gradient=std::max(gradient,std::abs(g[i]));
        }
        if (gradient<=1e-14) return;
        if (H.empty()) dense_gram();
        D.resize(n);
        for (std::size_t i=0;i<n;++i) D[i]=std::max(checked(H[i*n+i]),1e-12);
    }

    void dense_gram() {
        H.resize(n*n);
        // Pair long and short rows of the triangle to balance workers without
        // changing any dot product's reduction order.
        auto row=[&](std::size_t i) {
            std::size_t j=0;
            if (rows>=128) for (;j<i;j+=2) {
                const auto pair=dot_pair(jac(i),jac(j),jac(j+1),rows);
                H[i*n+j]=H[j*n+i]=pair.x;
                H[i*n+j+1]=H[(j+1)*n+i]=pair.y;
            }
            for (;j<=i;++j) H[i*n+j]=H[j*n+i]=dot(jac(i),jac(j),rows);
        };
        parallel_for((n+1)/2,n*n*rows<262144 ? 1 : workers,[&](std::size_t first,std::size_t end) {
            for (auto i=first;i<end;++i) {
                row(i);
                if (i!=n-1-i) row(n-1-i);
            }
        });
    }

    Column step(double damping,bool trust,bool limit_rank_work=false) const {
        return box_step(H,D,g,a,b,damping,trust,limit_rank_work);
    }

    Column point(const Column& x,const Column& p,double factor=1.) const {
        Column y(n);
        for (std::size_t i=0;i<n;++i)
            y[i]=std::clamp(x[i]+scale[i]*p[i]*factor,lo[i],hi[i]);
        return y;
    }

    double extent(const Column& x,const Column& y) const {
        double size=0;
        for (std::size_t i=0;i<n;++i) size=std::max(size,std::abs((y[i]-x[i])/scale[i]));
        return size;
    }

    Column apply(const Column& p) const {
        Column out(rows);
        auto panel=[&](std::size_t offset,std::size_t count,const double* data) {
            for (std::size_t i=0;i<n;++i) {
                const auto* col=data+(i+1)*count;
                for (std::size_t j=0;j<count;++j) out[offset+j]+=p[i]*col[j];
            }
        };
        if (replay) replay(panel);
        else panel(0,rows,r);
        return out;
    }

    Column residual(const Column& p) const {
        auto out=apply(p);
        for (std::size_t j=0;j<rows;++j) out[j]+=r[j];
        return out;
    }

    double remainder(const Column& p) const {return squared(residual(p));}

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
        if (replay) {
            NormalTree tree(rows,n,workers,false);
            replay([&](auto offset,auto count,const double* data) {
                tree.add(data,count,error.data()+offset);
            });
            d=tree.finish();
        }
        for (std::size_t i=0;i<n;++i) {
            d[i]=-(replay ? d[i] : dot(jac(i),error.data(),rows))/D[i];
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

// Only consulted for central models near a possible stop. Retry attempts
// share the rank audit, but the bounds depend on the proposed step.
struct Verification {
    bool audited=false,qualified=false,certified=false;
    Column recovery;
    double radius=1,local_gap=1,full_gap=1;

    bool qualify(const Model& model,double merit,const Column& p,double previous) {
        if (!audited) {
            qualified=audit(model,merit,recovery);
            audited=true;
        }
        if (certified) return true;
        if (!visible(model)) return false;
        // The tangent plane of ||r + Jp||² gives an upper bound on the
        // improvement over either the full box or its local intersection.
        const auto r=model.residual(p);
        double upper=merit-squared(r),local=upper;
        radius=std::max(1e-4,4*previous);
        for (double v:p) radius=std::max(radius,4*std::abs(v));
        for (std::size_t i=0;i<model.n;++i) {
            const double g=dot(model.jac(i),r.data(),model.rows);
            const double end=g>0 ? model.a[i] : model.b[i];
            upper+=2*g*(p[i]-end);
            local+=2*g*(p[i]-std::clamp(end,-radius,radius));
        }
        local_gap=local/merit;
        full_gap=upper/merit;
        if (upper>=-1e-12*merit && upper<=1e-8*merit) certified=qualified=true;
        return qualified;
    }

    bool local_candidate() const {
        return !qualified && radius<=.01 && local_gap>=-1e-12 && local_gap<=1e-10 &&
               full_gap>1e-8 && full_gap<=1e-7;
    }
};

inline bool stationary(const Model& model,double merit) {
    for (std::size_t i=0;i<model.n;++i) {
        const double g=model.g[i],h=model.H[i*model.n+i];
        if ((model.a[i]==0 && g>0) || (model.b[i]==0 && g<0)) continue;
        if (h>0 ? std::abs(g)/std::sqrt(h)/std::sqrt(merit)>1e-7 : g!=0) return false;
    }
    return true;
}
}

// The optional observer borrows coordinates only during the call. Production
// callers compile out observation and retain no trial history.
struct VariantEvent : variant::State {
    const char* kind;
    const Column& x;
    double merit;
    int rejected;
    const char* reason;
};
struct IgnoreVariant { void operator()(const VariantEvent&) const {} };

template<class Design, class Observer=IgnoreVariant>
std::pair<Column,std::string> solve_variant(const Design& design,Observer&& observe={},bool trust=false) {
    auto x=design.initial;
    using Block=decltype(design.start_search());
    bool forward=trust && design.limits.empty() && !design.spec.focal_constraint;
    const double cutoff=x.size()>=24 ? .0025 : .02;
    Column constant_column;
    auto refresh=[&](const Column& point,Block prior={}) {
        // The accepted trial has already passed all geometry and pupil
        // checks. Restore the unscaled column before Model scales it.
        if (!constant_column.empty() && prior.data.size()==design.rows) {
            prior.data.insert(prior.data.end(),constant_column.begin(),constant_column.end());
            return prior;
        }
        if (!trust) return design.linearize(point,std::move(prior));
        if (!forward) return design.evaluate(point,true,std::move(prior));
        try {
            return design.evaluate(point,true,std::move(prior),true);
        } catch (const std::invalid_argument&) {
            // A clipped or collapsed one-sided difference may still have
            // a usable central column. Rebuild the whole model consistently.
            forward=false;
            return design.evaluate(point,true);
        }
    };
    auto block=forward ? refresh(x) : design.start_search(!trust);
    if (block.constant_jacobian)
        constant_column.assign(block.data.begin()+design.rows,block.data.end());
    auto score=[&](const Block& v){
        return variant::checked(variant::dot(v.data.data(),v.data.data(),design.rows));
    };
    double merit=score(block), damping=1e-3;
    const double initial=merit;
    int rejected=0;
    variant::State s;
    auto emit=[&](const char* kind,const Column& point,double value) {
        observe(VariantEvent{s,kind,point,value,rejected,nullptr});
    };
    auto probe=[&](const char* kind,const Column& point,double& value) -> std::optional<Block> {
        if (point.empty()) return {};
        try {
            auto trial=design.evaluate(point,false);
            value=score(trial);
            emit(kind,point,value);
            return trial;
        } catch (const std::invalid_argument& error) {
            ++rejected;
            observe(VariantEvent{s,"rejected",x,merit,rejected,error.what()});
            return {};
        }
    };
    emit("initial",x,merit);
    double previous_step=1.; // Local termination requires a prior accepted step.
    const int cap=design.spec.max_iterations;
    for (int cycle=1;cycle<=cap && !design.target_met(block.measured);++cycle) {
        s.iteration=cycle;
        if (merit<=1e-24) {s.converged=true; s.status="merit"; break;}
        const bool central=trust && !forward;
        const auto entry_state=s;
        const double entry_damping=damping;
        auto confirm=[&] {
            // Replace this model in the same cycle. Only the accepted
            // point survives, never a tentative damping or stopping decision.
            forward=false;
            block=refresh(x,std::move(block));
            damping=entry_damping;
            s=entry_state;
            --cycle;
        };
        if (cycle==3 && !s.trigger) damping/=30;
        const variant::Model model(design,x,block);
        if (model.gradient<=1e-14) {
            if (trust && !central) {confirm(); continue;}
            s.converged=!trust || variant::visible(model);
            s.status=s.converged ? "gradient" : "stalled";
            break;
        }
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
                regular=model.step(ordinary,trust);
                // Keep the full comparison near stationarity and when the
                // ordinary model predicts almost perfect focus. In either
                // regime small differences can determine the next basin.
                const double ordinary_gain=model.prediction(regular);
                const bool limit_rank_work=ordinary_gain>1e-3*merit && ordinary_gain<(1.-1e-3)*merit;
                low=model.step(1e-10,trust,limit_rank_work);
                if (!low.empty()) {
                    s.gate=model.remainder(low)/std::max(1e-30,model.remainder(regular));
                    // Near a minimum both residual sums include the same irreducible
                    // blur. Compare the reducible part directly, without subtracting
                    // nearly equal sums. Require a meaningful gain and retain the
                    // ordinary step if the full trace disproves the prediction.
                    const double gain=model.prediction(low);
                    const bool local_gain=gain>1e-12*merit && gain<1e-3*merit &&
                                          gain>1.05*ordinary_gain;
                    if (s.gate<.5 || local_gain) {
                        s.low=true;
                        restore=ordinary;
                        damping=1e-10;
                    }
                }
            } catch (const std::invalid_argument&) {
                if (regular.empty() && !restore) throw;
            }
        }
        variant::Verification check;
        bool stop=false,stationary=false;
        const int entry_rejected=rejected;
        // Never replace the accepted state until the next model validates.
        auto accept=[&](Column& y,Block& winner,double best,bool done,bool local,bool special) {
            if (!done && cycle<cap && !design.target_met(winner.measured)) {
                try {winner=refresh(y,std::move(winner));}
                catch (const std::invalid_argument&) {++rejected; return false;}
            }
            if (trust) previous_step=model.extent(x,y);
            x=std::move(y);
            block=std::move(winner);
            merit=best;
            s.used|=special;
            s.accepted=true;
            // The local test cannot exclude coupled negative curvature.
            // Return the accepted point with a separate, provisional reason.
            s.converged=done && !local;
            s.status=local ? "local" : done ? "decrease" : "budget";
            stop=done;
            emit("accepted",x,merit);
            return true;
        };
        auto recover=[&](Column& y,std::optional<Block>& winner,double& best) {
            if (check.qualified || check.recovery.empty()) return false;
            auto q=model.point(x,check.recovery);
            double value=0;
            auto alt=probe("qr",q,value);
            if (!alt || best-value<=1e-10*merit) return false;
            best=value;
            winner=std::move(alt);
            y=std::move(q);
            return true;
        };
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
                    else p=model.step(damping,trust);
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
                    if (!fallback) {
                        if (central) check.qualify(model,merit,p,previous_step);
                        stop=true;
                        s.converged=k==1 && (!trust || check.qualified);
                        s.status=!trust || check.qualified ? "step" : "stalled";
                    }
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
                const bool ordinary_first=central && k==1 && !fallback && !special;
                if (ordinary_first && damping<=1e-6 && largest<=1e-6 &&
                    s.pred<=1e-12*merit && std::abs(merit-best)<=1e-12*merit)
                    stationary=variant::stationary(model,merit);
                if (best>=merit) {
                    if (central && k==1 && !fallback && s.pred<1e-10*merit && best-merit<1e-10*merit)
                        check.qualify(model,merit,p,previous_step);
                    return;
                }
                if (central && merit-best<1e-6*merit && !check.qualify(model,merit,p,previous_step) &&
                    recover(y,winner,best)) {
                    s.pred=merit-model.remainder(check.recovery);
                    s.rho=s.pred>0 ? (merit-best)/s.pred : 0.;
                }
                bool local=false;
                if (ordinary_first && rejected==entry_rejected && damping<=1e-6 &&
                    s.pred>0 && s.pred<=1e-10*merit && merit-best<1e-10*merit &&
                    check.local_candidate() && variant::visible(model)) {
                    // A failed or productive wider trial vetoes the local stop.
                    try {
                        auto wide=model.step(1e-12,true);
                        auto q=model.point(x,wide);
                        const double extent=model.extent(x,q);
                        if (extent>0 && extent<check.radius) q=model.point(x,wide,2*check.radius/extent);
                        double value=0;
                        local=extent>0 && probe("wide",q,value) && best-value<=1e-10*merit;
                    } catch (const std::invalid_argument&) {}
                }
                const bool done=local || best<=1e-24 ||
                    (merit-best<1e-10*merit && (!trust || (check.qualified && rejected==entry_rejected)));
                if (forward && (merit-best<cutoff*merit || largest<1e-4 ||
                                s.rho<.25 || s.rho>2 || cycle>=6)) forward=false;
                if (!accept(y,*winner,best,done,local,special)) return;
                if (s.rho>.75) damping=std::max(1e-12,damping/3);
                else if (s.rho<.25) damping*=4;
            };
            attempt();
            emit("attempt",x,merit);
            if (s.accepted || stop) break;
            damping*=10;
        }
        if (!s.accepted && trust && !central) {confirm(); continue;}
        if (!s.accepted && central) {
            Column y;
            std::optional<Block> winner;
            double best=merit;
            if (recover(y,winner,best) && accept(y,*winner,best,false,false,false)) {
                previous_step=1.; // Require an ordinary step before a local stop.
                continue;
            }
            if (stop && !s.converged && rejected==entry_rejected) {
                if (check.certified) {s.converged=true; s.status="verified";}
                else if (stationary && variant::resolved_free_columns(model)) {
                    s.converged=true;
                    s.status="stationary";
                }
            }
            if (!s.converged) s.status=!stop && check.qualified ? "failed search" : "stalled";
        } else if (!s.accepted && !stop) s.status="failed search";
        if (!s.accepted || stop) break;
    }
    if (design.target_met(block.measured)) s.status="target";
    emit("stop",x,merit);
    return {x,design.report(x,block.measured,s.converged,s.iteration,rejected,initial,merit,trust ? s.status : nullptr)};
}
}
