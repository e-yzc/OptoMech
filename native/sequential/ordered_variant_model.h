#pragma once
#include "sequential/ordered_box.h"
#include "sequential/ordered_normal.h"
#include "core/parallel.h"
#include "core/reduction.h"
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
} // namespace om::ordered
