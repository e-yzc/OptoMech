#pragma once
#include "sequential/ordered_solve.h"
#include "core/reduction.h"
#include <array>

namespace om::ordered {
using Column=std::vector<double>;

// Diagonalize a real symmetric model by cyclic Jacobi rotations. Only the
// upper triangle is live. The corresponding unit eigenvectors are rows of v.
inline Column symmetric_axes(Column& a,std::size_t n) {
    constexpr double eps=std::numeric_limits<double>::epsilon();
    Column v(n*n);
    for (std::size_t i=0;i<n;++i) v[i*n+i]=1.;
    for (int sweep=0;sweep<64;++sweep) {
        bool changed=false;
        for (std::size_t i=0;i<n;++i) for (std::size_t j=i+1;j<n;++j) {
            double &x=a[i*n+i],&y=a[j*n+j],&z=a[i*n+j];
            if (std::abs(z)<=eps*std::max(eps,std::sqrt(std::abs(x*y)))) continue;
            const double diff=y-x, twice=2*z;
            const double t=twice/(diff+std::copysign(std::hypot(diff,twice),diff));
            const double c=1/std::sqrt(1+t*t),s=c*t;
            auto rotate=[&](double& left,double& right) {
                const double tmp=c*left-s*right;
                right=s*left+c*right;
                left=tmp;
            };
            x-=t*z;
            y+=t*z;
            z=0.;
            for (std::size_t k=0;k<i;++k) rotate(a[k*n+i],a[k*n+j]);
            for (std::size_t k=i+1;k<j;++k) rotate(a[i*n+k],a[k*n+j]);
            for (std::size_t k=j+1;k<n;++k) rotate(a[i*n+k],a[j*n+k]);
            for (std::size_t k=0;k<n;++k) rotate(v[i*n+k],v[j*n+k]);
            changed=true;
        }
        if (!changed) return v;
    }
    throw std::invalid_argument("Sequential symmetric eigensystem did not converge");
}

#ifdef OM_ORDERED_LAPACK
Column lapack_axes(Column& a,std::size_t n);
#endif

// A symmetric matrix has singular values |mu|. Truncate the damped
// subproblem itself at the lstsq cutoff without squaring its condition.
inline Column symmetric_step(Column a,const Column& g) {
    const auto n=g.size();
    double scale=0.;
    for (double x:a) {
        if (!std::isfinite(x)) throw std::invalid_argument("Invalid sequential model");
        scale=std::max(scale,std::abs(x));
    }
    Column p(n);
    if (!scale) return p;
    for (double& x:a) x/=scale;
    Column v;
#ifdef OM_ORDERED_LAPACK
    v=lapack_axes(a,n);
#endif
    if (v.empty()) v=symmetric_axes(a,n);
    double largest=0.;
    for (std::size_t j=0;j<n;++j) largest=std::max(largest,std::abs(a[j*n+j]));
    const double cutoff=n*std::numeric_limits<double>::epsilon()*largest;
    for (std::size_t j=0;j<n;++j) {
        const double mu=a[j*n+j];
        if (std::abs(mu)<=cutoff) continue;
        double dot=0.;
        for (std::size_t i=0;i<n;++i) dot+=v[j*n+i]*g[i];
        const double coeff=-dot/mu/scale;
        for (std::size_t i=0;i<n;++i) p[i]+=coeff*v[j*n+i];
    }
    return p;
}

// The rank-aware fallback receives an already damped matrix. Equilibrate
// before applying the singular-value cutoff so that weakly scaled but
// independent columns survive. The ordinary Cholesky path is unchanged.
inline Column equilibrated_step(Column a,const Column& g) {
    const auto n=g.size();
    Column w(n),b(n);
    for (std::size_t i=0;i<n;++i) {
        w[i]=std::sqrt(a[i*n+i]);
        if (!(w[i]>0)) return symmetric_step(std::move(a),g);
        b[i]=g[i]/w[i];
    }
    for (std::size_t i=0;i<n;++i)
        for (std::size_t j=0;j<n;++j) a[i*n+j]=a[i*n+j]/w[i]/w[j];
    auto z=symmetric_step(std::move(a),b);
    for (std::size_t i=0;i<n;++i) z[i]/=w[i];
    return z;
}

namespace variant {
// A small gradient can skip formation of H. Still check that each movable
// coordinate affects the residual before reporting convergence.
template<class Model>
bool visible(const Model& model) {
    for (std::size_t i=0;i<model.n;++i) {
        if (model.a[i]==model.b[i]) continue;
        const double h=model.H.empty() ? optomech::reduction::dot(model.jac(i),model.jac(i),model.rows)
                                       : model.H[i*model.n+i];
        if (!(h>0 && std::isfinite(h))) return false;
    }
    return true;
}

template<class Model>
std::vector<std::size_t> free_columns(const Model& model) {
    std::vector<std::size_t> free;
    for (std::size_t i=0;i<model.n;++i) {
        if ((model.a[i]==0 && model.g[i]>0) || (model.b[i]==0 && model.g[i]<0)) continue;
        free.push_back(i);
    }
    return free;
}

// Use the normalized Gram matrix for a cheap independence check. Small
// Cholesky pivots require inspecting the Jacobian itself.
template<class Model>
bool resolved_free_columns(const Model& model,const std::vector<std::size_t>& free) {
    const auto m=free.size(),n=model.n;
    if (!m || m>128) return false;
    const auto& h=model.H;
    Column l(m*m);
    for (std::size_t i=0;i<m;++i) {
        const auto u=free[i];
        if (!(h[u*n+u]>0)) return false;
        for (std::size_t j=0;j<=i;++j) {
            const auto v=free[j];
            double pivot=h[u*n+v]/std::sqrt(h[u*n+u])/std::sqrt(h[v*n+v]);
            for (std::size_t k=0;k<j;++k) pivot-=l[i*m+k]*l[j*m+k];
            if (i==j) {
                if (!(pivot>1e-10)) return false;
                l[i*m+i]=std::sqrt(pivot);
            } else l[i*m+j]=pivot/l[j*m+j];
        }
    }
    return true;
}

template<class Model>
bool resolved_free_columns(const Model& model) {
    return resolved_free_columns(model,free_columns(model));
}

// A failed audit can supply a bounded recovery step. The caller must
// evaluate that step against the nonlinear objective before accepting it.
template<class Model>
bool audit(const Model& model,double merit,Column& recovery) {
    using optomech::reduction::dot;
    const auto free=free_columns(model);
    const auto m=free.size(),n=model.n,rows=model.rows;
    if (!m) return true;
    double peak=0;
    for (auto i:free) {
        const double h=model.H[i*n+i];
        if (!(h>0)) return false;
        peak=std::max(peak,std::abs(model.g[i])/std::sqrt(h*merit));
    }
    if (resolved_free_columns(model,free)) return peak<=1e-5;

    // Reorthogonalized modified Gram-Schmidt, with a 64 MiB limit on Q.
    constexpr std::size_t max_entries=64*1024*1024/sizeof(double);
    if (m>128 || rows>max_entries/m) return false;
    Column q(rows*m),r(m*m),rhs(m);
    double projection=0;
    for (std::size_t j=0;j<m;++j) {
        auto* v=q.data()+j*rows;
        const auto i=free[j];
        const double norm=std::sqrt(model.H[i*n+i]);
        for (std::size_t l=0;l<rows;++l) v[l]=model.jac(i)[l]/norm;
        for (int pass=0;pass<2;++pass) for (std::size_t k=0;k<j;++k) {
            const auto* u=q.data()+k*rows;
            const double c=dot(u,v,rows);
            r[k*m+j]+=c;
            for (std::size_t l=0;l<rows;++l) v[l]-=c*u[l];
        }
        const double d=std::sqrt(dot(v,v,rows));
        if (!(d>8*std::numeric_limits<double>::epsilon())) return false;
        r[j*m+j]=d;
        for (std::size_t l=0;l<rows;++l) v[l]/=d;
        rhs[j]=-dot(v,model.r,rows);
        projection+=rhs[j]*rhs[j];
    }
    if (projection<=1e-10*merit) return true;
    recovery.assign(n,0.);
    for (std::size_t j=m;j-->0;) {
        for (std::size_t k=j+1;k<m;++k) rhs[j]-=r[j*m+k]*rhs[k];
        rhs[j]/=r[j*m+j];
        const auto i=free[j];
        recovery[i]=std::clamp(rhs[j]/std::sqrt(model.H[i*n+i]),model.a[i],model.b[i]);
    }
    return false;
}
} // namespace variant

// For a normalized Gram matrix, interlacing bounds the second eigenvalue
// below by the smaller eigenvalue of any principal 2x2 block. The trace
// bounds the largest above. A single witness rules out spectral damping.
// Probe only pairs with the strongest diagonal, leaving uncertain cases to
// the original eigensolver (including a 1% margin at the ratio threshold).
inline bool excludes_spectral_target(const Column& h,const Column& w) {
    const auto n=w.size();
    double trace=0.,largest=0.;
    std::size_t anchor=0;
    for (std::size_t i=0;i<n;++i) {
        const double x=h[i*n+i]/w[i]/w[i];
        trace+=x;
        if (x>largest) {largest=x;anchor=i;}
    }
    if (!(trace>0. && std::isfinite(trace))) return false;
    for (std::size_t j=0;j<n;++j) if (j!=anchor) {
        const double y=h[j*n+j]/w[j]/w[j];
        const double z=h[anchor*n+j]/w[anchor]/w[j];
        const double lower=.5*(largest+y-std::hypot(largest-y,2*z));
        if (lower>1.01e-5*trace) return true;
    }
    return false;
}

inline double spectral_target(const Column& h,const Column& d,const Column& g,double merit) {
    constexpr double skip=std::numeric_limits<double>::infinity();
    const auto n=g.size();
    if (n<3) return skip;
    Column w(n);
    for (std::size_t i=0;i<n;++i) w[i]=std::sqrt(d[i]);
    if (excludes_spectral_target(h,w)) return skip;
    Column a(n*n);
    for (std::size_t i=0;i<n;++i) for (std::size_t j=i;j<n;++j)
        a[i*n+j]=h[j*n+i]/w[j]/w[i];
    const auto v=symmetric_axes(a,n);
    std::array<std::size_t,3> top{n,n,n};
    for (std::size_t i=0;i<n;++i) {
        auto k=i;
        for (auto& j:top) if (k!=n && (j==n || a[k*n+k]>a[j*n+j])) std::swap(k,j);
    }
    const auto mu=[&](std::size_t i) { return a[top[i]*(n+1)]; };
    if (!(mu(1)>100*std::numeric_limits<double>::epsilon()*mu(0) &&
          mu(1)<1e-5*mu(0) && std::max(0.,mu(2))<1e-5*mu(1))) return skip;
    const auto projection=[&](std::size_t j) {
        double dot=0.;
        for (std::size_t i=0;i<n;++i) dot+=v[top[j]*n+i]*(g[i]/w[i]);
        return std::abs(dot)/std::sqrt(mu(j)*merit);
    };
    return projection(0)<.01 && projection(1)>.95 ? std::max(1e-12,.4*mu(1)) : skip;
}

inline Column box_step(const Column& h,const Column& d,const Column& g,
                       const Column& lo,const Column& hi,double damping,bool equilibrate=false,
                       bool limit_rank_work=false) {
    const auto n=g.size();
    Column p(n),matrix,gradient;
    std::vector<int> fixed(n);
    std::vector<std::size_t> free;
    double scale=1.;
    for (std::size_t i=0;i<n;++i) {
        if (lo[i]==0 && g[i]>0) fixed[i]=-1;
        if (hi[i]==0 && g[i]<0) fixed[i]=1;
        scale=std::max(scale,std::abs(g[i]));
    }
    for (std::size_t pass=0;pass<10*n+50;++pass) {
        free.clear();
        for (std::size_t i=0;i<n;++i) if (!fixed[i]) free.push_back(i);
        if (!free.empty()) {
            // Off-diagonal entries are unchanged by damping. The free
            // gradient includes all previously pinned displacements.
            matrix.clear();
            gradient.clear();
            for (auto i:free) {
                double offset=0.;
                for (std::size_t j=0;j<n;++j) if (fixed[j]) offset+=h[i*n+j]*p[j];
                gradient.push_back(g[i]+offset);
                for (auto j:free) matrix.push_back(h[i*n+j]);
            }
            // Use Cholesky only when its condition bound guarantees that
            // every singular value clears the rank cutoff by a factor of ten.
            // Large speculative active sets can trigger a cubic eigensolve
            // on every bound hit. Decline only that optional candidate, never
            // return a partially solved step. Keep small rank solves available.
            auto fallback=equilibrate ? equilibrated_step : symmetric_step;
            if (limit_rank_work && free.size()>=32)
                fallback=[](Column,const Column&) {return Column{};};
            const auto z=optomech::optimization::damped_step(matrix,gradient,damping,fallback,.1);
            if (z.empty()) return {};
            double alpha=std::numeric_limits<double>::infinity();
            std::size_t hit=n;
            for (std::size_t k=0;k<free.size();++k) {
                if (!std::isfinite(z[k])) throw std::invalid_argument("Non-finite sequential step");
                const auto i=free[k];
                const auto bound=std::clamp(z[k],lo[i],hi[i]);
                if (z[k]==bound) continue;
                const double t=(bound-p[i])/(z[k]-p[i]);
                if (t<alpha) { alpha=t; hit=k; }
            }
            if (hit!=n) {
                for (std::size_t k=0;k<free.size();++k) {
                    const auto i=free[k];
                    p[i]=std::clamp(p[i]+alpha*(z[k]-p[i]),lo[i],hi[i]);
                }
                const auto j=free[hit];
                fixed[j]=z[hit]<lo[j] ? -1 : 1;
                p[j]=fixed[j]<0 ? lo[j] : hi[j];
                continue;
            }
            for (std::size_t k=0;k<free.size();++k) p[free[k]]=z[k];
        }
        double worst=1e-13*scale;
        std::size_t release=n;
        for (std::size_t i=0;i<n;++i) if (fixed[i]) {
            double dot=0.;
            for (std::size_t j=0;j<n;++j) dot+=(h[i*n+j]+(i==j ? damping*d[i] : 0.))*p[j];
            const double violation=fixed[i]*(dot+g[i]);
            if (!std::isfinite(violation)) throw std::invalid_argument("Non-finite sequential multiplier");
            if (violation>worst) { worst=violation; release=i; }
        }
        if (release==n) return p;
        fixed[release]=0;
    }
    throw std::invalid_argument("Sequential active set did not converge");
}
}
