#pragma once
#include "ordered_solve.h"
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
    const auto v=symmetric_axes(a,n);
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

inline double spectral_target(const Column& h,const Column& d,const Column& g,double merit) {
    constexpr double skip=std::numeric_limits<double>::infinity();
    const auto n=g.size();
    if (n<3) return skip;
    Column w(n),a(n*n);
    for (std::size_t i=0;i<n;++i) w[i]=std::sqrt(d[i]);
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
                       const Column& lo,const Column& hi,double damping) {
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
            const auto z=optomech::optimization::damped_step(matrix,gradient,damping,symmetric_step,.1);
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
