#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace optomech::optimization {
// One-sided Jacobi SVD of a small symmetric normal matrix. Orthogonalize
// the columns directly (never form A^T A). The rank policy matches lstsq
// with rcond=None. Near the cutoff the decomposition itself can decide
// which side of it a mode falls on, so defer ambiguous cases to LAPACK.
inline std::vector<double> minimum_norm(std::vector<double> a,const std::vector<double>& gradient) {
    const auto n=gradient.size();
    constexpr double eps=std::numeric_limits<double>::epsilon();
    constexpr const char* retry="Unresolved numerical rank requires the complete solver";
    if (!n || n>128 || a.size()!=n*n) throw std::invalid_argument(retry);
    double scale=0;
    for (double x:a) {
        if (!std::isfinite(x)) throw std::invalid_argument(retry);
        scale=std::max(scale,std::abs(x));
    }
    std::vector<double> step(n),v(n*n);
    if (!scale) return step;
    for (double& x:a) x/=scale;
    for (std::size_t i=0;i<n;++i) v[i*n+i]=1.;
    // a is symmetric on input. Store each rotated column contiguously.
    const auto dot=[&](const double* x,const double* y) {
        double sum=0;
        for (std::size_t i=0;i<n;++i) sum+=x[i]*y[i];
        return sum;
    };
    for (int sweep=0;;++sweep) {
        if (sweep==64) throw std::invalid_argument(retry);
        bool changed=false;
        for (std::size_t p=0;p<n;++p) for (std::size_t q=p+1;q<n;++q) {
            const auto *x=a.data()+p*n,*y=a.data()+q*n;
            const double xx=dot(x,x),yy=dot(y,y),xy=dot(x,y);
            if (std::min(xx,yy)<eps*eps || std::abs(xy)<=n*eps*std::sqrt(xx*yy)) continue;
            const double diff=yy-xx;
            const double t=2*xy/(diff+std::copysign(std::hypot(diff,2*xy),diff));
            const double c=1/std::sqrt(1+t*t),s=c*t;
            auto rotate=[&](double* b) {
                for (std::size_t i=0;i<n;++i) {
                    const double left=b[p*n+i],right=b[q*n+i];
                    b[p*n+i]=c*left-s*right;
                    b[q*n+i]=s*left+c*right;
                }
            };
            rotate(a.data());
            rotate(v.data());
            changed=true;
        }
        if (!changed) break;
    }
    std::vector<double> squared(n);
    for (std::size_t j=0;j<n;++j) squared[j]=dot(a.data()+j*n,a.data()+j*n);
    const double cutoff=n*eps*std::sqrt(*std::max_element(squared.begin(),squared.end()));
    for (std::size_t j=0;j<n;++j) {
        const double sigma=std::sqrt(squared[j]);
        if (sigma<cutoff*.5) continue;
        if (sigma<=cutoff*2) throw std::invalid_argument(retry);
        const double coeff=-dot(a.data()+j*n,gradient.data())/squared[j]/scale;
        for (std::size_t i=0;i<n;++i) step[i]+=coeff*v[j*n+i];
    }
    for (double x:step) if (!std::isfinite(x)) throw std::invalid_argument(retry);
    return step;
}

// Bound the condition number by ||A||_inf * ||L^-1||_F^2 before
// accepting the fast triangular solve. Use SVD on rank-sensitive systems.
inline std::vector<double> damped_step(const std::vector<double>& hessian,
                                       const std::vector<double>& gradient, double damping,
                                       decltype(&minimum_norm) fallback=minimum_norm, double rank_margin=1e-6) {
    const auto n=gradient.size();
    if (!n || n>4096 || hessian.size()!=n*n || !(damping>=0 && std::isfinite(damping)))
        throw std::invalid_argument("Invalid damped normal equations");
    if (n==1) {
        const auto d=hessian[0]+damping*std::max(hessian[0],1e-12);
        if (d==0) return {0.};
        if (d>0 && std::isfinite(d) && std::isfinite(gradient[0]/d)) return {-gradient[0]/d};
    }
    auto a=hessian;
    double norm=0;
    for (std::size_t i=0;i<n;++i) {
        a[i*n+i]+=damping*std::max(a[i*n+i],1e-12);
        double sum=0;
        for (std::size_t j=0;j<n;++j) sum+=std::abs(a[i*n+j]);
        norm=std::max(norm,sum);
    }
    auto retry=[&] {
        auto original=hessian;
        for (std::size_t i=0;i<n;++i) original[i*n+i]+=damping*std::max(original[i*n+i],1e-12);
        return fallback(std::move(original),gradient);
    };
    // Lower triangle stores L. Use the unused upper triangle for L^-T.
    double inverse=0;
    auto x=gradient;
    for (std::size_t i=0;i<n;++i) {
        for (std::size_t j=0;j<=i;++j) {
            double s=a[i*n+j];
            for (std::size_t k=0;k<j;++k) s-=a[i*n+k]*a[j*n+k];
            if (i==j && !(s>0)) return retry();
            a[i*n+j]=i==j ? std::sqrt(s) : s/a[j*n+j];
        }
        const auto diag=a[i*n+i];
        inverse+=1/(diag*diag);
        x[i]=-x[i];
        for (std::size_t j=0;j<i;++j) {
            double sum=a[i*n+j]/a[j*n+j];
            for (std::size_t k=j+1;k<i;++k) sum+=a[i*n+k]*a[j*n+k];
            a[j*n+i]=-sum/diag;
            inverse+=a[j*n+i]*a[j*n+i];
            x[i]-=a[i*n+j]*x[j];
        }
        x[i]/=diag;
    }
    if (!(norm*inverse < rank_margin/(n*std::numeric_limits<double>::epsilon())))
        return retry();
    for (std::size_t i=n;i--;) {
        for (std::size_t j=i+1;j<n;++j) x[i]-=a[j*n+i]*x[j];
        x[i]/=a[i*n+i];
        if (!std::isfinite(x[i])) return retry();
    }
    return x;
}
}
