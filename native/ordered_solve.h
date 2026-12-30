#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace optomech::optimization {
// Solve the positively damped normal equations without linking a platform BLAS.
// The complete runtime handles rank-sensitive problems with its SVD. Bound the
// condition number by ||A||_inf * ||L^-1||_F^2 before using the triangular solve.
inline std::vector<double> damped_step(const std::vector<double>& hessian,
                                       const std::vector<double>& gradient, double damping) {
    const auto n=gradient.size();
    if (!n || n>4096 || hessian.size()!=n*n || !(damping>0 && std::isfinite(damping)))
        throw std::invalid_argument("Invalid damped normal equations");
    auto a=hessian;
    double norm=0;
    for (std::size_t i=0;i<n;++i) {
        a[i*n+i]+=damping*std::max(a[i*n+i],1e-12);
        double sum=0;
        for (std::size_t j=0;j<n;++j) sum+=std::abs(a[i*n+j]);
        norm=std::max(norm,sum);
    }
    const char* rank="Rank-sensitive normal equations require the complete solver";
    // Lower triangle stores L. Use the unused upper triangle for L^-T.
    double inverse=0;
    auto x=gradient;
    for (std::size_t i=0;i<n;++i) {
        for (std::size_t j=0;j<=i;++j) {
            double s=a[i*n+j];
            for (std::size_t k=0;k<j;++k) s-=a[i*n+k]*a[j*n+k];
            if (i==j && !(s>0)) throw std::invalid_argument(rank);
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
    if (!(norm*inverse < 1e-6/(n*std::numeric_limits<double>::epsilon())))
        throw std::invalid_argument(rank);
    for (std::size_t i=n;i--;) {
        for (std::size_t j=i+1;j<n;++j) x[i]-=a[j*n+i]*x[j];
        x[i]/=a[i*n+i];
        if (!std::isfinite(x[i])) throw std::invalid_argument(rank);
    }
    return x;
}
}
