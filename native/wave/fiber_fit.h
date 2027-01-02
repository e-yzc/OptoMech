#pragma once
#include "core/reduction.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <vector>

namespace optomech::field {
struct FiberSample { double u,v,path,weight; };
struct FiberFit { double rms,share; };
inline constexpr int fit_terms(int available) {
    for (int n : {28,15,10,6}) if (available>=n) return n;
    return 0;
}

// Remove just the quadratic part of a higher order fit. A quadratic-only fit
// absorbs part of the spherical aberration and overstates the coupled power.
inline std::optional<FiberFit> fiber_fit(const std::vector<FiberSample>& rays,double wavelength) {
    const auto n=rays.size();
    if (n<8) return {};
    const auto total=reduction::sum(0,n,[&](auto i){return rays[i].weight;});
    if (!(total>0)) return {};
    const double piston=std::max_element(rays.begin(),rays.end(),
        [](auto& a,auto& b){return a.weight<b.weight;})->path;
    int terms=fit_terms(int(std::min<std::size_t>(n-2,28)));
    std::vector<double> data(n*(terms+1));
    auto column=[&](int j){return data.data()+j*n;};
    auto* rhs=column(terms);
    for (std::size_t i=0;i<n;++i) {
        const auto& r=rays[i];
        const double scale=std::sqrt(r.weight/total);
        double x[7]={1}, y[7]={1};
        for (int d=0,j=0;j<terms;++d) {
            if (d) {x[d]=x[d-1]*r.u; y[d]=y[d-1]*r.v;}
            for (int a=0;a<=d;++a) column(j++)[i]=scale*(x[a]*y[d-a]);
        }
        rhs[i]=scale*((r.path-piston)/wavelength);
    }
    // In-place Householder QR of the weighted Vandermonde matrix. Retain
    // only complete polynomial degrees if an aperture leaves dependent columns.
    for (int j=0;j<terms;++j) {
        double* q=column(j);
        double norm=0;
        for (std::size_t i=j;i<n;++i) norm+=q[i]*q[i];
        const double alpha=-std::copysign(std::sqrt(norm),q[j]);
        if (std::abs(alpha)<=n*std::numeric_limits<double>::epsilon()) {
            terms=fit_terms(j);
            if (!terms) return {};
            break;
        }
        q[j]-=alpha;
        auto reflect=[&](double* v) {
            double dot=0;
            for (std::size_t i=j;i<n;++i) dot+=q[i]*v[i];
            const double factor=dot/(alpha*q[j]);
            for (std::size_t i=j;i<n;++i) v[i]+=factor*q[i];
        };
        for (int k=j+1;k<terms;++k) reflect(column(k));
        reflect(rhs);
        q[j]=alpha;
    }
    for (int i=terms-1;i>=0;--i) {
        for (int j=i+1;j<terms;++j) rhs[i]-=column(j)[i]*rhs[j];
        rhs[i]/=column(i)[i];
    }
    auto error=[&](const FiberSample& r) {
        const double low=rhs[0]+r.v*rhs[1]+r.u*rhs[2]+r.v*r.v*rhs[3]+r.u*r.v*rhs[4]+r.u*r.u*rhs[5];
        return (r.path-piston)/wavelength-low;
    };
    const double mean=reduction::sum(0,n,[&](auto i){return rays[i].weight/total*error(rays[i]);});
    std::complex<double> amplitude{};
    const double variance=reduction::sum(0,n,[&](auto i){
        const double e=error(rays[i]), w=rays[i].weight/total;
        amplitude+=std::polar(w,6.28318530717958647692*e);
        return w*(e-mean)*(e-mean);
    });
    return FiberFit{std::sqrt(variance),std::norm(amplitude)};
}
}
