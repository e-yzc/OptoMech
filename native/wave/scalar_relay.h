#pragma once
#include "wave/scaled_grid.h"
#include <array>

namespace optomech::scalar {
// A radial map sampled at increasing radii and sines. Coefficients are
// amplitude per sqrt(solid angle) and intensity transmission, respectively.
struct Radial {
    const double *radius,*sine,*opl,*transmission,*amplitude;
    std::size_t count;
    double wave;
    double spectrum(double s,double waist) const {
        const double scale=pi*waist/wave*s;
        return std::sqrt(2*pi)*waist/wave*std::exp(-scale*scale);
    }
};
struct Interval {
    std::size_t i;
    double t;
    Interval(const double* axis,std::size_t count,double x) {
        i=std::size_t(std::lower_bound(axis+1,axis+count-1,x)-axis)-1;
        t=(x-axis[i])/(axis[i+1]-axis[i]);
    }
    double operator()(const double* y) const {return y[i]+t*(y[i+1]-y[i]);}
};

// Forward propagation into a common pupil, or adjoint projection of a
// receiving mode back into that pupil. No full-grid coordinate arrays.
inline std::array<double,2> project(const Radial& p,Complex* launch,const Complex* beam,std::size_t n,
                                    double pitch,double waist,double power,double x0,double y0,std::size_t workers) {
    std::vector<double> through(n);
    std::vector<Complex> sums(n);
    const double k=2*pi/p.wave,scale=std::sqrt(power);
    om::parallel_for(n,std::min(workers,1+n*n/8192),[&](auto a,auto b){
        for (auto i=a;i<b;++i) {
            const double y=(i-.5*(n-1))*pitch;
            for (std::size_t j=0;j<n;++j) {
                const double x=(j-.5*(n-1))*pitch,r=std::hypot(x,y);
                if (r>p.radius[p.count-1]) {
                    if (launch) launch[i*n+j]=0;
                    continue;
                }
                const Interval at(p.radius,p.count,r);
                if (beam) through[i]+=std::norm(beam[i*n+j])*at(p.transmission);
                if (beam && !waist) continue;
                const double s=at(p.sine),factor=at(p.amplitude)*std::pow(1-s*s,.25);
                const auto transfer=std::polar(factor,k*at(p.opl));
                if (launch) launch[i*n+j]=Complex(0,-scale*p.spectrum(s,waist))*transfer;
                else {
                    const double shift=r ? (s/r)*(x0*x+y0*y) : 0.;
                    sums[i]+=beam[i*n+j]*transfer*std::polar(p.spectrum(s,waist),-k*shift);
                }
            }
        }
    });
    double total=0;
    Complex overlap{};
    for (std::size_t i=0;i<n;++i) { total+=through[i]; overlap+=sums[i]; }
    return {total*pitch*pitch,std::norm(overlap*(pitch*pitch))};
}

inline Complex sample(const Complex* values,std::size_t n,double pitch,double x,double y) {
    const double x0=-.5*(n-1)*pitch;
    double u=(x-x0)/pitch,v=(y-x0)/pitch;
    if (!std::isfinite(u) || !std::isfinite(v)) return {};
    const auto i=std::size_t(std::clamp(u,0.,double(n-2))),j=std::size_t(std::clamp(v,0.,double(n-2)));
    u-=i; v-=j;
    const auto* p=values+j*n+i;
    return (1-v)*((1-u)*p[0]+u*p[1])+v*((1-u)*p[n]+u*p[n+1]);
}

inline void focus(const Radial& p,const Complex* beam,Complex* out,std::size_t n,double pitch,
                  double target,std::size_t workers) {
    std::vector<double> factor(p.count),u(n),frequencies(n);
    const double max_sine=p.sine[p.count-1],du=2*max_sine/n;
    if (!(max_sine>0) || target*du>p.wave || (target/n)*2*max_sine>p.wave)
        throw std::invalid_argument("Focal grid exceeds the sampled angular bandwidth. Increase samples or reduce output_width_mm.");
    for (std::size_t i=0;i<p.count;++i)
        if (p.amplitude[i]>0) factor[i]=p.transmission[i]/p.amplitude[i]/std::pow(1-p.sine[i]*p.sine[i],.25);
    for (std::size_t i=0;i<n;++i) {
        u[i]=(i-.5*(n-1))*du;
        frequencies[i]=(i-.5*(n-1))*(target/n)/p.wave;
    }
    const double k=2*pi/p.wave;
    std::vector<Complex> angular(n*n);
    om::parallel_for(n,std::min(workers,1+n*n/8192),[&](auto a,auto b){
        for (auto i=a;i<b;++i)
            for (std::size_t j=0;j<n;++j) {
                const double s=std::hypot(u[i],u[j]);
                if (s>max_sine) continue;
                const Interval at(p.sine,p.count,s);
                const double ratio=s ? at(p.radius)/s : 0.;
                angular[i*n+j]=sample(beam,n,pitch,ratio*u[j],ratio*u[i])*std::polar(at(factor.data()),k*at(p.opl));
            }
    });
    fourier(angular.data(),out,u.data(),frequencies.data(),n,n,workers);
    for (std::size_t i=0;i<n*n;++i) out[i]/=Complex(0,p.wave);
}
}
