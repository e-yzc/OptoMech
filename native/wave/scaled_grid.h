#pragma once
#include "wave/fresnel_sampling.h"
#include "wave/scalar_grid.h"
#include <exception>

namespace optomech::scalar {
// Separable chirp-z quadrature. The convolution needs lags -(n-1)..m-1.
// Keep one strip per worker, transposing the square workspace in place.
inline void transpose(Complex* data,std::size_t n,std::size_t workers) {
    constexpr std::size_t block=32;
    const auto blocks=(n+block-1)/block;
    om::parallel_for(blocks,workers,[&](auto first,auto last){
        for (auto i=first;i<last;++i) {
            const auto row=(i%2 ? blocks-1-i/2 : i/2)*block;
            for (std::size_t col=0;col<=row;col+=block)
                for (auto y=row;y<std::min(n,row+block);++y)
                    for (auto x=col;x<std::min(y,col+block);++x)
                        std::swap(data[y*n+x],data[x*n+y]);
        }
    });
}

template<class T>
void fourier(const T* input,Complex* out,const double* x,const double* f,std::size_t n,
             std::size_t m,std::size_t workers,const Complex* chirp=nullptr) {
    const double dx=(x[n-1]-x[0])/(n-1),df=(f[m-1]-f[0])/(m-1),c=pi*dx*df;
    std::size_t size=1;
    while (size<n+m-1) size*=2;
    std::vector<Complex> pre(n),post(m),kernel(size);
    for (std::size_t j=0;j<n;++j) {
        pre[j]=std::polar(std::abs(dx),-double(j)*(2*pi*dx*f[0]+c*j));
        if (j) kernel[size-j]=std::polar(1.,c*(j*j));
    }
    for (std::size_t j=0;j<m;++j) {
        post[j]=std::polar(1.,-(2*pi*x[0]*f[j]+c*(j*j)));
        kernel[j]=std::polar(1.,c*(j*j));
    }
    om::fft_rows(kernel.data(),1,size,false,1);
    const auto jobs=std::min({workers,std::size_t(6),1+std::min(n,m)/128});
    const auto width=std::min(std::max(n,m),std::size_t(32));
    std::vector<Complex> scratch(size*width*jobs);
    std::vector<std::exception_ptr> errors(jobs);
    auto rows=[&](auto data,Complex* result,std::size_t count,bool first){
        om::parallel_for(jobs,jobs,[&](auto start,auto stop){
            auto buf=scratch.data()+start*size*width;
            try {
                for (auto i=start*count/jobs;i<stop*count/jobs;i+=width) {
                    const auto length=std::min(width,stop*count/jobs-i);
                    for (std::size_t k=0;k<length;++k) {
                        auto dest=buf+k*size;
                        for (std::size_t j=0;j<n;++j) {
                            const auto v=data[first ? (i+k)*n+j : j*m+i+k];
                            dest[j]=first && chirp ? v*chirp[j]*chirp[i+k]*pre[j] : v*pre[j];
                        }
                        std::fill(dest+n,dest+size,Complex{});
                    }
                    om::fft_rows(buf,length,size,false,1);
                    for (std::size_t k=0;k<length;++k)
                        for (std::size_t j=0;j<size;++j) buf[k*size+j]*=kernel[j];
                    om::fft_rows(buf,length,size,true,1);
                    for (std::size_t k=0;k<length;++k)
                        for (std::size_t j=0;j<m;++j)
                            result[(i+k)*m+j]=buf[k*size+j]*post[j];
                }
            } catch (...) { errors[start]=std::current_exception(); }
        });
        for (auto& error:errors) if (error) std::rethrow_exception(error);
    };
    std::vector<Complex> extra(n==m ? 0 : n*m);
    auto tmp=n==m ? out : extra.data();
    rows(input,tmp,n,true);
    if (n==m) {
        transpose(tmp,n,jobs);
        chirp=nullptr;
    }
    rows(tmp,out,m,n==m);
    transpose(out,m,jobs);
}

struct FresnelCheck {
    bool aliased=false;
    double error=0,quartic=0;
};

template<class T>
FresnelCheck scaled(const T* input,Complex* out,std::size_t n,std::size_t m,double width,double target,
                    double distance,double wavelength,std::size_t workers) {
    const double span=wavelength*distance,dx=width/n,dy=target/m;
    std::vector<double> x(n),y(m),f(m),phase(std::max(n,m));
    std::vector<Complex> chirp(n);
    for (std::size_t i=0;i<n;++i) {
        x[i]=(i-.5*(n-1))*dx;
        phase[i]=(pi/span)*(x[i]*x[i]);
        chirp[i]=std::polar(1.,phase[i]);
    }
    const auto before=fresnel_sampling(input,x.data(),phase.data(),n,workers);
    for (std::size_t j=0;j<m;++j) {
        y[j]=(j-.5*(m-1))*dy;
        f[j]=y[j]/span;
        phase[j]=(pi/span)*(y[j]*y[j]);
    }
    fourier(input,out,x.data(),f.data(),n,m,workers,chirp.data());
    const auto after=fresnel_sampling(out,y.data(),phase.data(),m,workers);
    const auto factor=std::polar(1.,2*pi*distance/wavelength)/Complex(0.,span);
    chirp.resize(m);
    for (std::size_t i=0;i<m;++i) chirp[i]=std::polar(1.,phase[i]);
    om::parallel_for(m,std::min(workers,1+m*m/16384),[&](auto start,auto stop){
        for (auto i=start;i<stop;++i) {
            const auto v=chirp[i]*factor;
            for (std::size_t j=0;j<m;++j) out[i*m+j]=out[i*m+j]*chirp[j]*v;
        }
    });
    const double incident=energy(input,n,n)*dx*dx, power=energy(out,m,m)*dy*dy;
    if (!std::isfinite(incident+power)) throw std::invalid_argument("Field power exceeds the numerical range");
    if (!incident) return {};
    const double a=incident-energy(input,n,n,std::max<std::size_t>(1,n/32))*dx*dx;
    const double b=power-energy(out,m,m,std::max<std::size_t>(1,m/32))*dy*dy;
    const double r=std::sqrt(before.radius_sq)+std::sqrt(after.radius_sq);
    return {before.aliased || after.aliased || std::max(dx*target,dy*width)>span*(1+1e-12),
            std::max({std::abs(incident-power),a,b})/incident,2*pi/(8*span)*std::pow(r*r/distance,2)};
}
}
