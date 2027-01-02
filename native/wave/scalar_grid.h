#pragma once
#include "wave/angular_transfer.h"
#include "wave/fft.h"
#include "wave/field_core.h"
#include <stdexcept>

namespace optomech::scalar {
using Complex = std::complex<double>;
constexpr double pi = 3.14159265358979323846;

// Pixel-centred scalar amplitude in sqrt(power)/mm. Cells are independent.
inline void launch(Complex* out, std::size_t n, double pitch, double power, double radius,
                   double phase, bool gaussian, std::size_t workers) {
    const double scale = gaussian ? std::sqrt(2*power/pi)/radius : std::sqrt(power/pi);
    const double r2 = radius*radius;
    const Complex exponent(-1./r2,phase);
    om::parallel_for(n,n<128 ? 1 : workers,[&](auto first,auto last){
        for (auto i=first;i<last;++i) {
            const double y=(i-.5*(n-1))*pitch;
            for (std::size_t j=0;j<n;++j) {
                const double x=(j-.5*(n-1))*pitch, rho=x*x+y*y;
                out[i*n+j]=gaussian ? scale*std::exp(rho*exponent) : Complex(rho<=r2 ? scale/radius : 0.);
            }
        }
    });
}

inline double lens_phase(double x, double y, double focal, double wavelength_nm) {
    const double rho=x*x+y*y;
    return (-std::copysign(2*pi,focal)*1e6/wavelength_nm)*rho/(std::sqrt(focal*focal+rho)+std::abs(focal));
}

struct Sampling {
    AngularEnergy spectrum;
    double edge;
};

template<class T>
inline double energy(const T* data,std::size_t n,std::size_t stride,std::size_t rim=0) {
    double total=0;
    for (std::size_t y=rim;y<n-rim;++y) {
        double row=0;
        for (std::size_t x=rim;x<n-rim;++x) row+=std::norm(data[y*stride+x]);
        total+=row;
    }
    return total;
}

// Translation invariance permits all padding on the far side. The cropped
// field can overwrite the input once the forward transform has been staged.
inline Sampling advance(const Complex* input,Complex* output,std::size_t n,std::size_t size,
                        double phase,double ratio,double distance,double width,std::size_t workers,
                        std::vector<Complex>* workspace=nullptr) {
    const auto rim=std::max<std::size_t>(1,n/32);
    const double incident=energy(input,n,n);
    if (!std::isfinite(incident)) throw std::invalid_argument("Field power exceeds the numerical range");
    if (!incident || !distance) {
        if (output!=input) std::copy_n(input,n*n,output);
        return {};
    }
    const double centre=energy(input,n,n,rim);
    std::vector<Complex> scratch;
    auto& work=workspace ? *workspace : scratch;
    work.assign(size*size,Complex{});
    for (std::size_t i=0;i<n;++i) std::copy_n(input+i*n,n,work.data()+i*size);
    om::fft2(work.data(),size,size,false,workers);
    auto spectrum=angular_transfer(work.data(),size,phase,ratio,distance,width,workers);
    om::fft2(work.data(),size,size,true,workers);
    for (std::size_t i=0;i<n;++i) std::copy_n(work.data()+i*size,n,output+i*n);
    const double edge=std::max(incident-centre,energy(work.data(),size,size)-energy(output,n,n,rim));
    const double scale=incident*size*size;
    return {{spectrum.high/scale,spectrum.wrapped/scale,spectrum.evanescent/scale},edge/incident};
}
} // namespace optomech::scalar
