#pragma once
#include "wave/fft.h"
#include "tracing/geometric.h"
#include "sequential/ordered_pupil.h"
#include "core/reduction.h"
#include <complex>
#include <iomanip>
#include <locale>
#include <sstream>

namespace om::radial {
using Complex = std::complex<double>;
using Grid = std::vector<Complex>;
using physics::square;
constexpr double pi=3.14159265358979323846;

inline std::ostringstream output() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    return out;
}

template<class F>
void array(std::ostream& out,std::size_t n,F value) {
    out << '[';
    for (std::size_t i=0;i<n;++i) {
        const double v=value(i);
        if (!std::isfinite(v)) throw std::invalid_argument("Non-finite imaging result");
        if (i) out << ',';
        out << v;
    }
    out << ']';
}

inline void reference(const double* r,const double* opl,const double* amplitude,std::size_t n,
                      double z,double wl,double* opd,Complex* field) {
    if (!(z>0)) throw std::invalid_argument("The image plane must lie after the exit pupil");
    for (std::size_t i=0;i<n;++i) {
        opd[i]=opl[i]-opl[0]+r[i]*r[i]/(std::hypot(z,r[i])+z);
        if (i && std::abs(opd[i]-opd[i-1])>=.4*wl)
            throw std::invalid_argument("Exit pupil phase exceeds the resolution of the radial map");
        field[i]=std::polar(amplitude[i],2*pi/wl*opd[i]);
    }
}

// Shift the origin onto the middle pixel for both odd and even sample counts.
inline double diffraction(Complex* field,double* image,std::size_t n,std::size_t workers) {
    const double ideal=optomech::reduction::sum(0,n*n,[&](auto i){return std::abs(field[i]);});
    fft2(field,n,n,false,workers);
    for (std::size_t y=0;y<n;++y)
        for (std::size_t x=0;x<n;++x) image[(y+n/2)%n*n+(x+n/2)%n]=std::norm(field[y*n+x]);
    return ideal*ideal;
}

// At vertical frequency zero the OTF is the 1D transform of the summed columns.
inline void transfer(std::ostream& out,const double* image,std::size_t n,double pixel,bool sagittal=false) {
    Grid otf(n);
    for (std::size_t x=0;x<n;++x) {
        otf[x]=optomech::reduction::sum(0,n,[&](auto y){return image[sagittal ? (x+n/2)%n*n+y : y*n+(x+n/2)%n];});
    }
    fft_rows(otf.data(),1,n,false,1);
    if (!(otf[0].real()>0)) throw std::invalid_argument("Empty diffraction image");
    const auto dc=otf[0];
    const auto width=n/2+1;
    for (std::size_t i=0;i<width;++i) otf[i]/=dc;
    if (sagittal) {
        out << R"(,"sagittal_mtf":)";
        array(out,width,[&](auto i){return std::abs(otf[i]);});
        return;
    }
    out << R"("frequency_lp_mm":)";
    array(out,width,[&](auto i){return i/(pixel*n);});
    out << R"(,"otf":{"real":)";
    array(out,width,[&](auto i){return otf[i].real();});
    out << R"(,"imag":)";
    array(out,width,[&](auto i){return otf[i].imag();});
    out << R"(},"mtf":)";
    array(out,width,[&](auto i){return std::abs(otf[i]);});
}

inline double radius(std::size_t i,std::size_t n) {
    const int mid=int(n/2), x=int(i%n)-mid, y=int(i/n)-mid;
    return std::sqrt(double(x*x+y*y));
}

inline void report(std::ostream& out,const double* image,std::size_t n,double pixel,double strehl,bool full) {
    const double power=optomech::reduction::sum(0,n*n,[&](auto i){return image[i];})*square(pixel);
    if (!std::isfinite(strehl) || !(power>0 && std::isfinite(power)))
        throw std::invalid_argument("Non-finite diffraction power or Strehl");
    out << R"("pixel_mm":)" << pixel << R"(,"power":)" << power << R"(,"strehl":)" << strehl << ',';
    transfer(out,image,n,pixel);
    if (full) {
        Samples bins(std::size_t(std::ceil(radius(0,n)))+1);
        for (std::size_t i=0;i<n*n;++i) bins[std::size_t(std::ceil(radius(i,n)))]+=image[i];
        for (std::size_t i=1;i<bins.size();++i) bins[i]+=bins[i-1];
        out << R"(,"encircled_energy":{"radius_mm":)";
        array(out,bins.size(),[&](auto i){return i*pixel;});
        out << R"(,"fraction":)";
        array(out,bins.size(),[&](auto i){return bins[i]/bins.back();});
        out << '}';
    }
}

struct Spectrum {
    std::string name;
    double wavelength,power;
    Pupil pupil;
};

template<class F>
auto integrate(const Samples& r,F value) {
    using T=decltype(value(0));
    return optomech::reduction::sum<T>(0,r.size()-1,[&](auto i) {
        return (r[i+1]*r[i+1]-r[i]*r[i])*(value(i+1)+value(i))*.5;
    });
}

inline Spectrum spectrum(std::string name,double wavelength,double weight,Pupil p,double entrance) {
    const auto fraction=integrate(p.launch,[&](auto i){return p.transmission[i];})/square(entrance);
    return {std::move(name),wavelength,weight*fraction,std::move(p)};
}

// Successive columns in each row are radially ordered in the first
// quadrant. Mirror those samples about the axis, never the pixel corners.
inline void raster(const Samples& r,const Samples& amplitude,const Samples& opd,
                   Grid& field,std::size_t n,double dx,double wave) {
    const auto mid=n/2;
    std::fill(field.begin(),field.end(),Complex{});
    for (std::size_t y=0;y<=mid;++y) {
        std::size_t j=1;
        for (std::size_t x=0;x<=y;++x) {
            const double h=std::sqrt(double(x*x+y*y))*dx;
            if (h>r.back()) break;
            while (j+1<r.size() && r[j]<h) ++j;
            auto sample=[&](const Samples& v) {
                if (h==r[j]) return v[j];
                return v[j-1]+(v[j]-v[j-1])/(r[j]-r[j-1])*(h-r[j-1]);
            };
            const auto a=std::polar(sample(amplitude),2*pi/wave*sample(opd));
            for (auto i : {mid-y,mid+y}) for (auto k : {mid-x,mid+x}) {
                if (i>=n || k>=n) continue;
                field[i*n+k]=field[k*n+i]=a;
            }
        }
    }
}

inline Samples plane(std::ostream& out,const std::vector<Spectrum>& inputs,double distance,
                     std::size_t n,std::size_t workers,bool full) {
    double pixel=std::numeric_limits<double>::infinity(),ideal=0,centre=0;
    for (const auto& s : inputs) {
        const auto& p=s.pupil;
        if (!(distance>p.distance)) throw std::invalid_argument("The image plane must lie after the exit pupil");
        pixel=std::min(pixel,s.wavelength*1e-6*(distance-p.distance)/(4.5*p.radius.back()));
    }
    auto sources=output();
    Samples psf(n*n),image(n*n);
    Grid field(n*n);
    for (const auto& s : inputs) {
        const auto& p=s.pupil;
        const double z=distance-p.distance, wave=s.wavelength*1e-6, dx=wave*z/(pixel*n);
        const auto& r=p.radius;
        Samples opd(r.size());
        Grid meridian(r.size());
        reference(r.data(),p.opl.data(),p.amplitude.data(),r.size(),z,wave,opd.data(),meridian.data());
        double step=0;
        for (std::size_t i=1;i<r.size();++i)
            step=std::max(step,std::abs((opd[i]-opd[i-1])/(r[i]-r[i-1])));
        step=step*dx/wave;
        if (step>=.4 || 2*r.back()/dx<12)
            throw std::invalid_argument("Exit pupil undersampled at "+std::to_string(s.wavelength)+
                                        " nm. Increase samples or reduce the defocus range.");
        raster(r,p.amplitude,opd,field,n,dx,wave);
        const auto peak=diffraction(field.data(),image.data(),n,workers);
        const auto total=optomech::reduction::sum(0,n*n,[&](auto i){return image[i];});
        const double scale=s.power/(total*square(pixel));
        for (std::size_t i=0;i<n*n;++i) psf[i]+=image[i]*scale;
        // Radial quadrature avoids edge pixelation in the axial Strehl.
        const double normal=s.power*pi/(integrate(r,[&](auto i){return square(p.amplitude[i]);})*square(wave*z));
        const double ref=normal*square(integrate(r,[&](auto i){return p.amplitude[i];}));
        const double actual=normal*std::norm(integrate(r,[&](auto i){return meridian[i];}));
        ideal+=ref;
        centre+=actual;
        if (full) {
            if (&s!=&inputs.front()) sources << ',';
            sources << optomech::quote(s.name) << R"(:{"wavelength_nm":)" << s.wavelength
                    << R"(,"power":)" << s.power << R"(,"strehl":)" << actual/ref
                    << R"(,"exit_radius_mm":)" << r.back() << R"(,"sampled_strehl":)" << image[n/2*n+n/2]/peak
                    << R"(,"max_waves_per_sample":)" << step << ',';
            transfer(sources,image.data(),n,pixel);
            sources << '}';
        }
    }
    report(out,psf.data(),n,pixel,centre/ideal,full);
    if (full) out << R"(,"by_source":{)" << sources.str() << '}';
    return psf;
}

template<class Input>
inline std::string imaging(const std::vector<Input>& inputs,double distance,const Samples& weights,
                           const Samples& offsets,std::size_t n,std::size_t workers,double* pixels=nullptr,
                           const std::string& metadata=R"("model":"scalar_reference_sphere")") {
    if (n<32 || n>1024 || offsets.size()>25 || inputs.empty())
        throw std::invalid_argument("Expected 32 to 1024 samples, up to 25 offsets and a nonempty spectrum");
    auto out=output();
    out << '{' << metadata << R"(,"samples":)" << n << R"(,"weights":)";
    array(out,weights.size(),[&](auto i){return weights[i];});
    out << ',';
    auto psf=plane(out,inputs,distance,n,workers,true);
    if (pixels) std::copy(psf.begin(),psf.end(),pixels);
    else {
        out << R"(,"psf_per_mm2":[)";
        for (std::size_t i=0;i<n;++i) {
            if (i) out << ',';
            array(out,n,[&](auto j){return psf[i*n+j];});
        }
        out << ']';
    }
    out << R"(,"through_focus":[)";
    for (std::size_t k=0;k<offsets.size();++k) {
        if (k) out << ',';
        out << R"({"defocus_mm":)" << offsets[k] << ',';
        plane(out,inputs,distance+offsets[k],n,workers,false);
        out << '}';
    }
    return out.str()+"]}";
}
}
