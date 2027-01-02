#pragma once
#include "sequential/ordered.h"
#include "sequential/ordered_imaging.h"
#include "sequential/ordered_mesh.h"

namespace om::radial {
struct Sheet {
    std::string name;
    double wavelength,power,pitch,z,chief,slope,extent;
    std::array<double,2> tangent;
    Samples x,y,path,transmission,area;
    std::vector<uint8_t> valid;
    std::size_t m;
    mesh::Mesh mesh_view() const {return {x.data(),y.data(),valid.data(),m,m};}
};

// Rotational symmetry puts the tangential plane on the local X axis.
// Launching at constant depth requires the incident phase ramp across X.
inline Sheet project(const std::vector<ordered::Face>& faces,double launch,double pupil,double tilt,
                     std::size_t n,std::size_t workers) {
    if (faces.size()<3 || !(pupil>0)) throw std::invalid_argument("Invalid pupil geometry");
    const auto m=2*(n/2)+1, count=m*m, mid=count/2;
    const double pitch=pupil/m,dz=1/std::hypot(1.,tilt),dx=tilt*dz;
    const double base=faces[faces.size()-2].vertex;
    Sheet s{};
    s.pitch=pitch;
    s.m=m;
    s.x.resize(count);
    s.y.resize(count);
    s.path.resize(count);
    s.transmission.resize(count);
    s.area.resize(count);
    s.valid.resize(count);
    Samples height(count),u(count),v(count),w(count);
    std::vector<uint8_t> aperture(count);
    parallel_for(count,count<2048 ? 1 : workers,[&](auto first,auto stop) {
        for (auto i=first;i<stop;++i) {
            const double x=(int(i%m)-int(m/2))*pitch, y=(int(i/m)-int(m/2))*pitch;
            if (std::hypot(x,y)>pupil/2) continue;
            aperture[i]=1;
            double z=dz*(launch/dz);
            ordered::Ray r{dx*(launch/dz)+x,y,dx,0,dz,1,0,0,ordered::detected};
            for (std::size_t k=0;k+1<faces.size() && r.status==ordered::detected;++k)
                r=ordered::advance(faces[k],k,false,z,r);
            if (r.status!=ordered::detected || !(r.power>0)) continue;
            s.valid[i]=1;
            s.transmission[i]=r.power;
            s.path[i]=r.opl;
            s.x[i]=r.x;
            s.y[i]=r.y;
            height[i]=z-base;
            u[i]=r.dx; v[i]=r.dy; w[i]=r.dz;
        }
    });
    if (!s.valid[mid] || !(w[mid]>0))
        throw std::invalid_argument("The chief ray misses the exit pupil. Reduce the field angle.");
    s.z=-std::numeric_limits<double>::infinity();
    std::size_t lit=0,launched=0;
    for (std::size_t i=0;i<count;++i) {
        launched+=aperture[i];
        if (!s.valid[i]) continue;
        ++lit;
        if (w[i]<=1e-8) throw std::invalid_argument("The pupil has grazing or backward rays at the reference plane");
        s.z=std::max(s.z,height[i]);
    }
    if (lit<16) throw std::invalid_argument("Too few rays in the 2D pupil. Check alignment, clear apertures and sampling.");
    s.slope=u[mid]/w[mid];
    s.chief=s.x[mid]+(s.z-height[mid])*s.slope;
    for (std::size_t i=0;i<count;++i) if (s.valid[i]) {
        const double d=(s.z-height[i])/w[i];
        s.x[i]+=u[i]*d;
        s.y[i]+=v[i]*d;
        s.path[i]+=d;
        s.path[i]+=(int(i%m)-int(m/2))*pitch*dx;
    }
    mesh::jacobian(s.mesh_view(),pitch,s.area.data());
    const double piston=s.path[mid];
    for (std::size_t i=0;i<count;++i) {
        if (!(s.area[i]>0)) {
            s.valid[i]=0;
            s.transmission[i]=0;
            continue;
        }
        s.x[i]-=s.chief;
        s.extent=std::max(s.extent,std::hypot(s.x[i],s.y[i]));
        s.path[i]-=piston;
    }
    s.power=optomech::reduction::sum(0,count,[&](auto i){return s.transmission[i];})/launched;
    return s;
}

inline Samples plane(std::ostream& out,const std::vector<Sheet>& inputs,double distance,
                     std::size_t n,std::size_t workers,bool full) {
    const auto& ref=inputs[inputs.size()/2];
    const double origin=ref.chief+(distance-ref.z)*ref.slope;
    double pixel=std::numeric_limits<double>::infinity(),ideal=0;
    for (const auto& p : inputs) {
        if (!(distance>p.z)) throw std::invalid_argument("The sensor must lie beyond the exit pupil");
        pixel=std::min(pixel,p.wavelength*1e-6*(distance-p.z)/(4.5*p.extent));
    }
    auto sources=output();
    Samples psf(n*n),image(n*n);
    for (const auto& p : inputs) {
        const auto m=p.m,count=m*m;
        const double z=distance-p.z, wave=p.wavelength*1e-6, pitch=wave*z/(n*pixel);
        Samples opd(count);
        Grid envelope(count),field(n*n);
        double step=0,lo=std::numeric_limits<double>::infinity(),hi=-lo;
        for (std::size_t i=0;i<count;++i) if (p.valid[i]) {
            const double r2=square(p.x[i]+p.chief-origin)+square(p.y[i]);
            if (r2>square(.2*z)) throw std::invalid_argument("The exit cone exceeds the small-angle focal transform");
            opd[i]=p.path[i]+r2/(std::sqrt(z*z+r2)+z);
            lo=std::min(lo,opd[i]);
            hi=std::max(hi,opd[i]);
            auto edge=[&](auto j) {
                if (!p.valid[j]) return;
                const double ds=std::hypot(p.x[i]-p.x[j],p.y[i]-p.y[j]);
                step=std::max(step,std::abs(opd[i]-opd[j])*std::max(1.,pitch/ds)/wave);
            };
            if (i%m) edge(i-1);
            if (i>=m) edge(i-m);
            envelope[i]=std::polar(std::sqrt(p.transmission[i]/p.area[i]),2*pi/wave*opd[i]);
        }
        if (step>=.4 || 2*p.extent/pitch<12)
            throw std::invalid_argument("Off-axis pupil undersampled. Increase samples.");
        const double first=-double(n/2)*pitch, last=double(n-1-n/2)*pitch;
        mesh::remap(p.mesh_view(),envelope.data(),first,(last-first)/(n-1),n,field.data(),opd.data(),p.valid.data(),.5*wave);
        const double mapped=optomech::reduction::sum(0,n*n,[&](auto i){return std::norm(field[i]);})*square(pitch);
        const double total=optomech::reduction::sum(0,count,[&](auto i){return p.transmission[i];});
        const double error=std::abs(mapped/(total*square(p.pitch))-1);
        if (!(error<=.1))
            throw std::invalid_argument("Off-axis pupil quadrature loses accuracy at the aperture. Increase samples.");
        const auto peak=diffraction(field.data(),image.data(),n,workers);
        const auto energy=optomech::reduction::sum(0,n*n,[&](auto i){return image[i];});
        const double scale=p.power/(energy*square(pixel));
        for (std::size_t i=0;i<n*n;++i) psf[i]+=image[i]*scale;
        ideal+=peak*scale;
        if (full) {
            const double mean=optomech::reduction::sum(0,count,[&](auto i){return opd[i]*p.transmission[i];})/total;
            const double variance=optomech::reduction::sum(0,count,[&](auto i){
                return square(opd[i]-mean)*p.transmission[i];
            })/total;
            if (&p!=&inputs.front()) sources << ',';
            sources << optomech::quote(p.name) << R"(:{"wavelength_nm":)" << p.wavelength << R"(,"power":)" << p.power
                    << R"(,"chief_image_mm":)";
            array(sources,2,[&](auto i){return p.tangent[i]*(p.chief+z*p.slope);});
            sources << R"(,"pupil_power_error":)" << error << R"(,"opd_rms_waves":)" << std::sqrt(variance)/wave
                    << R"(,"opd_pv_waves":)" << (hi-lo)/wave << R"(,"max_waves_per_sample":)" << step
                    << R"(,"strehl":)" << *std::max_element(image.begin(),image.end())/peak << ',';
            transfer(sources,image.data(),n,pixel);
            transfer(sources,image.data(),n,pixel,true);
            sources << '}';
        }
    }
    report(out,psf.data(),n,pixel,*std::max_element(psf.begin(),psf.end())/ideal,full);
    out << R"(,"reference_image_mm":)";
    array(out,2,[&](auto i){return ref.tangent[i]*origin;});
    transfer(out,psf.data(),n,pixel,true);
    if (full) out << R"(,"by_source":{)" << sources.str() << '}';
    return psf;
}

inline std::string tilted(const std::vector<std::vector<ordered::Face>>& tables,const std::vector<std::string>& names,
                          const Samples& waves,const Samples& weights,const Samples& offsets,double launch,
                          double pupil,double distance,std::array<double,2> field,std::size_t n,
                          std::size_t workers,double* pixels=nullptr) {
    const double x=std::tan(field[0]*(pi/180)),y=std::tan(field[1]*(pi/180)),t=std::hypot(x,y);
    if (!(std::abs(field[0])<90 && std::abs(field[1])<90 && t>0 && t<=.2))
        throw std::invalid_argument("Field slope outside the small-angle focal transform");
    const std::array<double,2> tangent{x/t,y/t};
    if (n<32 || n>1024 || tables.size()!=names.size() || waves.size()!=names.size() || weights.size()!=names.size())
        throw std::invalid_argument("Invalid off-axis samples or spectral tables");
    const auto active=std::count_if(weights.begin(),weights.end(),[](double a){return a>0;});
    if (active*(n+1)*(n+1)>4500000) throw std::invalid_argument("Reduce the grid or the number of wavelengths for off-axis imaging");
    std::vector<Sheet> inputs;
    for (std::size_t i=0;i<weights.size();++i) if (weights[i]>0) {
        auto p=project(tables[i],launch,pupil,t,n,workers);
        p.name=names[i];
        p.wavelength=waves[i];
        p.tangent=tangent;
        p.power*=weights[i];
        inputs.push_back(std::move(p));
    }
    auto meta=output();
    meta << R"("model":"scalar_off_axis","field_deg":[)" << field[0] << ',' << field[1]
         << R"(],"tangential_axis":[)" << tangent[0] << ',' << tangent[1]
         << R"(],"sagittal_axis":[)" << -tangent[1] << ',' << tangent[0] << ']';
    return imaging(inputs,distance,weights,offsets,n,workers,pixels,meta.str());
}
}
