#pragma once
#include "tracing/interaction.h"
#include <algorithm>
#include <tuple>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace om::radial {
using Samples = std::vector<double>;

struct Face {
    std::string name;
    double vertex,sign,rim,curvature,conic;
    Samples terms;
    double n1,n2,coating;
    bool mirror;

    // Signed sag and its first two radial derivatives in propagation coordinates.
    std::tuple<double,double,double> profile(double r) const {
        double c=curvature, r2=r*r, disc=1-(1+conic)*c*c*r2;
        if (!(disc>0)) throw std::invalid_argument("Vertical or undefined meridian at '"+name+"'");
        double root=std::sqrt(disc), sag=c*r2/(1+root), slope=c*r/root, second=c/(root*root*root);
        double power=4, rp=r2;
        for (auto a : terms) {
            double t=a*rp;
            sag+=t*r2;
            slope+=power*t*r;
            second+=power*(power-1)*t;
            power+=2;
            rp*=r2;
        }
        return {sign*sag,sign*slope,sign*second};
    }
};

struct Pupil {
    Samples radius,sine,opl,transmission,amplitude,launch,exit_sine,incidence;
    double distance=0;
    explicit Pupil(std::size_t n): radius(n),sine(n),opl(n),transmission(n,1.),amplitude(n),
        launch(n),exit_sine(n),incidence(n) {}
};

// Carry d(ray)/d(entrance radius) analytically. At a later aperture the
// limiting input radius is known only after projecting the entire incident
// bundle. Retry with that smaller aperture, retaining the original resolution.
inline Pupil transport(const std::vector<Face>& surfaces,double distance,std::size_t n) {
    if (surfaces.empty() || !(distance>0) || n<8 || n>65536)
        throw std::invalid_argument("Invalid radial pupil inputs");
    const bool plane=std::isinf(distance);
    double limit=surfaces.front().rim;
    Pupil p(n);
    auto& r=p.radius;
    Samples dr(n),z(n),slope(n),theta(n),dtheta(n),flux(n),m(n),h(n),gap(n),second(n),base(n);
    for (std::size_t attempt=0;attempt<6*surfaces.size();++attempt) {
        double index=1;
        bool clipped=false;
        for (std::size_t i=0;i<n;++i) {
            p.launch[i]=r[i]=i+1==n ? limit : i*(limit/(n-1));
            dr[i]=p.transmission[i]=1.;
            std::tie(z[i],slope[i],second[i])=surfaces.front().profile(r[i]);
            if (plane) {
                theta[i]=dtheta[i]=0;
                p.opl[i]=z[i];
            } else {
                const double dz=distance+z[i];
                if (!(dz>0)) throw std::invalid_argument("The point source must precede the whole entrance face");
                theta[i]=std::atan2(r[i],dz);
                p.opl[i]=std::hypot(r[i],dz);
                dtheta[i]=(dz-r[i]*slope[i])/(p.opl[i]*p.opl[i]);
                if (!(dtheta[i]>0)) throw std::invalid_argument("Entrance pupil is not single-valued from the point source");
            }
            p.sine[i]=std::sin(theta[i]);
            flux[i]=plane ? r[i] : p.sine[i]*dtheta[i];
        }
        const double axial=plane ? 1. : dtheta[0];
        for (std::size_t k=0;k<surfaces.size();++k) {
            const auto& s=surfaces[k];
            if (k) {
                const double rim=s.rim, edge=std::get<0>(s.profile(rim));
                bool ordered=true;
                for (std::size_t i=0;i<n;++i) {
                    m[i]=std::tan(theta[i]);
                    gap[i]=s.vertex-z[i];
                    base[i]=dr[i]*(1-m[i]*slope[i]);
                    h[i]=r[i]+m[i]*(gap[i]+edge);
                    if (i && h[i]<=h[i-1]) ordered=false;
                    if (h[i]>rim+1e-13) clipped=true;
                }
                if (clipped) {
                    if (!ordered) throw std::invalid_argument("Folded incident pupil at '"+s.name+"'");
                    const auto j=std::lower_bound(h.begin(),h.end(),rim)-h.begin();
                    if (j<=0 || std::size_t(j)>=n) throw std::invalid_argument("Empty pupil at '"+s.name+"'");
                    limit=p.launch[j-1]+(rim-h[j-1])*((p.launch[j]-p.launch[j-1])/(h[j]-h[j-1]));
                    break;
                }
                // Newton convergence is checked on the entire meridian.
                for (std::size_t i=0;i<n;++i) h[i]=std::clamp(r[i]+m[i]*gap[i],0.,rim);
                for (int iteration=0;;++iteration) {
                    double error=0;
                    for (std::size_t i=0;i<n;++i) {
                        std::tie(z[i],slope[i],second[i])=s.profile(h[i]);
                        const double scale=1-m[i]*slope[i];
                        if (!(scale>0)) throw std::invalid_argument("Grazing or ambiguous intersection at '"+s.name+"'");
                        const double residual=h[i]-r[i]-m[i]*(gap[i]+z[i]);
                        error=std::max(error,std::abs(residual));
                        dr[i]=residual/scale;
                    }
                    if (error<1e-12) break;
                    if (iteration==11) throw std::invalid_argument("Unresolved physical intersection at '"+s.name+"'");
                    for (std::size_t i=0;i<n;++i) h[i]=std::clamp(h[i]-dr[i],0.,rim);
                }
                for (std::size_t i=0;i<n;++i) {
                    const double dz=gap[i]+z[i];
                    if (!(dz>0)) throw std::invalid_argument("Surface '"+s.name+"' is behind the preceding interface");
                    p.opl[i]+=index*dz/std::cos(theta[i]);
                    z[i]+=s.vertex;
                    dr[i]=(base[i]+(1+m[i]*m[i])*dtheta[i]*dz)/(1-m[i]*slope[i]);
                    r[i]=h[i];
                    if (!(dr[i]>0) || (i && !(r[i]>r[i-1])))
                        throw std::invalid_argument("Caustic inside the lens at '"+s.name+"'");
                }
            }
            const double n1=s.sign<0 ? s.n2 : s.n1, n2=s.sign<0 ? s.n1 : s.n2;
            if (!s.mirror && std::abs(index-n1)>1e-9*std::max(index,n1))
                throw std::invalid_argument("Unexpected medium at '"+s.name+"'");
            for (std::size_t i=0;i<n;++i) {
                const double beta=std::atan(slope[i]), dbeta=second[i]*dr[i]/(1+slope[i]*slope[i]);
                const double inc=theta[i]+beta, ci=std::cos(inc);
                if (!(ci>0)) throw std::invalid_argument("Back-facing meridian at '"+s.name+"'");
                if (s.mirror) {
                    // The caller samples the actual angle-dependent coating.
                    p.incidence[i]=inc;
                    theta[i]+=2*beta;
                    dtheta[i]+=2*dbeta;
                    z[i]=-z[i];
                    slope[i]=-slope[i];
                } else {
                    const double st=n1*std::sin(inc)/n2;
                    if (!(std::abs(st)<1)) throw std::invalid_argument("Total internal reflection at '"+s.name+"'");
                    const double ct=std::sqrt(1-st*st);
                    p.transmission[i]*=1-physics::reflectance(ci,ct,n1/n2,s.coating);
                    theta[i]=std::asin(st)-beta;
                    dtheta[i]=n1*ci/(n2*ct)*(dtheta[i]+dbeta)-dbeta;
                }
                if (!(std::abs(theta[i])<1.5707963267948966)) throw std::invalid_argument("Non-forward pupil after '"+s.name+"'");
            }
            if (!s.mirror) index=n2;
        }
        if (clipped) continue;
        if (std::abs(index-1)>1e-9*std::max(1.,index)) throw std::invalid_argument("The exit pupil must be in air");
        const double end=*std::max_element(z.begin(),z.end());
        p.distance=end-surfaces.back().vertex;
        for (std::size_t i=0;i<n;++i) {
            const double dz=end-z[i], t=std::tan(theta[i]);
            p.opl[i]+=dz/std::cos(theta[i]);
            r[i]+=dz*t;
            dr[i]=(1-t*slope[i])*dr[i]+dz*(1+t*t)*dtheta[i];
            if (!(dr[i]>0) || (i && !(r[i]>r[i-1]))) throw std::invalid_argument("The exit pupil crosses a caustic");
            const double jac=i ? flux[i]/(r[i]*dr[i]) : physics::square(axial/dr[0]);
            p.amplitude[i]=std::sqrt(jac*p.transmission[i]);
            p.exit_sine[i]=std::sin(theta[i]);
            if (!std::isfinite(p.amplitude[i]) || !std::isfinite(p.opl[i]) || !std::isfinite(r[i]))
                throw std::invalid_argument("Non-finite pupil map");
        }
        return p;
    }
    throw std::invalid_argument("Cannot determine the clear pupil of the surface group");
}
}
