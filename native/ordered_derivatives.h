#pragma once
#include "ordered_merit.h"
#include "dual.h"

namespace om::ordered {
// A thickness or gap translates the entire suffix. In local coordinates
// this changes just one propagation distance. A radius changes c=1/R.
struct Variation {
    std::size_t face;
    double distance, curvature;
    std::size_t dependent=std::size_t(-1);
    double response=0;

    double dc(std::size_t k) const {
        return (face==k ? curvature : 0.)+(dependent==k ? response : 0.);
    }
};

// Differentiate the same reduced-slope recurrence as focal_lengths.
// The last air gap translates the sensor and cannot change lens power.
inline double focal_slope(const std::vector<Face>& faces,const Variation& v,bool back) {
    ad::Dual height=1,slope=0;
    for (std::size_t k=0;k+1<faces.size();++k) {
        const double after=faces[k+1].index;
        const ad::Dual curvature(faces[k].curvature,v.dc(k));
        slope=slope-(after-faces[k].index)*curvature*height;
        if (k+2<faces.size()) {
            const ad::Dual length(faces[k+1].vertex-faces[k].vertex,v.face==k+1 ? v.distance : 0.);
            height=height+slope*length/after;
        }
    }
    return ((back ? height : ad::Dual(1))/(0-slope)).derivative;
}

// At the nominal ray's z, x and y describe the displacement of the ray
// line, not the moving intersection. The other entries differentiate
// the unit direction and the logarithm of the transmitted power.
struct Tangent {
    double x[strip], y[strip], dx[strip], dy[strip], dz[strip], log_power[strip];
};

inline bool differentiate_face(const Face& face, std::size_t k, std::size_t n,
                               const Columns& a, const Columns& b,
                               const std::vector<Variation>& vars, Tangent* tangent) {
    const double c=face.curvature, mu=face.ratio;
    // Factors shared by all active columns. The spherical surface normal
    // m = c*(x,y,h) - ez has unit length on the surface, including a plane.
    double travel[strip], sx[strip], sy[strip], tx[strip], ty[strip], inv_z[strip];
    double hit[strip], g[strip], dg[strip], dlog[strip];
    for (std::size_t i=0;i<n;++i) {
        const double mx=c*b.x[i], my=c*b.y[i], mz=c*(b.z[i]-face.vertex)-1.;
        const double u=-(mx*a.dx[i]+my*a.dy[i]+mz*a.dz[i]);
        const double v=-(mx*b.dx[i]+my*b.dy[i]+mz*b.dz[i]);
        if (!(u>1e-8 && v>1e-8 && a.dz[i]>1e-8 && b.dz[i]>1e-8)) return false;
        inv_z[i]=1./a.dz[i];
        travel[i]=(b.z[i]-a.z[i])*inv_z[i];
        sx[i]=a.dx[i]*inv_z[i]; sy[i]=a.dy[i]*inv_z[i];
        tx[i]=b.dx[i]/b.dz[i]; ty[i]=b.dy[i]/b.dz[i];
        hit[i]=a.dz[i]/u;
        g[i]=mu*u-v;
        dg[i]=mu-mu*mu*u/v;
        // v^2=1-mu^2*(1-u^2). Differentiate both Fresnel amplitudes
        // with respect to u before averaging the reflected powers.
        const double ds=mu*u+v, dp=u+mu*v;
        const double rs=g[i]/ds, rp=(u-mu*v)/dp;
        const double factor=2*mu*(1-mu*mu)/v;
        dlog[i]=-factor*(rs/(ds*ds)+rp/(dp*dp))/(1-.5*(rs*rs+rp*rp));
    }
    for (std::size_t j=0;j<vars.size();++j) {
        if (vars[j].face>k && vars[j].dependent>k) continue;
        const double dc=vars[j].dc(k);
        const double dl=vars[j].face==k ? vars[j].distance : 0.;
        auto& d=tangent[j];
        for (std::size_t i=0;i<n;++i) {
            const double x=b.x[i], y=b.y[i], h=b.z[i]-face.vertex;
            const double px=d.x[i]+travel[i]*(d.dx[i]-sx[i]*d.dz[i])+sx[i]*dl;
            const double py=d.y[i]+travel[i]*(d.dy[i]-sy[i]*d.dz[i])+sy[i]*dl;
            // Implicit intersection c*(x^2+y^2+h^2)/2 = h.
            const double dh=hit[i]*(c*(x*px+y*py)+.5*dc*(x*x+y*y+h*h));
            const double nx=c*(px+sx[i]*dh)+dc*x, ny=c*(py+sy[i]*dh)+dc*y, nz=c*dh+dc*h;
            const double mx=c*x, my=c*y, mz=c*h-1.;
            const double du=-(nx*a.dx[i]+ny*a.dy[i]+nz*a.dz[i]+mx*d.dx[i]+my*d.dy[i]+mz*d.dz[i]);
            // Differentiate Snell's vector equation and return to the
            // fixed reference plane through the nominal intersection.
            d.dx[i]=mu*d.dx[i]+dg[i]*du*mx+g[i]*nx;
            d.dy[i]=mu*d.dy[i]+dg[i]*du*my+g[i]*ny;
            d.dz[i]=mu*d.dz[i]+dg[i]*du*mz+g[i]*nz;
            d.x[i]=px+(sx[i]-tx[i])*dh;
            d.y[i]=py+(sy[i]-ty[i])*dh;
            d.log_power[i]+=dlog[i]*du;
        }
    }
    return true;
}

template<bool derivatives>
inline bool evaluate_spot(const std::vector<Face>& faces, const std::vector<Variation>& vars,
                          double launch, double pupil, std::size_t rays, std::size_t batch,
                          std::size_t workers, std::array<double,2> field, const Coordinates* points,
                          const Columns* exit_rays, double weight, std::size_t stride,
                          double* out, double& measured) {
    const auto blocks=(rays+strip-1)/strip;
    std::size_t first=faces.size();
    for (const auto& v:vars) first=std::min(first,std::min(v.face,v.dependent));
    const auto jobs=rays<parallel_threshold ? 1 : std::min(blocks,workers);
    const auto bytes=rays*(sizeof(MeritSample)+vars.size()*sizeof(double))+blocks*sizeof(Summary)
                    +jobs*vars.size()*sizeof(Tangent);
    if (bytes>16*1024*1024) return false;
    std::vector<Summary> partial(blocks);
    std::vector<MeritSample> samples(rays);
    std::vector<double> logs(rays*vars.size());
    std::vector<Tangent> scratch(jobs*vars.size());
    const Illumination beam(field,launch-faces.front().vertex);
    Summary total;
    centre_on_chief<false>(total,beam,faces,launch,1./rays);
    std::atomic<bool> invalid{false};
    parallel_for(jobs,jobs,[&](auto begin,auto stop) {
        Columns lanes[2];
        auto* tangent=derivatives ? scratch.data()+begin*vars.size() : nullptr;
        for (auto block=blocks*begin/jobs;block<blocks*stop/jobs;++block) {
            auto& sum=partial[block];
            const auto end=std::min(rays,(block+1)*strip);
            for (auto base=block*strip;base<end;base+=std::min(batch,strip)) {
                const auto n=std::min(batch,end-base);
                if constexpr (derivatives) std::fill_n(tangent,vars.size(),Tangent{});
                // For a detector-only solve the train is fixed. Its exit
                // rays are already available and their tangents are zero.
                const auto last=faces.size()-1;
                if (!exit_rays) launch_strip(lanes[0],beam,launch,pupil,1./rays,points,rays,base,n);
                for (std::size_t k=0;!exit_rays && k<last;++k) {
                    auto& a=lanes[k%2];
                    auto& b=lanes[1-k%2];
                    if (!transmit_strip<false>(faces[k],n,a,b) ||
                        (derivatives && k>=first && !differentiate_face(faces[k],k,n,a,b,vars,tangent))) {
                        invalid=true;
                        return;
                    }
                }
                const auto& a=exit_rays ? exit_rays[block] : lanes[last%2];
                for (std::size_t i=0;i<n;++i) {
                    const double t=(faces.back().vertex-a.z[i])/a.dz[i];
                    const double x=a.x[i]+t*a.dx[i], y=a.y[i]+t*a.dy[i];
                    if (!(t>1e-9 && x*x+y*y<=faces.back().radius_sq)) {
                        invalid=true;
                        return;
                    }
                    samples[base+i]={x,y,a.w[i]};
                    sum.weight.add(a.w[i]);
                    const double dx=x-total.chief_x, dy=y-total.chief_y;
                    sum.sx.add(a.w[i]*dx);
                    sum.sy.add(a.w[i]*dy);
                    sum.sr2.add(a.w[i]*(dx*dx+dy*dy));
                    if constexpr (derivatives) for (std::size_t j=0;j<vars.size();++j) {
                        const auto& d=tangent[j];
                        const auto dt=((vars[j].face==last ? vars[j].distance : 0.)-t*d.dz[i])/a.dz[i];
                        auto* column=out+(j+1)*stride+2*(base+i);
                        column[0]=d.x[i]+t*d.dx[i]+dt*a.dx[i];
                        column[1]=d.y[i]+t*d.dy[i]+dt*a.dy[i];
                        logs[j*rays+base+i]=d.log_power[i];
                    }
                }
            }
        }
    });
    if (invalid) return false;
    for (const auto& s:partial) total.merge(s);
    const auto [w,x,y,rms,opl]=total.metrics();
    if (!(w>0)) return false;
    measured=rms;
    if constexpr (!derivatives) {
        spot_residuals(samples.data(),rays,weight,w,x,y,out);
        return true;
    }
    // Finish all centroid derivatives while the samples still hold power.
    struct Centre {double x,y,mean;};
    std::vector<Centre> centres(vars.size());
    for (std::size_t j=0;j<vars.size();++j) {
        auto* column=out+(j+1)*stride;
        const auto* log=logs.data()+j*rays;
        optomech::reduction::Accumulator dw,dx,dy;
        for (std::size_t i=0;i<rays;++i) {
            const auto& s=samples[i];
            dw.add(s.weight*log[i]);
            dx.add(s.weight*(column[2*i]+(s.x-x)*log[i]));
            dy.add(s.weight*(column[2*i+1]+(s.y-y)*log[i]));
        }
        centres[j]={dx.value()/w,dy.value()/w,dw.value()/w};
    }
    // The normalized scale is shared by the residual and every column.
    for (std::size_t i=0;i<rays;++i) {
        auto& s=samples[i];
        s.weight=std::sqrt(weight*s.weight/w);
        out[2*i]=s.weight*(s.x-x);
        out[2*i+1]=s.weight*(s.y-y);
    }
    for (std::size_t j=0;j<vars.size();++j) {
        auto* column=out+(j+1)*stride;
        const auto* log=logs.data()+j*rays;
        const auto [ux,uy,mean]=centres[j];
        for (std::size_t i=0;i<rays;++i) {
            const double scale=samples[i].weight;
            const double change=.5*(log[i]-mean);
            column[2*i]=scale*(column[2*i]-ux)+out[2*i]*change;
            column[2*i+1]=scale*(column[2*i+1]-uy)+out[2*i+1]*change;
        }
    }
    return true;
}
} // namespace om::ordered
