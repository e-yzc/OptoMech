#pragma once
#include "ordered.h"

namespace om::ordered::surface {

// The surface table uses signed vertex separations, curvature, conic and
// coefficients of u^p, u=x²+y². Scale includes the optimizer's box width.
enum Parameter { gap=-2, curvature=-1, conic=0 };
struct Variable {
    std::size_t face;
    int power;
    double scale;
};

// Differentials of the physical hit (z relative to its vertex), unit
// direction and log power. Two extra columns can follow the launch XY.
struct Differential {
    double x=0,y=0,z=0,dx=0,dy=0,dz=0,log_power=0;

    void add(const Differential& d,double s) {
        x+=s*d.x; y+=s*d.y; z+=s*d.z;
        dx+=s*d.dx; dy+=s*d.dy; dz+=s*d.dz; log_power+=s*d.log_power;
    }
};

// Explicit derivatives at fixed u of the sag and twice its radial slope.
// The conic base h satisfies 2h=c(u+(1+K)h²), including the plane c=0.
inline std::pair<double,double> partial(int power,double c,double k,double u,double root) {
    if (power>0) {
        const double p=std::pow(u,power-1);
        return {p*u,2*power*p};
    }
    const double h=c*u/(1+root), inv=1/(root*root*root);
    if (power==curvature) return {0.5*(u+k*h*h)/root,inv};
    return {0.5*c*h*h/root,0.5*c*c*c*u*inv};
}

// Reuse each nominal intersection for all columns. Differentiate the
// implicit sag constraint, the normalized normal, Snell and Fresnel in turn.
inline bool propagate(const Face& f,std::size_t face,bool image,const Ray& a,const Ray& b,
                      double travel,const std::vector<Variable>& vars,Differential* tangent,
                      std::size_t columns) {
    const double c=f.curvature, u=b.x*b.x+b.y*b.y;
    const double k=f.profile ? f.profile->f[physics::K1] : 1.;
    const double disc=1-k*c*c*u;
    if (!(disc>1e-12)) return false;
    const double root=std::sqrt(disc);
    double g=c/root, gu=0.5*k*c*c*c/(root*root*root);
    if (f.profile) {
        g+=2*f.profile->f[physics::NF];
        double p=1;
        int n=2;
        for (double term:f.profile->terms) {
            const double t=2*n*term*p;
            g+=t*u;
            gu+=(n-1)*t;
            ++n;
            p*=u;
        }
    }
    const double denom=a.dz-g*(a.dx*b.x+a.dy*b.y);
    const double inv=(f.reverse ? -1. : 1.)/std::sqrt(1+u*g*g);
    const double mx=inv*g*b.x,my=inv*g*b.y,mz=-inv;
    const double ci=denom*inv;
    if (!(ci>1e-8)) return false;
    const double mu=f.ratio;
    double bend=2*ci, slope=2, loss=0;
    if (!image && !f.mirror) {
        const double ct=-(b.dx*mx+b.dy*my+b.dz*mz);
        if (!(ct>1e-8)) return false;
        bend=mu*ci-ct;
        slope=mu-mu*mu*ci/ct;
        if (f.throughput<0 && mu!=1) {
            const double ds=mu*ci+ct,dp=ci+mu*ct,rs=bend/ds,rp=(ci-mu*ct)/dp;
            loss=-2*mu*(1-mu*mu)*(rs/(ds*ds)+rp/(dp*dp))/(ct*(1-0.5*(rs*rs+rp*rp)));
        }
    }
    for (std::size_t j=0;j<columns;++j) {
        auto& d=tangent[j];
        double dh=0,dg=0,dl=0;
        if (j<vars.size()) {
            const auto& v=vars[j];
            if (face==v.face) {
                if (v.power==gap) dl=v.scale;
                else {
                    const auto [height,gradient]=partial(v.power,c,k,u,root);
                    dh=v.scale*height;
                    dg=v.scale*gradient;
                }
            }
        }
        const double x=d.x+travel*d.dx,y=d.y+travel*d.dy,z=d.z+travel*d.dz-dl;
        const double dt=(dh+g*(b.x*x+b.y*y)-z)/denom;
        d.x=x+a.dx*dt; d.y=y+a.dy*dt; d.z=z+a.dz*dt;
        if (image) continue;
        dg+=2*gu*(b.x*d.x+b.y*d.y);
        const double nx=inv*(g*d.x+b.x*dg),ny=inv*(g*d.y+b.y*dg);
        const double proj=nx*mx+ny*my;
        const double dm_x=nx-mx*proj,dm_y=ny-my*proj,dm_z=-mz*proj;
        const double du=-(dm_x*a.dx+dm_y*a.dy+dm_z*a.dz+mx*d.dx+my*d.dy+mz*d.dz);
        const double factor=f.mirror ? 1. : mu;
        d.dx=factor*d.dx+du*slope*mx+bend*dm_x;
        d.dy=factor*d.dy+du*slope*my+bend*dm_y;
        d.dz=factor*d.dz+du*slope*mz+bend*dm_z;
        d.log_power+=loss*du;
    }
    return true;
}

// The aimed ray must continue to meet the same normalized stop target.
// Eliminate the two launch coordinates using the 2x2 stop-plane Jacobian.
inline bool fix_stop(Differential* d,std::size_t n) {
    const auto& a=d[n];
    const auto& b=d[n+1];
    const double det=a.x*b.y-b.x*a.y;
    if (!(std::abs(det)>1e-13*std::max(1.,std::abs(a.x*b.y)+std::abs(a.y*b.x)))) return false;
    for (std::size_t j=0;j<n;++j) {
        const double dx=(b.x*d[j].y-b.y*d[j].x)/det;
        const double dy=(a.y*d[j].x-a.x*d[j].y)/det;
        d[j].add(a,dx);
        d[j].add(b,dy);
    }
    return true;
}

// Differentiate the paraxial ray of unit input slope which crosses the
// axis at the stop. Its entrance height is -pupil_z relative to vertex 0.
// Hold that height fixed during the sweep and cancel the stop displacement
// with the original height transfer coefficient A.
inline double entrance_shift(const std::vector<Face>& faces,std::size_t stop,double entrance,
                             double A,const Variable& v) {
    double y=faces.front().vertex-entrance,slope=1,dy=0,ds=0;
    for (std::size_t j=0;j<stop;++j) {
        const auto& f=faces[j];
        const double mu=f.mirror ? -1. : f.ratio;
        const double c=f.curvature+(f.profile ? 2*f.profile->f[physics::NF] : 0.);
        const double dc=j!=v.face ? 0. : v.power==curvature ? v.scale : v.power==1 ? 2*v.scale : 0.;
        ds=mu*ds+(mu-1)*(dc*y+c*dy);
        slope=mu*slope+(mu-1)*c*y;
        const double length=faces[j+1].vertex-f.vertex;
        dy+=length*ds;
        if (j+1==v.face && v.power==gap) dy+=v.scale*slope;
        y+=length*slope;
    }
    return dy/A;
}

inline bool bundle(const std::vector<Face>& faces,const std::vector<Variable>& vars,
                   double launch,double distance,double pupil,double power,Coordinates field,
                   std::size_t stop,double radius,const double* samples,std::size_t count,
                   std::size_t batch,std::size_t workers,std::size_t first,
                   const double* cached,double* save,double* rays,double* columns,
                   std::size_t offset,std::size_t total) {
    double scale=1;
    const double entrance=pupil_z(faces,stop,&scale);
    const bool finite=std::isfinite(distance);
    if (finite) launch=faces.front().vertex-distance;
    const Illumination beam(field,launch-entrance,finite,faces.front().index);
    std::optional<StopAimer> aimer;
    if (radius && !cached) aimer.emplace(faces,stop,beam,launch,radius,scale);
    const bool aim_derivatives=radius && first<=stop;
    const auto n=vars.size(), width=n+(aim_derivatives ? 2 : 0);
    std::vector<double> shifts;
    if (first<=stop && (!radius || finite))
        for (const auto& v:vars) shifts.push_back(entrance_shift(faces,stop,entrance,scale,v));
    const auto jobs=batch<parallel_threshold ? 1 : std::min(workers,batch);
    std::vector<Differential> storage(width*jobs);
    std::atomic<bool> failed{false};
    const double incident=power*(1./total);
    auto run=[&](std::size_t i,Differential* d) {
        std::fill_n(d,width,Differential{});
        double z=launch;
        Ray ray;
        if (cached) {
            const auto* p=cached+i*8;
            ray={p[0],p[1],p[2],p[3],p[4],p[5],p[6],0,detected};
            z=p[7];
        } else {
            const auto point=samples ? Coordinates{samples[2*i],samples[2*i+1]} : optomech::sunflower(offset+i,total);
            if (aimer) {
                const auto aim=aimer->solve(point);
                if (!aim.converged) return false;
                ray=beam.start(aim.input[0],aim.input[1],incident);
            } else {
                const double u=point[0]*pupil*0.5,v=point[1]*pupil*0.5;
                ray=beam.start(u,v,incident);
                for (std::size_t j=0;j<shifts.size();++j) {
                    d[j].x=-shifts[j]*beam.dx/beam.dz;
                    d[j].y=-shifts[j]*beam.dy/beam.dz;
                    if (finite) {
                        const double s=-shifts[j]*ray.dz/(beam.distance*beam.distance);
                        const double proj=u*ray.dx+v*ray.dy;
                        d[j].dx=s*(u-ray.dx*proj);
                        d[j].dy=s*(v-ray.dy*proj);
                        d[j].dz=-s*ray.dz*proj;
                    }
                }
            }
            if (aim_derivatives) {
                if (finite) {
                    // A finite angular field moves the object point with
                    // the paraxial entrance pupil. The stop constraint can
                    // correct the direction, but not this displacement.
                    for (std::size_t j=0;j<n;++j) {
                        d[j].x=-shifts[j]*beam.dx/beam.dz;
                        d[j].y=-shifts[j]*beam.dy/beam.dz;
                    }
                    const double s=ray.dz/beam.distance;
                    d[n].dx=s*(1-ray.dx*ray.dx); d[n].dy=-s*ray.dx*ray.dy; d[n].dz=-s*ray.dx*ray.dz;
                    d[n+1].dx=d[n].dy; d[n+1].dy=s*(1-ray.dy*ray.dy); d[n+1].dz=-s*ray.dy*ray.dz;
                } else {
                    d[n].x=1;
                    d[n+1].y=1;
                }
            }
        }
        for (std::size_t j=cached ? first : 0;j<faces.size();++j) {
            if (save && j==first) {
                auto* p=save+i*8;
                p[0]=ray.x; p[1]=ray.y; p[2]=ray.dx; p[3]=ray.dy;
                p[4]=ray.dz; p[5]=ray.power; p[6]=ray.opl; p[7]=z;
            }
            const auto before=ray;
            const double start=z;
            const bool image=j+1==faces.size();
            ray=advance<false,false>(faces[j],j,image,z,ray);
            if (ray.status!=detected || !(ray.power>0)) return false;
            if (j<first && first>stop) continue;
            if (!(std::abs(before.dz)>1e-10)) return false;
            if (!propagate(faces[j],j,image,before,ray,(z-start)/before.dz,vars,d,j<=stop ? width : n))
                return false;
            if (aim_derivatives && j==stop && !fix_stop(d,n)) return false;
        }
        const double row[]={ray.x,ray.y,ray.dx,ray.dy,ray.dz,ray.power,ray.opl,double(ray.surface),0};
        std::copy_n(row,9,rays+9*i);
        for (std::size_t j=0;j<n;++j) {
            auto* out=columns+3*(j*count+i);
            out[0]=d[j].x; out[1]=d[j].y; out[2]=d[j].log_power;
        }
        return true;
    };
    transport::for_launch_batches(count,batch,[&](std::size_t start,std::size_t end) {
        if (failed) return;
        const auto size=end-start;
        parallel_for(jobs,jobs,[&](auto begin,auto last) {
            for (auto job=begin;job<last;++job) {
                auto* d=storage.data()+job*width;
                for (auto i=start+size*job/jobs;i<start+size*(job+1)/jobs;++i) {
                    if (!run(i,d)) {failed=true; return;}
                }
            }
        });
    });
    return !failed;
}
} // namespace om::ordered::surface
