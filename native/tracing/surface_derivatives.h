#pragma once
#include "sequential/ordered.h"
#include "core/dual.h"

namespace om::ordered::surface {

// The surface table uses signed vertex separations, curvature, conic and
// coefficients of u^p, u=x²+y². Scale includes the optimizer's box width.
enum Parameter { glass=-3, gap=-2, curvature=-1, conic=0 };
struct Variable {
    std::size_t face;
    int power;
    double scale;
    // A glass changes the index on both sides of any intervening mirrors.
    std::size_t exit_face=std::size_t(-1);
    std::size_t dependent=std::size_t(-1);
    double dc=0;

    double ratio(const Face& f,std::size_t i) const {
        if (power!=glass || f.mirror) return 0;
        const double after=f.index/f.ratio;
        if (i==face) return (ad::Dual(f.index)/ad::Dual(after,scale)).derivative;
        if (i==exit_face) return (ad::Dual(f.index,scale)/after).derivative;
        return 0;
    }
};

inline Variable variable(const std::vector<Face>& faces,std::size_t index,int kind,double scale) {
    if (index>=faces.size() || kind<glass || kind>49 || !std::isfinite(scale))
        throw std::invalid_argument("Invalid surface derivative");
    Variable v{index,kind,scale};
    if (kind==glass) {
        if (faces[index].mirror || index+1==faces.size())
            throw std::invalid_argument("Expected a transmitting interface for glass derivative");
        v.exit_face=index+1;
        while (v.exit_face<faces.size() && faces[v.exit_face].mirror) ++v.exit_face;
    }
    return v;
}

// Use the same paraxial update for the entrance pupil and the focal goals.
// A gap variable belongs to the following vertex.
inline void paraxial(const std::vector<Face>& faces,const Variable& v,std::size_t end,
                     ad::Dual& y,ad::Dual& slope) {
    for (std::size_t i=0;i<end;++i) {
        const auto& f=faces[i];
        const ad::Dual mu(f.mirror ? -1. : f.ratio,v.ratio(f,i));
        double dc=i==v.dependent ? v.dc : 0.;
        if (i==v.face) {
            if (v.power==curvature) dc+=v.scale;
            if (v.power==1) dc+=2*v.scale;
        }
        const ad::Dual c(f.curvature+(f.profile ? 2*f.profile->f[physics::NF] : 0.),dc);
        slope=mu*slope+(mu-1)*c*y;
        if (i+2<faces.size()) {
            const ad::Dual length(faces[i+1].vertex-f.vertex,i+1==v.face && v.power==gap ? v.scale : 0.);
            y=y+length*slope;
        }
    }
}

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
template<bool coupled,bool full>
inline bool propagate(const Face& f,std::size_t face,bool image,const Ray& a,const Ray& b,
                      double travel,const std::vector<Variable>& vars,Differential* tangent,
                      std::size_t columns,double* optical) {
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
    const double inv=((full && f.pose ? a.dz<0 : f.reverse) ? -1. : 1.)/std::sqrt(1+u*g*g);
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
            if (face==v.face && v.power!=glass) {
                if (v.power==gap) dl=full && f.pose ? 0. : v.scale;
                else {
                    const auto [height,gradient]=partial(v.power,c,k,u,root);
                    dh=v.scale*height;
                    dg=v.scale*gradient;
                }
            }
            if constexpr (coupled) if (face==v.dependent) {
                const auto [height,gradient]=partial(curvature,c,k,u,root);
                dh+=v.dc*height;
                dg+=v.dc*gradient;
            }
        }
        const double x=d.x+travel*d.dx,y=d.y+travel*d.dy,z=d.z+travel*d.dz-dl;
        const double dt=(dh+g*(b.x*x+b.y*y)-z)/denom;
        if constexpr (full) {
            optical[j]+=f.index*dt;
            if (j<vars.size()) {
                const auto& v=vars[j];
                if (v.power==glass && v.face<face && face<=v.exit_face) optical[j]+=v.scale*travel;
            }
        }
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
        if constexpr (coupled) {
            // The existing terms differentiate incidence and the moving
            // normal at fixed index ratio. Add only the direct ratio term.
            const double dmu=j<vars.size() ? vars[j].ratio(f,face) : 0.;
            if (dmu!=0.) {
                const ad::Dual ratio(mu,dmu);
                const auto ct=sqrt(1-ratio*ratio*(1-ci*ci));
                const auto deflection=ratio*ci-ct;
                d.dx+=dmu*a.dx+deflection.derivative*mx;
                d.dy+=dmu*a.dy+deflection.derivative*my;
                d.dz+=dmu*a.dz+deflection.derivative*mz;
                if (f.throughput<0) {
                    const auto rs=deflection/(ratio*ci+ct);
                    const auto rp=(ci-ratio*ct)/(ci+ratio*ct);
                    const auto transmission=1-.5*(rs*rs+rp*rp);
                    d.log_power+=transmission.derivative/transmission.value;
                }
            }
        }
    }
    return true;
}

// The aimed ray must continue to meet the same normalized stop target.
// Eliminate the two launch coordinates using the 2x2 stop-plane Jacobian.
inline bool fix_stop(Differential* d,std::size_t n,double* optical) {
    const auto& a=d[n];
    const auto& b=d[n+1];
    const double det=a.x*b.y-b.x*a.y;
    if (!(std::abs(det)>1e-13*std::max(1.,std::abs(a.x*b.y)+std::abs(a.y*b.x)))) return false;
    for (std::size_t j=0;j<n;++j) {
        const double dx=(b.x*d[j].y-b.y*d[j].x)/det;
        const double dy=(a.y*d[j].x-a.x*d[j].y)/det;
        if (optical) optical[j]+=dx*optical[n]+dy*optical[n+1];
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
    ad::Dual y=faces.front().vertex-entrance,slope=1;
    paraxial(faces,v,stop,y,slope);
    return y.derivative/A;
}

// Frame derivatives are world-space vertex velocity and angular velocity.
// Rotate the ray relative to the moving frame, then restore world coordinates
// after the interaction. The detector keeps its local readout.
using Triple=std::array<double,3>;
inline Triple rotate(const Pose& p,Triple x,bool local) {
    Triple y{};
    for (int i=0;i<3;++i) for (int k=0;k<3;++k)
        y[i]+=x[k]*p[3+(local ? 3*i+k : 3*k+i)];
    return y;
}

inline void transform(const Pose& p,Ray& r,double& z,Differential* d,std::size_t width,
                      std::size_t n,const double* motion,bool local) {
    Triple x{r.x,r.y,z},v{r.dx,r.dy,r.dz};
    if (local) for (int k=0;k<3;++k) x[k]-=p[k];
    else {x=rotate(p,x,false); v=rotate(p,v,false);}
    for (std::size_t j=0;j<width;++j) {
        auto& a=d[j];
        Triple dx{a.x,a.y,a.z},dv{a.dx,a.dy,a.dz};
        if (!local) {dx=rotate(p,dx,false); dv=rotate(p,dv,false);}
        if (j<n) {
            const double* m=motion+6*j;
            for (int k=0;k<3;++k) {
                const int l=(k+1)%3,h=(k+2)%3;
                const double sign=local ? -1. : 1.;
                dx[k]+=sign*(m[k]+m[3+l]*x[h]-m[3+h]*x[l]);
                dv[k]+=sign*(m[3+l]*v[h]-m[3+h]*v[l]);
            }
        }
        if (local) {dx=rotate(p,dx,true); dv=rotate(p,dv,true);}
        a.x=dx[0]; a.y=dx[1]; a.z=dx[2];
        a.dx=dv[0]; a.dy=dv[1]; a.dz=dv[2];
    }
    if (local) {x=rotate(p,x,true); v=rotate(p,v,true);}
    else for (int k=0;k<3;++k) x[k]+=p[k];
    r.x=x[0]; r.y=x[1]; z=x[2];
    r.dx=v[0]; r.dy=v[1]; r.dz=v[2];
}

struct Path {
    const double* motion=nullptr;
    std::size_t stride=0;
    const double* launches=nullptr; // per-ray world XYZ and unit direction
    bool vignette=false;
};

template<bool coupled,bool full=false>
inline bool bundle(const std::vector<Face>& faces,const std::vector<Variable>& vars,
                   double launch,double distance,double pupil,double power,Coordinates field,
                   std::size_t stop,double radius,const double* samples,std::size_t count,
                   std::size_t batch,std::size_t workers,std::size_t first,
                   const double* cached,double* save,double* rays,double* columns,
                   std::size_t offset,std::size_t total,Path path) {
    double scale=1;
    const double entrance=full && path.launches ? 0. : pupil_z(faces,stop,&scale);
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
    std::vector<double> distances(full ? width*jobs : 0);
    auto run=[&](std::size_t i,Differential* d) {
        double* optical=nullptr;
        if constexpr (full) {
            optical=distances.data()+(d-storage.data());
            std::fill_n(optical,width,0.);
        }
        std::fill_n(d,width,Differential{});
        double z=launch;
        Ray ray;
        if (full && path.launches) {
            const auto* p=path.launches+6*i;
            ray={p[0],p[1],p[3],p[4],p[5],incident,0.,0,detected};
            z=p[2];
        } else if (cached) {
            const auto* p=cached+i*8;
            ray={p[0],p[1],p[2],p[3],p[4],p[5],p[6],0,detected};
            z=p[7];
        } else {
            const auto point=samples ? Coordinates{samples[2*i],samples[2*i+1]} : optomech::sunflower(offset+i,total);
            if (aimer) {
                const auto aim=aimer->solve(point);
                if (!aim.converged) return false;
                ray=aimer->start(aim.input,incident,z);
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
                    if constexpr (full) {
                        optical[n]=beam.index*beam.dx;
                        optical[n+1]=beam.index*beam.dy;
                    }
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
            const bool image=j+1==faces.size();
            const auto active=j<=stop ? width : n;
            const auto& f=faces[j];
            if constexpr (full) if (f.pose)
                transform(*f.pose,ray,z,d,active,n,path.motion+j*path.stride,true);
            const auto before=ray;
            const double start=z;
            ray=advance<false,false>(faces[j],j,image,z,ray);
            if constexpr (full) if (path.vignette && ray.status==clipped) {
                auto* row=rays+9*i;
                std::fill_n(row,9,0.);
                row[7]=double(j); row[8]=double(clipped);
                for (std::size_t k=0;k<n;++k) std::fill_n(columns+7*(k*count+i),7,0.);
                return true;
            }
            if (ray.status!=detected || !(ray.power>0)) return false;
            if (!full && j<first && first>stop) continue;
            if (!(std::abs(before.dz)>1e-10)) return false;
            if (!propagate<coupled,full>(f,j,image,before,ray,(z-start)/before.dz,vars,d,active,optical))
                return false;
            if (aim_derivatives && j==stop && !fix_stop(d,n,optical)) return false;
            if constexpr (full) if (f.pose && !image)
                transform(*f.pose,ray,z,d,j<stop ? width : n,n,path.motion+j*path.stride,false);
        }
        const double row[]={ray.x,ray.y,ray.dx,ray.dy,ray.dz,ray.power,ray.opl,double(ray.surface),0};
        std::copy_n(row,9,rays+9*i);
        for (std::size_t j=0;j<n;++j) {
            auto* out=columns+(full ? 7 : 3)*(j*count+i);
            if constexpr (full) {
                out[3]=d[j].dx; out[4]=d[j].dy; out[5]=d[j].dz; out[6]=optical[j];
            }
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
