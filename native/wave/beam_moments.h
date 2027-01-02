#pragma once
#include "mechanics/attach.h"
#include "wave/beam_path.h"
#include <stdexcept>

// ISO 11146 measurements. The exponential sum, gradients, free-space transfer
// and detector axes all use the same kernels as the field API.
namespace optomech::field::iso {
using Pair=std::array<double,2>;
struct Tensor {
    double a=0,b=0,d=0; // symmetric xx, xy, yy
    Pair values() const {
        double m=(a+d)*.5, r=std::hypot((a-d)*.5,b);
        return {m-r,m+r};
    }
    Tensor turn(double c,double s) const {
        return {c*c*a+2*c*s*b+s*s*d,c*s*(d-a)+(c*c-s*s)*b,s*s*a-2*c*s*b+c*c*d};
    }
    Pair diag(double angle) const {
        auto t=turn(std::cos(angle),std::sin(angle));
        return {t.a,t.d};
    }
};
inline constexpr double aligned=1e-4, round_beam=1e-2;
inline double mixing(Tensor w,Tensor x,Tensor u,double phi) {
    double c=std::cos(phi),s=std::sin(phi);
    auto l=w.turn(c,s), m=x.turn(c,s), n=u.turn(c,s);
    return std::max({std::abs(l.b)/std::sqrt(std::max(std::abs(l.a*l.d),1e-300)),
                     std::abs(n.b)/std::sqrt(std::max(std::abs(n.a*n.d),1e-300)),
                     std::abs(m.b)/std::sqrt(std::max(std::sqrt(std::abs(l.a*n.a*l.d*n.d)),1e-300))});
}
inline double principal(Tensor w,Tensor x,Tensor u) {
    auto mixed=[&](double phi) { return mixing(w,x,u,phi); };
    auto spread=[](Tensor a,double of){return of>0 ? std::hypot(a.d-a.a,2*a.b)/of : 0.;};
    if (mixed(0)<=aligned || std::max({spread(w,w.a+w.d),spread(u,u.a+u.d),
        spread(x,std::sqrt(std::abs((w.a+w.d)*(u.a+u.d))))})<round_beam) return 0;
    constexpr double bound=3.14159265358979323846/4;
    double best=bound,score=std::numeric_limits<double>::infinity(),step=bound/360;
    for (int i=-360;i<=360;++i) {
        double value=mixed(i*step);
        if (value<score) {score=value; best=i*step;}
    }
    double lo=std::max(-bound,best-step),hi=std::min(bound,best+step);
    for (int i=0;i<60;++i) {
        double m1=hi-.618*(hi-lo),m2=lo+.618*(hi-lo);
        if (mixed(m1)<mixed(m2)) hi=m2; else lo=m1;
    }
    return (lo+hi)/2>-bound ? (lo+hi)/2 : bound;
}
inline constexpr double iso_far=20,iso_width=3;
struct Plan { Pair z,far; };
inline Plan caustic_plan(Pair a,Pair x,Pair u) {
    Pair z{},zr{};
    for (int i=0;i<2;++i) {
        u[i]=std::max(u[i],1e-30);
        z[i]=-x[i]/u[i];
        zr[i]=std::sqrt(std::max(a[i]-x[i]*x[i]/u[i],1e-30))/std::sqrt(u[i]);
    }
    double low=std::min(zr[0],zr[1]),high=std::max(zr[0],zr[1]);
    if (high<3*low && std::abs(z[0]-z[1])<low/2) {
        z[0]=z[1]=(z[0]+z[1])/2;
        zr[0]=zr[1]=high;
    }
    for (int i=0;i<2;++i) {
        if (std::abs(z[i])<.01*zr[i]) z[i]=0;
        zr[i]=std::min(zr[i]*iso_far,1e9);
    }
    return {z,zr};
}

struct Summary {
    Pair diameter,waist,shift,rayleigh,m2;
    double angle=0;
    std::optional<Vec> stokes;
};

inline void finish(Summary& result,Pair here,Pair z,Pair a,Pair x,Pair u,double k) {
    for (int i=0;i<2;++i) {
        u[i]=std::max(1e-30,u[i]);
        double waist=std::sqrt(std::max(a[i]-x[i]*x[i]/u[i],0.));
        result.diameter[i]=4*std::sqrt(std::max(here[i],0.));
        result.waist[i]=4*waist;
        result.shift[i]=z[i]-x[i]/u[i];
        result.rayleigh[i]=waist/std::sqrt(u[i]);
        result.m2[i]=2*k*std::sqrt(std::max(a[i]*u[i]-x[i]*x[i],0.));
    }
}

struct Statistics {
    Pair center{},tilt{};
    Tensor w,x,u;
    Vec stokes{};
};
struct Grid {
    Pair center,half;
    double c=1,s=0;
    static Grid axes(Pair center,Tensor w,double scale) {
        auto v=w.values();
        // Isotropic windows have no preferred basis. Keep detector axes
        // for exactly round beams, including signed-zero covariances.
        double angle=w.a==w.d && !w.b ? 0. : .5*std::atan2(-2*w.b,w.d-w.a);
        double floor=std::max(1e-30,v[1]*1e-12);
        return {center,{scale*std::sqrt(std::max(v[0],floor)),scale*std::sqrt(std::max(v[1],floor))},
                std::cos(angle),std::sin(angle)};
    }
};

// Pack a single coherent source once per measurement plane. Orthogonal
// copies occupy distinct channels and add in intensity.
class Plane {
    struct Rows {
        std::vector<double> q,p,opl;
        std::vector<Complex> Q,c,pol;
    };
    std::array<Rows,2> groups;
    bool polarized=false;
    double k,sign;
    size_t workers,channels=1;
public:
    Plane(const Beam& beam,double axis,size_t threads,double z=0) : k(beam.k),sign(axis),workers(threads) {
        double start=beam.rows.front().row->hit->opl;
        for (const auto& row:beam.rows) start=std::min(start,row.row->hit->opl);
        for (const auto& b:beam.rows) {
            const auto& h=*b.row->hit;
            Rows& group=groups.at(h.copy);
            const double x=h.dir[0],y=h.dir[1],dz=z*sign;
            double travel=0;
            auto q=b.Q;
            auto amp=b.c;
            if (dz) {
                double pz=std::sqrt(1-(x*x+y*y));
                travel=dz/pz;
                const double d=dz/(pz*pz*pz);
                const Matrix eye{1.,0.,0.,1.};
                auto t=transfer(q,eye,Matrix{travel+d*x*x,d*x*y,d*x*y,travel+d*y*y},{},eye);
                if (!t.regular) throw std::invalid_argument("Degenerate beamlet in ISO measurement");
                q=t.Q;
                amp*=t.factor;
            }
            group.q.insert(group.q.end(),{h.x+travel*x,h.y+travel*y});
            group.p.insert(group.p.end(),{x,y});
            group.opl.push_back(h.opl-start+travel);
            group.Q.insert(group.Q.end(),q.begin(),q.end());
            group.c.push_back(amp);
            polarized |= b.row->pol!=Jones{};
            group.pol.insert(group.pol.end(),b.row->pol.begin(),b.row->pol.end());
        }
        channels=!polarized ? 1 : groups[1].c.empty() ? 2 : 4;
    }

    Statistics measure(const Grid& g,int n,bool grad=false,double far=0) const {
        const size_t count=size_t(n)*n;
        std::vector<double> pts(count*2),power(count);
        std::vector<Complex> E(count*channels), dE(grad ? E.size()*2 : 0);
        for (size_t i=0;i<count;++i) {
            const double x=g.half[0]*((i%n)*(2./(n-1))-1),y=g.half[1]*((i/n)*(2./(n-1))-1);
            pts[2*i]=g.center[0]+x*g.c-y*g.s;
            pts[2*i+1]=g.center[1]+x*g.s+y*g.c;
        }
        for (size_t i=0;i<groups.size();++i) {
            const auto& r=groups[i];
            if (!r.c.empty())
                evaluate({r.q.data(),r.p.data(),r.opl.data(),r.Q.data(),r.c.data(),k,pts.data(),
                          polarized ? r.pol.data() : nullptr,nullptr,E.data(),dE.data(),r.c.size(),channels,2*i},
                         count,workers,grad);
        }
        Statistics m;
        for (size_t i=0;i<count;++i) {
            for (size_t j=0;j<channels;++j) power[i]+=std::norm(E[i*channels+j]);
            for (size_t j=0;j<2;++j) m.center[j]+=pts[i*2+j]*power[i];
            if (polarized) for (size_t j=0;j<channels;j+=2) {
                auto x=E[i*channels+j],y=E[i*channels+j+1];
                auto product=x*std::conj(y);
                m.stokes[0]+=std::norm(x)-std::norm(y);
                m.stokes[1]+=2*product.real();
                m.stokes[2]+=2*product.imag();
            }
        }
        const double P=reduction::sum(0,count,[&](size_t i){return power[i];});
        if (!(P>1e-300 && std::isfinite(P))) throw std::invalid_argument("Unresolved field in ISO grid");
        for (auto& c:m.center) c/=P;
        for (auto& v:m.stokes) v/=P;
        for (size_t i=0;i<count;++i) {
            const double x=pts[2*i]-m.center[0],y=pts[2*i+1]-m.center[1];
            m.w.a+=power[i]*x*x;
            m.w.b+=power[i]*x*y;
            m.w.d+=power[i]*y*y;
            if (far>0) {
                const double t=power[i]/(x*x+y*y+far*far);
                m.u.a+=t*x*x;
                m.u.b+=t*x*y;
                m.u.d+=t*y*y;
            }
            if (!grad) continue;
            double fx=0,fy=0;
            for (size_t j=i*channels;j<(i+1)*channels;++j) {
                auto a=dE[2*j], b=dE[2*j+1];
                fx+=std::imag(std::conj(E[j])*a)*sign;
                fy+=std::imag(std::conj(E[j])*b)*sign;
                m.u.a+=std::norm(a);
                m.u.b+=std::real(std::conj(a)*b);
                m.u.d+=std::norm(b);
            }
            m.tilt[0]+=fx; m.tilt[1]+=fy;
            m.x.a+=x*fx; m.x.b+=.5*(y*fx+x*fy); m.x.d+=y*fy;
        }
        m.w={m.w.a/P,m.w.b/P,m.w.d/P};
        for (auto& v:m.tilt) v/=k*P;
        const double f=grad ? k*k*P : P;
        m.u={m.u.a/f-m.tilt[0]*m.tilt[0],m.u.b/f-m.tilt[0]*m.tilt[1],m.u.d/f-m.tilt[1]*m.tilt[1]};
        m.x={m.x.a/(k*P),m.x.b/(k*P),m.x.d/(k*P)};
        return m;
    }

    Statistics window(Pair center,Tensor w,double far) const {
        for (int i=0;i<30;++i) {
            auto m=measure(Grid::axes(center,w,2*iso_width),40);
            auto old=w.values(), next=m.w.values();
            bool settled=true;
            for (int j=0;j<2;++j)
                settled&=std::abs(std::sqrt(std::max(old[j],0.))-std::sqrt(std::max(next[j],0.)))
                         <=1e-3*std::sqrt(std::max(next[j],0.));
            settled&=std::hypot(m.center[0]-center[0],m.center[1]-center[1])<=1e-3*std::sqrt(std::max(next[0],0.));
            center=m.center; w=m.w;
            if (settled) break;
        }
        return measure(Grid::axes(center,w,2*iso_width),80,false,far);
    }
};

inline Summary summarize(const Beam& beam,size_t workers) {
    if (beam.rows.empty()) throw std::invalid_argument("ISO field size outside report limit");
    double sum=reduction::sum(0,beam.rows.size(),[&](size_t i){return beam.rows[i].row->hit->power;});
    if (!(sum>1e-300)) throw std::invalid_argument("No power in ISO field");
    Pair center{}, mean{}, geo{},spread{};
    double radius=0;
    bool polarized=false;
    double axis=beam.rows.front().row->hit->dir[2]<0 ? -1. : 1.;
    for (const auto& b:beam.rows) {
        const auto& h=*b.row->hit;
        polarized|=b.row->pol!=Jones{};
        center[0]+=h.x*(h.power/sum); center[1]+=h.y*(h.power/sum);
        for (size_t i=0;i<2;++i) mean[i]+=h.dir[i]*(h.power/sum);
    }
    for (const auto& b:beam.rows) {
        const auto& h=*b.row->hit;
        const double x=h.x-center[0], y=h.y-center[1];
        geo[0]+=(h.power/sum)*x*x; geo[1]+=(h.power/sum)*y*y;
        for (int i=0;i<2;++i) spread[i]+=(h.power/sum)*std::pow(h.dir[i]-mean[i],2);
        auto ev=Tensor{b.Q[0].imag(),b.Q[1].imag(),b.Q[3].imag()}.values();
        radius=std::max(radius,std::hypot(x,y)+2*std::sqrt(2/(beam.k*std::max(ev[0],1e-30))));
    }
    Grid g{center,{}};
    for (int i=0;i<2;++i)
        g.half[i]=6*std::hypot(std::sqrt(geo[i]),std::min(radius/2,1/(2*beam.k*std::max(1e-12,std::sqrt(spread[i])))));
    Plane plane(beam,axis,workers);
    Statistics m;
    for (int n:{40,56,72}) {
        m=plane.measure(g,n);
        g={m.center,{5*std::max(1e-9,std::sqrt(m.w.a)),5*std::max(1e-9,std::sqrt(m.w.d))}};
    }
    Summary result;
    if (polarized) result.stokes=plane.measure(g,64).stokes;
    if (std::abs(m.w.b)>aligned*std::sqrt(std::abs(m.w.a*m.w.d))) {
        for (int n=0;n<40;++n) {
            auto old=m.w.values();
            m=plane.measure(Grid::axes(m.center,m.w,5),56);
            auto next=m.w.values();
            if (std::abs(next[0]-old[0])<=.002*std::abs(old[0]) &&
                std::abs(next[1]-old[1])<=.002*std::abs(old[1])) break;
        }
        g=Grid::axes(m.center,m.w,5);
    }
    m=plane.measure(g,beam.edge ? 64:128,true);
    const double angle=principal(m.w,m.x,m.u);
    result.angle=angle*180/3.14159265358979323846;
    Pair a=m.w.diag(angle),x=m.x.diag(angle),u=m.u.diag(angle),here=a,z{};
    if (beam.edge) {
        const auto plan=caustic_plan(a,x,u);
        z=plan.z;
        std::map<std::pair<double,double>,Statistics> seen;
        auto at=[&](double t,double far=0) {
            if (!std::isfinite(t)) throw std::invalid_argument("Nonfinite beam waist");
            auto [it,added]=seen.try_emplace({t,far});
            if (added) {
                auto move=[&](auto f){return f(m.w)+2*f(m.x)*t+f(m.u)*t*t;};
                Tensor w{move([](Tensor v){return v.a;}),move([](Tensor v){return v.b;}),move([](Tensor v){return v.d;})};
                Pair c{m.center[0]+m.tilt[0]*t,m.center[1]+m.tilt[1]*t};
                it->second=t ? Plane(beam,axis,workers,t).window(c,w,far) : plane.window(c,w,far);
            }
            return it->second;
        };
        here=at(0).w.diag(angle);
        for (int i=0;i<2;++i) {
            double d=plan.far[i];
            a[i]=at(z[i]).w.diag(angle)[i];
            auto plus=at(z[i]+d,d),minus=at(z[i]-d,d);
            x[i]=(plus.w.diag(angle)[i]-minus.w.diag(angle)[i])/(4*d);
            u[i]=(plus.u.diag(angle)[i]+minus.u.diag(angle)[i])/2-a[i]/(d*d);
        }
    }
    finish(result,here,z,a,x,u,beam.k);
    return result;
}
} // namespace optomech::field::iso
