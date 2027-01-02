// Recover detector routes from transmitted and reflected branches. Parent
// indices only survive one launch tile. A detector keeps one witness per path.
#pragma once
#include "wave/field_refinement.h"
#include "tracing/geometric.h"
#include "tracing/intersection.h"
#include "sequential/ordered_pupil.h"
#include "wave/scalar_relay.h"
#include <set>
#include <sstream>
#include <iomanip>

namespace optomech::physical {
using namespace physics;
using Complex=scalar::Complex;
using Grid=std::vector<Complex>;
using Pair=std::array<double,2>;
using Route=std::vector<std::pair<I,bool>>;
inline void require(bool ok) {
    if (!ok) throw std::invalid_argument("Unsupported physical route or sampling");
}
inline double dot3(const Vec& a,const Vec& b) {return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline Vec minus(const Vec& a,const Vec& b,double c=1.) {return {a[0]-c*b[0],a[1]-c*b[1],a[2]-c*b[2]};}
inline double norm(const Vec& a) {return std::sqrt(dot3(a,a));}
inline std::string number(double x,int digits=6) {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s<<std::setprecision(digits)<<x;
    return s.str();
}

struct Face {
    const Element* el;
    const double *f,*t,*terms;
    const I* flags;
    I k;
    Vec axis(int i=2) const {return {f[R0+i],f[R0+i+3],f[R0+i+6]};}
    Vec position() const {return {f[O],f[O+1],f[O+2]};}
    I kind() const {return flags[I_KIND];}
    om::radial::Face meridian(double z,double sign,double bore) const {
        require(kind()==KIND_REFRACT && flags[I_SHAPE]==-1 && !flags[I_SP] && f[WY]==1 && !flags[I_TOR]);
        return {el->name,z,sign,std::min(f[APRAD],bore),f[C],f[K1]-1.,
                {terms,terms+flags[I_NASPH]},t[0],t[1],t[2],false};
    }
};

struct Step {
    Face face;
    bool reflected;
    double z;
    Vec offset;
    Frame frame;
    Pair local(double x,double y) const {
        auto n=face.axis();
        Vec p=minus(minus(offset,frame[0],-x),frame[1],-y);
        p=minus(p,frame[2],dot3(p,n)/dot3(frame[2],n));
        return {dot3(p,face.axis(0)),dot3(p,face.axis(1))};
    }
};

struct Train {
    const Scene& scene;
    const om::transport::Packed& p;
    const Source& s;
    std::vector<Face> faces;
    std::vector<Route> routes;
    std::map<std::string,double> bores;
    std::vector<std::pair<Vec,I>> blocked;
    I detector=-1;

    Train(const Scene& scene,const std::string& name,std::size_t workers)
      : scene(scene),p(scene.packed),s(scene.sources.at(0)) {
        require(scene.sources.size()==1 && !scene.polarized && scene.obstacles.empty() && s.count<=200000);
        for (const auto& e:scene.elements) {
            if (name==e.name) {
                detector=I(faces.size());
                require(e.type=="detector" || (e.type=="monitor" && p.monitor_direction.at(detector)>=0));
            }
            for (std::size_t j=0;j<e.faces;++j) {
                I k=I(faces.size());
                faces.push_back({&e,p.sf.data()+k*NF,p.ntab.data()+k*NTAB_COLS,
                                 p.sa.data()+k*p.n_asph,p.si.data()+k*NI,k});
            }
            if (e.type=="lens")
                for (std::size_t j=0;j<scene.hardware.size();++j) {
                    const auto& b=scene.hardware[j];
                    if (p.body_names[j]==e.name && p.body_roles[j]=="mount" && b.bore>0 &&
                        std::isnan(b.end) && norm(cross(minus(b.anchor,e.position),e.axis))<1e-8 &&
                        std::abs(dot3(mech::frame(b.yaw,b.pitch)[0],e.axis))>1-1e-12) bores[e.name]=b.bore;
                }
        }
        require(detector>=0);
        om::transport::Params params;
        params.workers=workers; params.wave_history=true;
        params.min_child_power=scene.min_child_power;
        om::transport::BatchBudget budget;
        params.budget=&budget;
        std::map<I,Route> unique;
        std::set<I> seen;
        om::transport::for_launch_batches(scene.rays.size(),2048,[&](auto first,auto stop) {
            std::vector<om::transport::Ray> rays(scene.rays.begin()+first,scene.rays.begin()+stop);
            for (auto& ray:rays) ray.id=-1;
            auto trace=om::transport::trace(rays,p,params);
            require(!trace.ray_limit && !trace.stopped_at_bounce_limit && trace.total_internal_reflections==0);
            std::set<std::pair<I,I>> wanted;
            for (const auto& h:trace.hits) if (h.surface==detector && h.power>0) {
                require(h.dir[2]>0);
                if (!seen.count(h.path)) wanted.emplace(h.id,h.path);
            }
            std::map<std::pair<I,I>,std::pair<I,bool>> links;
            for (I j=0;j<I(trace.wave_steps.size());++j) {
                const auto& w=trace.wave_steps[j];
                if (w.surface>=I(p.names.size())) {
                    blocked.emplace_back(minus(w.pos,w.dir,-w.distance),w.surface-I(p.names.size()));
                    continue;
                }
                if (w.surface==detector && w.recorded && wanted.count({w.id,w.next}) && seen.insert(w.next).second) {
                    Route r{{detector,false}};
                    I key=w.path;
                    while (key) {
                        auto [index,reflected]=links.at({w.id,key});
                        const auto& prev=trace.wave_steps[index];
                        require(index<j && r.size()<64 && prev.surface>=0 && prev.surface<I(faces.size()));
                        if (prev.split) require(prev.children==1);
                        if (faces[prev.surface].kind()!=KIND_MONITOR) r.emplace_back(prev.surface,reflected);
                        key=prev.path;
                    }
                    std::reverse(r.begin(),r.end());
                    require(unique.emplace(w.path,std::move(r)).second);
                    require(unique.size()<=32);
                }
                if (w.continues) require(links.emplace(std::make_pair(w.id,w.next),std::make_pair(j,w.reflected)).second);
                for (std::size_t k=0;k<w.children;++k)
                    require(links.emplace(std::make_pair(w.id,trace.wave_children[w.first_child+k]),std::make_pair(j,true)).second);
            }
            for (auto key:wanted) require(seen.count(key.second));
        });
        for (auto& entry:unique) {
            const auto& r=entry.second;
            if (std::find(routes.begin(),routes.end(),r)!=routes.end()) continue;
            for (const auto& other:routes) {
                auto match=std::mismatch(r.begin(),r.end(),other.begin(),other.end());
                require(match.first!=r.end() && match.second!=other.end() &&
                        match.first->first==match.second->first && faces[match.first->first].kind()==KIND_SPLIT);
            }
            routes.push_back(r);
        }
        require(!routes.empty());
    }

    std::vector<Step> steps(const Route& route,double width,bool relay) const {
        Vec start=s.position;
        auto frame=frame_from_axis(s.axis);
        std::vector<Step> path;
        const double radius=width/std::sqrt(2.);
        const Element* previous=nullptr;
        for (auto [k,reflected]:route) {
            const Face& face=faces[k];
            const auto& axis=frame[2];
            const auto normal=face.axis(),delta=minus(face.position(),start);
            const double z=dot3(delta,axis),cosine=dot3(axis,normal);
            const auto offset=minus(minus(start,face.position()),axis,-z);
            require(z>0 && std::abs(cosine)>1e-9 && (k==detector || norm(offset)<=1e-8));
            if (!(face.kind()==KIND_SPLIT || (face.kind()==KIND_MIRROR && !face.f[C] && !face.flags[I_NASPH])))
                require(norm(cross(normal,axis))<=1e-9);
            for (const auto& [b,id]:blocked) {
                if (relay && p.body_roles.at(id)=="mount" && bores.count(p.body_names[id])) continue;
                const auto d=minus(b,start);
                double a=dot3(d,axis);
                require(a<0 || a>z || norm(minus(d,axis,a))>radius);
            }
            std::vector<Step> stops;
            for (const auto& f:faces) {
                if (f.el==face.el || f.el==previous || f.kind()==KIND_MONITOR) continue;
                const Vec d=minus(f.el->position,start);
                const double at=dot3(d,axis),reach=std::max(.5*f.el->diameter,f.f[STOPRAD]);
                const Vec shift=minus(minus(start,f.el->position),axis,-at);
                if (norm(shift)>radius+reach) continue;
                const double sine=norm(cross(f.el->axis,axis));
                if (f.el->faces==1 && !f.f[C] && !f.flags[I_NASPH]) {
                    if (at+reach*sine<0 || at-reach*sine>z) continue;
                    const double a=dot3(d,f.el->axis), b=dot3(minus(d,axis,z),f.el->axis);
                    if (std::min(a,b)>radius*sine || std::max(a,b)<-radius*sine) continue;
                } else if (at < -reach || at>z+reach) continue;
                require(f.kind()==KIND_ABSORBER && f.el->type=="block" && sine<=1e-9 && at>0 && at<z);
                stops.push_back({f,false,at,shift,frame});
            }
            std::stable_sort(stops.begin(),stops.end(),[](auto& a,auto& b){return a.z<b.z;});
            double prev=0;
            for (auto stop:stops) {
                double at=stop.z;
                stop.z-=prev;
                path.push_back(stop);
                prev=at;
            }
            path.push_back({face,reflected,z-prev,offset,frame});
            if (reflected) for (auto& v:frame) v=minus(v,normal,2*dot3(v,normal));
            start=face.position();
            previous=face.el;
        }
        return path;
    }
    bool inside(const Face& face,double x,double y) const {
        if (face.flags[I_SHAPE]<0) return x*x+y*y<=square(face.f[APRAD]);
        const I n=I(p.names.size());
        return inside_aperture(face.k,x,y,1.,{p.sf.data(),{n,NF}},{p.si.data(),{n,NI}},{p.sp.data(),{n,p.n_poly,2}});
    }
};
}
