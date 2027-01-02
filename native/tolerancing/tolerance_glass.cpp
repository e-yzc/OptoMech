#include "tolerancing/tolerance.h"
#include "sequential/ordered_design.h"
#include <numeric>

namespace optomech::tolerance {
namespace {
using std::size_t;
using std::string;
using om::ordered::Face;
constexpr double rad=3.14159265358979323846/180.;

void require(bool ok, const string& message) {
    if (!ok) throw std::invalid_argument("tolerancing: "+message);
}

// The two wedge components specify the slopes of the exit normal. Keep
// the rear vertex fixed and construct an orthonormal frame in lens space.
Frame rear_frame(double x, double y) {
    const Vec normal=unit({x,y,1}), tangent=unit({1,0,-x});
    return {tangent,cross(normal,tangent),normal};
}

Vec local(const Frame& frame, Vec a) {
    Vec out;
    for (int j=0;j<3;++j) out[j]=std::inner_product(a.begin(),a.end(),frame[j].begin(),0.);
    return out;
}

// Only wedged trials need rotated ray coordinates. Each face still uses
// ordered::advance for intersection, aperture, Fresnel loss and refraction.
om::ordered::Summary trace_wedged(const std::vector<Face>& faces, const std::vector<Frame>& frames,
                                   const std::vector<std::array<double,2>>& pupil, double diameter,
                                   double launch, std::array<double,2> field) {
    using namespace om::ordered;
    const Illumination beam(field,launch);
    Summary summary;
    for (const auto& uv:pupil) {
        auto ray=beam.start(uv[0]*diameter/2,uv[1]*diameter/2,1./pupil.size());
        double z=launch;
        for (size_t j=0;j<faces.size() && ray.status==detected;++j) {
            const auto& f=faces[j];
            if (j%2 && frames[j/2][2][2]!=0) {
                const auto& frame=frames[j/2];
                auto p=local(frame,{ray.x,ray.y,z-f.vertex});
                auto d=local(frame,{ray.dx,ray.dy,ray.dz});
                ray.x=p[0]; ray.y=p[1]; z=f.vertex+p[2];
                ray.dx=d[0]; ray.dy=d[1]; ray.dz=d[2];
                ray=advance(f,j,false,z,ray);
                p=world_vector(frame,{ray.x,ray.y,z-f.vertex});
                d=world_vector(frame,{ray.dx,ray.dy,ray.dz});
                ray.x=p[0]; ray.y=p[1]; z=f.vertex+p[2];
                ray.dx=d[0]; ray.dy=d[1]; ray.dz=d[2];
            } else ray=advance(f,j,j+1==faces.size(),z,ray);
        }
        if (ray.status==detected) {
            if (!summary.counts[0]) {
                summary.chief_x=ray.x;
                summary.chief_y=ray.y;
            }
            ray.x-=summary.chief_x;
            ray.y-=summary.chief_y;
        }
        summary.record(ray);
    }
    return summary;
}
}

void Study::prepare_ordered(const Value& root, const Value& spec, Records& records) {
    if (root.str("kind")=="sequential-surfaces") prepare_surfaces(root,records);
    else {
        ordered=prescription(root);
        // Resolve glass dispersion once with the same catalog as fixed_report.
        bench=build_scene(parse_yaml(ordered->bench()),records,LaunchMode::Batched);
    }
    const double count=spec.num("rays_per_wavelength",200);
    require(count>=1 && count<=1000000 && std::floor(count)==count,"invalid rays_per_wavelength");
    rays=size_t(count);
    const auto& angles=spec.has("fields_deg") ? spec : root;
    if (angles.has("fields_deg")) {
        for (const auto& field:angles.get("fields_deg").list()) {
            const auto& xy=field.list();
            require(xy.size()==2,"expected [x, y] field angles");
            fields.push_back({xy[0].number(),xy[1].number()});
            om::ordered::Illumination(fields.back(),0); // validate angular domain
        }
    } else fields.push_back({});
    require(!fields.empty() && fields.size()*bench.sources.size()<=1024,"expected 1 to 1024 field/wavelength pairs");
    launches=rays*fields.size()*bench.sources.size();
    pupil.reserve(rays);
    for (size_t i=0;i<rays;++i) pupil.push_back(sunflower(i,rays));
}

void Study::add_manufacturing(Error& error) {
    const auto it=std::find_if(bench.elements.begin(),bench.elements.end(),
                               [&](const Element& e){return e.name==error.target;});
    require(it!=bench.elements.end() && it->type=="lens" && it->faces==2 && it->edges==1 &&
            !it->cylinder && !it->lens_half_size[0],error.target+": expected a circular singlet");
    const auto index=size_t(it-bench.elements.begin());
    if (error.axis=="r1") require(it->curvature_front!=0,"cannot perturb a plane radius r1");
    if (error.axis=="r2") require(it->curvature_back!=0,"cannot perturb a plane radius r2");
    if (error.rotation) require(it->curvature_back==0 && it->back.spherical(),"wedge requires a planar rear face");
    if (ordered) {
        error.lens=index;
        return;
    }
    require(error.axis!="gap_after","gap_after needs a sequential prescription");
    auto part=std::find_if(parts.begin(),parts.end(),[&](const Part& p){return p.element==index;});
    error.lens=size_t(part-parts.begin());
    if (part==parts.end()) {
        auto radius=[](double c){return c ? 1/c : std::numeric_limits<double>::infinity();};
        parts.push_back({index,surfaces_of(*it),{it->name,radius(it->curvature_front),radius(it->curvature_back),
                         it->thickness,it->diameter,0,0.,it->front,it->back}});
    }
}

void Study::perturb(std::vector<Singlet>& lenses, std::vector<Glass>& glass, const Point& delta,
                    const Condition* condition,double focus,std::ostream* barrel_report,BarrelFit* fit) const {
    const auto* barrel=ordered && ordered->barrel ? &*ordered->barrel : nullptr;
    double bore_error=0;
    for (size_t j=0;j<delta.size();++j) {
        const auto& error=errors[j];
        if (error.axis=="bore_diameter") bore_error+=delta[j];
        if (!error.lens) continue;
        const auto k=*error.lens;
        auto& g=glass[k];
        if (error.axis=="index") g.dn+=delta[j];
        else if (error.axis=="wedge_x_deg") g.wedge_x+=delta[j];
        else if (error.axis=="wedge_y_deg") g.wedge_y+=delta[j];
        else lenses[k].variable(error.axis)+=delta[j];
    }
    if (condition) for (size_t i=0;i<lenses.size();++i) {
        auto& l=lenses[i];
        const auto& c=condition->components[i];
        // Front seats constrain the pitch, rear seats constrain the clear gap.
        l.gap*=c.gap;
        if (c.front_pitch) l.gap+=l.thickness*(c.gap-c.scale);
        l.thickness*=c.scale;
        l.r1*=c.scale;
        l.r2*=c.scale;
        l.diameter*=c.scale;
        thermal::expand(l.front,c.scale);
        thermal::expand(l.back,c.scale);
    }
    // Focus is travel in operating mm. Validate the wedge against the
    // achieved gap, including after thermal expansion and repeatability.
    if (ordered && !barrel) lenses.back().gap+=focus;
    for (size_t i=0;i<lenses.size();++i) {
        auto& g=glass[i];
        const auto& l=lenses[i];
        const auto& base=ordered ? ordered->lenses[i] : parts[i].nominal;
        require(l.r1*base.r1>0 && l.r2*base.r2>0 && std::min(std::abs(l.r1),std::abs(l.r2))>=1e-9,
                "radius crossed zero");
        require(std::max(std::abs(g.wedge_x),std::abs(g.wedge_y))<90,"invalid wedge");
        g.wedge_x=std::tan(g.wedge_x*rad);
        g.wedge_y=std::tan(g.wedge_y*rad);
    }
    if (barrel) {
        std::vector<double> slopes;
        for (const auto& g:glass) slopes.push_back(std::hypot(g.wedge_x,g.wedge_y));
        barrel->apply(lenses,condition ? condition->barrel : BarrelScale{},slopes,focus,bore_error,barrel_report,fit);
    }
    for (size_t i=0;i<lenses.size();++i) {
        const auto& g=glass[i];
        const auto& l=lenses[i];
        const double rim=std::hypot(g.wedge_x,g.wedge_y)*l.diameter/2;
        if (!ordered || rim) {
            require(profiles_separated(l.thickness-rim,l.diameter/2,l.front,1/l.r1,l.back,1/l.r2),
                    "lens surfaces intersect");
            if (ordered && rim) {
                const auto* next=i+1<lenses.size() ? &lenses[i+1] : nullptr;
                require(profiles_separated(l.gap-rim,(next ? std::min(l.diameter,next->diameter) : l.diameter)/2,
                        l.back,0,next ? next->front : Profile{},next ? 1/next->r1 : 0),"wedge reaches next surface");
            }
        }
    }
}

std::vector<Study::Reading> Study::invalid_geometry() const {
    return std::vector<Reading>(requirements.size(),Reading{0,0,0,0,0,true});
}

std::vector<Vec> Study::manufacture(om::transport::Packed& packed, const Point& delta,const Condition* condition) const {
    using namespace physics;
    std::vector<Singlet> lenses;
    for (const auto& part:parts) lenses.push_back(part.nominal);
    std::vector<Glass> glass(parts.size());
    perturb(lenses,glass,delta,condition);
    packed.ntab=bench.packed.ntab;
    const size_t colors=packed.ntab.size()/NTAB_COLS/packed.names.size();
    for (size_t i=0;i<parts.size();++i) {
        const auto& part=parts[i];
        const auto& e=bench.elements[part.element];
        const auto& l=lenses[i];
        const auto& g=glass[i];
        const auto& rows=part.rows;
        const double r=l.diameter/2, half=l.thickness/2;
        for (size_t side=0;side<2;++side) {
            auto* f=packed.sf.data()+rows[side]*NF;
            if (condition) {
                double scale=condition->components[i].scale;
                f[APRAD]*=scale;
                f[STOPRAD]*=scale;
                const auto& terms=(side ? l.back : l.front).terms;
                std::copy(terms.begin(),terms.end(),packed.sa.begin()+rows[side]*packed.n_asph);
            }
            f[C]=1/(side ? l.r2 : l.r1);
            for (int k=0;k<3;++k) f[O+k]=e.position[k]+(side ? half : -half)*e.axis[k];
            double h=(side ? l.back : l.front).bound(f[C],2*r);
            f[BR2]=square(std::hypot(2*r,h)*(1+1e-9)+1e-6);
            for (size_t w=0;w<colors;++w) {
                auto& n=packed.ntab[(rows[side]*colors+w)*NTAB_COLS+(1-side)];
                n+=g.dn+(condition ? condition->components[i].dn.at(w) : 0);
                require(n>0 && std::isfinite(n),"invalid glass index");
            }
        }
        auto* edge=packed.sf.data()+rows[2]*NF;
        if (condition) edge[APRAD]*=condition->components[i].scale;
        edge[EDGE0]=-half+l.front.height(1/l.r1,r);
        edge[EDGE1]=half+l.back.height(1/l.r2,r);
        if (g.wedge_x || g.wedge_y) {
            auto frame=rear_frame(g.wedge_x,g.wedge_y);
            auto* rear=packed.sf.data()+rows[1]*NF;
            for (int k=0;k<3;++k) {
                auto a=world_vector(e.lens_frame,frame[k]);
                for (int j=0;j<3;++j) rear[R0+3*j+k]=a[j];
            }
            // EDGE0 == 0 selects a sloping exit rim in the intersection kernel.
            for (int j=0;j<3;++j) edge[O+j]+=edge[EDGE0]*e.axis[j];
            edge[EDGE1]-=edge[EDGE0];
            edge[EDGE0]=0;
            edge[EDGE_X]=-g.wedge_x;
            edge[EDGE_Y]=-g.wedge_y;
        }
        double h=std::max(std::abs(edge[EDGE0]),std::abs(edge[EDGE1]))+r*std::hypot(g.wedge_x,g.wedge_y);
        edge[BR2]=square(std::hypot(r,h)*(1+1e-9)+1e-6);
    }
    if (!conditions.empty() && !conditions.front().paths.empty())
        return path_offsets(condition,lenses,glass,delta);
    return {};
}

std::vector<Study::Reading> Study::trace_ordered(const Point& delta,const Point& settings,const Condition* condition,
                                                       BarrelFit* fit) const {
    auto p=*ordered;
    std::vector<Glass> glass(p.lenses.size());
    try {
        perturb(p.lenses,glass,delta,condition,settings.empty() ? 0 : settings.front(),nullptr,fit);
        p.check_clearance();
    } catch (const std::invalid_argument&) {
        return invalid_geometry();
    }
    auto faces=om::ordered::Design::faces_of(p);
    std::vector<Frame> frames(glass.size());
    bool wedged=false;
    for (size_t j=0;j<glass.size();++j) {
        const auto& g=glass[j];
        if (g.wedge_x || g.wedge_y) {
            frames[j]=rear_frame(g.wedge_x,g.wedge_y);
            wedged=true;
        }
    }
    const auto colors=bench.sources.size();
    std::vector<Reading> channels(colors*fields.size());
    for (size_t w=0;w<colors;++w) {
        for (size_t j=0;j<glass.size();++j) {
            const double n=bench.packed.ntab[(2*j*colors+w)*physics::NTAB_COLS+1]+glass[j].dn+
                (condition ? condition->components[j].dn.at(w) : 0);
            if (!(n>0 && std::isfinite(n))) return invalid_geometry();
            faces[2*j].index=1;
            faces[2*j].ratio=1/n;
            faces[2*j+1].index=n;
            faces[2*j+1].ratio=n;
        }
        const auto& source=bench.sources[w];
        for (size_t f=0;f<fields.size();++f) {
            // Unit input power per channel makes throughput independent of
            // the number of wavelengths. No field can hide another's failure.
            auto summary=wedged ? trace_wedged(faces,frames,pupil,p.pupil,source.position[0],fields[f])
                                : om::ordered::trace(faces,source.position[0],p.pupil,1.,source.wavelength_nm,
                                      rays,65536,1,nullptr,nullptr,0,nullptr,nullptr,fields[f],pupil.data());
            auto [power,x,y,rms,opl]=summary.metrics();
            channels[f*colors+w]={x,y,rms,power,double(summary.counts[0])/rays};
        }
    }
    if (fit) return channels; // Design scores every field and wavelength.
    std::vector<Reading> out;
    for (const auto& r:requirements) out.push_back(channels[r.channel]);
    return out;
}
} // namespace optomech::tolerance
