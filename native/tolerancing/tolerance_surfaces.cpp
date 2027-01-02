#include "tolerancing/tolerance.h"
#include "core/buchdahl.h"
#include "sequential/ordered.h"
#include <algorithm>
#include <cmath>
#include <cctype>

namespace optomech::tolerance {
namespace {
using std::size_t;
using std::string;
constexpr double inf=std::numeric_limits<double>::infinity();

void require(bool ok,const string& message) {
    if (!ok) throw std::invalid_argument("surface tolerancing: "+message);
}

double extended(const Value& v) {
    if (v.plain && (v.scalar==".inf" || v.scalar==".Inf" || v.scalar==".INF")) return inf;
    if (v.plain && v.scalar=="-.inf") return -inf;
    return v.number();
}

double model_index(double nd,double vd,double wavelength) {
    require(nd>1 && vd>0,"invalid model glass");
    const double d=wavelength/1000-.5875618;
    require(1+2.5*d>0,"wavelength below model glass dispersion pole");
    return buchdahl(nd,vd,d);
}

Frame axes_at(const Frame& axes,const Vec& angles) {
    constexpr double rad=3.14159265358979323846/180;
    double a=angles[0]*rad,b=angles[1]*rad,c=angles[2]*rad;
    double ca=std::cos(a), cb=std::cos(b), cc=std::cos(c);
    double sa=std::sin(a), sb=std::sin(b), sc=std::sin(c);
    return {world_vector(axes,{cc*cb,sc*cb,-sb}),
            world_vector(axes,{cc*sb*sa-sc*ca,sc*sb*sa+cc*ca,cb*sa}),
            world_vector(axes,{cc*sb*ca+sc*sa,sc*sb*ca-cc*sa,cb*ca})};
}

void weights(const Value& root,const string& key,size_t n) {
    if (!root.has(key)) return;
    const auto& list=root.get(key).list();
    if (list.empty()) return;
    require(list.size()==n,"wrong number of "+key);
    bool positive=false;
    for (const auto& v:list) {
        double x=v.number();
        require(x>=0,"negative weight");
        positive|=x>0;
    }
    require(positive,"all weights are zero");
}
}

void Study::prepare_surfaces(const Value& root,Records& records) {
    root.keys({"kind","name","entrance_pupil_mm","wavelengths_nm","surfaces","primary",
               "wavelength_weights","fields_deg","field_weights","aiming","optimize"});
    auto& sys=system.emplace();
    auto aiming=root.str("aiming","paraxial");
    require(aiming=="paraxial" || aiming=="iterative","unknown aiming method");
    sys.iterative=aiming=="iterative";
    const auto& waves=root.get("wavelengths_nm").list();
    double primary=root.num("primary",1);
    require(primary>=1 && primary<=waves.size() && std::floor(primary)==primary && waves.size()<=1024,
            "invalid wavelengths or primary");
    weights(root,"wavelength_weights",waves.size());
    weights(root,"field_weights",root.has("fields_deg") ? root.get("fields_deg").list().size() : 1);
    for (const auto& wave:waves) {
        Source s{};
        s.wavelength_nm=wave.number(true);
        bench.sources.push_back(s);
    }
    const auto& rows=root.get("surfaces").list();
    require(rows.size()>=3,"expected object, optical interfaces and image");
    for (size_t i=0;i<rows.size();++i) {
        const auto& row=rows[i];
        row.keys({"radius","thickness","material","semi_diameter","stop","conic","asphere","comment",
                  "coating","a2","mirror","abbe","transmittance","reflectance","coordinate_break",
                  "decenter_mm","tilt_deg"});
        bool image=i+1==rows.size();
        auto& s=sys.rows.emplace_back();
        s.radius=row.has("radius") ? extended(row.get("radius")) : inf;
        s.gap=row.has("thickness") ? extended(row.get("thickness")) : 0;
        require(s.radius!=0 && (i ? std::isfinite(s.gap) : s.gap>0),"invalid radius or thickness");
        s.aperture=row.has("semi_diameter") && !row.get("semi_diameter").is_null()
                   ? row.get("semi_diameter").number(true) : inf;
        s.mirror=row.has("mirror") && row.get("mirror").boolean();
        s.boundary=row.has("coordinate_break") && row.get("coordinate_break").boolean();
        s.shape.conic=row.num("conic",0);
        s.a2=row.num("a2",0);
        if (row.has("asphere")) for (const auto& v:row.get("asphere").list()) s.shape.terms.push_back(v.number());
        if (row.has("stop") && row.get("stop").boolean()) {
            require(!sys.stop && i && !image && !s.boundary,"expected one interior aperture stop");
            sys.stop=i;
        }
        if (row.has("decenter_mm")) {
            const auto& xy=row.get("decenter_mm").list();
            require(xy.size()==2,"expected decenter_mm pair");
            s.decenter={xy[0].number(),xy[1].number(),0};
        }
        if (row.has("tilt_deg")) s.tilt=row.get("tilt_deg").vec();
        if (!sys.stop || i==sys.stop)
            require(!s.boundary && s.decenter==Vec{} && s.tilt==Vec{},"coordinate changes must follow the stop");
        string coating;
        if (row.has("coating")) {
            const auto& label=row.get("coating");
            require(label.is_scalar(),"expected a coating label");
            coating=label.scalar;
            for (auto& ch:coating) ch=char(std::toupper(static_cast<unsigned char>(ch)));
        }
        if (row.has("transmittance") && !row.get("transmittance").is_null()) {
            double t=row.get("transmittance").number(),r=row.get("reflectance").number();
            require(t>=0 && r>=0 && t+r<=1 && coating.empty(),"invalid coating powers");
            s.throughput=s.mirror ? r : t;
        } else {
            require((!row.has("reflectance") || row.get("reflectance").is_null()) &&
                    (coating.empty() || coating=="FRESNEL"),"expected Fresnel or explicit scalar coating powers");
        }
        if (s.boundary || image || !i)
            require(!s.mirror && !std::isfinite(s.radius) && s.shape.spherical() && !s.a2 &&
                    s.throughput<0 && coating.empty(),"invalid object, break or image");
        if (!i || s.boundary) require(!std::isfinite(s.aperture),"object or break has an aperture");
        if (image) require(!s.gap,"image must terminate the prescription");
        bool glass=row.has("material") && !row.get("material").is_null();
        bool model=row.has("abbe") && !row.get("abbe").is_null();
        require(!glass || !(s.mirror || image || s.boundary),"expected unchanged medium");
        require(!model || glass,"abbe requires a model glass");
        for (const auto& source:bench.sources) {
            double n=1;
            if (glass) {
                const auto& material=row.get("material");
                if (model) n=model_index(material.number(),row.get("abbe").number(),source.wavelength_nm);
                else if (material.plain && material.scalar.find_first_not_of("0123456789.eE+-")==string::npos)
                    n=material.number(true);
                else n=records.index(material.text(),source.wavelength_nm);
            }
            require(n>0 && std::isfinite(n),"invalid refractive index");
            s.indices.push_back(n);
        }
    }
    require(sys.stop,"missing aperture stop");
    double aperture=sys.rows[sys.stop].aperture;
    require(!sys.iterative || std::isfinite(aperture),"iterative aiming needs a finite stop");
    if (root.has("entrance_pupil_mm") && !root.get("entrance_pupil_mm").is_null())
        sys.diameter=root.get("entrance_pupil_mm").number(true);
    else {
        require(sys.stop==1 && std::isfinite(aperture),"specify entrance_pupil_mm");
        sys.diameter=2*aperture;
    }
}

void Study::add_surface_error(Error& e) {
    const auto& rows=system->rows;
    for (size_t i=0;i<rows.size();++i) if (e.target=="S"+std::to_string(i)) e.lens=i;
    require(e.lens.has_value(),"use S followed by the surface number, e.g. S2");
    auto i=*e.lens;
    const auto& s=rows[i];
    const auto& a=e.axis;
    bool pose=a=="decenter_x" || a=="decenter_y" || a=="tilt_x_deg" || a=="tilt_y_deg" || a=="roll_deg";
    if (a=="a2" && std::isfinite(s.aperture) && i+1<rows.size()) return;
    for (size_t k=0;k<s.shape.terms.size();++k) {
        if (a=="a"+std::to_string(4+2*k)) {
            e.term=k;
            return;
        }
    }
    bool valid=(a=="radius" && std::isfinite(s.radius)) ||
               (a=="conic" && std::isfinite(s.radius)) ||
               (a=="semi_diameter" && std::isfinite(s.aperture)) ||
               (a=="thickness" && s.gap!=0 && std::isfinite(s.gap)) ||
               (a=="index" && !s.mirror && !s.boundary && i+1<rows.size()) ||
               (pose && i>system->stop);
    require(valid,"unsupported variable "+e.name);
}

// Rebuild one immutable prescription per assembly. A cemented interface has
// one curvature and one outgoing medium, shared by both adjoining elements.
std::vector<Study::Reading> Study::trace_surfaces(const Point& delta,const Point& settings,const Condition* condition) const {
    const auto& sys=*system;
    auto rows=sys.rows;
    for (size_t j=0;j<delta.size();++j) {
        const auto& e=errors[j];
        auto& s=rows[*e.lens];
        if (e.axis=="radius") s.radius+=delta[j];
        else if (e.axis=="thickness") s.gap+=delta[j];
        else if (e.axis=="a2") s.a2+=delta[j];
        else if (e.term) s.shape.terms[*e.term]+=delta[j];
        else if (e.axis=="conic") s.shape.conic+=delta[j];
        else if (e.axis=="semi_diameter") s.aperture+=delta[j];
        else if (e.axis=="index") for (auto& n:s.indices) n+=delta[j];
        else if (e.axis=="decenter_x" || e.axis=="decenter_y") s.decenter[e.axis.back()=='y']+=delta[j];
        else s.tilt[e.axis=="tilt_x_deg" ? 0 : e.axis=="tilt_y_deg" ? 1 : 2]+=delta[j];
    }
    if (condition) for (size_t i=0;i<condition->components.size();++i) {
        auto& s=rows[i];
        const auto& c=condition->components[i];
        s.gap*=c.gap;
        s.radius*=c.scale;
        s.aperture*=c.scale;
        s.a2/=c.scale;
        thermal::expand(s.shape,c.scale);
        for (size_t w=0;w<c.dn.size();++w) s.indices.at(w)+=c.dn[w];
    }
    if (!settings.empty()) rows[rows.size()-2].gap+=settings.front();
    bool transformed=false;
    for (size_t i=0;i<rows.size();++i) {
        const auto& s=rows[i];
        if (!(s.aperture>0 && s.radius*sys.rows[i].radius>0) ||
            (sys.rows[i].gap && !(s.gap*sys.rows[i].gap>0))) return invalid_geometry();
        if ((s.a2 || !s.shape.terms.empty()) && !std::isfinite(s.aperture)) return invalid_geometry();
        if (std::isfinite(s.aperture) && (1+s.shape.conic)*std::pow(s.aperture/s.radius,2)>1)
            return invalid_geometry();
        transformed|=s.boundary || s.decenter!=Vec{} || s.tilt!=Vec{};
    }
    try {
        Frame axes={Vec{1,0,0},Vec{0,1,0},Vec{0,0,1}};
        Vec origin{};
        std::vector<om::ordered::Face> faces;
        std::vector<size_t> numbers;
        double vertex=0;
        bool reverse=false;
        for (size_t i=1;i<rows.size();++i) {
            const auto& s=rows[i];
            auto rotation=axes_at(axes,s.tilt);
            auto position=world_vector(axes,s.decenter);
            for (size_t j=0;j<3;++j) position[j]+=origin[j];
            if (s.boundary) {
                axes=rotation;
                origin=position;
            } else {
                // Axial clearance is local to this pair, even if a later
                // surface or the image is displaced.
                if (!reverse && !s.mirror && i+1<rows.size() && s.gap>0 &&
                    s.decenter==Vec{} && s.tilt==Vec{}) {
                    const auto& next=rows[i+1];
                    double r=std::min(s.aperture,next.aperture);
                    if (!next.boundary && next.tilt==Vec{} && next.decenter==Vec{} &&
                        std::isfinite(r) && !s.a2 && !next.a2 &&
                        !profiles_separated(s.gap,r,s.shape,1/s.radius,next.shape,1/next.radius))
                        return invalid_geometry();
                }
                double opening=s.aperture*(1+64*std::numeric_limits<double>::epsilon());
                if (sys.iterative && i==sys.stop) opening=s.aperture+2e-12*std::max(1.,s.aperture);
                om::ordered::Face face{vertex,1/s.radius,opening*opening,1,1};
                face.direct=true;
                face.reverse=reverse;
                face.mirror=s.mirror;
                face.throughput=s.throughput;
                face.shape(s.shape,s.a2);
                if (s.mirror) reverse=!reverse;
                if (transformed) {
                    auto pose=std::make_shared<om::ordered::Pose>();
                    for (size_t j=0;j<3;++j) {
                        (*pose)[j]=position[j];
                        for (size_t k=0;k<3;++k) (*pose)[3+3*j+k]=rotation[j][k];
                    }
                    face.pose=pose;
                }
                numbers.push_back(i);
                faces.push_back(std::move(face));
            }
            vertex+=s.gap;
            for (size_t j=0;j<3;++j) origin[j]+=axes[2][j]*s.gap;
        }
        const auto& first=rows[1];
        double r=std::isfinite(first.aperture) ? first.aperture : sys.diameter/2;
        double depth=std::max(0.,-1/first.radius)*r*r-std::min(0.,first.a2)*r*r;
        for (size_t k=0;k<first.shape.terms.size();++k)
            if (first.shape.terms[k]<0) depth-=first.shape.terms[k]*std::pow(r,4+2*k);
        if (!std::isfinite(depth)) return invalid_geometry();
        const double launch=-std::max({10.,r,depth+1});
        const size_t colors=bench.sources.size();
        std::vector<Reading> channels(colors*fields.size());
        for (size_t w=0;w<colors;++w) {
            double n=rows[0].indices[w];
            if (!(n>0)) return invalid_geometry();
            for (size_t i=0;i<faces.size();++i) {
                auto& face=faces[i];
                face.index=n;
                if (!face.mirror && i+1<faces.size()) n=rows[numbers[i]].indices[w];
                if (!(n>0)) return invalid_geometry();
                face.ratio=face.index/n;
            }
            for (size_t f=0;f<fields.size();++f) {
                auto summary=om::ordered::trace(faces,launch,sys.diameter,1.,bench.sources[w].wavelength_nm,
                    rays,65536,1,nullptr,nullptr,0,nullptr,nullptr,fields[f],pupil.data(),{},
                    rows.front().gap,sys.stop-1,sys.iterative ? rows[sys.stop].aperture : 0.);
                auto [power,x,y,rms,opl]=summary.metrics();
                channels[f*colors+w]={x,y,rms,power,double(summary.counts[0])/rays};
            }
        }
        std::vector<Reading> out;
        for (const auto& req:requirements) out.push_back(channels[req.channel]);
        return out;
    } catch (const std::invalid_argument&) {
        return invalid_geometry();
    }
}
}
