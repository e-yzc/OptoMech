#include "sequential/prescription.h"
#include "tracing/geometric.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace optomech {
namespace {
using std::string;
void require(bool ok,const string& why) {
    if (!ok) throw std::invalid_argument("barrel: "+why);
}

// Preserve the mechanical and study inputs when exporting an optimized design.
void write_input(std::ostream& out,const Value& v) {
    if (v.is_null()) out<<"null";
    else if (v.is_scalar()) {
        if (v.plain) {
            if (v.scalar=="true" || v.scalar=="false") { out<<v.scalar; return; }
            try { out<<v.number(); return; } catch (const std::invalid_argument&) {}
        }
        out<<quote(v.scalar);
    } else {
        out<<(v.is_map() ? '{' : '[');
        bool comma=false;
        for (const auto& field:v.fields) {
            if (comma) out<<',';
            out<<quote(field.first)<<':';
            write_input(out,field.second);
            comma=true;
        }
        for (const auto& item:v.items) {
            if (comma) out<<',';
            write_input(out,item);
            comma=true;
        }
        out<<(v.is_map() ? '}' : ']');
    }
}

struct Contact {
    double front,back,clear;
};
Contact contact(const Barrel& b,size_t i,const Singlet& l,const BarrelScale& scale,double slope) {
    auto annulus=[&](size_t j) {
        auto a=j==b.spacers.size() ? b.ring : b.spacers[j];
        double s=j==b.spacers.size() ? scale.ring : scale.spacers.empty() ? 1 : scale.spacers[j];
        a.inner*=s;
        a.outer*=s;
        return a;
    };
    auto left=i ? annulus(i-1) : Barrel::Annulus{b.material,b.shoulder*scale.housing,b.bore*scale.housing};
    auto right=annulus(i);
    double r1=std::min(left.outer,l.diameter)/2, r2=std::min(right.outer,l.diameter)/2;
    require(left.inner/2<r1 && right.inner/2<r2,l.name+" has no annular contact");
    // A tilted planar exit touches the downstream ring at its highest rim.
    double a=l.front.span(1/l.r1,left.inner/2,r1)[0];
    double z=l.thickness+l.back.span(1/l.r2,right.inner/2,r2)[1]+r2*slope;
    require(std::isfinite(a) && std::isfinite(z) && z>a,l.name+" invalid contact span");
    return {a,z,std::min(left.inner,right.inner)};
}
}

Barrel Barrel::parse(const Value& root,const std::vector<Singlet>& lenses,bool size) {
    const auto& v=root.get("barrel");
    v.keys({"material","bore_mm","shoulder_id_mm","spacers","retainer","detector"});
    Barrel b{};
    b.material=v.get("material").text();
    b.bore=v.get("bore_mm").number(true);
    b.shoulder=v.get("shoulder_id_mm").number(true);
    auto annulus=[](const Value& spec) {
        Annulus a{spec.get("material").text(),spec.get("id_mm").number(true),spec.get("od_mm").number(true)};
        require(a.inner<a.outer,"ID must be smaller than OD");
        return a;
    };
    const auto& ring=v.get("retainer");
    ring.keys({"material","id_mm","od_mm","thickness_mm","clearance_mm"});
    b.ring=annulus(ring);
    b.ring_thickness=ring.get("thickness_mm").number(true);
    b.play=ring.get("clearance_mm").number();
    require(b.play>=0,"negative retainer clearance");
    const auto& sensor=v.get("detector");
    sensor.keys({"material","flange_to_sensor_mm"});
    b.sensor_offset=sensor.get("flange_to_sensor_mm").number();
    require(b.sensor_offset>=0,"negative flange to sensor distance");
    b.detector_material=sensor.get("material").text();
    if (v.has("spacers")) {
        const auto& rows=v.get("spacers");
        require(rows.is_map() && rows.fields.size()+1==lenses.size(),"expected one spacer after each nonfinal lens");
        for (size_t i=0;i+1<lenses.size();++i) {
            const auto& row=rows.get(lenses[i].name);
            row.keys({"material","id_mm","od_mm"});
            b.spacers.push_back(annulus(row));
        }
    } else require(lenses.size()==1,"missing spacers");
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::setprecision(17);
    for (auto key:{"barrel","thermal","tolerancing"}) if (root.has(key)) {
        out<<','<<quote(key)<<':';
        write_input(out,root.get(key));
    }
    b.inputs=out.str();
    if (root.has("optimize") && root.get("optimize").has("thermal")) {
        out.str("");
        write_input(out,root.get("optimize").get("thermal"));
        b.thermal_plan=out.str();
    }
    if (size) b.size_for(lenses);
    return b;
}

void Barrel::set_dimensions(std::vector<Singlet>& lenses,const std::vector<double>& lengths_mm,
                            double flange_mm) const {
    double vertex=0, rear=0;
    for (size_t i=0;i<lenses.size();++i) {
        const auto& l=lenses[i];
        auto seat=contact(*this,i,l,{},0);
        if (!i) vertex=-seat.front;
        else if (lengths_mm[i-1]>0) {
            double target=rear+lengths_mm[i-1]-seat.front;
            lenses[i-1].gap+=target-vertex;
            vertex=target;
        }
        rear=vertex+seat.back;
        vertex+=l.thickness+l.gap;
    }
    if (flange_mm>0) lenses.back().gap+=flange_mm+sensor_offset-vertex;
}

void Barrel::size_for(const std::vector<Singlet>& lenses) {
    lengths.clear();
    gaps.clear();
    double vertex=0, rear=0;
    for (size_t i=0;i<lenses.size();++i) {
        const auto& l=lenses[i];
        auto seat=contact(*this,i,l,{},0);
        if (!i) vertex=-seat.front;
        else {
            double length=vertex+seat.front-rear;
            require(length>0,l.name+" needs a positive spacer length");
            lengths.push_back(length);
        }
        rear=vertex+seat.back;
        vertex+=l.thickness+l.gap;
        gaps.push_back(l.gap);
    }
    stop=rear+play+ring_thickness;
    flange=vertex-sensor_offset;
    auto test=lenses;
    apply(test,{},{},0,0);
}

void Barrel::apply(std::vector<Singlet>& lenses,const BarrelScale& scale,const std::vector<double>& slopes,
                   double focus,double bore_error,std::ostream* out,BarrelFit* margins) const {
    const double diameter=(bore+bore_error)*scale.housing;
    if (margins) margins->radial=diameter/2;
    const double sensor_flange=(flange+(lenses.back().gap-gaps.back()))*scale.housing+focus;
    const double image=sensor_flange+sensor_offset*scale.detector;
    const double limit=stop*scale.housing;
    const double ring_front=limit-ring_thickness*scale.ring;
    if (out) *out<<R"({"datum":"front_shoulder","bore_mm":)"<<diameter<<R"(,"lenses":[)";
    struct Seat { double inner,outer,start,end; };
    std::vector<Seat> seats{{shoulder*scale.housing/2,diameter/2,0,0}};
    std::vector<double> vertices;
    double station=0,previous=0;
    for (size_t i=0;i<lenses.size();++i) {
        auto& l=lenses[i];
        auto seat=contact(*this,i,l,scale,slopes.empty() ? 0 : slopes[i]);
        const double vertex=station-seat.front;
        vertices.push_back(vertex);
        const double radial=(diameter-l.diameter)/2;
        if (margins) margins->radial=std::min(margins->radial,radial);
        require(radial>=-1e-10,l.name+" radial interference");
        if (i) lenses[i-1].gap=vertex-previous;
        previous=vertex+l.thickness;
        l.clear=seat.clear;
        station=vertex+seat.back;
        if (out) {
            if (i) *out<<',';
            *out<<R"({"of":)"<<quote(l.name)<<R"(,"vertex_mm":)"<<vertex
                <<R"(,"front_seat_mm":)"<<vertex+seat.front<<R"(,"rear_seat_mm":)"<<station
                <<R"(,"clear_aperture_mm":)"<<l.clear<<R"(,"radial_clearance_mm":)"<<radial;
        }
        if (i<lengths.size()) {
            double s=scale.spacers.empty() ? 1 : scale.spacers[i];
            double length=(lengths[i]+(l.gap-gaps[i]))*s;
            double fit=(diameter-spacers[i].outer*s)/2;
            require(length>0,l.name+" nonpositive spacer length");
            if (margins) margins->radial=std::min(margins->radial,fit);
            require(fit>=-1e-10,l.name+" spacer radial interference");
            if (out) *out<<R"(,"spacer_length_mm":)"<<length<<R"(,"spacer_radial_clearance_mm":)"<<fit;
            seats.push_back({spacers[i].inner*s/2,spacers[i].outer*s/2,station,station+length});
            station+=length;
        }
        if (out) *out<<'}';
    }
    lenses.back().gap=image-previous;
    const double clearance=ring_front-station;
    const double fit=(diameter-ring.outer*scale.ring)/2;
    if (out) {
        *out<<R"(],"gaps_mm":[)";
        for (size_t i=0;i<lenses.size();++i) *out<<(i ? "," : "")<<lenses[i].gap;
        *out<<R"(],"retainer_radial_clearance_mm":)"<<fit<<R"(,"axial_clearance_mm":)"<<clearance
            <<R"(,"retainer_stop_mm":)"<<limit<<R"(,"flange_mm":)"<<sensor_flange
            <<R"(,"image_mm":)"<<image<<'}';
    }
    if (margins) {
        margins->radial=std::min(margins->radial,fit);
        margins->axial=clearance;
    }
    require(fit>=-1e-10,"retainer radial interference");
    require(clearance>=-1e-10,"axial interference at retainer");
    require(sensor_flange>=limit-1e-10,"detector flange reaches retainer");

    // A large rim can reach around a smaller neighbour. Check the actual
    // overlapping radial bands against more distant seats and optics.
    seats.push_back({ring.inner*scale.ring/2,ring.outer*scale.ring/2,ring_front,limit});
    for (size_t i=0;i<lenses.size();++i) {
        const auto& l=lenses[i];
        double front=vertices[i], rear=front+l.thickness, radius=l.diameter/2;
        double slope=slopes.empty() ? 0 : slopes[i];
        for (size_t j=0;j<seats.size();++j) {
            if (j==i || j==i+1) continue;
            const auto& a=seats[j];
            double r=std::min(a.outer,radius);
            if (r<=a.inner) continue;
            if (j<i)
                require(front+l.front.span(1/l.r1,a.inner,r)[0]>=a.end-1e-10,
                        l.name+" reaches an upstream seat");
            else
                require(rear+l.back.span(1/l.r2,a.inner,r)[1]+slope*r<=a.start+1e-10,
                        l.name+" reaches a downstream seat");
        }
        for (size_t j=i+2;j<lenses.size();++j) {
            const auto& next=lenses[j];
            double r=std::min(radius,next.diameter/2);
            require(profiles_separated(vertices[j]-rear-slope*r,r,l.back,1/l.r2,next.front,1/next.r1),
                    l.name+" reaches "+next.name);
        }
        require(rear+l.back.span(1/l.r2,0,radius)[1]+slope*radius<image,l.name+" reaches sensor");
    }
}

std::string Barrel::report(std::vector<Singlet> lenses) const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::setprecision(17);
    apply(lenses,{},{},0,0,&out);
    return out.str();
}
}
