#pragma once
#include "reports/report_format.h"
#include "reports/report.h"
#include "scene/records.h"

namespace optomech::mech {
inline Body optic_box(const Element& e, Records& records, const double* edge, bool reflects, bool chip) {
    using report_format::supported;
    const auto& u=e.axis;
    const double yaw=std::hypot(u[0],u[1])>1e-9 ? std::atan2(u[1],u[0]) : 0.;
    if (e.objective) {
        const auto& o = *e.objective;
        return axial_box(e.position,u,o.diameter/2,o.shoulder-o.thread_length,o.nose);
    }
    if (e.type=="prism") {
        supported(!e.prism_corners.empty());
        const auto axes=frame(yaw,0);
        XYZ lo{},hi{};
        bool first=true;
        for (auto& p:e.prism_corners) {
            for (int k=0;k<3;++k) {
                const auto& a=axes[k];
                const auto v=p[0]*a[0]+p[1]*a[1]+p[2]*a[2];
                lo[k]=first?v:std::min(lo[k],v);
                hi[k]=first?v:std::max(hi[k],v);
            }
            first=false;
        }
        XYZ center{},size{};
        for (int k=0;k<3;++k) {
            center[k]=(lo[k]+hi[k])/2;
            size[k]=hi[k]-lo[k];
        }
        return {world_vector(axes,center),size,yaw};
    }
    if (e.cube_side) {
        supported(u[2]==0);
        return {e.position,{e.cube_side,e.cube_side,e.cube_side},yaw+.78539816339744830962};
    }
    const double a=e.diameter/2;
    double low=0,high=0;
    if (!e.part.empty() && records.part(e.part).str("kind")=="fiber_mount") {
        const auto& m=records.part(e.part).get("mechanical");
        low=m.get("body_front_x").number();
        high=low+m.get("thickness").number();
    } else if (e.type=="lens") {
        supported(edge!=nullptr);
        low=std::min(-e.thickness/2,edge[physics::EDGE0]);
        high=std::max(e.thickness/2,edge[physics::EDGE1]);
        if (!e.lens_half_size[0] && (!e.front.terms.empty() || !e.back.terms.empty())) {
            low=std::min(low,-e.thickness/2+e.front.span(e.curvature_front,0,a)[0]);
            high=std::max(high,e.thickness/2+e.back.span(e.curvature_back,0,a)[1]);
        }
    } else {
        const bool housing=e.type=="detector" || e.type=="block";
        const bool thin=e.type=="ideal_lens" || (housing && !e.part.empty() &&
                        records.part(e.part).get("mechanical").has("axis_height"));
        double depth=e.thickness && !thin ? e.thickness : default_depths().at(e.type);
        if (edge) depth+=a*std::hypot(edge[physics::EDGE_X],edge[physics::EDGE_Y]);
        if (e.type=="mirror" || e.type=="beamsplitter" || reflects) {
            auto span=e.front.span(e.curvature_front,0,a);
            low=span[0]-depth; high=span[1];
        } else if (e.type=="faraday_rotator" || e.type=="aom") {
            low=-depth/2; high=depth/2;
        } else high=depth;
    }
    auto box=axial_box(e.position,u,a,low,high);
    if (chip && e.type=="detector") {
        const auto h=e.sensor_half_height;
        supported(h>0 && h<=a);
        box.size[1]=2*std::sqrt((a-h)*(a+h));
        box.size[2]=2*h;
    }
    return box;
}

// Optical surfaces precede rims in the shared packed scene. Hardware and
// ray blockers are emitted together so their placement cannot diverge.
struct BenchBodies {
    std::vector<Component> bodies;
    std::optional<Body> slab;
    std::vector<std::string> parts;
    std::size_t optics=0;
    BenchBodies(const Scene& scene,Records& records) {
        const auto& p=scene.packed;
        std::size_t face=0,rim=0;
        for (const auto& e:scene.elements) rim+=e.faces;
        for (const auto& e:scene.elements) {
            if (e.type!="monitor") {
                bool chip=false;
                if (e.type=="detector") for (const auto& item:scene.cages.fields) {
                    const auto& v=item.second;
                    for (const auto& name:(v.is_map()?v.get("members"):v).list())
                        if (name.text()==e.name) chip=true;
                }
                const auto* edge=e.edges ? &p.sf.at(rim*physics::NF) : nullptr;
                bool reflect=p.si.at(face*physics::NI+physics::I_KIND)==physics::KIND_PHASE_R;
                parts.push_back(e.part);
                bodies.push_back({optic_box(e,records,edge,reflect,chip),e.name,"optic"});
            }
            face+=e.faces;
            rim+=e.edges;
        }
        for (const auto& plate:scene.launch_plates) {
            parts.push_back(plate.part);
            bodies.push_back({optic_box(plate,records,nullptr,false,false),plate.name,"optic"});
        }
        optics=bodies.size();
        for (std::size_t i=0;i<scene.hardware.size();++i) {
            const auto& body=scene.hardware[i];
            if (p.body_roles.at(i)=="table") slab=body;
            else bodies.push_back({upright_body(body),p.body_names.at(i),p.body_roles[i]});
        }
    }
};
}
