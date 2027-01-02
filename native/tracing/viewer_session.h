#pragma once
#include "tracing/geometric.h"
#include "reports/report.h"
#include "reports/report_format.h"
#include "tracing/viewer.h"
#include <cstring>
#include <limits>

namespace optomech::inspect {
// A revision holds only display rows, never the full transport history.
// Wire format: little-endian JSON length, padded UTF-8 JSON, float32 display
// coordinates. All analysis and reported measurements remain double precision.
struct FrameData {
    std::string metadata;
    std::vector<float> lines;

    void capture(const Scene& scene, const om::transport::Result& trace) {
        auto out=report_format::stream();
        out<<std::setprecision(15);
        auto vec=[&](const Vec& v){ out<<'['<<v[0]<<','<<v[1]<<','<<v[2]<<']'; };
        out<<R"({"name":)"<<quote(scene.name)<<R"(,"elements":[)";
        bool first=true;
        auto item=[&](const auto& el) {
            if (!first) out<<',';
            first=false;
            out<<R"({"name":)"<<quote(el.name)<<R"(,"type":)"<<quote(el.type)<<R"(,"position":)";
            vec(el.position);
            out<<R"(,"axis":)";
            vec(el.axis);
        };
        for (const auto& el:scene.elements) {
            item(el);
            out<<R"(,"diameter":)"<<el.diameter<<R"(,"thickness":)"<<el.thickness
               <<R"(,"cube":)"<<el.cube_side<<R"(,"part":)"<<quote(el.part);
            if (el.type=="lens" && !el.cylinder) {
                out<<R"(,"profile":[)";
                for (int j=0;j<=49;++j) {
                    bool front=j<=24;
                    double r=el.diameter*(front ? j : 49-j)/48;
                    double z=front ? el.front.height(el.curvature_front,r)-el.thickness/2
                                   : el.back.height(el.curvature_back,r)+el.thickness/2;
                    if (j) out<<',';
                    out<<'['<<r<<','<<z<<']';
                }
                out<<']';
            }
            out<<'}';
        }
        for (const auto& src:scene.sources) {
            item(src);
            out<<R"(,"source":true,"nm":)"<<src.wavelength_nm<<'}';
        }
        out<<R"(],"bodies":[)";
        first=true;
        for (const auto& b:scene.hardware) {
            if (!first) out<<',';
            first=false;
            out<<'['; vec(b.center); out<<','; vec(b.size);
            out<<','<<b.yaw<<','<<b.pitch<<','<<b.round<<']';
        }
        out<<R"(],"rays":)"<<scene.rays_launched;
        const auto& s=trace.segments;
        auto chosen=om::viewer::select_rows(s.ray.data(),s.bounce.data(),
            [&](auto i){return s.start[i].data();},[&](auto i){return s.end[i].data();},
            s.wavelength_nm.data(),s.ray.size(),400,scene.polarized);
        auto append=[&](const auto& group,const auto& rows,bool ghost) {
            for (auto i:rows) {
                for (double v:group.start[i]) lines.push_back(float(v));
                for (double v:group.end[i]) lines.push_back(float(v));
                lines.push_back(float(group.wavelength_nm[i]));
                lines.push_back(ghost ? -1.f : float(group.ray[i]));
            }
        };
        append(s,chosen.rows,false);
        const auto& g=trace.ghost_segments;
        append(g,om::viewer::select_ghosts(g.ray.data(),g.order.data(),g.ray.size(),
               chosen.ids.data(),chosen.ids.size(),2000).rows,true);
        out<<R"(,"drawn":)"<<chosen.ids.size()<<R"(,"report":)";
        metadata=out.str();
    }

    std::string encode(const std::string& report) {
        metadata+=report+"}";
        metadata.append((4-metadata.size()%4)%4,' ');
        if (metadata.size()>std::numeric_limits<std::uint32_t>::max()) throw std::length_error("Viewer report too large");
        std::uint32_t n=std::uint32_t(metadata.size());
        std::string packet(reinterpret_cast<const char*>(&n),sizeof n);
        packet+=metadata;
        if (!lines.empty()) packet.append(reinterpret_cast<const char*>(lines.data()),lines.size()*sizeof(float));
        return packet;
    }
};

class Session {
    Records& records;
    std::size_t workers;
    std::string previous, packet;
public:
    Session(Records& db,std::size_t threads):records(db),workers(threads) {}
    const std::string& evaluate(const std::string& yaml,bool preview) {
        if (!previous.empty() && previous==yaml) return packet;
        auto root=parse_scene_yaml(yaml);
        FrameData frame;
        std::string report="null";
        if (preview) {
            // Preview never exposes detector measurements from a reduced launch.
            for (auto& src:root.fields.at("sources").items) {
                constexpr int preview_limit=200; // minimum supported wave launch
                const auto type=src.str("type");
                if (type=="rays" || src.num("rays",type=="gaussian" ? 1000 : 200)<=preview_limit) continue;
                auto& n=src.fields["rays"];
                n.kind=Value::Scalar; n.plain=true; n.scalar=std::to_string(preview_limit);
            }
            auto scene=build_scene(root,records);
            om::transport::Params params;
            params.recording=om::transport::Recording::All;
            params.workers=workers;
            params.polarized=scene.polarized;
            params.min_child_power=scene.min_child_power;
            frame.capture(scene,om::transport::trace(scene.rays,scene.packed,params));
        } else {
            report=inline_report(std::move(root),records,workers,true,0,64,-1,
                [&](const auto& scene,const auto& trace){ frame.capture(scene,trace); });
        }
        auto next=frame.encode(report);
        previous=preview ? std::string{} : yaml;
        packet=std::move(next);
        return packet;
    }
};
}
