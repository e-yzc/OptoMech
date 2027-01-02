#include "tolerancing/tolerance.h"
#include "tracing/geometric.h"
#include <algorithm>
#include <cmath>
#include <ostream>
#include <set>

namespace optomech::tolerance {
namespace {
using std::string;
void require(bool ok,const string& message) {
    if (!ok) throw std::invalid_argument("thermal assembly: "+message);
}
Vec along(const Vec& axis,double length) {
    return {axis[0]*length,axis[1]*length,axis[2]*length};
}
Vec plus(Vec a,const Vec& b) {
    for (size_t k=0;k<3;++k) a[k]+=b[k];
    return a;
}
Vec difference(Vec a,const Vec& b) {
    for (size_t k=0;k<3;++k) a[k]-=b[k];
    return a;
}
double norm(Vec v) { return std::hypot(v[0],v[1],v[2]); }
}

void Study::prepare_paths(const Value& spec,Records& records,Condition& c,const SegmentModel& model) const {
    spec.keys({"datum_mm","materials","spacers"});
    require(bench.board && !bench.assemblies.empty(),"expected a mounted bench");
    require(bench.cages.is_null() && bench.launch_plates.empty(),"cages and launch plates need manual supports");
    const auto datum=spec.has("datum_mm") ? spec.get("datum_mm").vec() : Vec{};
    require(datum[2]==bench.board->top,"datum_mm must lie on the table top");
    const auto& materials=spec.get("materials");
    require(materials.is_map(),"expected materials keyed by part number");
    std::set<string> used;
    std::map<string,const Element*> elements;
    for (const auto& e:bench.elements) {
        require(e.cable.empty() && !e.facet,"fibre assemblies need manual supports");
        elements.emplace(e.name,&e);
    }
    std::map<string,size_t> nodes;
    auto add=[&](const Element& e) -> thermal::Path& {
        require(nodes.emplace(e.name,c.paths.size()).second,e.name+": multiple locating paths");
        auto& p=c.paths.emplace_back();
        p.name=p.root=e.name;
        p.axis=e.axis;
        p.rows=surfaces_of(e);
        p.thickness=e.thickness;
        if (e.type=="lens") {
            auto it=std::find_if(parts.begin(),parts.end(),[&](const Part& l){
                return &bench.elements[l.element]==&e;
            });
            require(it!=parts.end(),e.name+": missing singlet");
            p.lens=size_t(it-parts.begin());
        }
        return p;
    };

    // Derive every support edge from the installed placement. The bolt can
    // be off the post axis and the buried part of a post is not free length.
    auto segment=[&](thermal::Path& p,const string& role,const string& part,Vec v) {
        require(materials.has(part),p.name+": missing material for "+part);
        used.insert(part);
        double s=model(p.name,role,part,materials.get(part).text(),v);
        p.offset=plus(p.offset,along(v,s-1));
        return s;
    };
    for (const auto& a:bench.assemblies) {
        const auto& e=*elements.at(a.name);
        require(a.reachable && a.bolt && a.placement_clear,e.name+": unresolved bolt, reach or placement");
        require(std::abs(e.axis[2])<1e-12,e.name+": tilted mounts need manual supports");
        auto& p=add(e);
        const auto& mount=e.mount;
        const Vec bolt{(*a.bolt)[0],(*a.bolt)[1],datum[2]};
        const Vec foot{a.post[0],a.post[1],datum[2]+a.base_thickness};
        const Vec clamp{a.post[0],a.post[1],a.holder_top};
        const Vec tap{a.post[0],a.post[1],a.mount_bottom};
        segment(p,"table",bench.table.str("part"),difference(bolt,datum));
        // Each blocker follows the displacement of its own centre.
        // Its anchor moves with it. The optical seat has a distinct path.
        auto bodies=[&](const string& role,Vec anchor,Vec shift,double scale) {
            for (size_t j=0;j<bench.hardware.size();++j) {
                if (bench.packed.body_names[j]!=e.name || bench.packed.body_roles[j]!=role) continue;
                const Vec arm=difference(bench.hardware[j].center,anchor);
                c.motions.push_back({{}, {j},plus(shift,along(arm,scale-1)),scale});
            }
        };
        Vec shift=p.offset;
        if (mount.has("base")) {
            double s=segment(p,"base",mount.str("base"),difference(foot,bolt));
            bodies("base",bolt,shift,s);
        } else require(norm(difference(foot,bolt))<=mech::touch,e.name+": unlocated holder");
        shift=p.offset;
        double holder=segment(p,"post_holder",mount.str("post_holder"),difference(clamp,foot));
        bodies("post_holder",foot,shift,holder);
        shift=p.offset;
        double post=segment(p,"post",mount.str("post"),difference(tap,clamp));
        bodies("post",clamp,shift,post);
        shift=p.offset;
        Vec seat=e.position;
        if (p.lens) {
            require(a.shoulder.has_value(),e.name+": missing verified lens shoulder");
            p.shoulder=a.shoulder;
            seat=plus(seat,along(p.axis,a.shoulder->contact));
            p.seat="shoulder";
        } else if (e.type=="detector" && !mount.has("optic_mount")) {
            // The resolved tap already includes tap_offset. Thread inserts
            // are flush and do not add the catalog screw engagement length.
            p.seat="detector_seat";
        } else if (e.type=="mirror") {
            const auto& m=records.part(mount.str("optic_mount")).get("mechanical");
            require(m.has("seat_depth") && e.thickness>0 && e.thickness<=m.num("seat_depth",0),
                    e.name+": missing or unsupported mirror seat");
            seat=difference(seat,along(e.axis,e.thickness));
            p.seat="mirror_back";
        } else throw std::invalid_argument("thermal assembly: unsupported seat for "+e.name);
        p.mount_scale=segment(p,p.seat,mount.str("optic_mount",e.part),difference(seat,tap));
        bodies(e.type=="detector" ? "camera" : "mount",tap,shift,p.mount_scale);
    }

    // Placement has no implicit constraint between nearby elements. A spacer
    // names its endpoints only. Infer the length from their nominal seats.
    std::set<string> outgoing;
    std::map<string,const Value*> pending;
    if (spec.has("spacers")) for (const auto& link:spec.get("spacers").list()) {
        link.keys({"from","to","material"});
        const string from=link.get("from").text(), to=link.get("to").text();
        require(elements.count(from) && elements.count(to),"unknown spacer endpoint "+from+" -> "+to);
        require(outgoing.insert(from).second,from+": branching spacer chain");
        require(!nodes.count(to) && pending.emplace(to,&link).second,to+": multiple locating paths");
    }
    while (!pending.empty()) {
        auto it=std::find_if(pending.begin(),pending.end(),[&](const auto& item){
            return nodes.count(item.second->str("from"));
        });
        require(it!=pending.end(),"cyclic or unanchored spacer chain");
        const auto& link=*it->second;
        const auto& source=*elements.at(link.str("from"));
        const auto& e=*elements.at(it->first);
        require(source.type=="lens" && (e.type=="lens" || e.type=="detector"),
                e.name+": spacer requires a lens followed by a lens or detector");
        require(norm(difference(source.axis,e.axis))<1e-9,e.name+": spacer axes must agree");
        auto& p=add(e);
        p.parent=nodes.at(source.name);
        p.root=c.paths[*p.parent].root;
        Vec start=plus(source.position,along(source.axis,source.thickness/2));
        double to_sensor=0;
        if (!p.lens && !e.part.empty()) {
            const auto& m=records.part(e.part).get("mechanical");
            require(m.has("tap_offset"),e.name+": missing detector tap offset");
            to_sensor=-m.get("tap_offset").number();
        }
        const Vec end=difference(e.position,along(e.axis,p.lens ? e.thickness/2 : to_sensor));
        Vec span=difference(end,start);
        require(span[0]*e.axis[0]+span[1]*e.axis[1]>0 && norm(difference(span,along(e.axis,norm(span))))<1e-7,
                e.name+": spacer must have positive, coaxial length");
        p.seat=p.lens ? "front_vertex" : "detector_seat";
        auto scale=model(p.name,"spacer","",link.get("material").text(),span);
        p.offset=along(span,scale-1);
        double sensor_scale=1;
        if (!p.lens && !e.part.empty())
            sensor_scale=segment(p,"detector_seat",e.part,along(e.axis,to_sensor));
        p.gap=norm(span)+to_sensor;
        p.scaled_gap=norm(span)*scale+to_sensor*sensor_scale;
        pending.erase(it);
    }
    for (const auto& e:bench.elements)
        require(nodes.count(e.name),e.name+": no mounted or spacer path");
    for (const auto& entry:materials.fields)
        require(used.count(entry.first),"unused material assignment for "+entry.first);
}

std::vector<Vec> Study::path_offsets(const Condition* condition,const std::vector<Singlet>& lenses,
                                     const std::vector<Glass>& glass,const Point& delta) const {
    const auto& paths=condition ? condition->paths : conditions.front().paths;
    std::vector<Vec> moves;
    moves.reserve(paths.size());
    // Relative placement errors change clearance, but do not change the
    // free length of a spacer or translate the rest of the support chain.
    auto axial=[&](const thermal::Path& p) {
        double distance=0;
        for (size_t i=0;i<delta.size();++i) {
            const auto& e=errors[i];
            if (e.lens || e.rotation || e.target!=p.name) continue;
            for (size_t k=0;k<3;++k) distance+=delta[i]*e.direction[k]*p.axis[k];
        }
        return distance;
    };
    for (const auto& path:paths) {
        Vec d=condition ? path.offset : Vec{};
        if (path.parent) {
            const auto& parent=paths[*path.parent];
            const auto& prev=lenses[*parent.lens];
            const auto& g=glass[*parent.lens];
            const auto* next=path.lens ? &lenses[*path.lens] : nullptr;
            double radius=(next ? std::min(prev.diameter,next->diameter) : prev.diameter)/2;
            double gap=(condition ? path.scaled_gap : path.gap)+axial(path)-axial(parent)
                       -radius*std::hypot(g.wedge_x,g.wedge_y);
            require(profiles_separated(gap,radius,prev.back,1/prev.r2,
                    next ? next->front : Profile{},next ? 1/next->r1 : 0),path.name+": spacer surfaces intersect");
            double rear=(prev.thickness-parent.thickness)/2;
            d=plus(d,plus(moves[*path.parent],along(parent.axis,rear)));
        }
        if (path.lens) {
            auto i=*path.lens;
            const auto& l=lenses[i];
            double shift=(l.thickness-path.thickness)/2;
            if (path.shoulder) {
                const auto& seat=*path.shoulder;
                // Glass and mount need not have the same radial expansion.
                // Re-evaluate sag after radius and thickness errors as well.
                double mount=condition ? path.mount_scale : 1;
                double inner=seat.inner*mount, ring=seat.ring_inner*mount;
                double outer=seat.outer*(condition ? condition->components[i].scale : 1);
                require(inner<outer && ring<outer,path.name+": no shoulder contact");
                double contact=l.front.span(1/l.r1,inner,outer)[0]-l.thickness/2;
                double rear=l.back.span(1/l.r2,ring,outer)[1]+l.thickness/2+
                            outer*std::hypot(glass[i].wedge_x,glass[i].wedge_y);
                require(rear>contact && rear-contact<=seat.max_thickness*mount+.05,
                        path.name+": invalid held thickness");
                shift=seat.contact-contact;
            }
            d=plus(d,along(path.axis,shift));
        }
        moves.push_back(d);
    }
    return moves;
}

void Study::report_paths(std::ostream& out,const Condition& c) const {
    std::vector<Singlet> lenses;
    for (const auto& part:parts) lenses.push_back(part.nominal);
    std::vector<Glass> glass(parts.size());
    std::vector<Vec> moves;
    try {
        perturb(lenses,glass,{},&c);
        moves=path_offsets(&c,lenses,glass,{});
    } catch (const std::invalid_argument& error) {
        out << ",\"assembly_paths\":[],\"assembly_error\":" << quote(error.what());
        return;
    }
    out << ",\"assembly_paths\":[";
    for (size_t i=0;i<c.paths.size();++i) {
        const auto& p=c.paths[i];
        const auto& v=moves[i];
        if (i) out << ',';
        out << "{\"of\":" << quote(p.name) << ",\"root\":" << quote(p.root) << ",\"seat\":" << quote(p.seat);
        if (p.parent) out << ",\"from\":" << quote(c.paths[*p.parent].name);
        if (p.shoulder) out << ",\"contact_mm\":" << p.shoulder->contact;
        out << ",\"translation_mm\":[" << v[0] << ',' << v[1] << ',' << v[2] << "]}";
    }
    out << ']';
}
} // namespace optomech::tolerance
