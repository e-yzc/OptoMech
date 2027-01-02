#include "reports/report_internal.h"
#include "mechanics/bench_collision.h"
#include "reports/bill.h"
#include "scene/records.h"
#include <algorithm>
#include <cmath>
#include <set>

namespace optomech::report_detail {
using namespace report_format;
std::string xy(const mech::XY& v, int digits) {
    return "["+rounded(v[0],digits)+","+rounded(v[1],digits)+"]";
}

string piece(const om::transport::Packed& p, size_t i) {
    if (p.body_roles[i]!="mount") return {};
    auto pair=[&](size_t j) { return p.body_names[j]==p.body_names[i] && p.body_roles[j]=="mount"; };
    if (i>=2 && pair(i-1) && pair(i-2)) return "rods";
    if (i && i+1<p.body_names.size() && pair(i-1) && pair(i+1)) return "top arm";
    if (i+2<p.body_names.size() && pair(i+1) && pair(i+2)) return "bottom arm";
    if (i && pair(i-1)) return "front";
    if (i+1<p.body_names.size() && pair(i+1)) return "back";
    return {};
}

string blocker_label(const om::transport::Packed& p, size_t i) {
    static const std::map<string,string> labels{{"mount","optic mount"},{"post","post"},
        {"post_holder","post holder"},{"base","base"},{"placeholder","placeholder holder"},
        {"camera","camera body"},{"laser","laser box"},{"stand","laser stand"},
        {"cell_adapter","lens cell adapter"},{"lens_cell","threaded lens cell"},{"objective_adapter","objective adapter"},{"fiber_plug","fibre plug"},{"fiber_cable","fibre cable"}};
    const auto& role=p.body_roles[i];
    const auto& part=p.body_parts[i];
    if (role=="obstacle") return "the keep-out obstacle '"+p.body_names[i]+"'";
    if (role=="table") return "the breadboard ("+part+")";
    supported(labels.count(role));
    auto half=piece(p,i);
    if (half=="front" || half=="back") half+=" plate";
    return "the "+(half.empty() ? "" : half+" of the ")+labels.at(role)+" of '"+p.body_names[i]+"'"+
           (part.empty() ? "" : " ("+part+")");
}

// With blocking disabled still report where a chief ray would hit a support.
void clearance_advice(const Scene& scene,const om::transport::Segments& seg,std::vector<string>& notes) {
    const auto& p=scene.packed;
    std::map<string,Vec> centers;
    std::set<size_t> chief;
    std::vector<string> targets;
    for (const auto& s:scene.sources) {centers[s.name]=s.position; chief.insert(s.first_ray);}
    for (const auto& e:scene.elements) {
        centers[e.name]=e.position;
        targets.insert(targets.end(),e.faces,e.name);
    }
    for (const auto& e:scene.elements) targets.insert(targets.end(),e.edges,e.name);
    std::set<std::tuple<string,string,string>> seen;
    for (size_t i=0;i<seg.ray.size();++i) if (chief.count(seg.ray[i])) {
        const auto& a=seg.start[i];
        const auto& b=seg.end[i];
        auto target=seg.surface[i]<0 ? string() : targets.at(seg.surface[i]);
        for (size_t k=0;k<scene.hardware.size();++k) {
            const auto& body=scene.hardware[k];
            const auto& name=p.body_names[k];
            const auto& role=p.body_roles[k];
            if (role=="table") continue;
            if ((role=="laser" || role=="stand") && length(centers.at(name),a)<1e-6) continue;
            if ((role=="mount" || role=="camera" || role=="adapter") &&
                std::min(length(centers.at(name),a),length(centers.at(name),b))<body.size[1]) continue;
            if (!mech::segment_hits(body.center,body.size,mech::frame(body.yaw,body.pitch),a,b)) continue;
            if (!seen.emplace(name,role,target).second) continue;
            string where=target.empty() ? "leaving the setup" : "on its way to '"+target+"'";
            notes.push_back("The chief ray "+where+" passes through "+blocker_label(p,k)+".");
        }
    }
}

static std::vector<string> alternatives(const Assembly& a,const Element& e,double top,Records& records) {
    supported(records.support_parts!=nullptr);
    const auto& holder=records.part(e.mount.str("post_holder"));
    const auto& post=records.part(e.mount.str("post"));
    mech::Stock holders,posts;
    for (size_t i=0;i<records.support_count;++i) {
        const auto& part=records.part(records.support_parts[i]);
        const bool sleeve=part.str("kind")=="post_holder";
        const auto& current=sleeve ? holder : post;
        const auto thread=sleeve ? "base_thread" : "stud_thread";
        if (part.str("vendor")!=current.str("vendor") ||
            part.get("mechanical").str(thread)!=current.get("mechanical").str(thread)) continue;
        const auto& m=part.get("mechanical");
        auto pn=part.str("part_number");
        if (part.str("kind")=="post_holder")
            holders.emplace_back(pn,m.get("height").number(),m.get("bore_depth").number());
        else posts.emplace_back(pn,m.get("length").number(),0.);
    }
    return mech::alternatives(e.position[2],top,a.base_thickness,a.axis_height,holders,posts);
}

string support_advice(const Scene& scene, const om::transport::Segments& seg, size_t k,const Suggestions& fixes) {
    const auto& name=scene.packed.body_names[k];
    const auto& role=scene.packed.body_roles[k];
    if (role!="post" && role!="post_holder" && role!="base") return {};
    std::vector<double> z;
    for (size_t i=0;i<seg.blocker.size();++i)
        if (seg.blocker[i]==physics::I(k)) z.push_back(seg.end[i][2]);
    supported(!z.empty());
    auto mid=z.begin()+z.size()/2;
    std::nth_element(z.begin(),mid,z.end());
    double h=z.size()%2 ? *mid : (*mid+*std::max_element(z.begin(),mid))/2;
    auto a=std::find_if(scene.assemblies.begin(),scene.assemblies.end(),[&](const auto& row){return row.name==name;});
    if (a==scene.assemblies.end()) return {};
    if (!a->reachable) {
        const auto bench=scene.bench_elements();
        auto found=std::find_if(bench.begin(),bench.end(),[&](const auto* e){return e->name==name;});
        supported(found!=bench.end());
        const auto* it=*found;
        double top=role=="post" ? a->mount_bottom : role=="post_holder" ? a->holder_top :
            scene.board->top+a->base_thickness;
        double beam=it->position[2];
        auto text=stream();
        text << " Its top is at " << rounded(top,1) << " mm, " << rounded(std::abs(top-beam),1)
             << " mm " << (top>=beam ? "above" : "below") << " the beam at " << beam << " mm: "
             << it->mount.str("post_holder") << " with " << it->mount.str("post") << " reach "
             << rounded(a->lo,1) << " to " << rounded(a->hi,1) << " mm; ";
        const auto& choices=fixes.at(name);
        for (const auto& v:choices) text << (&v==&choices.front() ? "" : " or ") << v;
        text << (choices.empty() ? "no catalog combination reaches it." : " reach it.");
        return text.str();
    }
    if (role!="post") {
        double top=role=="post_holder" ? a->holder_top : scene.board->top+a->base_thickness;
        auto advice=" Its top is at "+rounded(top,1)+" mm";
        if (top<=h) return advice+": move '"+name+"' out of their path.";
        auto what=role=="post_holder" ? "a shorter post holder" : "no base";
        return advice+", "+rounded(top-h,1)+" mm above the rays it stops ("+rounded(h,1)+
            " mm high): lower it by more than that ("+what+") or move '"+name+"' out of their path.";
    }
    return " They meet it at "+rounded(h,1)+" mm, between its holder's top at "+rounded(a->holder_top,1)
         +" mm and its mount at "+rounded(a->mount_bottom,1)+" mm: move '"+name+"' out of their path.";
}

// The bench was already placed to build opaque blockers. Report those exact
// anchors rather than repeating the placement search at reporting time.
void bench_json(std::ostream& out,const Scene& scene, Records& records,std::vector<string>& notes,Suggestions& fixes) {
    std::map<mech::XY,std::vector<string>> claimed;
    std::vector<mech::XY> holes;
    auto claim=[&](mech::XY hole,const string& name) {
        auto& occupants=claimed[hole];
        if (occupants.empty()) holes.push_back(hole);
        occupants.push_back(name);
    };
    std::set<string> held;
    out << R"(,"mechanics":{"table":)";
    if (!scene.board) out << "null";
    else {
        const auto& t=*scene.board;
        const auto& board=records.part(scene.table.str("part"));
        out << R"({"part":)" << quote(board.str("part_number")) << R"(,"corner":)" << xy(t.corner)
            << R"(,"size":)" << xy(t.size) << R"(,"thickness":)" << board.get("mechanical").num("thickness",0)
            << R"(,"pitch":)" << t.pitch << R"(,"first_hole":)" << xy(t.first)
            << R"(,"holes":[)" << t.count[0] << ',' << t.count[1] << R"(],"top_z":)" << t.top << '}';
    }
    if (!scene.cage_anchors.empty()) {
        out << R"(,"cages":{)";
        bool first=true;
        for (const auto& [name,anchors]:scene.cage_anchors) {
            const auto& entry=scene.cages.get(name);
            out << (first ? "" : ",") << quote(name) << R"(:{"members":[)";
            first=false;
            const auto& members=(entry.is_map() ? entry.get("members") : entry).list();
            for (const auto& m:members) {
                out << (&m==&members.front() ? "" : ",") << quote(m.text());
                held.insert(m.text());
            }
            claim(anchors.second,name);
            out << R"(],"center_mm":)" << xy(anchors.first) << R"(,"bolt_hole_mm":)" << xy(anchors.second) << '}';
        }
        out << '}';
    }
    out << R"(,"assemblies":{)";
    size_t j=0;
    const auto bench=scene.bench_elements();
    for (const auto* item:bench) {
        const auto& e=*item;
        if (e.mount.is_null()) continue;
        const auto& a=scene.assemblies.at(j++);
        const auto& t=*scene.board;
        supported(a.name==e.name && a.placement_clear);
        if (!a.reachable) {
            auto& choices=fixes[a.name];
            choices=alternatives(a,e,t.top,records);
            auto text=stream();
            text << "'" << a.name << "': beam height " << e.position[2] << " mm is out of reach for "
                 << e.mount.str("post_holder") << " with " << e.mount.str("post")
                 << " (range " << rounded(a.lo,1) << " to " << rounded(a.hi,1) << " mm).";
            for (const auto& v:choices) text << (&v==&choices.front() ? " These reach it: " : "; ") << v;
            if (choices.empty()) text << " No catalog combination reaches it";
            text << ". The stack's own overlaps (post, holder, base, mount) follow from this.";
            notes.push_back(text.str());
        }
        auto hole=a.bolt;
        const auto [x,y]=a.post;
        if (x<t.corner[0] || x>t.corner[0]+t.size[0] || y<t.corner[1] || y>t.corner[1]+t.size[1]) {
            auto text=stream();
            text << "'" << a.name << "': its post at [" << std::setprecision(4) << x << ", " << y << "] is off the table.";
            notes.push_back(text.str());
        }
        if (!e.mount.has("base")) {
            auto nearest=mech::nearest_hole(t,a.post);
            double off=std::hypot(nearest[0]-x,nearest[1]-y);
            if (off<=mech::touch) hole=nearest;
            else {
                hole.reset();
                auto text=stream();
                text << "'" << a.name << "': its post holder is " << rounded(off,2)
                     << " mm from the nearest table hole at [" << nearest[0] << ", " << nearest[1]
                     << "]. Move '" << a.name << "' by [" << std::setprecision(4) << nearest[0]-x
                     << ", " << nearest[1]-y << "] mm in x and y to put it there, or add a base.";
                notes.push_back(text.str());
            }
        }
        if (hole) claim(*hole,a.name);
        const auto& rec=records.part(e.mount.str("optic_mount",e.part));
        const auto& m=rec.get("mechanical");
        out << (j>1 ? "," : "") << quote(a.name) << ":{";
        for (const auto& [role,pn]:e.mount.fields) out << quote(role) << ':' << quote(pn.text()) << ',';
        out << R"("beam_height_mm":)" << std::setprecision(17) << e.position[2]
            << R"(,"reachable":)" << a.reachable << R"(,"post_inserted_mm":)" << (a.reachable ? rounded(a.inserted,3) : "null")
            << R"(,"height_range_mm":)" << xy({a.lo,a.hi},2)
            << R"(,"bolt_hole_mm":)" << (hole ? xy(*hole) : "null") << R"(,"post_position_mm":)" << xy(a.post,3)
            << R"(,"tilt_deg":)" << rounded(std::asin(std::min(1.,std::abs(e.axis[2])))*180/3.14159265358979323846,4)
            << R"(,"adjust_range_deg":)" << m.num("adjust_range_deg",0);
        if (std::isfinite(a.mount_offset)) out << R"(,"mount_offset_mm":)" << a.mount_offset;
        out << cell_fit_json(a.cell_fit);
        if (std::isfinite(a.ring_face)) out << R"(,"ring_face_x_mm":)" << a.ring_face;
        if (a.base_deg) out << R"(,"base_deg":)" << *a.base_deg;
        if (!e.mount.has("optic_mount") && e.type=="grating") {
            double h=mech::placeholder_height;
            auto w=rounded(e.diameter,3), d=rounded(e.thickness,3);
            out << R"(,"placeholder_holder":{"block_mm":[)" << d << ',' << w << ',' << h
                << R"(],"body_mm":[)" << d << ',' << w << ',' << w << "]}";
            auto text=stream();
            text << "'" << e.name << "': no " << rec.str("vendor") << " mount holds " << e.part
                 << " (its body is " << reported_value(d) << " mm along the beam, " << reported_value(w)
                 << " mm across and " << reported_value(w) << " mm tall), so it stands on a placeholder holder, a "
                 << h << " mm block under it that is not a catalog part. Choose a holder for it; the parts list names it under not_in_catalog.";
            notes.push_back(text.str());
        }
        out << '}';
    }
    for (const auto& hole:holes) {
        const auto& names=claimed.at(hole);
        if (names.size()<2) continue;
        auto text=stream();
        for (const auto& name:names) {
            supported(name.find_first_of("'\\\n\t")==string::npos);
            text << (&name==&names.front() ? "" : " and ") << "'" << name << "'";
        }
        text << " are bolted into the same table hole at [" << hole[0] << ", " << hole[1]
             << "]. Move one of them so it reaches another hole.";
        notes.push_back(text.str());
    }
    notes.insert(notes.end(),scene.support_notes.begin(),scene.support_notes.end());
    out << R"(},"unmounted":[)";
    bool first=true;
    for (const auto* item:bench) {
        const auto& e=*item;
        if (!e.mount.is_null() || e.type=="monitor" || held.count(e.name)) continue;
        out << (first ? "" : ",") << quote(e.name);
        first=false;
    }
    out << R"(],"collision_bodies":)";
}

void collision_report(std::ostringstream& out,const Scene& scene,Records& records,
                             std::vector<string>& diagnostics,const Suggestions& fixes) {
    const mech::BenchBodies bench(scene,records);
    const auto& p=scene.packed;
    const auto& bodies=bench.bodies;
    const auto collisions=mech::primitive_collisions(bodies,bench.slab);
    out << R"({"mode":"primitives","checked":)" << bodies.size() << R"(}},"collisions":[)";
    auto ref=[&](size_t i) {
        const bool optic=i<bench.optics;
        const size_t index=optic ? i : i-bench.optics;
        const auto& part=optic ? bench.parts[i] : p.body_parts.at(index);
        const auto& owner=optic ? bodies[i].owner : p.body_names.at(index);
        auto role=optic ? "optic" : p.body_roles.at(index);
        out << R"({"element":)" << quote(owner) << R"(,"role":)" << quote(role)
            << R"(,"part":)" << (part.empty() ? "null" : quote(part)) << '}';
        return optic ? "the optic of '"+owner+"'"+(part.empty() ? "" : " ("+part+")") : blocker_label(p,index);
    };
    bool first=true;
    for (const auto& c:collisions) {
        out << (first?"":",") << R"({"a":)";
        first=false;
        auto message=ref(c.first);
        message[0]='T';
        out << R"(,"b":)";
        auto other=ref(c.second);
        if (c.second==bodies.size()) {
            const auto& b=bodies[c.first].body;
            double low=bench.slab->center[2]+bench.slab->size[2]/2-(b.center[2]-b.size[2]/2);
            message+=" reaches "+rounded(low,2)+" mm into "+other+". Raise it or lower what it stands on.";
        } else {
            message+=" and "+other+" overlap, "+rounded(c.depth,2)+" mm deep. Move one of them by at least that much.";
        }
        out << R"(,"overlap":true,"depth_mm":)" << rounded(c.depth,3) << R"(,"message":)" << quote(message) << '}';
        // The unreachable stack already has one actionable diagnosis. Its
        // internal overlaps remain in the machine-readable collision list.
        if (!fixes.empty() && fixes.count(bodies[c.first].owner) &&
            (c.second==bodies.size() || bodies[c.second].owner==bodies[c.first].owner)) continue;
        diagnostics.push_back(message);
    }
    out << ']';
}

} // namespace optomech::report_detail
