#include "prescription.h"
#include "tolerance.h"
#include "ordered_design.h"
#include "ordered_variant.h"
#include "ordered_tilt.h"
#include "geometric.h"
#include "aberrations.h"
#include "irradiance.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>

namespace optomech {
namespace {
using std::string;

void check(bool ok, const string& message) {
    if (!ok) throw std::invalid_argument(message);
}

string name_of(const Value& row) {
    auto name = row.get("name").text();
    check(name.find_first_not_of(" \t\r\n") != string::npos, "expected a nonempty name");
    return name;
}

double positive(const Value& v) {
    double x = v.number(true);
    check(x <= 1e9, "dimension exceeds 1e9");
    return x;
}

double radius(const Value& v) {
    auto text = v.scalar;
    text.erase(0, text.find_first_not_of(" \t\r\n"));
    text.erase(text.find_last_not_of(" \t\r\n")+1);
    if (!text.empty() && (text[0]=='+' || text[0]=='-')) text.erase(0,1);
    for (auto& c : text) if (c >= 'A' && c <= 'Z') c += 'a'-'A';
    if (text == ".inf" || text == "inf" || text == "infinity")
        return std::numeric_limits<double>::infinity();
    double r = v.number();
    check(std::abs(r) >= 1e-9, "expected a nonzero signed radius or .inf");
    return r;
}

std::ostringstream json_stream() {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    return out;
}
}

double& Singlet::variable(const std::string& attr) {
    if (attr=="r1") return r1;
    if (attr=="r2") return r2;
    if (attr=="gap_after") return gap;
    if (attr=="thickness") return thickness;
    if (attr=="conic1") return front.conic;
    if (attr=="conic2") return back.conic;
    for (auto* p : {&front,&back}) {
        const string prefix=p==&front ? "asphere1.A" : "asphere2.A";
        if (attr.compare(0,prefix.size(),prefix)!=0) continue;
        for (std::size_t j=0;j<p->terms.size();++j)
            if (attr==prefix+std::to_string(4+2*j)) return p->terms[j];
        throw std::invalid_argument("List the even coefficient "+attr+" in the lens prescription");
    }
    throw std::invalid_argument("vary r1, r2, thickness, gap_after, a conic or an even asphere coefficient");
}

// Bound separation over the whole common aperture, including between rays.
// Work in squared radius. A positive lower bound certifies separation. If
// subdivision runs out of budget, fail closed instead of accepting samples.
double profile_clearance(double gap, double r, const Profile& a, double c,
                         const Profile& b, double d, double quadratic) {
    if (!(gap>0 && gap<=1e9)) return 0;
    auto separation=[&](double radius) {
        return gap-a.height(c,radius)+b.height(d,radius)+quadratic*radius*radius;
    };
    const double edge=separation(r);
    if (!(edge>0)) return 0;
    if (!quadratic && a.spherical() && b.spherical()) return std::min(gap,edge);
    int remaining=4096;
    auto bound=[&](auto&& self,double lo,double hi,double left,double right,int depth)->double {
        auto range=[&](const Profile& p,double k) {
            return physics::profile_range(lo,hi,k,1+p.conic,p.terms.size(),
                                          [&](auto j){return p.terms[j];},0.);
        };
        const auto [al,ah,agl,agh,ok1]=range(a,c);
        const auto [bl,bh,bgl,bgh,ok2]=range(b,d);
        if (!ok1 || !ok2) return 0;
        if (agh<=bgl+quadratic || agl>=bgh+quadratic) return std::min(left,right);
        const double lower=gap-ah+bl+quadratic*(quadratic<0 ? hi : lo);
        if (lower>0) return lower;
        if (!depth || remaining--<=0) return 0;
        const double mid=(lo+hi)/2, center=separation(std::sqrt(mid));
        if (!(center>0)) return 0;
        const double first=self(self,lo,mid,left,center,depth-1);
        return first>0 ? std::min(first,self(self,mid,hi,center,right,depth-1)) : 0;
    };
    return bound(bound,0,r*r,gap,edge,32);
}

bool profiles_separated(double gap,double r,const Profile& a,double c,const Profile& b,double d) {
    return profile_clearance(gap,r,a,c,b,d,0)>0;
}

void Prescription::check_clearance() const {
    const Profile plane;
    for (std::size_t i=0; i<lenses.size(); ++i) {
        const auto& l = lenses[i];
        if (!i && !l.front.spherical())
            check(profiles_separated(std::max(1.,l.diameter),l.diameter/2,plane,0,l.front,1/l.r1),
                  "First lens reaches the source plane");
        check(profiles_separated(l.thickness,l.diameter/2,l.front,1/l.r1,l.back,1/l.r2),
              "Invalid sequential lens dimensions for " + l.name);
        auto next = i+1 < lenses.size() ? &lenses[i+1] : nullptr;
        double r = (next ? std::min(l.diameter,next->diameter) : l.diameter)/2;
        check(profiles_separated(l.gap,r,l.back,1/l.r2,next ? next->front : plane,next ? 1/next->r1 : 0),
              l.name + " reaches " + (next ? next->name : "the image plane") + ", increase gap_after");
    }
}

Prescription prescription(const Value& root) {
    root.keys({"kind","name","entrance_pupil_mm","wavelengths_nm","lenses","optimize","tolerancing","barrel","thermal","fields_deg","field_weights"});
    if (root.has("thermal")) check(root.has("barrel") && root.get("thermal").is_map(),
                                   "use thermal command for a thermal prescription without a barrel");
    if (root.has("tolerancing")) check(root.get("tolerancing").is_map(),"expected tolerancing mapping");
    check(root.str("kind") == "sequential", "expected kind: sequential");
    Prescription p{name_of(root), positive(root.get("entrance_pupil_mm")), {}, {}};
    if (root.has("fields_deg")) {
        for (const auto& row:root.get("fields_deg").list()) {
            const auto& pair=row.list();
            check(pair.size()==2,"expected two angles per field");
            double x=pair[0].number(), y=pair[1].number();
            check(std::abs(x)<90 && std::abs(y)<90,"field angles must be between -90 and 90 degrees");
            p.fields.push_back({x,y});
        }
        check(!p.fields.empty(),"expected nonempty fields_deg");
    }
    if (root.has("field_weights")) {
        double total=0;
        for (const auto& value:root.get("field_weights").list()) {
            double weight=value.number();
            check(weight>=0,"negative field weight");
            p.field_weights.push_back(weight);
            total+=weight;
        }
        check(p.fields.size()==p.field_weights.size() && total>0 && std::isfinite(total),
              "expected one field weight per field and positive finite total");
    } else p.field_weights.assign(p.fields.size(),1.);
    std::set<double> wavelengths;
    for (auto& v : root.get("wavelengths_nm").list()) {
        double w = positive(v);
        check(wavelengths.insert(w).second, "list each wavelength only once in wavelengths_nm");
        p.wavelengths.push_back(w);
    }
    check(!p.wavelengths.empty(), "wavelengths_nm must be a nonempty list");
    std::set<string> names;
    for (auto& v : root.get("lenses").list()) {
        v.keys({"name","r1","r2","thickness","diameter","gap_after","flip","material",
                "conic1","conic2","asphere1","asphere2"});
        Singlet l{name_of(v),radius(v.get("r1")),radius(v.get("r2")),positive(v.get("thickness")),
                  positive(v.get("diameter")),positive(v.get("gap_after")),{},Profile::parse(v,"1"),Profile::parse(v,"2")};
        check(names.insert(l.name).second, "duplicate lens name: " + l.name);
        auto& mat = v.get("material");
        if (mat.plain && mat.scalar.find_first_not_of("0123456789.+-eE") == string::npos)
            l.material = positive(mat);
        else l.material = mat.text();
        if (v.has("flip") && v.get("flip").boolean()) {
            std::swap(l.r1, l.r2);
            std::swap(l.front,l.back);
            for (auto* p : {&l.front,&l.back}) for (auto& a : p->terms) a=-a;
            l.r1 = -l.r1;
            l.r2 = -l.r2;
        }
        p.lenses.push_back(l);
    }
    check(!p.lenses.empty(), "lenses must be a nonempty list");
    check(p.pupil <= p.lenses.front().diameter, "entrance_pupil_mm exceeds first lens diameter");
    p.check_clearance();
    if (root.has("barrel")) {
        p.barrel=Barrel::parse(root,p.lenses);
        p.barrel->apply(p.lenses,{},{},0,0);
        // Retain the exact nominal design variables, without contact roundoff.
        for (size_t i=0;i<p.lenses.size();++i) p.lenses[i].gap=p.barrel->gaps[i];
    }
    if (!root.has("optimize")) return p;
    const auto& plan = root.get("optimize");
    plan.keys({"variables","max_iterations","objectives","focal_constraint","thermal"});
    if (plan.has("thermal")) {
        check(p.barrel && !plan.has("objectives") && !plan.has("focal_constraint"),
              "optimize.thermal requires a barrel and defines its own objective");
    }
    if (plan.has("max_iterations")) {
        auto& v = plan.get("max_iterations");
        auto end = v.scalar.data()+v.scalar.size();
        auto result = std::from_chars(v.scalar.data(),end,p.max_iterations);
        check(v.plain && result.ec == std::errc{} && result.ptr == end &&
              p.max_iterations >= 1 && p.max_iterations <= 500,
              "optimize.max_iterations must be an integer from 1 to 500");
    }
    std::set<std::pair<string,string>> seen;
    for (const auto& row : plan.get("variables").list()) {
        row.keys({"of","vary","bounds"});
        auto name = row.get("of").text(), attr = row.get("vary").text();
        check(seen.emplace(name,attr).second,"optimize repeats " + name + "." + attr);
        auto it = std::find_if(p.lenses.begin(),p.lenses.end(),[&](auto& l){return l.name==name;});
        check(it != p.lenses.end(), "unknown lens " + name);
        auto& bounds = row.get("bounds").list();
        check(bounds.size()==2,"expected two variable bounds");
        double lo=bounds[0].number(), hi=bounds[1].number(), initial=it->variable(attr);
        const bool shape=attr.rfind("conic",0)==0 || attr.rfind("asphere",0)==0;
        check(lo < hi && lo<=initial && initial<=hi,"bounds must increase and contain " + name + "." + attr);
        if (shape) check(lo>=-1e9 && hi<=1e9,"profile bounds exceed 1e9");
        else check(lo>0 || hi<0,"bounds must exclude zero for "+name+"."+attr);
        p.variables.emplace_back(name,attr,lo,hi);
    }
    if (plan.has("thermal")) validate_barrel_design(root,p);
    else check(!p.variables.empty(),"optimize.variables must be nonempty");
    if (plan.has("focal_constraint")) {
        const auto& row=plan.get("focal_constraint");
        row.keys({"measure","target","wavelength_nm","of","vary","bounds"});
        auto measure=row.get("measure").text(), name=row.get("of").text(), attr=row.get("vary").text();
        check(measure=="effective_focal_length_mm" || measure=="focal_position_mm",
              "focal_constraint requires effective_focal_length_mm or focal_position_mm");
        const auto target=row.get("target").number(), nm=row.get("wavelength_nm").number(true);
        check(target!=0 || measure=="focal_position_mm","effective focal length cannot be zero");
        check(wavelengths.count(nm),"focal_constraint wavelength_nm must be in wavelengths_nm");
        check(attr=="r1" || attr=="r2","focal_constraint must solve for r1 or r2");
        check(!seen.count({name,attr}),"focal_constraint radius cannot also be a free variable");
        auto lens=std::find_if(p.lenses.begin(),p.lenses.end(),[&](auto& l){return l.name==name;});
        check(lens!=p.lenses.end(),"unknown focal_constraint lens " + name);
        const auto& bounds=row.get("bounds").list();
        check(bounds.size()==2,"expected two focal_constraint radius bounds");
        const auto lo=bounds[0].number(), hi=bounds[1].number();
        check(lo<hi && (lo>=1e-9 || hi<=-1e-9),"focal_constraint radius bounds must increase and exclude zero");
        p.focal_constraint=FocalConstraint{measure,target,nm,std::size_t(lens-p.lenses.begin()),attr,lo,hi};
    }
    if (plan.has("objectives")) {
        for (const auto& obj : plan.get("objectives").list()) {
            obj.keys({"measure","target","weight","wavelength_nm","tolerance_mm"});
            auto measure = obj.get("measure").text();
            bool rms = measure=="rms_radius_mm" || measure=="opd_rms_mm";
            check(rms || measure=="focal_position_mm" || measure=="effective_focal_length_mm",
                  "unsupported sequential measure: " + measure);
            double target = obj.num("target",0), weight = obj.num("weight",1);
            check(!rms || target>=0, "RMS target must be nonnegative");
            check(weight>0, "objective weight must be positive");
            std::optional<double> nm;
            if (obj.has("wavelength_nm")) {
                nm = obj.get("wavelength_nm").number(true);
                check(wavelengths.count(*nm), "objective wavelength_nm must be in wavelengths_nm");
            }
            Tolerance tolerance;
            if (obj.has("tolerance_mm")) {
                const auto& limit=obj.get("tolerance_mm");
                if (limit.is_list()) {
                    std::vector<double> limits;
                    for (const auto& v:limit.list()) limits.push_back(v.number(true));
                    check(!limits.empty(),"tolerance_mm requires a positive limit for each field");
                    tolerance=std::move(limits);
                } else tolerance=limit.number(true);
            }
            if (!p.objectives.empty())
                check(bool(std::get<4>(p.objectives.front()))==bool(tolerance),
                      "Set tolerance_mm on every objective or omit it on all objectives");
            p.objectives.emplace_back(measure,target,weight,nm,std::move(tolerance));
        }
        check(!p.objectives.empty(),"optimize.objectives must be nonempty");
    }
    return p;
}

static void lens_parameters(std::ostringstream& out, const Singlet& l);

std::string Prescription::bench() const {
    auto out = json_stream();
    out << std::showpoint;
    std::set<string> used;
    for (auto& l : lenses) used.insert(l.name);
    auto unique = [&](string key) {
        while (!used.insert(key).second) key += "_";
        return quote(key);
    };
    auto optic = [&](const string& key, const string& type, double x) {
        out << R"({"name":)" << key << R"(,"type":)" << quote(type)
            << R"(,"axis":[1,0,0],"position":[)" << x << ",0,0]";
    };
    out << R"({"name":)" << quote(name) << R"(,"sources":[)";
    for (std::size_t i=0; i<wavelengths.size(); ++i) {
        if (i) out << ',';
        optic(unique("source_"+std::to_string(i+1)), "collimated", -std::max(1.,lenses.front().diameter));
        out << R"(,"wavelength_nm":)" << wavelengths[i] << R"(,"power":)" << 1./wavelengths.size()
            << R"(,"diameter":)" << pupil << "}";
    }
    out << R"(],"elements":[)";
    double vertex = 0, diameter = 2*lenses.back().gap;
    for (auto& l : lenses) {
        optic(quote(l.name),"lens", vertex+l.thickness/2);
        lens_parameters(out,l);
        if (l.clear) out << R"(,"clear_aperture":)" << l.clear;
        out << "},";
        vertex += l.thickness + l.gap;
        diameter = std::max(diameter, l.diameter);
    }
    optic(unique("image"),"detector",vertex);
    out << R"(,"diameter":)" << diameter << "}]}";
    return out.str();
}

// A validated ordered bench has exactly two faces per lens, followed by
// the sensor. The summary and direct image routes use the same surface table.
static std::vector<om::ordered::Face> colour_faces(const Scene& scene, std::size_t i) {
    using namespace physics;
    // The general scene appends barrel edges after the detector. Those
    // blockers are not part of the ordered path.
    const auto n = 2*scene.elements.size()-1;
    check(n <= scene.packed.names.size() && scene.packed.si[(n-1)*NI+I_KIND]==KIND_DETECTOR,
          "expected two lens faces per singlet followed by the sensor");
    std::vector<om::ordered::Face> faces;
    faces.reserve(n);
    for (std::size_t k=0; k<n; ++k) {
        auto f = scene.packed.sf.data()+k*NF;
        auto t = scene.packed.ntab.data()+(k*scene.sources.size()+i)*NTAB_COLS;
        faces.push_back({f[O], f[C], square(f[APRAD]), t[0], k+1==n ? 1. : t[0]/t[1]});
        if (k+1<n) {
            const auto& lens=scene.elements[k/2];
            faces.back().shape(k%2 ? lens.back : lens.front);
        }
    }
    return faces;
}

static om::ordered::Summary trace_colour(const Scene& scene, std::size_t i, double pupil,
                                         std::size_t rays, std::size_t batch, std::size_t workers, Image* image,
                                         std::array<double,2> field = {}, bool geometry_only=false) {
    const auto& src = scene.sources[i];
    const auto faces = colour_faces(scene,i);
    auto run=geometry_only ? om::ordered::trace<true> : om::ordered::trace<false>;
    return run(faces,src.position[0],pupil,src.power,src.wavelength_nm,rays,batch,workers,
                              nullptr,image,0,nullptr,nullptr,field,nullptr,{},{},0,0.,nullptr);
}

void ordered_image(const Scene& scene, double pupil, const std::string& source, Image& image,
                   std::size_t rays, std::size_t batch, std::size_t workers) {
    check(rays && rays <= 100000000, "expected 1 to 100000000 rays per wavelength");
    bool matched = false;
    image.stop = rays;
    for (std::size_t i=0; i<scene.sources.size(); ++i) {
        const auto& src = scene.sources[i];
        if ((!source.empty() && source!=src.name) ||
            (image.wavelength && image.wavelength!=src.wavelength_nm)) continue;
        matched = true;
        trace_colour(scene, i, pupil, rays, batch, workers, &image);
    }
    check(matched, "unknown source or wavelength");
}

static std::string field_report(const Prescription& p, const Scene& scene, std::size_t rays,
                                std::size_t batch, std::size_t workers, bool export_only,
                                const std::array<double,2>* field,bool geometry_only) {
    auto out = json_stream();
    out << R"({"kind":"sequential","name":)" << quote(p.name) << R"(,"entrance_pupil_mm":)" << p.pupil
        << R"(,"image_gap_mm":)" << p.lenses.back().gap;
    if (p.barrel) out << R"(,"barrel":)" << p.barrel->report(p.lenses);
    if (export_only) return out.str()+"}";
    if (geometry_only) out << R"(,"geometry_only":true)";
    std::vector<om::ordered::FieldData> data;
    if (field) for (std::size_t i=0;i<scene.sources.size();++i)
        data.push_back(om::ordered::field_data(colour_faces(scene,i),scene.sources[i].position[0],p.pupil,*field));
    if (field) out << R"(,"field_deg":[)" << (*field)[0] << ',' << (*field)[1] << ']';
    out << R"(,"rays_per_wavelength":)" << rays << R"(,"by_source":{)";
    for (std::size_t i=0; i<scene.sources.size(); ++i) {
        const auto& src = scene.sources[i];
        auto s = trace_colour(scene, i, p.pupil, rays, batch, workers, nullptr,
                              field ? *field : std::array<double,2>{},geometry_only);
        auto [w,x,y,rms,opl] = s.metrics();
        if (i) out << ',';
        out << quote(src.name) << R"(:{"wavelength_nm":)" << src.wavelength_nm
            << R"(,"hits":)" << s.counts[0] << R"(,"clipped":)" << s.counts[1]
            << R"(,"missed":)" << s.counts[2] << R"(,"tir":)" << s.counts[3] << R"(,"power":)";
        if (geometry_only) out << "null";
        else out << w;
        if (field) {
            out << R"(,"aberrations":{)";
            bool first=true;
            for (const auto& [key,value] : om::ordered::aberrations(data[i],data[data.size()/2])) {
                if (!first) out << ',';
                first=false;
                out << quote(key) << ':';
                if (value) out << *value;
                else out << "null";
            }
            out << '}';
        }
        if (w) {
            out << R"(,"centroid_mm":[)" << x << ',' << y << R"(],"rms_radius_mm":)" << rms << R"(,"mean_opl_mm":)";
            if (geometry_only) out << "null";
            else out << opl;
        }
        else out << R"(,"centroid_mm":null,"rms_radius_mm":null,"mean_opl_mm":null)";
        out << '}';
    }
    out << '}';
    if (!p.variables.empty() || (p.barrel && !p.barrel->thermal_plan.empty())) out << R"(,"warning":"Traced the fixed prescription. The optimize block was not applied.")";
    return out.str()+"}";
}

std::string fixed_report(const Prescription& p, Records& records, std::size_t rays,
                         std::size_t batch, std::size_t workers, bool export_only,
                         const std::vector<std::array<double,2>>& fields,bool geometry_only) {
    check(rays && rays <= 100000000 && batch, "expected 1 to 100000000 rays and positive batch size");
    check(!export_only || fields.empty(), "cannot trace fields during export only");
    auto scene = build_scene(parse_yaml(p.bench()),records,LaunchMode::Batched);
    if (fields.empty()) return field_report(p,scene,rays,batch,workers,export_only,nullptr,geometry_only);
    auto out = json_stream();
    out << R"({"kind":"sequential","name":)" << quote(p.name) << R"(,"fields":[)";
    for (std::size_t i=0; i<fields.size(); ++i) {
        if (i) out << ',';
        out << field_report(p,scene,rays,batch,workers,false,&fields[i],geometry_only);
    }
    return out.str()+"]}";
}

std::string image_prescription(const Prescription& p,Records& records,std::size_t workers,ImagingOptions options) {
    auto scene=build_scene(parse_yaml(p.bench()),records,LaunchMode::Batched);
    auto& w=options.weights;
    if (w.empty()) for (const auto& src : scene.sources) w.push_back(src.power);
    check(w.size()==scene.sources.size(),"Provide one weight per wavelength");
    reduction::Accumulator sum;
    for (double weight : w) {
        check(weight>=0,"Expected non-negative spectral weights");
        sum.add(weight);
    }
    check(sum.value()>0 && std::isfinite(sum.value()),"Expected positive total spectral power");
    for (auto& weight : w) weight/=sum.value();
    if (options.field[0]!=0 || options.field[1]!=0) {
        om::ordered::Tables tables;
        std::vector<std::string> names;
        for (std::size_t i=0;i<w.size();++i) {
            tables.push_back(colour_faces(scene,i));
            names.push_back(scene.sources[i].name);
        }
        return om::radial::tilted(tables,names,p.wavelengths,w,options.offsets,scene.sources.front().position[0],
                                 p.pupil,p.lenses.back().gap,options.field,options.samples,workers);
    }
    std::vector<om::radial::Spectrum> inputs;
    for (std::size_t i=0;i<w.size();++i) {
        if (!w[i]) continue;
        const auto& src=scene.sources[i];
        const auto tables=colour_faces(scene,i);
        std::vector<om::radial::Face> faces;
        for (std::size_t k=0;k+1<tables.size();++k) {
            const auto& f=tables[k];
            const auto& profile=k%2 ? p.lenses[k/2].back : p.lenses[k/2].front;
            faces.push_back({scene.packed.names[k],f.vertex-tables.front().vertex,1.,std::sqrt(f.radius_sq),
                             f.curvature,profile.conic,profile.terms,f.index,tables[k+1].index,-1.,false});
        }
        faces.front().rim=std::min(faces.front().rim,p.pupil/2);
        auto pupil=om::radial::transport(faces,std::numeric_limits<double>::infinity(),2048);
        inputs.push_back(om::radial::spectrum(src.name,src.wavelength_nm,w[i],std::move(pupil),p.pupil/2));
    }
    return om::radial::imaging(inputs,p.lenses.back().gap,w,options.offsets,options.samples,workers);
}

std::string optimize_prescription(Prescription& p, Records& records, std::size_t rays, std::size_t batch,
                                  std::size_t workers, const std::vector<std::array<double,2>>& fields, SequentialStrategy strategy,
                                  std::size_t draft_rays) {
    if (p.barrel && !p.barrel->thermal_plan.empty()) {
        check(!draft_rays && strategy==SequentialStrategy::active_set,
              "thermal barrel search uses its own bounded solver without draft rays");
        return tolerance::Study::design_barrel(p,records,rays,fields,workers);
    }
    auto scene=build_scene(parse_yaml(p.bench()),records,LaunchMode::Batched);
    om::ordered::Tables tables;
    for (std::size_t i=0;i<scene.sources.size();++i) tables.push_back(colour_faces(scene,i));
    om::ordered::Design problem(p,std::move(tables),rays,batch,workers,fields);
    om::ordered::NativeAlgebra math;
    auto solve=[&](auto& design) {
        return strategy==SequentialStrategy::projected ? design.solve(math)
            : design.solve_v(strategy==SequentialStrategy::trust_region);
    };
    auto draft=json_stream();
    if (draft_rays) {
        check(draft_rays>=2 && draft_rays<rays,"--draft-rays must be at least 2 and smaller than --rays");
        draft << R"(,"draft":{"rays":)" << draft_rays;
        bool used=false;
        try {
            om::ordered::Design coarse(p,problem.indices,draft_rays,batch,workers,fields);
            auto [seed,summary]=solve(coarse);
            const auto result=parse_yaml(summary);
            const bool converged=result.get("converged").boolean();
            const auto iterations=result.get("iterations").number();
            draft << R"(,"iterations":)" << iterations << R"(,"merit":)" << result.get("merit").number()
                  << R"(,"converged":)" << (converged?"true":"false");
            if (result.has("stop")) draft << R"(,"stop":)" << quote(result.str("stop"));
            if (converged || (result.has("target_met") && result.get("target_met").boolean()) ||
                result.str("stop")=="budget" || (!result.has("stop") && iterations==p.max_iterations)) {
                // Only the variables change. Reuse the full problem's immutable
                // launch, material and fixed-prefix tables for both scores.
                auto score=[&](const auto& values) {
                    const auto trial=problem.evaluate(values,false);
                    return math.norm(trial.data.data(),problem.rows);
                };
                const auto candidate=score(seed),original=score(problem.initial);
                draft << R"(,"original_merit":)" << original << R"(,"candidate_merit":)" << candidate;
                if (candidate<original) {
                    problem.initial=std::move(seed);
                    used=true;
                } else draft << R"(,"reason":"no_improvement")";
            } else draft << R"(,"reason":"draft_not_converged")";
        } catch (const std::invalid_argument& error) {
            draft << R"(,"reason":"invalid_draft","detail":)" << quote(error.what());
        }
        draft << R"(,"used":)" << (used?"true":"false") << '}';
    }
    auto [x,report]=solve(problem);
    if (draft_rays) {
        report.pop_back();
        report+=draft.str()+"}";
    }
    auto objectives=std::move(p.objectives);
    p=problem.prescription_at(x);
    p.objectives=std::move(objectives);
    return report;
}

static void lens_parameters(std::ostringstream& out, const Singlet& l) {
    auto face = [&](double r) { if (std::isinf(r)) out << "\".inf\""; else out << r; };
    out << R"(,"r1":)"; face(l.r1);
    out << R"(,"r2":)"; face(l.r2);
    for (const auto* p : {&l.front,&l.back}) {
        const auto side=p==&l.front ? "1" : "2";
        if (p->conic) out << R"(,"conic)" << side << R"(":)" << p->conic;
        if (p->terms.empty()) continue;
        out << R"(,"asphere)" << side << R"(":[)";
        for (std::size_t i=0;i<p->terms.size();++i) out << (i ? "," : "") << p->terms[i];
        out << ']';
    }
    out << R"(,"thickness":)" << l.thickness << R"(,"diameter":)" << l.diameter << R"(,"material":)";
    if (auto m=std::get_if<string>(&l.material)) out << quote(*m);
    else out << std::get<double>(l.material);
}

static void write_constraint(std::ostringstream& out,const Prescription& p,std::optional<double> value={}) {
    const auto& c=*p.focal_constraint;
    const auto& lens=p.lenses[c.lens];
    out << R"(,"focal_constraint":{"measure":)" << quote(c.measure) << R"(,"target":)" << c.target
        << R"(,"wavelength_nm":)" << c.wavelength << R"(,"of":)" << quote(lens.name)
        << R"(,"vary":)" << quote(c.attr) << R"(,"bounds":[)" << c.lower << ',' << c.upper << ']';
    if (value) out << R"(,"value":)" << *value << R"(,"error_mm":)" << *value-c.target
                   << R"(,"radius_mm":)" << (c.attr=="r1" ? lens.r1 : lens.r2);
    out << '}';
}

std::string Prescription::json() const {
    auto out=json_stream();
    out << std::showpoint << R"({"kind":"sequential","name":)" << quote(name)
        << R"(,"entrance_pupil_mm":)" << pupil << R"(,"wavelengths_nm":[)";
    for (std::size_t i=0;i<wavelengths.size();++i) out << (i ? "," : "") << wavelengths[i];
    if (!fields.empty()) {
        out << R"(],"fields_deg":[)";
        for (std::size_t i=0;i<fields.size();++i)
            out << (i ? ",[" : "[") << fields[i][0] << ',' << fields[i][1] << ']';
        out << R"(],"field_weights":[)";
        for (std::size_t i=0;i<field_weights.size();++i) out << (i ? "," : "") << field_weights[i];
    }
    out << R"(],"lenses":[)";
    for (std::size_t i=0;i<lenses.size();++i) {
        if (i) out << ',';
        out << R"({"name":)" << quote(lenses[i].name);
        lens_parameters(out,lenses[i]);
        out << R"(,"gap_after":)" << lenses[i].gap << '}';
    }
    out << ']';
    if (barrel) out << barrel->inputs;
    out << R"(,"optimize":{"max_iterations":)" << max_iterations << R"(,"variables":[)";
    for (std::size_t i=0;i<variables.size();++i) {
        const auto& [name,attr,lo,hi]=variables[i];
        if (i) out << ',';
        out << R"({"of":)" << quote(name) << R"(,"vary":)" << quote(attr)
            << R"(,"bounds":[)" << lo << ',' << hi << "]}";
    }
    out << ']';
    if (barrel && !barrel->thermal_plan.empty()) out << R"(,"thermal":)" << barrel->thermal_plan;
    if (focal_constraint) write_constraint(out,*this);
    if (!objectives.empty()) {
        out << R"(,"objectives":[)";
        for (std::size_t i=0;i<objectives.size();++i) {
            const auto& [measure,target,weight,nm,tolerance]=objectives[i];
            if (i) out << ',';
            out << R"({"measure":)" << quote(measure) << R"(,"target":)" << target << R"(,"weight":)" << weight;
            if (nm) out << R"(,"wavelength_nm":)" << *nm;
            if (tolerance) {
                out << R"(,"tolerance_mm":)";
                if (auto scalar=std::get_if<double>(&*tolerance)) out << *scalar;
                else {
                    const auto& limits=std::get<std::vector<double>>(*tolerance);
                    out << '[';
                    for (std::size_t j=0;j<limits.size();++j) out << (j?",":"") << limits[j];
                    out << ']';
                }
            }
            out << '}';
        }
        out << ']';
    }
    return out.str()+"}}";
}
}

namespace om::ordered {
std::pair<Column,std::string> Design::solve_v(bool trust) const {
    return solve_variant(*this,IgnoreVariant{},trust);
}

std::string Design::objectives_json(const Column& measured) const {
    auto out=optomech::json_stream();
    out << '[';
    std::size_t n=0;
    for (const auto& s : spectra) for (auto index : s.targets) {
        if (n) out << ',';
        const auto& [measure,target,weight,nm,tolerance]=spec.objectives[index];
        out << R"({"measure":)" << optomech::quote(measure) << R"(,"target":)" << target
            << R"(,"weight":)" << weight << R"(,"wavelength_nm":)" << spec.wavelengths[s.colour];
        if (explicit_fields) out << R"(,"field_deg":[)" << s.field[0] << ',' << s.field[1] << ']';
        if (tolerance) out << R"(,"tolerance_mm":)" << limits.at(n);
        out << R"(,"value":)" << measured.at(n++) << '}';
    }
    return out.str()+"]";
}

std::string Design::report(const Column& x,const Column& values,bool converged,int iterations,
                           int rejected,double initial_merit,double merit,const char* stop) const {
    auto out=optomech::json_stream();
    out << '{';
    if (stop) out << R"("stop":)" << optomech::quote(stop) << ',';
    if (!limits.empty()) out << R"("target_met":)" << (target_met(values)?"true":"false") << ',';
    out << R"("converged":)" << (converged?"true":"false") << R"(,"iterations":)" << iterations
        << R"(,"initial_merit":)" << initial_merit << R"(,"merit":)" << merit
        << R"(,"rejected":)" << rejected << R"(,"objectives":)" << objectives_json(values)
        << R"(,"variables":[)";
    for (std::size_t i=0;i<x.size();++i) {
        const auto& [name,attr,a,b]=spec.variables[i];
        if (i) out << ',';
        out << R"({"of":)" << optomech::quote(name) << R"(,"vary":)" << optomech::quote(attr)
            << R"(,"initial":)" << initial[i] << R"(,"value":)" << x[i] << '}';
    }
    out << ']';
    if (spec.focal_constraint) {
        double value;
        auto p=prescription_at(x,&value);
        optomech::write_constraint(out,p,value);
        out << R"(,"feasible":true)";
    }
    return out.str()+"}";
}
}
