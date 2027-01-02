#include "sequential/prescription.h"
#include "tolerancing/tolerance.h"
#include "sequential/prescription_format.h"
#include "tracing/aperture_bounds.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>

namespace optomech {
using namespace prescription_format;
namespace {
using std::string;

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
