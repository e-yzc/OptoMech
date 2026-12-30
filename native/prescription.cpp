#include "prescription.h"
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

Prescription prescription(const Value& root) {
    root.keys({"kind","name","entrance_pupil_mm","wavelengths_nm","lenses","optimize"});
    check(root.str("kind") == "sequential", "expected kind: sequential");
    Prescription p{name_of(root), positive(root.get("entrance_pupil_mm")), {}, {}};
    std::set<double> wavelengths;
    for (auto& v : root.get("wavelengths_nm").list()) {
        double w = positive(v);
        check(wavelengths.insert(w).second, "list each wavelength only once in wavelengths_nm");
        p.wavelengths.push_back(w);
    }
    check(!p.wavelengths.empty(), "wavelengths_nm must be a nonempty list");
    std::set<string> names;
    for (auto& v : root.get("lenses").list()) {
        v.keys({"name","r1","r2","thickness","diameter","gap_after","flip","material"});
        Singlet l{name_of(v),radius(v.get("r1")),radius(v.get("r2")),positive(v.get("thickness")),
                  positive(v.get("diameter")),positive(v.get("gap_after")),{}};
        check(names.insert(l.name).second, "duplicate lens name: " + l.name);
        auto& mat = v.get("material");
        if (mat.plain && mat.scalar.find_first_not_of("0123456789.+-eE") == string::npos)
            l.material = positive(mat);
        else l.material = mat.text();
        if (v.has("flip") && v.get("flip").boolean()) {
            std::swap(l.r1, l.r2);
            l.r1 = -l.r1;
            l.r2 = -l.r2;
        }
        p.lenses.push_back(l);
    }
    check(!p.lenses.empty(), "lenses must be a nonempty list");
    check(p.pupil <= p.lenses.front().diameter, "entrance_pupil_mm exceeds first lens diameter");
    // Coaxial spherical faces have monotone separation over the shared aperture.
    for (std::size_t i=0; i<p.lenses.size(); ++i) {
        const auto& l = p.lenses[i];
        auto next = i+1 < p.lenses.size() ? &p.lenses[i+1] : nullptr;
        double r = (next ? std::min(l.diameter,next->diameter) : l.diameter)/2;
        double gap = l.gap - Profile{}.height(1/l.r2,r);
        if (next) gap += Profile{}.height(1/next->r1,r);
        check(gap > 0, l.name + " reaches " + (next ? next->name : "the image plane") +
              " at the rim, increase gap_after");
    }
    if (!root.has("optimize")) return p;
    const auto& plan = root.get("optimize");
    plan.keys({"variables","max_iterations","objectives"});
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
        double lo=bounds[0].number(), hi=bounds[1].number(), initial;
        if (attr=="r1") initial = it->r1;
        else if (attr=="r2") initial = it->r2;
        else if (attr=="gap_after") initial = it->gap;
        else if (attr=="thickness") initial = it->thickness;
        else throw std::invalid_argument("vary r1, r2, thickness or gap_after");
        check(lo < hi && (lo>0 || hi<0) && lo<=initial && initial<=hi,
              "bounds must increase, exclude zero and contain " + name + "." + attr);
        p.variables.emplace_back(name,attr,lo,hi);
    }
    check(!p.variables.empty(),"optimize.variables must be nonempty");
    if (plan.has("objectives")) {
        for (const auto& obj : plan.get("objectives").list()) {
            obj.keys({"measure","target","weight","wavelength_nm"});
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
            p.objectives.emplace_back(measure,target,weight,nm);
        }
        check(!p.objectives.empty(),"optimize.objectives must be nonempty");
    }
    return p;
}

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
        auto face = [&](double r) { if (std::isinf(r)) out << "\".inf\""; else out << r; };
        out << R"(,"r1":)"; face(l.r1);
        out << R"(,"r2":)"; face(l.r2);
        out << R"(,"thickness":)" << l.thickness << R"(,"diameter":)" << l.diameter << R"(,"material":)";
        if (auto m=std::get_if<string>(&l.material)) out << quote(*m);
        else out << std::get<double>(l.material);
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
    }
    return faces;
}

static om::ordered::Summary trace_colour(const Scene& scene, std::size_t i, double pupil,
                                         std::size_t rays, std::size_t batch, std::size_t workers, Image* image,
                                         std::array<double,2> field = {}) {
    const auto& src = scene.sources[i];
    const auto faces = colour_faces(scene,i);
    return om::ordered::trace(faces,src.position[0],pupil,src.power,src.wavelength_nm,rays,batch,workers,
                              nullptr,image,0,nullptr,nullptr,field);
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
                                const std::array<double,2>* field) {
    auto out = json_stream();
    out << R"({"kind":"sequential","name":)" << quote(p.name) << R"(,"entrance_pupil_mm":)" << p.pupil
        << R"(,"image_gap_mm":)" << p.lenses.back().gap;
    if (export_only) return out.str()+"}";
    std::vector<om::ordered::FieldData> data;
    if (field) for (std::size_t i=0;i<scene.sources.size();++i)
        data.push_back(om::ordered::field_data(colour_faces(scene,i),scene.sources[i].position[0],p.pupil,*field));
    if (field) out << R"(,"field_deg":[)" << (*field)[0] << ',' << (*field)[1] << ']';
    out << R"(,"rays_per_wavelength":)" << rays << R"(,"by_source":{)";
    for (std::size_t i=0; i<scene.sources.size(); ++i) {
        const auto& src = scene.sources[i];
        auto s = trace_colour(scene, i, p.pupil, rays, batch, workers, nullptr,
                              field ? *field : std::array<double,2>{});
        auto [w,x,y,rms,opl] = s.metrics();
        if (i) out << ',';
        out << quote(src.name) << R"(:{"wavelength_nm":)" << src.wavelength_nm
            << R"(,"hits":)" << s.counts[0] << R"(,"clipped":)" << s.counts[1]
            << R"(,"missed":)" << s.counts[2] << R"(,"tir":)" << s.counts[3] << R"(,"power":)" << w;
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
        if (w) out << R"(,"centroid_mm":[)" << x << ',' << y << R"(],"rms_radius_mm":)" << rms << R"(,"mean_opl_mm":)" << opl;
        else out << R"(,"centroid_mm":null,"rms_radius_mm":null,"mean_opl_mm":null)";
        out << '}';
    }
    out << '}';
    if (!p.variables.empty()) out << R"(,"warning":"Traced the fixed prescription. The optimize block was not applied.")";
    return out.str()+"}";
}

std::string fixed_report(const Prescription& p, Records& records, std::size_t rays,
                         std::size_t batch, std::size_t workers, bool export_only,
                         const std::vector<std::array<double,2>>& fields) {
    check(rays && rays <= 100000000 && batch, "expected 1 to 100000000 rays and positive batch size");
    check(!export_only || fields.empty(), "cannot trace fields during export only");
    auto scene = build_scene(parse_yaml(p.bench()),records,LaunchMode::Batched);
    if (fields.empty()) return field_report(p,scene,rays,batch,workers,export_only,nullptr);
    auto out = json_stream();
    out << R"({"kind":"sequential","name":)" << quote(p.name) << R"(,"fields":[)";
    for (std::size_t i=0; i<fields.size(); ++i) {
        if (i) out << ',';
        out << field_report(p,scene,rays,batch,workers,false,&fields[i]);
    }
    return out.str()+"]}";
}
}
