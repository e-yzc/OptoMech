#include "tolerancing/tolerance.h"
#include "tracing/geometric.h"
#include <iomanip>
#include <set>
#include <sstream>

namespace optomech::tolerance {
namespace {
using std::string;
void require(bool valid,const string& message) {
    if (!valid) throw std::invalid_argument("thermal: "+message);
}
const Value& mapping(const Value& parent,const string& key) {
    static const Value empty{};
    if (!parent.has(key)) return empty;
    auto& value=parent.get(key);
    require(value.is_map(),"expected mapping for "+key);
    return value;
}
}

void Study::prepare_thermal(const Value& cfg,const Value& root,Records& records) {
    cfg.keys({"reference_k","cases","materials","optics","gaps","supports","compensation","assembly"});
    require(!cfg.has("assembly") || (!sequential() && !cfg.has("supports")),
            "assembly needs a bench without manual supports");
    const auto& custom=mapping(cfg,"materials");
    require(!custom.has("fixed"),"fixed is a reserved assumption");
    const auto& optics=mapping(cfg,"optics");
    const auto& gaps=mapping(cfg,"gaps");
    const auto* barrel=ordered && ordered->barrel ? &*ordered->barrel : nullptr;
    require(!barrel || !cfg.has("gaps"),"barrel and thermal.gaps both constrain the same gaps");
    const auto& cases=cfg.get("cases").list();
    require(!cases.empty() && cases.size()<=128,"expected 1 to 128 cases");
    require(!sequential() || !cfg.has("supports"),"use gaps for sequential prescriptions");
    require(sequential() || !cfg.has("gaps"),"use supports for bench elements");
    reference_k=cfg.get("reference_k").number(true);
    auto policy=cfg.str("compensation","reference_only");
    require(policy=="reference_only" || policy=="shared","expected reference_only or shared compensation");
    shared_alignment=policy=="shared";
    std::set<string> names,used;
    if (!sequential()) for (const auto& e:bench.elements) {
        require(e.type=="lens" || e.type=="mirror" || e.type=="detector" || e.type=="stop",
                "unsupported bench element "+e.name);
        if (e.type=="lens") {
            Error error{};
            error.target=e.name;
            error.axis="thickness";
            add_manufacturing(error);
        }
    }
    for (const auto& row:cases) {
        row.keys({"name","temperature_k"});
        thermal::Condition c;
        c.name=row.get("name").text();
        c.kelvin=row.get("temperature_k").number(true);
        require(names.insert(c.name).second,"duplicate case "+c.name);
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(17) << "{\"name\":" << quote(c.name) << ",\"temperature_k\":" << c.kelvin
            << ",\"models\":[";
        bool comma=false;
        auto model=[&](const string& target,const string& role,const string& name,bool optical=false) {
            used.insert(name);
            auto m=thermal::material(name,custom,optical);
            double scale=m.scale(reference_k,c.kelvin);
            if (comma) out << ',';
            comma=true;
            out << "{\"of\":" << quote(target) << ",\"role\":" << quote(role) << ",\"material\":" << quote(name)
                << ",\"source\":" << quote(m.source) << ",\"scale\":" << scale
                << ",\"range_k\":[" << m.low << ',' << m.high << "],\"expansion\":"
                << quote(m.expansion_name());
            if (m.expansion==thermal::Expansion::cp_titanium) out << ",\"proxy\":true";
            if (m.expansion==thermal::Expansion::linear) out << ",\"cte_ppm_per_k\":" << m.cte*1e6;
            if (optical) {
                out << ",\"index_model\":" << quote(m.schott ? "SCHOTT TIE-19, dry normal air" :
                                                     name=="fixed" ? "fixed" : "linear relative");
                if (!m.schott) out << ",\"dn_dt_per_k\":" << m.dn;
            }
            return m;
        };
        size_t count=system ? system->rows.size()-1 : ordered ? ordered->lenses.size() : parts.size();
        c.components.resize(count);
        size_t ng=0,no=0;
        for (size_t i=0;i<count;++i) {
            auto& component=c.components[i];
            string target,glass;
            if (system) {
                target="S"+std::to_string(i);
                const auto& surface=root.get("surfaces").list()[i];
                if (surface.has("material") && !surface.get("material").is_null())
                    glass=surface.get("material").scalar;
            } else if (ordered) {
                auto& lens=ordered->lenses[i];
                target=lens.name;
                glass=std::holds_alternative<string>(lens.material) ? std::get<string>(lens.material) : "numeric";
            } else {
                const auto& el=bench.elements[parts[i].element];
                target=el.name;
                glass=el.glass;
            }
            const string dispersion=glass;
            const bool medium=!dispersion.empty();
            if (optics.has(target)) {
                glass=optics.get(target).text();
                ++no;
            }
            // The exit face of an air-spaced lens expands with the preceding
            // medium. Its following air space has a separate mechanical datum.
            if (system && !medium && i && !c.components[i-1].dn.empty() && glass.empty())
                component.scale=c.components[i-1].scale;
            if (!system || !glass.empty()) {
                auto m=model(target,medium ? "optic" : "surface",glass,medium);
                component.scale=m.scale(reference_k,c.kelvin);
                if (medium) {
                    require(!m.schott || dispersion==m.name,
                            target+": cannot apply "+m.name+" thermal model to "+dispersion+" dispersion");
                    out << ",\"dispersion\":" << quote(dispersion) << ",\"indices\":[";
                    for (size_t w=0;w<bench.sources.size();++w) {
                        const auto& src=bench.sources[w];
                        size_t wi=sequential() ? w : size_t(src.wavelength_index);
                        size_t face=ordered ? i*2 : system ? 0 : parts[i].rows.front();
                        const auto& p=bench.packed;
                        size_t colors=system ? 0 : p.ntab.size()/physics::NTAB_COLS/p.names.size();
                        double n=system ? system->rows[i].indices[w] : p.ntab.at((face*colors+wi)*physics::NTAB_COLS+1);
                        double dn=m.shift(reference_k,c.kelvin,src.wavelength_nm,n);
                        require(std::isfinite(n+dn) && n+dn>0,"invalid index for "+target);
                        if (wi==component.dn.size()) component.dn.push_back(dn);
                        if (w) out << ',';
                        out << "{\"wavelength_nm\":" << src.wavelength_nm << ",\"n\":" << n+dn << '}';
                    }
                    out << "]}";
                    if (system) component.gap=component.scale;
                } else out << '}';

            }
            if (gaps.has(target)) {
                require(!system || !medium,"cannot assign a spacer to glass thickness "+target);
                const auto& gap=gaps.get(target);
                gap.keys({"material","datum"});
                string datum=gap.str("datum","rear_vertex");
                component.front_pitch=datum=="front_vertex";
                require(datum=="rear_vertex" || (component.front_pitch && ordered),"invalid gap datum");
                auto m=model(target,"gap",gap.get("material").text());
                component.gap=m.scale(reference_k,c.kelvin);
                double length=ordered ? ordered->lenses[i].gap : system->rows[i].gap;
                if (component.front_pitch) length+=ordered->lenses[i].thickness;
                require(std::isfinite(length),"cannot scale infinite distance");
                out << ",\"datum\":" << quote(datum) << ",\"delta_mm\":" << length*(component.gap-1) << '}';
                ++ng;
            } else require(!ordered || barrel,"declare gap material or fixed for "+target);
        }
        require(ng==gaps.fields.size() && no==optics.fields.size(),"unknown optic or gap target");
        if (barrel) {
            auto factor=[&](const string& target,const string& role,const string& material) {
                auto m=model(target,role,material);
                out << '}';
                return m.scale(reference_k,c.kelvin);
            };
            c.barrel.housing=factor("barrel","housing",barrel->material);
            c.barrel.ring=factor("barrel","retainer",barrel->ring.material);
            c.barrel.detector=factor("image","detector_flange",barrel->detector_material);
            for (size_t i=0;i<barrel->spacers.size();++i)
                c.barrel.spacers.push_back(factor(ordered->lenses[i].name,"spacer",barrel->spacers[i].material));
        }
        if (cfg.has("assembly")) {
            auto segment=[&](const string& target,const string& role,const string& part,
                             const string& material,Vec v) {
                auto m=model(target,role,material);
                double scale=m.scale(reference_k,c.kelvin);
                if (!part.empty()) out << ",\"part\":" << quote(part);
                out << ",\"vector_mm\":[" << v[0] << ',' << v[1] << ',' << v[2] << ']';
                out << ",\"translation_mm\":[" << v[0]*(scale-1) << ',' << v[1]*(scale-1)
                    << ',' << v[2]*(scale-1) << "]}";
                return scale;
            };
            prepare_paths(cfg.get("assembly"),records,c,segment);
        }
        if (cfg.has("supports")) for (const auto& s:cfg.get("supports").list()) {
            s.keys({"of","material","vector_mm"});
            auto target=s.get("of").text();
            auto it=std::find_if(bench.elements.begin(),bench.elements.end(),[&](const Element& e){return e.name==target;});
            require(it!=bench.elements.end(),"unknown supported element "+target);
            auto m=model(target,"support",s.get("material").text());
            auto v=s.get("vector_mm").vec();
            for (auto& x:v) {
                x*=m.scale(reference_k,c.kelvin)-1;
                require(std::isfinite(x),"invalid support motion");
            }
            thermal::Motion motion{surfaces_of(*it),{},v};
            for (size_t j=0;j<bench.packed.body_names.size();++j)
                if (bench.packed.body_names[j]==target) motion.bodies.push_back(j);
            c.motions.push_back(std::move(motion));
            out << ",\"translation_mm\":[" << v[0] << ',' << v[1] << ',' << v[2] << "]}";
        }
        require(comma,"no thermal components");
        out << ']';
        if (!c.paths.empty()) report_paths(out,c);
        if (barrel) report_barrel(out,{},&c,0);
        out << '}';
        c.report=out.str();
        conditions.push_back(std::move(c));
    }
    // Unselected alternatives are still declared users of custom models.
    if (barrel && !barrel->thermal_plan.empty())
        for (const auto& row:root.get("optimize").get("thermal").get("variables").list())
            if (row.has("choices")) for (const auto& item:row.get("choices").list()) {
                auto m=thermal::material(item.text(),custom,false);
                for (const auto& c:conditions) m.scale(reference_k,c.kelvin);
                used.insert(item.text());
            }
    for (const auto& entry:custom.fields) require(used.count(entry.first),"unused material "+entry.first);
}

// Only materialize detailed geometry for requested reports. Use the same
// perturbation and clearance checks as the optical evaluation.
void Study::report_barrel(std::ostream& out,const Point& delta,const Condition* c,double focus) const {
    auto p=*ordered;
    std::vector<Glass> glass(p.lenses.size());
    std::ostringstream geometry;
    geometry.imbue(std::locale::classic());
    geometry << std::setprecision(17);
    try {
        perturb(p.lenses,glass,delta,c,focus,&geometry);
        p.check_clearance();
        out << R"(,"barrel":)" << geometry.str();
    } catch (const std::invalid_argument& e) {
        out << R"(,"assembly_error":)" << quote(e.what());
    }
}

std::vector<Study::Reading> Study::envelope(Workspace& work,const Point& delta,const Point& settings,
                                            const std::vector<Reading>* factory) const {
    if (conditions.empty()) return evaluate(work,delta,settings);
    // A shared image-plane command must be installable at the factory
    // even when optical acceptance is specified only at other temperatures.
    std::vector<Reading> adjusted;
    if (!factory && sequential() && !settings.empty()) {
        adjusted=evaluate(work,delta,settings);
        factory=&adjusted;
    }
    const auto total=requirements.size()*conditions.size();
    if (factory && factory->front().invalid)
        return std::vector<Reading>(total,factory->front());
    std::vector<Reading> all;
    all.reserve(total);
    for (const auto& c:conditions) {
        if (factory && c.kelvin==reference_k) {
            all.insert(all.end(),factory->begin(),factory->end());
        } else {
            auto values=evaluate(work,delta,settings,&c);
            all.insert(all.end(),values.begin(),values.end());
        }
    }
    return all;
}
} // namespace optomech::tolerance

namespace optomech::tolerance {
std::string Study::sweep() const {
    if (conditions.empty()) throw std::invalid_argument("thermal block required");
    Workspace work(bench);
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha
        << "{\"method\":\"thermal\",\"reference_k\":" << reference_k << ",\"thermal_cases\":[";
    for (size_t k=0;k<conditions.size();++k) {
        const auto& c=conditions[k];
        if (k) out << ',';
        out << c.report.substr(0,c.report.size()-1) << ",\"measurements\":[";
        auto readings=evaluate(work,{},{},&c);
        for (size_t i=0;i<requirements.size();++i) {
            if (i) out << ',';
            out << '{';
            if (unconstrained) {
                const auto& r=requirements[i];
                out << "\"at\":" << quote(r.detector) << ",\"measure\":" << quote(r.measure);
                if (sequential()) {
                    auto field=fields[r.channel/bench.sources.size()];
                    out << ",\"field_deg\":[" << field[0] << ',' << field[1] << "],\"wavelength_nm\":"
                        << bench.sources[r.channel%bench.sources.size()].wavelength_nm;
                }
            } else describe_requirement(out,requirements[i]);
            const bool undefined=requirements[i].measure=="centroid_displacement_mm" && !reference[i].throughput;
            out << ",\"value\":";
            if (undefined) out << "null";
            else {
                auto [value,met]=measurement(i,readings[i]);
                if (!readings[i].invalid && (readings[i].throughput>0 || requirements[i].lower)) out << value;
                else out << "null";
                if (!unconstrained) out << ",\"met\":" << met;
            }
            out << ",\"coverage\":" << readings[i].coverage << '}';
        }
        out << "],\"invalid_geometry\":" << readings.front().invalid << '}';
    }
    out << "]}";
    return out.str();
}
} // namespace optomech::tolerance
