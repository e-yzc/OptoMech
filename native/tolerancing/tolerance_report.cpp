#include "tolerancing/tolerance.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace optomech::tolerance {
namespace {
using std::string;

string html(const string& s) {
    string result;
    for (char c:s) {
        if (c=='&') result+="&amp;";
        else if (c=='<') result+="&lt;";
        else if (c=='>') result+="&gt;";
        else if (c=='"') result+="&quot;";
        else result+=c;
    }
    return result;
}

string cell(const string& s,bool numeric=false) {
    string result="\"";
    // Keep user-supplied labels literal in spreadsheet applications.
    auto pos=s.find_first_not_of(" \t\r\n");
    if (!numeric && pos!=string::npos && string("=+-@").find(s[pos])!=string::npos) result+="'";
    for (char c:s) {
        if (c=='"') result+='"';
        result+=c;
    }
    return result+"\"";
}

string number(double x) {
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s << std::setprecision(6) << x;
    return s.str();
}

string report_field(const Value& v,const string& name) {
    if (!v.has(name) || v.get(name).is_null()) return {};
    return v.get(name).scalar;
}

const char* page=R"HTML(<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OptoMech · Tolerancing</title><style>
:root{color-scheme:light dark;--paper:#f7f9fc;--ink:#152838;--muted:#52667b;--line:#d9e2eb;--accent:#08796f;--bad:#b44122}
@media(prefers-color-scheme:dark){:root{--paper:#121c27;--ink:#e0eaf3;--line:#304154;--muted:#a7bacc;--accent:#53d5bc;--bad:#ffa07a}}
body{background:var(--paper);color:var(--ink);font:14px/1.45 system-ui;margin:0 auto;padding:18px;max-width:980px}
header{color:var(--accent);font-weight:700;letter-spacing:.08em;font-size:11px}
header span{font-weight:500;color:var(--muted);letter-spacing:0}
@media screen and (max-height:700px){body{padding:10px;font-size:12px}section{padding:5px 0}h2{margin-top:10px}}

h2{font-size:15px;margin:20px 0 4px}
p{color:var(--muted);margin:5px 0}section{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr) minmax(0,1fr);gap:12px;border-top:1px solid var(--line);align-items:center;padding:8px 0;overflow-wrap:anywhere}
b{text-align:right;font-variant-numeric:tabular-nums}small{color:var(--muted);font-size:12px}
i{display:block;height:7px;background:var(--line);border-radius:4px;margin-top:5px}em{display:block;background:var(--accent);height:100%;border-radius:4px}
.fail b{color:var(--bad)}.fail em{background:var(--bad)}
@media(max-width:480px){body{padding:10px}section{grid-template-columns:1fr 1fr;gap:3px}small{grid-column:1/-1}}
@media print{body{background:white;color:black}section{break-inside:avoid}h2{break-after:avoid}*{print-color-adjust:exact}}
</style></head><body><header>OPTOMECH · )HTML";

// Both formats consume the same measurements. CSV retains unrounded values.
class Report {
    std::ostringstream out;
    bool csv;
    string group;
public:
    explicit Report(bool table):csv(table) {
        out.imbue(std::locale::classic());
        if (csv) out << "section,label,value,context,status\r\n";
        else out << page;
    }
    void section(const string& title) {
        group=title;
        if (!csv) out << "<h2>" << html(title) << "</h2>";
    }
    void row(const string& label,const string& value,const string& context="",const string& status="",
             double fraction=-1,const string& display="") {
        if (csv) {
            // Only canonical decimal strings may bypass formula hardening.
            bool numeric=!value.empty() && value.find_first_not_of("0123456789.eE+-")==string::npos
                         && value.find_first_of("0123456789")!=string::npos;
            out << cell(group) << ',' << cell(label) << ',' << cell(value,numeric) << ','
                << cell(context) << ',' << cell(status) << "\r\n";
            return;
        }
        out << (status=="fail" ? "<section class=\"fail\">" : "<section>") << "<span>" << html(label)
            << "</span><b>" << html(display.empty() ? (value.empty() ? "—" : value) : display);
        if (fraction>=0) out << "<i><em style=\"width:" << 100*std::min(1.,fraction) << "%\"></em></i>";
        out << "</b><small>" << html(context) << (status.empty() ? "" : " · "+html(status)) << "</small></section>";
    }
    void population(const string& label,const Value& p,const string& unit) {
        const auto& interval=p.get("wilson_95").list();
        double y=p.get("yield").number();
        string context=report_field(p,"passed")+" passed · 95% Wilson "+number(100*interval.at(0).number())+
                       "% – "+number(100*interval.at(1).number())+"%";
        row(label,report_field(p,"yield"),context,p.has("feasible") ? (report_field(p,"feasible")=="true" ? "pass" : "fail") : "",
            y,number(100*y)+"%");
        for (auto key:{"cost","cost_per_good","target_met","budget_met","invalid_geometry","first_failure","recovered","lost_after_setting"})
            if (p.has(key)) row(key,report_field(p,key),p.has("cost") && string(key).find("cost")==0 ? unit : label);
    }
    void barrel(const string& label,const Value& b) {
        auto mm=[](const Value& v,const string& key){return number(v.get(key).number())+" mm";};
        row(label+" · axial clearance",mm(b,"axial_clearance_mm"),"Stack to retainer");
        row(label+" · detector flange",mm(b,"flange_mm"),"Sensor at "+mm(b,"image_mm")+" from shoulder");
        row(label+" · retainer",mm(b,"retainer_radial_clearance_mm"),"Radial clearance");
        for (const auto& lens:b.get("lenses").list()) {
            auto name=label+" · "+report_field(lens,"of");
            row(name,mm(lens,"radial_clearance_mm"),"Radial clearance · vertex "+mm(lens,"vertex_mm"));
            if (lens.has("spacer_length_mm"))
                row(name+" spacer",mm(lens,"spacer_length_mm"),"Length · radial clearance "+mm(lens,"spacer_radial_clearance_mm"));
        }
    }
    void measurements(const Value& data) {
        const auto& req=data.get("requirements").list();
        auto metric=[](const Value& r) {
            string name=report_field(r,"at")+" · "+report_field(r,"measure");
            if (r.has("case")) name=report_field(r,"case")+" · "+name;
            if (r.has("field_deg")) {
                const auto& f=r.get("field_deg").list();
                name+=" · "+report_field(r,"wavelength_nm")+" nm ("+f.at(0).scalar+", "+f.at(1).scalar+")°";
            }
            return name;
        };
        if (data.has("yield")) {
            section("Assembly yield");
            population("As built",data,"");
            if (data.has("aligned")) population("After adjustment",data.get("aligned"),"");
        }
        if (data.has("barrel")) {
            section("Nominal barrel");
            barrel("Reference",data.get("barrel"));
        }
        if (data.has("thermal_cases")) {
            section("Operating conditions");
            row("Compensation",report_field(data,"compensation"),report_field(data,"reference_k")+" K reference");
            for (const auto& c:data.get("thermal_cases").list()) {
                string label=report_field(c,"name")+" · "+report_field(c,"temperature_k")+" K";
                if (c.has("yield")) population(label,c,"");
                if (c.has("aligned") && c.has("yield")) population(label+" adjusted",c.get("aligned"),"");
                for (const auto& m:c.get("models").list())
                    row(label+" · "+report_field(m,"of"),report_field(m,"material"),
                        report_field(m,"role")+(m.has("part") ? " · "+report_field(m,"part") : "")+
                        " · "+report_field(m,"expansion")+" · "+report_field(m,"source")+
                        (m.has("index_model") ? " · "+report_field(m,"index_model") : "")+
                        (m.has("dispersion") ? " · dispersion "+report_field(m,"dispersion") : ""));
                if (c.has("barrel")) barrel(label,c.get("barrel"));
                if (c.has("assembly_error"))
                    row(label,"Invalid nominal geometry",report_field(c,"assembly_error"));
                if (c.has("assembly_paths")) for (const auto& path:c.get("assembly_paths").list()) {
                    auto v=path.get("translation_mm").vec();
                    string from=path.has("from") ? " from "+report_field(path,"from") : " from table";
                    row(label+" · "+report_field(path,"of"),
                        number(v[0]*1000)+", "+number(v[1]*1000)+", "+number(v[2]*1000)+" µm",
                        report_field(path,"seat")+from+" · nominal XYZ displacement");
                }
            }
        }
        section("Requirement failures");
        double n=data.get("samples").number(true);
        for (const auto& r:req) {
            string bound=(r.has("max") ? "≤ "+report_field(r,"max") : "≥ "+report_field(r,"min"))+
                         " · coverage ≥ "+report_field(r,"min_coverage");
            for (auto key:{"failures","aligned_failures"}) if (r.has(key)) {
                auto count=r.get(key).number();
                row(metric(r),report_field(r,key),(string(key)=="failures" ? "As built " : "Adjusted ")+bound,
                    count ? "fail" : "pass",count/n,report_field(r,key)+" / "+report_field(data,"samples"));
            }
        }
        if (data.has("aligned")) {
            section("Adjuster travel");
            for (const auto& c:data.get("aligned").get("compensators").list())
                row(report_field(c,"of")+" · "+report_field(c,"vary"),report_field(c,"max_abs_travel"),
                    "Peak absolute · "+report_field(c,"at_limit")+" at limit");
        }
        const auto& errors=data.get("errors").list();
        auto show=[&](const Value& result,const string& label) {
            const auto& values=result.get("measurements").list();
            for (size_t i=0;i<req.size();++i) {
                const auto& r=req[i];
                const auto& v=values.at(i);
                double limit=r.num("max",1);
                double ratio=limit>0 && !v.get("value").is_null() ? v.get("value").number()/limit : -1;
                row(label,report_field(v,"value"),metric(r)+" · coverage "+report_field(v,"coverage"),
                    report_field(v,"met")=="true" ? "pass" : "fail",ratio);
            }
        };
        section("Error scales");
        for (const auto& e:errors) {
            const string scale=e.has("sigma") ? "sigma" : "half_width";
            row(report_field(e,"name"),report_field(e,scale),scale+" · "+report_field(e,"unit")+
                (e.has("bias") ? " · bias "+report_field(e,"bias") : ""));
        }
        section("Nominal");
        show(data.get("nominal"),"Reference");
        bool sweep=report_field(data,"method")=="sensitivity";
        if (sweep) section("Sensitivity · bars show fraction of upper limit or full transmission");
        for (const auto& t:data.get("trials").list()) {
            const auto& offsets=t.get("offsets").list();
            string label="Trial "+report_field(t,"index");
            if (sweep) {
                size_t k=std::stoul(report_field(t,"index"))/2;
                label=report_field(errors.at(k),"name")+" · "+number(offsets.at(k).number())+" "+report_field(errors.at(k),"unit");
            } else {
                section(label);
                for (size_t k=0;k<errors.size();++k)
                    row(report_field(errors[k],"name"),offsets.at(k).scalar,report_field(errors[k],"unit"));
            }
            show(t.get("result"),label);
            if (t.has("alignment")) {
                const auto& a=t.get("alignment");
                show(a.get("result"),label+" · adjusted");
                const auto& controls=data.get("aligned").get("compensators").list();
                size_t k=0;
                for (const auto& setting:a.get("settings").list()) {
                    const auto& c=controls.at(k++);
                    row(report_field(c,"of")+" · "+report_field(c,"vary"),report_field(setting,"actual"),
                        label+" · command "+report_field(setting,"command")+" · "+report_field(a,"search_status"));
                }
            }
        }
    }
    void plot(const Value& data,const string& unit) {
        const auto& points=data.get("training_frontier").list();
        if (csv || points.size()<2) return;
        const double lo=points.front().get("cost").number(), hi=points.back().get("cost").number();
        if (!(hi>lo)) return;
        auto x=[&](double cost) { return 58+500*((cost-lo)/(hi-lo)); };
        auto y=[](double p) { return 190-170*p; };
        out << "<svg viewBox=\"0 0 616 244\" role=\"img\" aria-label=\"Training yield versus build cost\" "
               "style=\"width:100%;font:13px system-ui;fill:currentColor\">";
        for (int tick=0;tick<=4;++tick) {
            double h=y(.25*tick);
            out << "<path d=\"M58 " << h << "h500\" stroke=\"var(--line)\"/>"
                << "<text x=\"48\" y=\"" << h+4 << "\" text-anchor=\"end\">" << 25*tick << "%</text>";
        }
        out << "<text x=\"58\" y=\"211\">" << number(lo) << "</text>"
            << "<text x=\"558\" y=\"211\" text-anchor=\"end\">" << number(hi) << "</text>"
            << "<text x=\"308\" y=\"232\" text-anchor=\"middle\">Build cost · " << html(unit) << "</text>";
        if (data.has("cost_budget")) {
            auto budget=data.get("cost_budget").number();
            if (budget>=lo && budget<=hi)
                out << "<path d=\"M" << x(budget) << " 20v170\" stroke=\"var(--bad)\" stroke-dasharray=\"4 4\"/>"
                    << "<text x=\"" << x(budget) << "\" y=\"14\" text-anchor=\"middle\">Budget</text>";
        }
        // A step represents the best observed yield attainable for each
        // spending limit. There are no interpolated grades between quotes.
        out << "<path fill=\"none\" stroke=\"var(--accent)\" stroke-width=\"2.5\" d=\"";
        for (const auto& p:points) {
            double cost=p.get("cost").number(), rate=p.get("yield").number();
            if (cost==lo) out << 'M' << x(cost) << ' ' << y(rate);
            else out << 'H' << x(cost) << 'V' << y(rate);
        }
        out << "\"/>";
        const auto& selected=data.get("selected").get("training");
        for (const auto& p:points) {
            double cost=p.get("cost").number(), rate=p.get("yield").number();
            bool chosen=cost==selected.get("cost").number() && rate==selected.get("yield").number();
            out << "<circle cx=\"" << x(cost) << "\" cy=\"" << y(rate) << "\" r=\"" << (chosen ? 6 : 4)
                << "\" fill=\"var(--accent)\" stroke=\"" << (chosen ? "currentColor" : "var(--paper)")
                << "\"><title>" << (chosen ? "Selected · " : "") << number(cost) << " " << html(unit)
                << " · " << number(rate*100) << "%</title></circle>";
        }
        out << "</svg>";
    }
    void search(const Value& data) {
        string unit=report_field(data,"cost_unit");
        group="Overview";
        if (data.has("selected")) {
            for (auto key:{"baseline","selected"}) {
                const auto& p=data.get(key).get("validation");
                double y=p.get("yield").number();
                string label=string(key)=="baseline" ? "Baseline yield" : "Selected yield";
                string note="Validation";
                if (p.has("cost")) note+=" · "+number(p.get("cost").number())+" "+unit;
                row(label,report_field(p,"yield"),note,p.has("feasible") ? (report_field(p,"feasible")=="true" ? "pass" : "fail") : "",
                    y,number(y*100)+"%");
            }
        } else {
            row("Worst assembly",report_field(data,"passed"),"Within search bounds",report_field(data,"passed")=="true" ? "pass" : "fail");
        }
        section("Search · no global guarantee");
        for (auto key:{"status","evaluations","max_evaluations","compensated","normal_sigma","objective",
                       "target_yield","criterion","cost_budget","fixed_cost","invalid_geometry"})
            if (data.has(key)) row(key,report_field(data,key),string(key)=="cost_budget" || string(key)=="fixed_cost" ? unit : "");
        if (data.has("offsets")) {
            section("Worst assembly found");
            for (const auto& [name,x]:data.get("offsets").fields) row(name,x.scalar,"Offset");
            size_t i=0;
            for (const auto& v:data.get("measurements").list()) {
                string label=report_field(v,"at")+" · "+report_field(v,"measure")+" · channel "+report_field(v,"channel");
                if (v.has("field_deg")) {
                    const auto& xy=v.get("field_deg").list();
                    label+=" · "+report_field(v,"wavelength_nm")+" nm ("+xy.at(0).scalar+", "+xy.at(1).scalar+")°";
                }
                string context=i++==data.get("limiting_requirement").number() ? "Limiting · " : "";
                if (v.has("max")) context+="≤ "+report_field(v,"max")+" · ";
                if (v.has("min")) context+="≥ "+report_field(v,"min")+" · ";
                context+="coverage "+report_field(v,"coverage");
                if (v.has("min_coverage")) context+=" ≥ "+report_field(v,"min_coverage");
                row(label,report_field(v,"value"),context,report_field(v,"met")=="true" ? "pass" : "fail");
            }
            if (data.has("alignment")) {
                const auto& a=data.get("alignment");
                section("Adjustment · "+report_field(a,"search_status"));
                for (const auto& c:a.get("settings").list())
                    row(report_field(c,"of")+" · "+report_field(c,"vary"),report_field(c,"actual"),"Actual · command "+report_field(c,"command"));
            }
            return;
        }
        for (auto key:{"baseline","selected"}) {
            const auto& choice=data.get(key);
            section(string(key)=="baseline" ? "Baseline" : "Selected");
            for (auto group_name:{"scales","biases","variable_costs"}) if (choice.has(group_name))
                for (const auto& [name,x]:choice.get(group_name).fields)
                    row(name,x.scalar,string(group_name)=="variable_costs" ? "Cost · "+unit : group_name);
            for (auto phase:{"training","validation"}) {
                const auto& p=choice.get(phase);
                population(phase,p,unit);
                row("Samples",report_field(p,"samples"),string(phase)+" · first "+report_field(p,"first"));
                row("Mean loss",report_field(p,"mean_loss"),phase);
                row("Peak loss",report_field(p,"peak_loss"),phase);
            }
        }
        if (data.has("training_frontier")) {
            section("Cost and yield · training grades");
            plot(data,unit);
            for (const auto& point:data.get("training_frontier").list()) {
                string names;
                for (const auto& [name,x]:point.get("scales").fields)
                    names+=(names.empty() ? "" : " · ")+name+" "+number(x.number());
                double y=point.get("yield").number();
                row(report_field(point,"cost")+" "+unit,report_field(point,"yield"),names,"",y,number(100*y)+"%");
            }
        }
    }
    string render(const Value& data) {
        auto name=report_field(data,"method");
        std::replace(name.begin(),name.end(),'_',' ');
        if (!csv) out << html(name) << " <span> · Seed " << html(report_field(data,"seed"))
                      << " · " << html(report_field(data,"rays_per_trial"))
                      << (report_field(data,"rays_per_trial")=="1" ? " ray" : " rays") << " per trial</span></header>";
        if (data.has("requirements")) measurements(data);
        else search(data);
        section("Study");
        for (auto key:{"method","kind","seed","rays_per_trial","first","samples","invalid_geometry","factory_invalid_geometry"})
            if (data.has(key)) row(key,report_field(data,key));
        if (!csv) out << "</body></html>\n";
        return out.str();
    }
};
}

std::string render_report(const std::string& json,const std::string& format) {
    if (format!="html" && format!="csv") throw std::invalid_argument("choose an .html or .csv tolerance report");
    return Report(format=="csv").render(parse_yaml(json));
}
}
