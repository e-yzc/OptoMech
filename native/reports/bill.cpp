#include "reports/bill.h"
#include "tracing/geometric.h"
#include "scene/records.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace optomech {
namespace {
using std::string;
using Names=std::vector<string>;

// Round the original binary value directly to decimal cents. Multiplying
// by 100 before rounding would change ties at sub-cent prices.
double cents(double value) {
    if (!std::isfinite(value)) throw std::invalid_argument("nonfinite parts cost");
    if (!value) return 0.;
    std::stringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::fixed << std::setprecision(2) << value;
    if (!(stream >> value)) throw std::invalid_argument("invalid parts cost");
    return value;
}

string strings(const Names& names) {
    string result="[";
    for (const auto& name : names) {
        if (result.size()>1) result+=',';
        result+=quote(name);
    }
    return result+"]";
}
}

void Bill::add(const string& part, const string& kind, std::size_t quantity, std::optional<double> price,
               bool orderable, const string& fibre_users) {
    static constexpr std::string_view order[]={"breadboard","lens","objective","prism","mirror","beamsplitter","filter",
        "grating","phase_plate","polarizer","waveplate","faraday_rotator","aom","detector","fiber","block",
        "mount","cell_adapter","objective_adapter","fiber_mount","fiber_cable","adapter","post","post_holder","base"};
    const auto rank=std::find(std::begin(order),std::end(order),kind);
    if (rank==std::end(order)) throw std::invalid_argument("unknown parts kind "+kind);
    Line line{lines.size(),std::size_t(rank-order),part,{}, {},orderable};
    count+=quantity;
    if (price) line.cost=cents(*price*quantity);
    if (kind=="fiber") {
        line.note=string("Fibre is sold by length and the scene gives none: quantity is 1 m per endpoint that uses it")
                  +(price ? ", price_usd is per metre" : ", no list price")+". Order the length the setup needs.";
        assumptions.push_back(part+": 1 m of fibre for each of "+fibre_users+", "+std::to_string(quantity)
                              +" m in all; "+(price ? "priced_subtotal_usd prices that length and " : "")
                              +"total_parts counts each metre as one");
    }
    lines.push_back(std::move(line));
}

void Bill::finish(bool all_listed) {
    std::sort(lines.begin(),lines.end(),[](const Line& a,const Line& b){
        return a.rank==b.rank ? a.part<b.part : a.rank<b.rank;
    });
    double sum=0, correction=0;
    for (const auto& line : lines) {
        if (!line.orderable) not_orderable.push_back(line.part);
        if (!line.cost) unpriced.push_back(line.part);
        else {
            // Match the compensated sum of Python 3.12+.
            const double x=*line.cost, next=sum+x;
            correction+=std::abs(sum)>=std::abs(x) ? (sum-next)+x : (x-next)+sum;
            sum=next;
        }
    }
    subtotal=cents(sum+correction);
    if (all_listed && unpriced.empty()) total=subtotal;
}

string bill_json(const Scene& scene, Records& records) {
    struct Usage {
        const Value& part;
        Names users;
        std::optional<double> price;
    };
    std::map<string,std::size_t> ids;
    std::vector<Usage> uses;
    Names missing;
    auto use=[&](const string& part,const string& name){
        const auto& record=records.part(part);
        auto [it,inserted]=ids.emplace(record.str("part_number"),uses.size());
        if (inserted) uses.push_back({record,{},{}});
        uses[it->second].users.push_back(name);
    };
    const auto bench = scene.bench_elements();
    for (const auto* item : bench) {
        const auto& e = *item;
        if (e.type=="monitor") continue;
        if (e.part.empty()) missing.push_back(e.name);
        else use(e.part,e.name);
        for (const auto& [role,pn] : e.mount.fields) use(pn.text(),e.name);
        if (!e.cable.empty()) use(e.cable,e.name);
        else if (!e.fiber.empty()) use(e.fiber,e.name);
    }
    for (const auto& src : scene.sources)
        if (!src.body.is_null()) missing.push_back(src.name+" (generic laser box)");
    std::map<std::size_t,string> cages;
    for (const auto& [name,cage] : scene.cages.fields) {
        auto n=(cage.is_map() ? cage.get("members") : cage).list().size();
        cages[cage.index]=name+" (custom cage: 1 base, 4 rods, "+std::to_string(2*n)+" clamps)";
    }
    for (const auto& [index,name] : cages) missing.push_back(name);
    for (const auto* item : bench) {
        const auto& e = *item;
        if (!e.mount.is_null() && !e.mount.has("optic_mount") && !e.part.empty()
            && !records.part(e.part).get("mechanical").has("axis_height"))
            missing.push_back(e.name+" (placeholder holder for "+e.part+": no part number, no price; choose a holder)");
    }
    if (!scene.table.is_null()) use(scene.table.str("part"),"table");

    Bill bill;
    for (auto& row : uses) {
        const auto& p=row.part;
        if (p.has("commercial")) {
            const auto& sale=p.get("commercial");
            if (sale.has("price_usd") && !sale.get("price_usd").is_null()) row.price=sale.num("price_usd",0);
        }
        const auto& source=p.get("source");
        string users;
        if (p.str("kind")=="fiber") for (const auto& name : row.users) {
            if (name.find_first_of("'\\\n\r\t")!=string::npos)
                throw std::invalid_argument("escaped fibre names require the complete driver");
            users+=(users.empty() ? "'" : ", '")+name+"'";
        }
        bill.add(p.str("part_number"),p.str("kind"),row.users.size(),row.price,
                 !source.has("synthetic") || !source.get("synthetic").boolean(),users);
    }
    bill.finish(missing.empty());
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha << R"({"items":[)";
    auto amount=[&](std::optional<double> x){if (x) out << *x; else out << "null";};
    for (const auto& line : bill.lines) {
        if (&line!=&bill.lines.front()) out << ',';
        const auto& row=uses[line.index];
        out << R"({"part_number":)" << quote(line.part) << R"(,"quantity":)" << row.users.size()
            << R"(,"used_by":)" << strings(row.users) << R"(,"orderable":)" << line.orderable;
        for (auto field : {"vendor","kind","description"}) out << ',' << quote(field) << ':' << quote(row.part.str(field));
        out << R"(,"price_usd":)";
        amount(row.price);
        out << R"(,"cost_usd":)";
        amount(line.cost);
        if (line.note.empty()) out << R"(,"unit":"piece")";
        else out << R"(,"unit":"m","note":)" << quote(line.note);
        out << '}';
    }
    out << R"(],"total_parts":)" << bill.count << R"(,"not_in_catalog":)" << strings(missing)
        << R"(,"not_orderable":)" << strings(bill.not_orderable) << R"(,"priced_subtotal_usd":)" << bill.subtotal
        << R"(,"total_cost_usd":)";
    amount(bill.total);
    out << R"(,"unpriced":)" << strings(bill.unpriced) << R"(,"assumptions":)" << strings(bill.assumptions) << '}';
    return out.str();
}
}
