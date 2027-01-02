#include "tolerancing/tolerance.h"
#include "tracing/geometric.h"
#include "core/parallel.h"
#include "tolerancing/tolerance_check.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <iomanip>
#include <sstream>

namespace optomech::tolerance {
using std::size_t;
using std::string;
using validation::check;

// Search and standalone Monte Carlo share draw IDs, factory checks, alignment
// commands and repeatability. Keep only one bounded batch of trials in memory.
std::vector<Study::Trial> Study::simulate(size_t n,std::uint64_t seed,size_t first,size_t workers,
                                          bool compensate,bool sensitivity) const {
    std::vector<Trial> trials(n);
    std::vector<std::exception_ptr> exceptions(trials.size());
    om::parallel_for(trials.size(),workers,[&](size_t begin,size_t end) {
        try {
            Workspace work(bench);
            for (size_t j=begin; j<end; ++j) {
                auto& t = trials[j];
                const auto id = first+j;
                if (sensitivity) {
                    for (const auto& e : errors) t.delta.push_back(e.bias);
                    t.delta[id/2] += (id%2 ? 1 : -1)*errors[id/2].scale;
                } else {
                    t.delta=draw(seed,id);
                    for (size_t k=0;k<errors.size();++k)
                        t.delta[k]=errors[k].bias+errors[k].scale*t.delta[k];
                }
                // Assembly precedes cooling. An impossible installation
                // cannot be repaired by scoring only the operating cases.
                std::vector<Reading> factory;
                if (!conditions.empty() && (sequential() || !parts.empty() || (compensate && !shared_alignment))) {
                    factory=evaluate(work,t.delta);
                    t.factory_invalid=factory.front().invalid;
                }
                t.readings=envelope(work,t.delta,{},factory.empty() ? nullptr : &factory);
                if (!compensate) continue;
                if (t.factory_invalid) {
                    t.alignment={Point(controls.size()),Point(controls.size()),t.readings,"invalid_geometry"};
                } else if (conditions.empty() || shared_alignment) {
                    t.alignment=align(work,t.delta,t.readings,seed,id);
                } else {
                    auto& a=t.alignment;
                    a=align(work,t.delta,factory,seed,id);
                    a.readings=envelope(work,t.delta,a.actual,&a.readings);
                }
            }
        } catch (...) {
            exceptions[begin] = std::current_exception();
        }
    });
    for (auto& error : exceptions) if (error) std::rethrow_exception(error);
    return trials;
}

Study::Yield Study::manufacturing_yield(size_t n,std::uint64_t seed,size_t first,size_t workers,bool compensate) const {
    check(!compensate || !controls.empty(),"compensation requires declared compensators");
    Yield result{};
    result.samples=n;
    const size_t total=conditions.size()*requirements.size();
    const size_t batch=std::min<size_t>(512,262144/total);
    workers=std::min(workers,std::max<size_t>(1,2000000/rays));
    for (size_t offset=0;offset<n;offset+=batch) {
        for (const auto& trial:simulate(std::min(n-offset,batch),seed,first+offset,workers,compensate,false)) {
            const auto& readings=compensate ? trial.alignment.readings : trial.readings;
            bool passed=true,invalid=false;
            for (size_t i=0;i<readings.size();++i) {
                invalid|=readings[i].invalid;
                passed&=measurement(i,readings[i]).second;
            }
            result.invalid+=invalid;
            result.passed+=passed;
        }
    }
    return result;
}

std::string Study::run(size_t samples, std::uint64_t seed, size_t first, bool details, size_t workers, bool compensate) const {
    check(!compensate || !controls.empty(), "compensation requires declared compensators");
    const bool sensitivity = samples==0;
    check(first<=0xffffffffULL && samples<=10000000, "invalid trial range");
    const size_t count = sensitivity ? 2*errors.size() : samples;
    check(!sensitivity || first==0, "sensitivity starts at zero");
    check(first+count-1 <= 0xffffffffULL, "trial index exceeds replay range");
    // Limit simultaneous launch storage on large benches. The transport
    // kernel also allocates space for active branches and detector arrivals.
    workers = std::min(workers, std::max<size_t>(1, 2000000 / std::max<size_t>(1,sequential() ? rays : launches)));
    const size_t cases=std::max<size_t>(1,conditions.size()), width=requirements.size();
    const size_t total=cases*width;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha;
    out << "{\"method\":\"" << (sensitivity ? "sensitivity" : "monte_carlo")
        << "\",\"seed\":" << seed << ",\"first\":" << first << ",\"samples\":" << count
        << ",\"rays_per_trial\":" << launches*cases;
    if (sequential()) out << ",\"kind\":\"" << (system ? "sequential-surfaces" : "sequential")
                          << "\",\"rays_per_wavelength\":" << rays;
    out << ",\"errors\":[";
    for (size_t i=0; i<errors.size(); ++i) {
        const auto& e = errors[i];
        if (i) out << ',';
        out << "{\"name\":" << quote(e.name) << ",\"of\":" << quote(e.target) << ",\"vary\":" << quote(e.axis)
            << ",\"unit\":\"" << (e.axis=="a2" || e.term ? "coefficient" : e.axis=="conic" ? "conic" : e.axis=="index" ? "index" : e.rotation ? "deg" : "mm") << "\",\""
            << (e.normal ? "sigma" : "half_width") << "\":" << e.scale;
        if (e.bias) out << ",\"bias\":" << e.bias;
        out << '}';
    }
    std::vector<size_t> failures(total), aligned_failures(total);
    std::vector<size_t> successes(cases), adjusted(cases);
    auto case_counts=[&](const std::vector<Reading>& readings,std::vector<size_t>& counts) {
        for (size_t k=0;k<conditions.size();++k) {
            bool ok=true;
            for (size_t i=0;i<width;++i) ok &= measurement(i,readings[k*width+i]).second;
            counts[k]+=ok;
        }
    };
    std::optional<size_t> first_failure, first_unrecovered;
    auto score = [&](const std::vector<Reading>& readings, bool write, std::vector<size_t>* misses) {
        bool passed = true;
        if (write) out << "{\"measurements\":[";
        for (size_t i=0; i<total; ++i) {
            const auto& r = requirements[i%width];
            const auto& v = readings[i];
            auto [value,met]=measurement(i,v);
            if (misses && !met) ++(*misses)[i];
            passed &= met;
            if (write) {
                if (i) out << ',';
                out << "{\"value\":";
                if (!v.invalid && (v.throughput>0 || r.lower)) out << value;
                else out << "null";
                out << ",\"coverage\":" << v.coverage << ",\"met\":" << met << '}';
            }
        }
        if (write) {
            out << "],\"passed\":" << passed;
            if (std::any_of(readings.begin(),readings.end(),[](auto& v){return v.invalid;})) out << ",\"invalid_geometry\":true";
            out << '}';
        }
        return passed;
    };
    out << "],\"nominal\":";
    if (conditions.empty()) score(reference,true,nullptr);
    else {
        Workspace work(bench);
        score(envelope(work,{}),true,nullptr);
        out << ",\"reference_k\":" << reference_k << ",\"compensation\":"
            << quote(compensate ? (shared_alignment ? "shared" : "reference_only") : "none");
    }
    if (ordered && ordered->barrel) out << R"(,"barrel":)" << ordered->barrel->report(ordered->lenses);
    out << ",\"trials\":[";
    size_t factory_invalid=0, recovered=0, invalid=0, passed=0, aligned=0, evaluations=0, lost_after_setting=0;
    std::map<std::string,size_t> statuses;
    Point peak(controls.size()), travel(controls.size());
    std::vector<size_t> limits(controls.size());
    // Bound temporary storage independently of population size. Join before
    // reducing in trial order so worker scheduling never affects the report.
    const size_t batch = std::min<size_t>(512,262144/total);
    for (size_t offset=0; offset<count; offset+=batch) {
        auto trials=simulate(std::min(batch,count-offset),seed,first+offset,workers,compensate,sensitivity);
        for (size_t j=0; j<trials.size(); ++j) {
            const auto& t = trials[j];
            const bool write = sensitivity || details;
            if (write) {
                if (offset+j) out << ',';
                out << "{\"index\":" << first+offset+j << ",\"offsets\":[";
                for (size_t i=0; i<t.delta.size(); ++i) {
                    if (i) out << ',';
                    out << t.delta[i];
                }
                out << "],\"result\":";
            }
            factory_invalid+=t.factory_invalid;
            invalid+=std::any_of(t.readings.begin(),t.readings.end(),[](auto& v){return v.invalid;});
            case_counts(t.readings,successes);
            const bool as_built=score(t.readings,write,&failures);
            if (as_built) ++passed;
            else if (!first_failure) first_failure = first+offset+j;
            auto geometry=[&](double focus) {
                if (!write || !ordered || !ordered->barrel) return;
                report_barrel(out,t.delta,nullptr,focus);
                if (conditions.empty()) return;
                out << R"(,"barrel_cases":[)";
                bool comma=false;
                for (const auto& c:conditions) {
                    if (comma) out << ',';
                    out << R"({"name":)" << quote(c.name);
                    report_barrel(out,t.delta,&c,focus);
                    out << '}';
                    comma=true;
                }
                out << ']';
            };
            geometry(0);
            if (compensate) {
                const auto& a=t.alignment;
                evaluations+=a.evaluations;
                lost_after_setting+=a.lost_after_setting;
                ++statuses[a.status];
                if (write) out << ",\"alignment\":{\"search_status\":" << quote(a.status)
                               << ",\"evaluations\":" << a.evaluations << ",\"settings\":[";
                for (size_t k=0;k<controls.size();++k) {
                    const auto& c=controls[k];
                    const double x=a.actual[k];
                    const bool limit=(x!=0 && (x==c.lo || x==c.hi));
                    peak[k]=std::max(peak[k],std::abs(x));
                    travel[k]+=std::abs(x);
                    limits[k]+=limit;
                    if (write) {
                        if (k) out << ',';
                        out << "{\"command\":" << a.commanded[k] << ",\"actual\":" << x
                            << ",\"at_limit\":" << limit << ",\"remaining\":[" << x-c.lo << ',' << c.hi-x << "]}";
                    }
                }
                if (write) out << "],\"result\":";
                case_counts(a.readings,adjusted);
                if (score(a.readings,write,&aligned_failures)) {
                    ++aligned;
                    recovered+=!as_built;
                }
                else {
                    if (!first_unrecovered) first_unrecovered=first+offset+j;
                }
                geometry(a.actual.empty() ? 0 : a.actual.front());
                if (write) out << '}';
            }
            if (write) out << '}';
        }
    }
    out << "],\"requirements\":[";
    for (size_t i=0; i<total; ++i) {
        const auto& r = requirements[i%width];
        if (i) out << ',';
        out << '{';
        describe_requirement(out,r);
        if (!conditions.empty()) out << ",\"case\":" << quote(conditions[i/width].name);
        out << ",\"failures\":" << failures[i];
        if (compensate) out << ",\"aligned_failures\":" << aligned_failures[i];
        out << '}';
    }
    out << "],\"passed\":" << passed;
    if (sequential() || !parts.empty()) out << ",\"invalid_geometry\":" << invalid;
    if (!conditions.empty()) out << ",\"factory_invalid_geometry\":" << factory_invalid;
    auto yield_report=[&](size_t successes,std::optional<size_t> failure) {
        if (sensitivity) return;
        out << ",\"first_failure\":" << (failure ? std::to_string(*failure) : "null");
        const auto [lo,hi]=wilson(successes,count);
        out << ",\"yield\":" << double(successes)/count << ",\"wilson_95\":[" << lo << ',' << hi << ']';
    };
    yield_report(passed,first_failure);
    if (!conditions.empty()) {
        out << ",\"thermal_cases\":[";
        for (size_t k=0;k<cases;++k) {
            if (k) out << ',';
            auto& report=conditions[k].report;
            out << report.substr(0,report.size()-1) << ",\"passed\":" << successes[k];
            auto rates=[&](size_t n) {
                if (sensitivity) return;
                auto [lo,hi]=wilson(n,count);
                out << ",\"yield\":" << double(n)/count << ",\"wilson_95\":[" << lo << ',' << hi << ']';
            };
            rates(successes[k]);
            if (compensate) {
                out << ",\"aligned\":{\"passed\":" << adjusted[k];
                rates(adjusted[k]);
                out << '}';
            }
            out << '}';
        }
        out << ']';
    }
    if (compensate) {
        out << ",\"aligned\":{\"passed\":" << aligned << ",\"recovered\":" << recovered
            << ",\"lost_after_setting\":" << lost_after_setting
            << ",\"evaluations\":" << evaluations << ",\"max_evaluations\":" << max_evaluations;
        yield_report(aligned,first_unrecovered);
        out << ",\"search_statuses\":{";
        bool comma=false;
        for (const auto& [key,n] : statuses) {
            if (comma) out << ',';
            out << quote(key) << ':' << n;
            comma=true;
        }
        out << "},\"compensators\":[";
        for (size_t k=0;k<controls.size();++k) {
            const auto& c=controls[k];
            if (k) out << ',';
            out << "{\"of\":" << quote(c.target) << ",\"vary\":" << quote(c.axis)
                << ",\"installed_limits\":[" << c.physical_lo << ',' << c.physical_hi
                << "],\"bounds\":[" << c.lo << ',' << c.hi << "],\"resolution\":" << c.resolution
                << ",\"repeatability_sigma\":" << c.sigma << ",\"max_abs_travel\":" << peak[k]
                << ",\"mean_abs_travel\":" << travel[k]/count << ",\"at_limit\":" << limits[k] << '}';
        }
        out << "]}";
    }
    out << '}';
    return out.str();
}
} // namespace optomech::tolerance
