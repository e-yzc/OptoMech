#include "tolerancing/tolerance.h"
#include "tracing/geometric.h"
#include "core/parallel.h"
#include "bindings/poll.h"
#include <cmath>
#include <exception>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>

namespace optomech::tolerance {
namespace {
using std::size_t;
using std::string;
constexpr double pi=3.14159265358979323846;

void require(bool ok, const string& message) {
    if (!ok) throw std::invalid_argument("tolerancing: "+message);
}

size_t count(const Value& v, const string& key, size_t fallback) {
    double n=v.num(key,fallback);
    require(n>=1 && n<=100000 && std::floor(n)==n,"invalid "+key);
    return size_t(n);
}
}

void Study::configure_search(const Value& spec) {
    auto index=[&](const Value& v) {
        auto name=v.text();
        for (size_t i=0;i<errors.size();++i) if (errors[i].name==name) return i;
        throw std::invalid_argument("tolerancing: unknown error "+name);
    };
    if (spec.has("correlations")) for (const auto& group : spec.get("correlations").list()) {
        group.keys({"errors","matrix"});
        Block b;
        for (const auto& v : group.get("errors").list()) {
            auto i=index(v);
            require(!errors[i].correlated,"repeated correlated error "+errors[i].name);
            errors[i].correlated=true;
            b.rows.push_back(i);
        }
        const size_t n=b.rows.size();
        const auto& matrix=group.get("matrix").list();
        require(n>=2 && matrix.size()==n,"invalid correlation matrix size");
        // Semidefinite Cholesky allows perfectly shared errors. A zero
        // pivot requires a zero residual in the rest of that column.
        b.factor.assign(n,Point(n));
        for (size_t i=0;i<n;++i) {
            const auto& row=matrix[i].list();
            require(row.size()==n,"expected square correlation matrix");
            for (size_t j=0;j<=i;++j) {
                double d=row[j].number();
                require(std::abs(d)<=1 && (i==j ? d==1 : d==matrix[j].list()[i].number()),
                        "expected symmetric correlation matrix with unit diagonal");
                auto& f=b.factor;
                for (size_t k=0;k<j;++k) d-=f[i][k]*f[j][k];
                if (i==j) {
                    require(d>=-1e-12,"correlation matrix must be positive semidefinite");
                    f[i][j]=d<=1e-14 ? 0 : std::sqrt(d);
                } else if (f[j][j]) f[i][j]=d/f[j][j];
                else require(std::abs(d)<=1e-12,"correlation matrix must be positive semidefinite");
            }
        }
        blocks.push_back(std::move(b));
    }
    if (spec.has("worst_case")) {
        const auto& cfg=spec.get("worst_case");
        cfg.keys({"max_evaluations","normal_sigma"});
        worst.budget=count(cfg,"max_evaluations",128);
        worst.sigma=cfg.num("normal_sigma",3);
        require(worst.sigma>0 && worst.sigma<=100,"invalid normal_sigma");
    }
    auto configure=[&](Plan& plan,const Value& cfg,bool allocate) {
        if (allocate) plan.configure_cost(cfg);
        else cfg.keys({"variables","samples","validation_samples","max_evaluations"});
        plan.samples=count(cfg,"samples",128);
        plan.validation=count(cfg,"validation_samples",512);
        plan.budget=count(cfg,"max_evaluations",64);
        std::set<size_t> used;
        for (const auto& row : cfg.get("variables").list()) {
            const auto i=index(row.get("error"));
            require(used.insert(i).second,"duplicate variable "+errors[i].name);
            if (allocate) {
                plan.variables.push_back(price_variable(row,i));
                continue;
            }
            row.keys({"error","min","max"});
            Variable v;
            v.row=i;
            v.lo=row.get("min").number();
            v.hi=row.get("max").number();
            require(v.lo>=-1e6 && v.lo<v.hi && v.hi<=1e6 && v.lo<=errors[i].bias && errors[i].bias<=v.hi,
                    "bounds must contain initial value of "+errors[i].name);
            plan.variables.push_back(v);
        }
        require(!used.empty(),"expected search variables");
    };
    if (spec.has("robust_design")) configure(design,spec.get("robust_design"),false);
    if (spec.has("allocation")) configure(allocation,spec.get("allocation"),true);
}

// The matrix describes latent Gaussian correlations. Transform only
// after mixing, preserving uniform marginals and legacy independent draws.
Study::Point Study::draw(std::uint64_t seed,size_t id) const {
    Point z(errors.size());
    for (size_t k=0;k<errors.size();++k) {
        const auto counter=std::uint64_t(id)*512+2*k;
        const auto u=uniform(seed,counter);
        z[k]=errors[k].normal || errors[k].correlated ?
            std::sqrt(-2*std::log(u))*std::cos(2*pi*uniform(seed,counter+1)) : 2*u-1;
    }
    for (const auto& b : blocks) {
        for (size_t i=b.rows.size();i--;) {
            double t=0;
            for (size_t j=0;j<=i;++j) t+=b.factor[i][j]*z[b.rows[j]];
            auto k=b.rows[i];
            z[k]=errors[k].normal ? t : std::erf(t/std::sqrt(2.));
        }
    }
    return z;
}

namespace {
using optimization::Point;
struct Outcome {
    bool passed=true, invalid=false;
    double loss=0;
    size_t limiting=0;
};

struct Population {
    size_t passed=0, invalid=0;
    double mean=0, peak=0, cost=0;
};

// All candidates are normalized. Cache clipped boundary probes and
// preserve the incumbent even when the budget runs out inside a poll.
template<class Score>
void minimize(Point start,size_t budget,bool corners,Score score,std::ostringstream& out,
              const std::vector<size_t>& grades={}) {
    std::map<Point,Point> cache;
    Point best, rank;
    auto probe=[&](Point x)->std::pair<Point,string> {
        for (size_t i=0;i<grades.size();++i) if (grades[i])
            x[i]=std::round(x[i]*(grades[i]-1))/(grades[i]-1);
        if (cache.size()>=budget) return {{},"evaluation_limit"};
        auto [it,fresh]=cache.try_emplace(x);
        if (fresh) {
            it->second=score(x);
            if (best.empty() || it->second<rank) {
                best=x;
                rank=it->second;
            }
        }
        return {it->second,{}};
    };
    const size_t n=start.size();
    probe(start);
    for (double v : {0.,1.,.5}) probe(Point(n,v));
    if (corners) {
        // Exhaust small vertex sets. Leave room for interior refinement.
        const bool enumerate=n<20 && (size_t(1)<<n)+1<=budget;
        size_t limit=enumerate ? size_t(1)<<n : budget;
        for (size_t i=1;i<limit && (enumerate || cache.size()<budget*2/3);++i) {
            Point x(n);
            for (size_t k=0;k<n;++k)
                x[k]=enumerate ? (i>>k)&1 :
                    ((i*0x9e3779b97f4a7c15ULL*(2*k+1))>>63);
            probe(x);
        }
    }
    auto basis=[&]() {
        Point mat(n*n,-2./n);
        for (size_t i=0;i<n;++i) mat[i*n+i]+=1;
        if (n==2) mat={.6,.8,.8,-.6};
        return mat;
    };
    // A binary grade cannot be crossed by the poll's quarter-range step.
    // Check actual adjacent grades before polling and after each refinement.
    auto neighbors=[&]() {
        const Point center=best;
        for (size_t i=0;i<grades.size() && cache.size()<budget;++i) if (grades[i]) {
            for (double direction : {-1.,1.}) {
                auto x=center;
                x[i]=std::clamp(x[i]+direction/(grades[i]-1),0.,1.);
                probe(x);
            }
        }
        return best!=center;
    };
    neighbors();
    auto result=optimization::poll(best,rank,true,10000,1e-5,probe,basis);
    while (neighbors()) result=optimization::poll(best,rank,true,10000,1e-5,probe,basis);
    out << ",\"evaluations\":" << cache.size() << ",\"max_evaluations\":" << budget
        << ",\"status\":" << quote(result.status);
}
}

std::string Study::search(const string& method,std::uint64_t seed,size_t workers,bool compensate) const {
    require(conditions.empty(),"thermal cases require sensitivity or Monte Carlo");
    const bool adversary=method=="worst_case", allocate=method=="allocation";
    require(adversary || allocate || method=="robust_design","unknown search method");
    const Plan& plan=adversary ? worst : allocate ? allocation : design;
    require(adversary || !plan.variables.empty(),"missing "+method+" block");
    require(!compensate || !controls.empty(),"compensation requires declared compensators");
    workers=std::min(workers,std::max<size_t>(1,2000000/std::max<size_t>(1,sequential() ? rays : launches)));
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17) << std::boolalpha << "{\"method\":" << quote(method)
        << ",\"seed\":" << seed << ",\"compensated\":" << compensate
        << ",\"rays_per_trial\":" << launches << ",\"global_guarantee\":false";
    auto assess=[&](const std::vector<Reading>& readings) {
        Outcome o;
        o.invalid=readings.front().invalid;
        for (size_t i=0;i<requirements.size();++i) {
            const auto& r=requirements[i];
            const auto& v=readings[i];
            auto [value,met]=measurement(i,v);
            o.passed &= met;
            double loss=r.lower ? 1+(r.limit-value) : value/std::max(1e-12,r.limit);
            if (v.coverage<r.coverage) loss=std::max(loss,1+(r.coverage-v.coverage));
            loss=v.invalid ? 1e12 : v.throughput<=0 ? 1e11 : std::min(loss,1e10);
            if (loss>o.loss) {
                o.loss=loss;
                o.limiting=i;
            }
        }
        return o;
    };
    auto trace=[&](Workspace& work,const Point& delta,size_t id) {
        auto readings=evaluate(work,delta);
        if (compensate) return align(work,delta,readings,seed,id).readings;
        return readings;
    };
    if (adversary) {
        // Full-rank copulas have support throughout the marginal box.
        // Collapse exact copies/opposites to one physical search direction.
        std::vector<size_t> source(errors.size());
        std::iota(source.begin(),source.end(),0);
        Point sign(errors.size(),1);
        for (const auto& b : blocks) for (size_t i=0;i<b.rows.size();++i) {
            if (b.factor[i][i]) continue;
            auto k=b.rows[i];
            for (size_t j=0;j<i;++j) {
                double rho=std::inner_product(b.factor[i].begin(),b.factor[i].end(),b.factor[j].begin(),0.);
                if (std::abs(rho)>1-1e-12 && errors[k].normal==errors[b.rows[j]].normal) {
                    source[k]=b.rows[j];
                    sign[k]=std::copysign(1.,rho);
                    break;
                }
            }
            require(source[k]!=k,"worst_case requires full rank or perfect links of like distributions");
        }
        std::vector<size_t> axis(errors.size());
        size_t n=0;
        for (size_t i=0;i<errors.size();++i) if (source[i]==i) axis[i]=n++;
        Workspace work(bench);
        Point witness, best;
        std::vector<Reading> values;
        Alignment recovery;
        auto score=[&](const Point& x) {
            Point delta(errors.size());
            for (size_t i=0;i<errors.size();++i) {
                const auto& e=errors[i];
                delta[i]=e.bias+sign[i]*(2*x[axis[source[i]]]-1)*e.scale*(e.normal ? plan.sigma : 1.);
            }
            auto readings=evaluate(work,delta);
            Alignment adjustment;
            if (compensate) {
                adjustment=align(work,delta,readings,seed,0);
                readings=std::move(adjustment.readings);
            }
            auto o=assess(readings);
            Point rank={double(o.passed),-o.loss};
            if (best.empty() || rank<best) {
                best=rank;
                recovery=std::move(adjustment);
                witness=delta;
                values=std::move(readings);
            }
            return rank;
        };
        minimize(Point(n,.5),plan.budget,true,score,out);
        auto o=assess(values);
        out << ",\"normal_sigma\":" << plan.sigma << ",\"passed\":" << o.passed
            << ",\"invalid_geometry\":" << o.invalid << ",\"limiting_requirement\":" << o.limiting
            << ",\"loss\":" << o.loss << ",\"offsets\":{";
        for (size_t i=0;i<errors.size();++i)
            out << (i ? "," : "") << quote(errors[i].name) << ':' << witness[i];
        out << '}';
        if (compensate) {
            out << ",\"alignment\":{\"search_status\":" << quote(recovery.status)
                << ",\"evaluations\":" << recovery.evaluations << ",\"settings\":[";
            for (size_t j=0;j<controls.size();++j) {
                const auto& c=controls[j];
                out << (j ? "," : "") << "{\"of\":" << quote(c.target) << ",\"vary\":" << quote(c.axis)
                    << ",\"command\":" << recovery.commanded[j] << ",\"actual\":" << recovery.actual[j]
                    << ",\"bounds\":[" << c.lo << ',' << c.hi << "]}";
            }
            out << "]}";
        }
        out << ",\"measurements\":[";
        for (size_t i=0;i<values.size();++i) {
            auto [value,met]=measurement(i,values[i]);
            const auto& r=requirements[i];
            out << (i ? "," : "") << '{';
            describe_requirement(out,r);
            out << ",\"channel\":" << r.channel << ",\"value\":";
            if (values[i].invalid || (!r.lower && values[i].throughput<=0)) out << "null";
            else out << value;
            out << ",\"coverage\":" << values[i].coverage << ",\"met\":" << met << '}';
        }
        out << "]}";
        return out.str();
    }

    Point start;
    for (const auto& v : plan.variables) {
        const auto& e=errors[v.row];
        start.push_back(v.coordinate(allocate ? e.scale : e.bias));
    }
    auto setting=[&](const Point& x,size_t i) {
        const auto& v=plan.variables[i];
        const auto& e=errors[v.row];
        return v.scale(x[i],allocate ? e.scale : e.bias);
    };
    auto price=[&](const Point& x,size_t i) {
        const auto& v=plan.variables[i];
        return v.cost(x[i],errors[v.row].scale);
    };
    auto population=[&](const Point& x,size_t first,size_t samples) {
        Population p;
        p.cost=plan.fixed;
        Point bias, scale;
        for (const auto& e : errors) {
            bias.push_back(e.bias);
            scale.push_back(e.scale);
        }
        for (size_t i=0;i<x.size();++i) {
            const auto& v=plan.variables[i];
            (allocate ? scale : bias)[v.row]=setting(x,i);
            if (allocate) p.cost+=price(x,i);
        }
        std::vector<Outcome> results(samples);
        std::vector<std::exception_ptr> failures(samples);
        om::parallel_for(samples,workers,[&](size_t begin,size_t end) {
            try {
                Workspace work(bench);
                for (size_t j=begin;j<end;++j) {
                    auto delta=draw(seed,first+j);
                    for (size_t k=0;k<delta.size();++k) delta[k]=bias[k]+scale[k]*delta[k];
                    results[j]=assess(trace(work,delta,first+j));
                }
            } catch (...) { failures[begin]=std::current_exception(); }
        });
        for (size_t j=0;j<samples;++j) {
            if (failures[j]) std::rethrow_exception(failures[j]);
            const auto& o=results[j];
            p.passed+=o.passed;
            p.invalid+=o.invalid;
            p.mean+=o.loss/samples;
            p.peak=std::max(p.peak,o.loss);
        }
        return p;
    };
    const bool per_good=plan.objective=="minimize_cost_per_good";
    auto target_met=[&](size_t passed,size_t n) {
        return (plan.conservative ? wilson(passed,n).first : double(passed)/n)>=plan.target;
    };
    auto affordable=[&](double cost) {
        return !plan.cost_budget || cost<=*plan.cost_budget*(1+1e-13);
    };
    Population baseline, selected;
    Point best, chosen;
    const size_t combinations=allocate ? plan.combinations() : 0;
    // Keep the highest training yield at each price for the discrete frontier.
    std::map<double,std::pair<size_t,Point>> frontier;
    auto score=[&](const Point& x) {
        auto p=population(x,0,plan.samples);
        if (x==start) baseline=p;
        const double y=double(p.passed)/plan.samples, miss=1-y;
        Point rank={miss,p.mean,p.peak};
        if (allocate) {
            if (combinations) {
                auto& entry=frontier[p.cost];
                if (entry.second.empty() || entry.first<p.passed) entry={p.passed,x};
            }
            if (!affordable(p.cost)) rank={1,1,p.cost,miss,p.mean};
            else if (!target_met(p.passed,plan.samples) || (per_good && !p.passed))
                rank={1,0,miss,p.mean,p.cost};
            else if (plan.objective=="maximize_yield") rank={0,miss,p.cost,p.mean};
            else rank={0,per_good ? p.cost/y : p.cost,miss,p.mean};
        }
        if (best.empty() || rank<best) {
            best=rank;
            selected=p;
            chosen=x;
        }
        return rank;
    };
    auto settings=[&](const Point& x) {
        out << '{';
        for (size_t i=0;i<x.size();++i)
            out << (i ? "," : "") << quote(errors[plan.variables[i].row].name) << ':' << setting(x,i);
        out << '}';
    };
    if (combinations) {
        Point x(start.size());
        for (size_t j=0;j<combinations;++j) {
            size_t code=j;
            for (size_t i=0;i<x.size();++i) {
                const size_t n=plan.variables[i].scales.size();
                x[i]=double(code%n)/(n-1);
                code/=n;
            }
            score(x);
        }
        out << ",\"evaluations\":" << combinations << ",\"max_evaluations\":" << plan.budget
            << ",\"status\":\"enumerated\",\"training_frontier\":[";
        size_t highest=0;
        bool first=true;
        for (const auto& [cost,entry] : frontier) {
            if (!first && entry.first<=highest) continue;
            highest=entry.first;
            out << (first ? "" : ",") << "{\"cost\":" << cost << ",\"yield\":"
                << double(highest)/plan.samples << ",\"scales\":";
            settings(entry.second);
            out << '}';
            first=false;
        }
        out << ']';
    } else {
        std::vector<size_t> grades;
        for (const auto& v : plan.variables) grades.push_back(v.scales.size());
        minimize(start,plan.budget,false,score,out,grades);
    }
    if (allocate) {
        out << ",\"objective\":" << quote(plan.objective) << ",\"cost_unit\":" << quote(plan.unit)
            << ",\"fixed_cost\":" << plan.fixed;
        if (plan.cost_budget) out << ",\"cost_budget\":" << *plan.cost_budget;
        if (plan.target) out << ",\"target_yield\":" << plan.target
                            << ",\"criterion\":\"" << (plan.conservative ? "wilson_lower" : "empirical") << '"';
    }
    auto summary=[&](Population p,size_t first,size_t n) {
        const double y=double(p.passed)/n;
        const auto [lo,hi]=wilson(p.passed,n);
        out << "{\"first\":" << first << ",\"samples\":" << n << ",\"passed\":" << p.passed
            << ",\"invalid_geometry\":" << p.invalid << ",\"yield\":" << y
            << ",\"wilson_95\":[" << lo << ',' << hi
            << "],\"mean_loss\":" << p.mean << ",\"peak_loss\":" << p.peak;
        if (allocate) {
            out << ",\"cost\":" << p.cost << ",\"cost_per_good\":";
            if (p.passed) out << p.cost/y;
            else out << "null";
            bool met=target_met(p.passed,n);
            if (plan.target) out << ",\"target_met\":" << met;
            if (plan.cost_budget) out << ",\"budget_met\":" << affordable(p.cost);
            out << ",\"feasible\":" << (met && affordable(p.cost) && (!per_good || p.passed));
        }
        out << '}';
    };
    auto report=[&](const Point& x,Population p) {
        out << (allocate ? "{\"scales\":" : "{\"biases\":");
        settings(x);
        if (allocate) {
            out << ",\"variable_costs\":{";
            for (size_t i=0;i<x.size();++i)
                out << (i ? "," : "") << quote(errors[plan.variables[i].row].name) << ':' << price(x,i);
            out << '}';
        }
        out << ",\"training\":";
        summary(p,0,plan.samples);
        out << ",\"validation\":";
        summary(population(x,plan.samples,plan.validation),plan.samples,plan.validation);
        out << '}';
    };
    out << ",\"baseline\":";
    report(start,baseline);
    out << ",\"selected\":";
    report(chosen,selected);
    out << '}';
    return out.str();
}
}
