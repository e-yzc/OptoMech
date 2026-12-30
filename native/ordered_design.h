#pragma once
#include "ordered_merit.h"
#include "ordered_solve.h"
#include "damped_search.h"
#include "prescription.h"
#include <memory>

namespace om::ordered {
using Column = std::vector<double>;
using Angles = std::array<double,2>;
using Tables = std::vector<std::vector<Face>>;

struct Evaluation {
    Column data; // residuals followed by contiguous Jacobian columns
    Column measured;
};

struct Design {
    struct Spectrum {
        std::size_t colour;
        Angles field;
        std::vector<std::size_t> targets;
        std::vector<Objective> goals;
        std::size_t rows=0;
    };
    optomech::Prescription spec;
    std::size_t rays,batch,workers,rows=0;
    Tables indices;
    std::vector<Coordinates> pupil_cache;
    bool explicit_fields;
    std::vector<std::size_t> lenses;
    Column lo,hi,initial,scale;
    std::vector<Spectrum> spectra;

    Design(const optomech::Prescription& p, Tables tables, std::size_t count, std::size_t batch_size,
           std::size_t threads, std::vector<Angles> fields)
        : spec(p), rays(count), batch(batch_size), workers(threads),
          indices(std::move(tables)), explicit_fields(!fields.empty()) {
        if (p.variables.empty())
            throw std::invalid_argument("Sequential optimization requires an optimize block with bounded variables");
        if (rays<2 || rays>5000000 || !batch || !workers || indices.size()!=p.wavelengths.size())
            throw std::invalid_argument("Expected 2 to 5000000 optimization rays and a positive batch size");
        // Launch positions are invariant under supported prescription
        // perturbations. Cache at most 2 MiB across all slopes and colours.
        if (rays<=131072) {
            pupil_cache.reserve(rays);
            for (std::size_t i=0;i<rays;++i) pupil_cache.push_back(optomech::sunflower(i,rays));
        }
        if (!explicit_fields) fields.push_back({});
        for (const auto& [name,attr,a,b] : p.variables) {
            std::size_t k=0;
            while (spec.lenses.at(k).name!=name) ++k;
            lenses.push_back(k);
            initial.push_back(spec.lenses[k].variable(attr));
            lo.push_back(a);
            hi.push_back(b);
            scale.push_back(b-a);
        }
        if (spec.objectives.empty()) spec.objectives.emplace_back("rms_radius_mm",0.,1.,std::nullopt);
        for (std::size_t i=0;i<indices.size();++i) {
            if (indices[i].size()!=2*spec.lenses.size()+1) throw std::invalid_argument("Invalid sequential face table");
            Spectrum spectrum{i,{}, {}, {}};
            for (std::size_t j=0;j<spec.objectives.size();++j) {
                const auto& [measure,target,weight,wavelength]=spec.objectives[j];
                if (wavelength && *wavelength!=spec.wavelengths[i]) continue;
                auto key=measure=="rms_radius_mm" ? spot_radius : measure=="opd_rms_mm" ? opd_rms :
                         measure=="focal_position_mm" ? focal_position : effective_focal_length;
                spectrum.targets.push_back(j);
                spectrum.goals.push_back({key,target,weight/(wavelength ? 1 : indices.size())/fields.size()});
                spectrum.rows+=spectrum.goals.back().rows(rays);
            }
            if (spectrum.goals.empty()) continue;
            for (auto field : fields) {
                spectrum.field=field;
                spectra.push_back(spectrum);
                rows+=spectrum.rows;
                if (rows>32000000/(initial.size()+1))
                    throw std::invalid_argument("Reduce rays, variables or wavelengths to bound the sequential Jacobian");
            }
        }
    }

    optomech::Prescription prescription_at(const Column& x) const {
        auto p=spec;
        if (x.size()!=initial.size()) throw std::invalid_argument("Expected one value per variable");
        for (std::size_t i=0;i<x.size();++i)
            p.lenses[lenses[i]].variable(std::get<1>(spec.variables[i]))=x[i];
        p.check_clearance();
        return p;
    }

    std::vector<Face> geometry(const Column& x) const {
        auto p=prescription_at(x);
        std::vector<Face> faces;
        double vertex=0, radius=p.lenses.back().gap;
        for (const auto& lens : p.lenses) {
            double r=lens.diameter/2, c1=1/lens.r1, c2=1/lens.r2;
            // For two spherical faces the radial separation is monotone.
            optomech::Profile profile;
            if (!(lens.thickness-profile.height(c1,r)+profile.height(c2,r)>0 && lens.thickness<=1e9 && lens.gap<=1e9))
                throw std::invalid_argument("Invalid sequential lens dimensions");
            const double mid=vertex+lens.thickness/2;
            faces.push_back({mid-lens.thickness/2,c1,r*r,0,0});
            faces.push_back({mid+lens.thickness/2,c2,r*r,0,0});
            radius=std::max(radius,r);
            vertex+=lens.thickness+lens.gap;
        }
        faces.push_back({vertex,0,radius*radius,1,1});
        return faces;
    }

    Evaluation evaluate(Column x, bool derivatives, Evaluation prior={}) const {
        Tables tables{geometry(x)};
        Column spans;
        if (derivatives) for (std::size_t j=0;j<x.size();++j) {
            const double value=x[j], h=1e-5*std::max(1.,std::abs(value));
            double span=0;
            for (double sign : {-1.,1.}) {
                x[j]=std::clamp(value+sign*h,lo[j],hi[j]);
                try { tables.push_back(geometry(x)); }
                catch (const std::invalid_argument&) {
                    x[j]=value;
                    tables.push_back(tables.front());
                }
                span+=sign*x[j];
            }
            spans.push_back(span);
            x[j]=value;
        }
        const bool reuse=!prior.data.empty();
        auto& out=prior.data;
        out.resize(rows*(1+spans.size()));
        const double launch=-std::max(1.,spec.lenses.front().diameter);
        std::size_t offset=0;
        for (const auto& s : spectra) {
            for (auto& table : tables) for (std::size_t i=0;i<table.size();++i) {
                const auto& f=indices[s.colour][i];
                table[i].index=f.index;
                table[i].ratio=f.ratio;
            }
            double* measurements=nullptr;
            if (!reuse) {
                const auto n=prior.measured.size();
                prior.measured.resize(n+s.goals.size());
                measurements=prior.measured.data()+n;
            }
            equations(tables,launch,spec.pupil,rays,batch,workers,s.goals,s.rows,spans.data(),
                      out.data()+offset,measurements,s.field,rows,pupil_cache.empty()?nullptr:pupil_cache.data());
            offset+=s.rows;
        }
        for (double v : out) if (!std::isfinite(v)) throw std::invalid_argument("Non-finite merit or slope at this prescription");
        return prior;
    }

    std::string objectives_json(const Column& measured) const;
    std::string report(const Column& x,const Column& values,bool converged,int iterations,
                       int rejected,double initial_merit,double merit) const;

    template<class Algebra>
    std::pair<Column,std::string> solve(Algebra& math) const {
        auto x=initial;
        const auto n=x.size();
        double damping=1e-3;
        bool converged=false;
        int iterations=0,rejected=0;
        auto run=[&](const Column& a, bool derivatives, Evaluation prior={}) {
            return math.compute([&]{return evaluate(a,derivatives,std::move(prior));});
        };
        auto block=run(x,true);
        double merit=math.norm(block.data.data(),rows), start=merit;
        auto free=std::make_unique<bool[]>(n);
        for (int cycle=1;cycle<=spec.max_iterations;++cycle) {
            iterations=cycle;
            if (merit<=1e-24) {converged=true; break;}
            auto* jac=block.data.data()+rows;
            for (std::size_t i=0;i<n;++i)
                for (std::size_t j=0;j<rows;++j) jac[i*rows+j]*=scale[i];
            auto gradient=math.gradient(block.data.data(),jac,rows,n);
            std::vector<std::size_t> active;
            double largest=0;
            for (std::size_t i=0;i<n;++i) {
                free[i]=!((x[i]==lo[i] && gradient[i]>0) || (x[i]==hi[i] && gradient[i]<0));
                if (free[i]) {
                    active.push_back(i);
                    largest=std::max(largest,std::abs(gradient[i]));
                }
            }
            if (largest<=1e-14) {converged=true; break;}
            auto step=math.factor(jac,rows,n,active,gradient);
            auto trial=[&](const Column& candidate) {
                try {
                    auto next=run(candidate,false);
                    const double score=math.norm(next.data.data(),rows);
                    if (score<merit) {
                        converged=merit-score<1e-10*merit || score<=1e-24;
                        if (!converged && cycle<spec.max_iterations)
                            next=run(candidate,true,std::move(next));
                        x=candidate;
                        block=std::move(next);
                    }
                    return score;
                } catch (const std::invalid_argument&) {
                    ++rejected;
                    return std::numeric_limits<double>::infinity();
                }
            };
            auto result=optomech::optimization::search(n,x.data(),lo.data(),hi.data(),scale.data(),
                free.get(),damping,merit,true,step,trial,[]{return true;});
            damping=result.damping;
            merit=result.score;
            if (!result.trials) converged=true;
            if (converged || !result.accepted) break;
        }
        return {x,report(x,block.measured,converged,iterations,rejected,start,merit)};
    }
};

struct NativeAlgebra {
    template<class F> auto compute(F f) const {return f();}
    static double dot(const double* a, const double* b, std::size_t n) {
        return optomech::reduction::sum(0,n,[&](auto i){return a[i]*b[i];});
    }
    double norm(const double* a,std::size_t n) const {return dot(a,a,n);}
    Column gradient(const double* r,const double* j,std::size_t rows,std::size_t n) const {
        Column g(n);
        for (std::size_t k=0;k<n;++k) g[k]=dot(j+rows*k,r,rows);
        return g;
    }
    auto factor(const double* j,std::size_t rows,std::size_t,
                const std::vector<std::size_t>& active,const Column& gradient) const {
        const auto n=active.size();
        if (n>4096) throw std::invalid_argument("Too many free variables for the native solver");
        Column h(n*n),g(n);
        for (std::size_t i=0;i<n;++i) {
            g[i]=gradient[active[i]];
            for (std::size_t k=0;k<=i;++k)
                h[k*n+i]=h[i*n+k]=dot(j+rows*active[i],j+rows*active[k],rows);
        }
        return [h=std::move(h),g=std::move(g)](double d) {
            return optomech::optimization::damped_step(h,g,d);
        };
    }
};
}
