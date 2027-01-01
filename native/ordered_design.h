#pragma once
#include "ordered_derivatives.h"
#include "ordered_memory.h"
#include "ordered_normal.h"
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
    bool constant_jacobian=false;
    Column normal; // scaled gradient followed by its symmetric Gram matrix
    Replay replay;
};

struct Design {
    struct Spectrum {
        std::size_t colour;
        Angles field;
        std::vector<std::size_t> targets;
        std::vector<Objective> goals;
        std::size_t rows=0;
        std::shared_ptr<const Columns[]> exit_rays{};
    };
    optomech::Prescription spec;
    std::size_t rays,batch,workers,rows=0;
    MemoryBudget memory=ordered_memory();
    Tables indices;
    std::vector<Coordinates> pupil_cache;
    bool explicit_fields;
    std::vector<std::size_t> lenses;
    Column lo,hi,initial,scale,limits;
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
        double total_weight=0;
        const bool weighted=fields==spec.fields;
        for (double weight:spec.field_weights) total_weight+=weight;
        for (const auto& [name,attr,a,b] : p.variables) {
            std::size_t k=0;
            while (spec.lenses.at(k).name!=name) ++k;
            lenses.push_back(k);
            initial.push_back(spec.lenses[k].variable(attr));
            lo.push_back(a);
            hi.push_back(b);
            scale.push_back(b-a);
        }
        if (spec.objectives.empty()) spec.objectives.emplace_back("rms_radius_mm",0.,1.,std::nullopt,std::nullopt);
        for (std::size_t i=0;i<indices.size();++i) {
            if (indices[i].size()!=2*spec.lenses.size()+1) throw std::invalid_argument("Invalid sequential face table");
            Spectrum spectrum{i,{}, {}, {}};
            for (std::size_t j=0;j<spec.objectives.size();++j) {
                const auto& [measure,target,weight,wavelength,tolerance]=spec.objectives[j];
                if (wavelength && *wavelength!=spec.wavelengths[i]) continue;
                auto key=measure=="rms_radius_mm" ? spot_radius : measure=="opd_rms_mm" ? opd_rms :
                         measure=="focal_position_mm" ? focal_position : effective_focal_length;
                spectrum.targets.push_back(j);
                spectrum.goals.push_back({key,target,weight/(wavelength ? 1 : indices.size())/fields.size()});
                spectrum.rows+=spectrum.goals.back().rows(rays);
            }
            if (spectrum.goals.empty()) continue;
            for (std::size_t k=0;k<fields.size();++k) {
                spectrum.field=fields[k];
                for (auto j:spectrum.targets) {
                    const auto& tolerance=std::get<4>(spec.objectives[j]);
                    if (!tolerance) continue;
                    if (auto scalar=std::get_if<double>(&*tolerance)) limits.push_back(*scalar);
                    else {
                        const auto& list=std::get<Column>(*tolerance);
                        if (list.size()!=fields.size())
                            throw std::invalid_argument("Expected one tolerance_mm per requested field");
                        limits.push_back(list[k]);
                    }
                }
                spectra.push_back(spectrum);
                if (weighted && total_weight>0)
                    for (auto& goal:spectra.back().goals)
                        goal.weight*=spec.field_weights[k]/total_weight*fields.size();
                rows+=spectrum.rows;
                if (rows>memory.jacobian/sizeof(double) ||
                    (streamable() ? spectrum.rows : rows)>panel_limit())
                    throw std::invalid_argument(model_limit);
            }
        }
        // A final air gap moves only the detector. Keep the exit rays for
        // every trial and slope, with a single 16 MiB budget across channels.
        const auto blocks=(rays+strip-1)/strip;
        if (lenses.size()==1 && lenses.front()+1==spec.lenses.size() &&
            std::get<1>(spec.variables.front())=="gap_after" && !spec.focal_constraint &&
            batch>=rays && !pupil_cache.empty() && spectra.size()<=16*1024*1024/(blocks*sizeof(Columns))) {
            auto faces=faces_of(spec);
            for (auto& s:spectra) {
                set_indices(faces,s.colour);
                std::unique_ptr<Columns[]> data(new (std::nothrow) Columns[blocks]);
                if (data && PrefixBank::capture(data.get(),faces,launch(),spec.pupil,rays,workers,s.field,
                                                pupil_cache.data(),blocks,faces.size()-1,1))
                    s.exit_rays=std::move(data);
            }
        }
    }

    static constexpr auto model_limit="Sequential Jacobian exceeds memory budget. Reduce rays, "
                                      "variables or wavelengths or increase OPTOMECH_JACOBIAN_MIB";

    bool streamable() const {
        return initial.size()>=24 && initial.size()<=256 && !pupil_cache.empty();
    }

    std::size_t panel_limit() const {
        return memory.jacobian/sizeof(double)/(initial.size()+1);
    }

    double launch() const { return -std::max(1.,spec.lenses.front().diameter); }

    void set_indices(std::vector<Face>& faces, std::size_t colour) const {
        for (std::size_t i=0;i<faces.size();++i) {
            const auto& f=indices[colour][i];
            faces[i].index=f.index;
            faces[i].ratio=f.ratio;
        }
    }

    // Eliminate the dependent radius before geometry checks and every
    // finite-difference trace. The Jacobian then follows the constraint.
    double constrain_focus(optomech::Prescription& p) const {
        const auto& c=*p.focal_constraint;
        const auto colour=std::find(p.wavelengths.begin(),p.wavelengths.end(),c.wavelength)-p.wavelengths.begin();
        auto faces=faces_of(p,true);
        const auto& medium=indices.at(colour);
        for (std::size_t i=0;i<faces.size();++i) faces[i].index=medium[i].index;
        const auto k=2*c.lens+(c.attr=="r2");
        const bool back=c.measure=="focal_position_mm";
        const double radius=focal_radius(faces,k,back,c.target);
        const double bounded=std::clamp(radius,c.lower,c.upper);
        if (!std::isfinite(radius) || std::abs(radius-bounded)>64*std::numeric_limits<double>::epsilon()*std::abs(radius))
            throw std::invalid_argument("Infeasible focal_constraint, solved radius outside bounds");
        p.lenses[c.lens].variable(c.attr)=bounded;
        faces[k].curvature=1/bounded;
        const auto [bfl,efl]=focal_lengths(faces);
        const double value=back ? bfl : efl;
        if (!std::isfinite(value) || std::abs(value-c.target)>1e-12*std::max(1.,std::abs(c.target)))
            throw std::invalid_argument("Ill-conditioned focal_constraint, choose another dependent radius");
        return value;
    }

    optomech::Prescription prescription_at(const Column& x, double* focal=nullptr) const {
        auto p=spec;
        if (x.size()!=initial.size()) throw std::invalid_argument("Expected one value per variable");
        for (std::size_t i=0;i<x.size();++i)
            p.lenses[lenses[i]].variable(std::get<1>(spec.variables[i]))=x[i];
        if (p.focal_constraint) {
            const double value=constrain_focus(p);
            if (focal) *focal=value;
        }
        p.check_clearance();
        if (p.barrel) p.barrel->size_for(p.lenses);
        return p;
    }

    static std::vector<Face> faces_of(const optomech::Prescription& p, bool paraxial=false) {
        std::vector<Face> faces;
        faces.reserve(2*p.lenses.size()+1);
        double vertex=0, radius=p.lenses.back().gap;
        for (const auto& lens : p.lenses) {
            double r=(lens.clear ? lens.clear : lens.diameter)/2, c1=1/lens.r1, c2=1/lens.r2;
            auto [a,b]=lens.vertices(vertex);
            faces.push_back({a,c1,r*r,0,0});
            if (!paraxial) faces.back().shape(lens.front);
            faces.push_back({b,c2,r*r,0,0});
            if (!paraxial) faces.back().shape(lens.back);
            radius=std::max(radius,lens.diameter/2);
            vertex+=lens.thickness+lens.gap;
        }
        faces.push_back({vertex,0,radius*radius,1,1});
        return faces;
    }

    // Combine signed spherical spots with paraxial goals. Retain the
    // numerical path for OPD, nonzero spot targets and singular rays.
    template<bool derivatives>
    bool spot_evaluation(std::vector<Face>& faces, Evaluation& out,
                         std::size_t begin,std::size_t end,std::size_t stride) const {
        if (pupil_cache.empty()) return false;
        for (const auto& f:faces) if (f.profile) return false;
        for (auto i=begin;i<end;++i) for (const auto& g:spectra[i].goals)
            if (g.measure==opd_rms || (g.measure==spot_radius && g.target!=0)) return false;
        std::vector<Variation> vars;
        if constexpr (derivatives) for (std::size_t j=0;j<lenses.size();++j) {
            const auto k=2*lenses[j];
            const auto& attr=std::get<1>(spec.variables[j]);
            if (attr=="r1" || attr=="r2") {
                const auto face=k+(attr=="r2");
                const double c=faces[face].curvature;
                vars.push_back({face,0.,-c*c});
            } else if (attr=="thickness" || attr=="gap_after") {
                vars.push_back({k+1+(attr=="gap_after"),1.,0.});
            } else return false;
        }
        if constexpr (derivatives) if (spec.focal_constraint) {
            const auto& c=*spec.focal_constraint;
            const auto colour=std::find(spec.wavelengths.begin(),spec.wavelengths.end(),c.wavelength);
            set_indices(faces,colour-spec.wavelengths.begin());
            const auto k=2*c.lens+(c.attr=="r2");
            const bool back=c.measure=="focal_position_mm";
            const double sensitivity=focal_slope(faces,{k,0.,1.},back);
            if (!sensitivity || !std::isfinite(sensitivity)) return false;
            for (auto& v:vars) {
                v.response=-focal_slope(faces,v,back)/sensitivity;
                v.dependent=k;
            }
        }
        out.data.resize(stride*(1+vars.size()));
        // Small pupils may have only one or two strips. Spread heavy
        // Jacobians across independent spectra without nesting thread pools.
        const bool heavy=double(rays)*vars.size()*faces.size()*(end-begin)>=200000;
        const auto work=spot_work(memory.workspace,rays,vars.size(),workers,heavy ? (end-begin) : 1,faces.size());
        std::size_t goals=0;
        for (auto i=begin;i<end;++i) goals+=spectra[i].goals.size();
        out.measured.resize(goals);
        std::vector<SpotTask> tasks;
        tasks.reserve(work.spectra);
        auto flush=[&](const std::vector<Variation>& columns,std::size_t first) {
            const bool valid=evaluate_window<derivatives>(tasks,columns,launch(),spec.pupil,rays,batch,
                                                        work.strips,pupil_cache.data(),stride,first,work.reverse);
            tasks.clear();
            return valid;
        };
        std::size_t offset=0;
        auto* measured=out.measured.data();
        for (auto index=begin;index<end;++index) {
            const auto& s=spectra[index];
            set_indices(faces,s.colour);
            bool traced=false;
            for (const auto& g:s.goals) {
                auto* row=out.data.data()+offset;
                if (g.measure==spot_radius) {
                    auto enqueue=[&](std::size_t columns) {
                        tasks.emplace_back(faces,s.field,launch(),s.exit_rays.get(),g.weight,
                                           row,*measured,rays,columns);
                    };
                    if (work.columns==vars.size()) {
                        enqueue(vars.size());
                        if (tasks.size()==work.spectra && !flush(vars,0)) return false;
                    } else {
                        std::vector<Variation> tile;
                        tile.reserve(work.columns);
                        for (std::size_t j=0;j<vars.size();j+=work.columns) {
                            tile.assign(vars.begin()+j,vars.begin()+std::min(j+work.columns,vars.size()));
                            enqueue(tile.size());
                            if (!flush(tile,j)) return false;
                        }
                    }
                    ++measured;
                    traced=true;
                } else {
                    const auto [bfl,efl]=focal_lengths(faces);
                    const bool back=g.measure==focal_position;
                    const double value=back ? bfl : efl;
                    *measured++=value;
                    row[0]=std::sqrt(g.weight)*(value-g.target);
                    for (std::size_t j=0;j<vars.size();++j)
                        row[(j+1)*stride]=std::sqrt(g.weight)*focal_slope(faces,vars[j],back);
                }
                offset+=g.rows(rays);
            }
            // A focal-only objective still requires every active ray to arrive.
            if (!traced) {
                const auto check=trace(faces,launch(),spec.pupil,1.,0.,rays,batch,workers,
                                       nullptr,nullptr,0,nullptr,nullptr,s.field,pupil_cache.data());
                if (check.counts[detected]!=rays || !(std::get<0>(check.metrics())>0)) return false;
            }
        }
        if (!flush(vars,0)) return false;
        for (double v:out.data) if (!std::isfinite(v)) return false;
        // A detector translation leaves every transmitted direction and
        // power unchanged. Subtracting the weighted centroid is linear too.
        out.constant_jacobian=vars.size()==1 && vars.front().face==faces.size()-1;
        return true;
    }

    // Stream complete spectra, retaining all wavelengths and fields in
    // their original order. A trial correction can replay the same panels
    // for Jp and J^T e without keeping the full Jacobian alive.
    bool panels(const Column& point,const PanelConsumer& consume,Column* measured) const {
        auto faces=faces_of(prescription_at(point));
        std::size_t offset=0;
        for (std::size_t begin=0;begin<spectra.size();) {
            auto end=begin;
            std::size_t count=0;
            while (end<spectra.size() && spectra[end].rows<=panel_limit()-count)
                count+=spectra[end++].rows;
            Evaluation part;
            if (end==begin || !spot_evaluation<true>(faces,part,begin,end,count)) return false;
            if (measured) measured->insert(measured->end(),part.measured.begin(),part.measured.end());
            for (std::size_t j=0;j<scale.size();++j) {
                auto* column=part.data.data()+(j+1)*count;
                for (std::size_t i=0;i<count;++i) column[i]*=scale[j];
            }
            consume(offset,count,part.data.data());
            offset+=count;
            begin=end;
        }
        return true;
    }

    Evaluation linearize(const Column& point,Evaluation prior={}) const {
        if (rows<=panel_limit()) return evaluate(point,true,std::move(prior));
        if (!streamable()) throw std::invalid_argument(model_limit);
        Evaluation block;
        block.data.resize(rows);
        NormalTree tree(rows,scale.size(),workers,true);
        if (!panels(point,[&](auto offset,auto count,const double* data) {
            std::copy_n(data,count,block.data.data()+offset);
            tree.add(data,count);
        },&block.measured)) throw std::invalid_argument(model_limit);
        block.normal=tree.finish();
        block.replay=[this,point](const PanelConsumer& consume) {
            if (!panels(point,consume,nullptr)) throw std::invalid_argument(model_limit);
        };
        return block;
    }

    Evaluation evaluate(Column x, bool derivatives, Evaluation prior={}, bool forward=false) const {
        if (derivatives && rows>panel_limit()) throw std::invalid_argument(model_limit);
        Tables tables{faces_of(prescription_at(x))};
        // Trial points only need residuals. Use the same strip projection
        // as the Jacobian, without propagating or storing any tangents.
        {
            Evaluation exact;
            if (derivatives ? spot_evaluation<true>(tables.front(),exact,0,spectra.size(),rows)
                            : spot_evaluation<false>(tables.front(),exact,0,spectra.size(),rows)) return exact;
        }
        Column spans;
        if (derivatives) tables.reserve(1+2*x.size());
        if (derivatives) for (std::size_t j=0;j<x.size();++j) {
            // Even coefficients can be many orders below one in mm units.
            const auto& attr=std::get<1>(spec.variables[j]);
            const double value=x[j];
            const double h=(forward ? 1e-7 : 1e-5)*(attr.rfind("asphere",0)==0 ? scale[j] : std::max(1.,std::abs(value)));
            if (forward) {
                // Use the full inward step at an upper bound. In a narrower
                // interval choose the side with the larger usable displacement.
                const double up=hi[j]-value, down=value-lo[j];
                x[j]=std::clamp(value+(up>=h || up>down ? h : -h),lo[j],hi[j]);
                if (x[j]==value) throw std::invalid_argument("Collapsed forward perturbation");
                tables.emplace_back(); // The nominal residual supplies the left side.
                tables.push_back(faces_of(prescription_at(x)));
                spans.push_back(x[j]-value);
                x[j]=value;
                continue;
            }
            double span=0;
            for (double sign : {-1.,1.}) {
                x[j]=std::clamp(value+sign*h,lo[j],hi[j]);
                try { tables.push_back(faces_of(prescription_at(x))); }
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
        std::size_t offset=0;
        for (const auto& s : spectra) {
            for (auto& table : tables) set_indices(table,s.colour);
            Resume fixed;
            if (s.exit_rays) fixed={s.exit_rays.get(),tables.front().size()-1};
            double* measurements=nullptr;
            if (!reuse) {
                const auto n=prior.measured.size();
                prior.measured.resize(n+s.goals.size());
                measurements=prior.measured.data()+n;
            }
            equations(tables,launch(),spec.pupil,rays,batch,workers,s.goals,s.rows,spans.data(),
                      out.data()+offset,measurements,s.field,rows,pupil_cache.empty()?nullptr:pupil_cache.data(),forward,fixed);
            offset+=s.rows;
        }
        for (double v : out) if (!std::isfinite(v)) throw std::invalid_argument("Non-finite merit or slope at this prescription");
        return prior;
    }

    // Compare individual physical measurements before weighting or aggregation.
    bool target_met(const Column& measured) const {
        if (limits.empty()) return false;
        std::size_t i=0;
        for (const auto& s:spectra) for (const auto& goal:s.goals) {
            if (!(std::abs(measured.at(i)-goal.target)<=limits[i])) return false;
            ++i;
        }
        return true;
    }

    Evaluation start_search(bool stream=false) const {
        Evaluation first;
        if (!limits.empty()) {
            first=evaluate(initial,false);
            if (target_met(first.measured)) return first;
        }
        return stream ? linearize(initial,std::move(first)) : evaluate(initial,true,std::move(first));
    }

    std::string objectives_json(const Column& measured) const;
    std::string report(const Column& x,const Column& values,bool converged,int iterations,
                       int rejected,double initial_merit,double merit,const char* stop=nullptr) const;

    std::pair<Column,std::string> solve_v(bool trust=false) const;

    struct IgnoreStep {
        void operator()(const char*,int,const Column&,double,double,int) const {}
    };

    template<class Algebra, class Observer=IgnoreStep>
    std::pair<Column,std::string> solve(Algebra& math, Observer observe={}) const {
        auto x=initial;
        const auto n=x.size();
        double damping=1e-3;
        bool converged=false;
        int iterations=0,rejected=0;
        auto run=[&](const Column& a, bool derivatives, Evaluation prior={}) {
            return math.compute([&]{return evaluate(a,derivatives,std::move(prior));});
        };
        auto block=math.compute([&]{return start_search();});
        double merit=math.norm(block.data.data(),rows), start=merit;
        observe("initial",0,x,merit,damping,rejected);
        auto free=std::make_unique<bool[]>(n);
        for (int cycle=1;cycle<=spec.max_iterations && !target_met(block.measured);++cycle) {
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
                        if (!converged && cycle<spec.max_iterations && !target_met(next.measured))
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
            observe(result.accepted ? "accepted" : "attempt",cycle,x,merit,damping,rejected);
            if (!result.trials) converged=true;
            if (converged || !result.accepted) break;
        }
        observe("stop",iterations,x,merit,damping,rejected);
        return {x,report(x,block.measured,converged,iterations,rejected,start,merit)};
    }
};

struct NativeAlgebra {
    template<class F> auto compute(F f) const {return f();}
    double norm(const double* a,std::size_t n) const {return optomech::reduction::dot(a,a,n);}
    Column gradient(const double* r,const double* j,std::size_t rows,std::size_t n) const {
        Column g(n);
        for (std::size_t k=0;k<n;++k) g[k]=optomech::reduction::dot(j+rows*k,r,rows);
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
                h[k*n+i]=h[i*n+k]=optomech::reduction::dot(j+rows*active[i],j+rows*active[k],rows);
        }
        return [h=std::move(h),g=std::move(g)](double d) {
            return optomech::optimization::damped_step(h,g,d);
        };
    }
};
}
