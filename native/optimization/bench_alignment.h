// Residuals, differential probes and absolute placements for the target solver in bench_optimize.cpp.
#pragma once

// Keep the ray identity beside each geometric residual. The two derivative
// trials can illuminate different parts of a finite aperture.
struct Observations {
    using Key=std::tuple<size_t,physics::I,int>;
    std::vector<Key> keys;
    Point x,y,w,d,opl,nm;
    std::vector<const Hit*> hits;

    void add(const Hit& h) {
        keys.emplace_back(h.id,h.optical_path,h.copy);
        x.push_back(h.x); y.push_back(h.y); w.push_back(h.power);
        d.insert(d.end(),h.dir.begin(),h.dir.end());
        opl.push_back(h.opl); nm.push_back(h.wavelength_nm);
        hits.push_back(&h);
    }

    Residual geometry(const Target& goal) const {
        const auto n=x.size();
        auto spot=measure_spot(n,x.data(),y.data(),d.data(),w.data(),opl.data());
        Residual b;
        if (!(spot.power>1e-300)) return b;
        b.power=spot.power;
        const auto& measure=goal.measure;
        if (measure=="power") b.values={spot.power};
        else if (measure=="tilt_mrad") b.values={spot.tilt_x,spot.tilt_y};
        else if (measure=="centroid_mm") b.values={spot.x,spot.y};
        else if (measure=="rms_radius_mm") {
            b.values={spot.rms};
            if (goal.wanted[0]==0) for (size_t i=0;i<n;++i) {
                const double weight=std::sqrt(w[i]/spot.power);
                b.errors.push_back(weight*(x[i]-spot.x)/goal.tolerance);
                b.errors.push_back(weight*(y[i]-spot.y)/goal.tolerance);
            }
        } else if (measure=="wavefront_rms_waves") {
            for (size_t i=1;i<n;++i)
                supported(nm[i]==nm[0] && std::get<1>(keys[i])==std::get<1>(keys[0]) &&
                          d[3*i+2]*d[2]>0 && hits[i]->source==hits[0]->source);
            RayReport fit{spot,{}};
            Point z;
            fit_wavefront(fit,n,x.data(),y.data(),d.data(),w.data(),opl.data(),nm[0],goal.reference=="plane",&z);
            supported(fit.waves.has_value());
            b.values={*fit.waves};
            if (goal.wanted[0]==0)
                for (size_t i=0;i<n;++i) b.errors.push_back(std::sqrt(w[i]/spot.power)*z[i]/goal.tolerance);
        } else supported(false);
        b.quadratic=!b.errors.empty();
        if (!b.quadratic) for (size_t i=0;i<b.values.size();++i)
            b.errors.push_back((b.values[i]-goal.wanted[i])/goal.tolerance);
        return b;
    }
};

// Trace five independent probes instead of differentiating every Gaussian
// sample for a paraxial coupling objective. Their frame and displacement
// convention is shared with field::differentials.
Residual fiber_target(const Target& goal,const Scene& scene,const Observations& samples,
                      const om::transport::Params& params) {
    const auto& source=scene.sources.front();
    supported(scene.sources.size()==1 && source.type=="gaussian" && !scene.polarized);
    const auto detector=std::find_if(scene.elements.begin(),scene.elements.end(),
                                  [&](const auto& e){return e.name==goal.at;});
    supported(detector!=scene.elements.end());
    const auto path=samples.hits.front()->optical_path;
    for (auto* h:samples.hits) supported(h->optical_path==path);
    std::vector<om::transport::Ray> launch(5,scene.rays.front());
    for (int i=0;i<5;++i) {
        auto& r=launch[i];
        field::launch_rays(source,&r,i,1);
        r.id=i; r.power=source.power;
    }
    const auto probes=om::transport::trace(launch,scene.packed,params);
    std::array<const Hit*,5> rays{};
    for (const auto& hit:probes.hits)
        if (hit.detector==goal.at && hit.optical_path==path) rays.at(hit.id)=&hit;
    for (auto* r:rays) supported(r!=nullptr);
    std::array<double,16> j;
    const auto& c=*rays[0];
    for (size_t i=0;i<4;++i) {
        const auto& h=*rays[i+1];
        const double eps=i<2 ? field::eps_position:field::eps_direction;
        j[i]=(h.x-c.x)/eps;
        j[4+i]=(h.y-c.y)/eps;
        for (size_t k=0;k<2;++k) j[(2+k)*4+i]=(h.dir[k]-c.dir[k])/eps;
    }
    auto mode=chief_projection(source,*detector,samples.hits,c,j,true);
    supported(mode.fit.rms<=.25 && !(mode.passed<.99 && mode.eta<.99));
    const double fraction=mode.fit.share*mode.passed,eta=mode.eta*fraction;
    Residual b;
    b.power=sum(0,samples.w.size(),[&](auto i){return samples.w[i];});
    b.values={eta};
    if (goal.wanted[0]==1) {
        b.quadratic=true;
        const auto& a=mode.amplitudes;
        const auto phase=std::conj(a[0])/std::max(std::abs(a[0]),1e-300);
        for (size_t i=1;i<a.size();++i) {
            const auto value=a[i]*phase*std::sqrt(fraction);
            b.errors.push_back(value.real());
            b.errors.push_back(value.imag());
        }
        b.errors.push_back(std::sqrt(std::max(0.,1-eta-Residual::dot(b.errors,b.errors))));
        const double loss=Residual::dot(b.errors,b.errors);
        if (loss>0) {
            const double logloss=loss<.5 ? -std::log1p(-loss) : -std::log(std::max(eta,1e-300));
            const double limit=-std::log(std::max(1-goal.tolerance,1e-300));
            for (double& v:b.errors) v*=std::sqrt(logloss/(loss*limit));
        }
    } else b.errors={(eta-goal.wanted[0])/goal.tolerance};
    return b;
}

Residual port_target(const Target& goal,const Scene& scene,const field::Groups& groups,const Observations& samples,
                     size_t workers) {
    const auto& source=scene.sources.front();
    supported(scene.sources.size()==1 && source.wave);
    const auto it=groups.find({source.name,goal.at});
    supported(it!=groups.end());
    const auto beam=field::attach(source.launch,source,it->second);
    supported(!beam.rows.empty() && !beam.missing);
    const auto port=field::integrate(source.launch,source,beam,workers);
    Residual b;
    b.power=sum(0,samples.w.size(),[&](auto i){return samples.w[i];});
    b.values={port.power};
    if (goal.wanted[0]==0) {
        b.quadratic=true;
        b.errors={0};
        for (auto v:port.dark) b.errors.push_back(v/std::sqrt(goal.tolerance));
    } else b.errors={(port.power-goal.wanted[0])/goal.tolerance};
    return b;
}

struct AlignmentTrial:Trial {
    std::vector<Observations> columns;
    om::transport::Result result;
};

Point differences(const Plan& plan,const AlignmentTrial& base,const AlignmentTrial& probe) {
    Point delta;
    for (size_t i=0;i<plan.targets.size();++i) {
        const auto& t=plan.targets[i];
        const auto& a=base.columns[i];
        const auto& b=probe.columns[i];
        const auto& r=base.blocks[i];
        const auto offset=delta.size();
        delta.resize(offset+r.errors.size());
        if (probe.blocks[i].errors.empty()) continue;
        if (a.keys==b.keys || t.measure=="power" || t.measure=="port_power" || t.measure=="coupling") {
            supported(probe.blocks[i].errors.size()==r.errors.size());
            for (size_t j=0;j<r.errors.size();++j) delta[offset+j]=probe.blocks[i].errors[j]-r.errors[j];
            continue;
        }
        // Refit both wavefronts on the intersection and restore the base
        // row order, leaving the missing rays with zero derivative.
        std::map<Observations::Key,const Hit*> overlap;
        for (size_t j=0;j<b.keys.size();++j) overlap.emplace(b.keys[j],b.hits[j]);
        Observations ref,other;
        std::vector<size_t> index;
        for (size_t j=0;j<a.keys.size();++j) {
            auto found=overlap.find(a.keys[j]);
            if (found==overlap.end()) continue;
            index.push_back(j);
            ref.add(*a.hits[j]);
            other.add(*found->second);
        }
        if (index.empty()) continue;
        auto left=ref.geometry(t),right=other.geometry(t);
        if (left.errors.empty() || right.errors.empty()) continue;
        auto width=r.quadratic ? left.errors.size()/index.size() : 1;
        for (size_t j=0;j<left.errors.size();++j) {
            auto k=r.quadratic ? index[j/width]*width+j%width : j;
            delta.at(offset+k)=right.errors[j]-left.errors[j];
        }
    }
    return delta;
}

// A prepared search owns its working copy of the YAML numbers. Every
// trial is an absolute perturbation from the original frame. Rebuild
// mounts for real poses, never translate an existing blocker by hand.
struct TargetBench {
    const Plan& plan;
    Records& records;
    size_t workers;
    Value root;
    std::vector<Translation> moves;
    std::vector<Value*> tokens;
    std::vector<size_t> first;
    Alignment<AlignmentTrial> fit;
    Scene& nominal;
    bool fixed;
    size_t traces=0,rays=0;
    bool wave=false,coupling=false;
    int rejected=0;

    TargetBench(const Plan& goals,const Value& initial,Scene& scene,Records& catalog,size_t threads,bool installed)
        :plan(goals),records(catalog),workers(threads),root(initial),nominal(scene),fixed(installed) {
        supported(!scene.ghost_order && !initial.has("coupling") && !scene.polarized && scene.rays_launched<=200000);
        root.fields.erase("optimize");
        for (const auto& t:plan.targets) {
            wave|=t.measure=="port_power";
            coupling|=t.measure=="coupling";
            supported(t.measure!="visibility" && t.measure!="divergence_rms_mrad");
        }
        supported(!(coupling && wave));
        auto& writable=root.fields.at("elements").items;
        const auto& elements=initial.get("elements").list();
        for (const auto& v:plan.variables) {
            const auto j=fit.x.size();
            fit.x.push_back(0); fit.scale.push_back((v.hi-v.lo)/2);
            fit.lo.push_back(v.lo); fit.hi.push_back(v.hi);
            first.push_back(moves.size());
            for (auto index:v.elements) {
                const auto& e=scene.elements.at(index);
                const auto& spec=elements.at(index);
                auto& edit=writable.at(index);
                supported(!installed || (e.mount.is_null() && scene.cages.is_null()));
                auto add=[&](const Value& token,Value& change,double factor) {
                    if (!factor) return;
                    for (const auto& m:moves) supported(m.token!=&token);
                    moves.push_back({e.name,v.axis,&token,token.number(),v.lo,v.hi,{},j,factor});
                    tokens.push_back(&change);
                };
                if (v.axis=="yaw_deg" || v.axis=="pitch_deg") add(spec.get(v.axis),edit.fields.at(v.axis),1.);
                else for (size_t k=0;k<3;++k)
                    add(spec.get("position").list().at(k),edit.fields.at("position").items.at(k),
                        v.axis=="along_axis" ? e.axis[k] : double(k==string("xyz").find(v.axis)));
            }
        }
        // The complete driver narrows travel when an optic can reach
        // a detector plane. Only search the original bounds when every
        // combination of translations stays clear, including roundoff.
        for (const auto& d:scene.elements) {
            if (std::none_of(plan.targets.begin(),plan.targets.end(),
                    [&](const auto& t){return d.name==t.at;})) continue;
            for (const auto& e:scene.elements) {
                if (e.type=="detector" || e.type=="monitor") continue;
                double gap=0,motion=0;
                for (size_t k=0;k<3;++k) gap+=(d.position[k]-e.position[k])*d.axis[k];
                if (gap<=0) continue;
                for (const auto& v:plan.variables) for (auto index:v.elements) {
                    const auto& owner=scene.elements.at(index);
                    if (&owner!=&e && &owner!=&d) continue;
                    if (v.axis=="yaw_deg" || v.axis=="pitch_deg") {
                        supported(&owner!=&d);
                        continue;
                    }
                    double rate=0;
                    for (size_t k=0;k<3;++k)
                        rate+=d.axis[k]*(v.axis=="along_axis" ? owner.axis[k]:double(k==string("xyz").find(v.axis)));
                    motion+=std::abs(rate)*std::max(-v.lo,v.hi);
                }
                if (motion>1e-12) supported(gap>motion+e.diameter+e.thickness+e.cube_side+.10001);
            }
        }
    }
    Point place(const Point& shift,bool rounded_pose) {
        Point values;
        for (size_t i=0;i<moves.size();++i) {
            const auto& m=moves[i];
            double value=m.initial+m.factor*shift[m.variable];
            if (rounded_pose) value=grid(value);
            values.push_back(value);
            auto s=stream();
            s << std::setprecision(17) << value;
            tokens[i]->scalar=s.str();
        }
        return values;
    }
    bool collides(const Scene& scene) {
        mech::BenchBodies bench(scene,records);
        return !mech::primitive_collisions(bench.bodies,bench.slab).empty();
    }
    Scene candidate(LaunchMode mode) {
        auto scene=build_scene(root,records,mode);
        // Installed poses may only move unmounted optics. Check the
        // complete packed hardware as well as the bolt registration.
        if (fixed) {
            const auto& base=nominal.packed.bf;
            const auto& trial=scene.packed.bf;
            // An open bore has a NaN endpoint in both packs.
            supported(std::equal(base.begin(),base.end(),trial.begin(),trial.end(),[](double a,double b) {
                return a==b || (std::isnan(a) && std::isnan(b));
            }) && scene.assemblies.size()==nominal.assemblies.size());
            for (size_t i=0;i<scene.assemblies.size();++i) {
                const auto& a=scene.assemblies[i];
                const auto& b=nominal.assemblies[i];
                supported(a.name==b.name && a.post==b.post && a.bolt==b.bolt && a.base_deg==b.base_deg);
            }
        }
        return scene;
    }
    AlignmentTrial evaluate(const Point& shift,bool check,bool verify=false) {
        if (check && plan.avoid && !verify) {
            place(shift,true);
            if (collides(candidate(LaunchMode::Inventory))) {++rejected;return {};}
        }
        place(shift,verify);
        // Position-only designs retain the launch pupil unless moving a
        // face changes the source sampling decision. Interference may add
        // polarized copies, so that route owns its own launch.
        bool reuse=!wave;
        auto scene=candidate(reuse ? LaunchMode::Inventory:LaunchMode::Full);
        if (reuse) for (const auto& s:nominal.sources) {
            if (s.wave && field::first_optic(s,nominal.packed)!=field::first_optic(s,scene.packed)) {
                reuse=false;
                scene=candidate(LaunchMode::Full);
                break;
            }
        }
        if (check && plan.avoid && collides(scene)) {++rejected;return {};}
        auto exchange=[&] {
            if (reuse) {
                scene.sources.swap(nominal.sources);
                scene.rays.swap(nominal.rays);
            }
        };
        exchange();
        om::transport::Params params;
        params.workers=workers;
        params.min_child_power=scene.min_child_power;
        params.wave_history=wave;
        AlignmentTrial trial;
        auto& result=trial.result;
        result=wave ? trace_bench(scene,params) : om::transport::trace(scene.rays,scene.packed,params);
        supported(!result.ray_limit && !result.stopped_at_bounce_limit);
        auto groups=wave ? field::differentials(scene,result,workers) : field::Groups{};
        if (!verify) ++traces;
        rays+=scene.rays_launched*(wave ? (scene.polarized ? 15:5):1);
        if (verify && !coupling && std::any_of(scene.elements.begin(),scene.elements.end(),
                [](const auto& e){return !e.mode_radii.empty();}))
            for (const auto& s:scene.sources) if (s.type=="gaussian") rays+=5;
        for (const auto& goal:plan.targets) {
            auto& a=trial.columns.emplace_back();
            for (const auto& h:result.hits)
                if (h.detector==goal.at && (goal.source.empty() || goal.source==h.source)) a.add(h);
            auto& b=trial.blocks.emplace_back();
            if (a.hits.empty()) continue;
            if (goal.measure=="port_power") b=port_target(goal,scene,groups,a,workers);
            else if (goal.measure=="coupling") {
                b=fiber_target(goal,scene,a,params);
                rays+=5;
            } else b=a.geometry(goal);
        }
        exchange();
        if (check) for (const auto& block:trial.blocks) if (block.errors.empty()) return {};
        return trial;
    }
    void solve(int maximum) {
        auto probe=[&](const auto& base,const auto& point) {
            auto other=evaluate(point,false);
            rejected=0;
            return differences(plan,base,other);
        };
        fit.solve(maximum,[&](const auto& x,bool check){return evaluate(x,check);},probe,[&]{return rejected;});
    }
};
