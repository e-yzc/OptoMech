#pragma once
#include "wave/physical_train.h"

namespace optomech::physical {
struct Propagation {
    const Train& train;
    const Source& s;
    std::size_t n,padding,workers;
    double pitch,wave,input,output,mfd=0;
    bool unresolved=false;
    std::vector<std::string> diagnostics;
    GridSample metrics;
    std::string coupling_error;
    std::vector<Complex> buffer;
    std::ostringstream path;
    double sampled=0;
    const double pi=scalar::pi;
    explicit Propagation(const Train& t,std::size_t n,std::size_t pad,std::size_t threads,double width,double target)
       :train(t),s(t.s),n(n),padding(pad),workers(threads),pitch(width/n),wave(s.wavelength_nm*1e-6),input(width),output(target) {
        const auto& modes=t.faces[t.detector].el->mode_radii;
        if (!modes.empty()) mfd=2*modes.at(s.wavelength_nm);
        path.imbue(std::locale::classic());
        path<<std::setprecision(17);
        if (padding==1) warn("Without padding the field is periodic. Use padding of at least 2 to check for wrap.");
    }
    void warn(const std::string& message) {
        if (std::find(diagnostics.begin(),diagnostics.end(),message)==diagnostics.end()) diagnostics.push_back(message);
    }
    double power(const Grid& data) const {
        const double value=scalar::energy(data.data(),n,n)*pitch*pitch;
        require(std::isfinite(value));
        return value;
    }
    Grid launch() {
        double radius=s.waist_diameter/2,phase=0;
        const bool gaussian=s.type=="gaussian";
        if (gaussian) {
            auto b=field::gaussian_beam(s.wavelength_nm,s.waist_diameter,s.waist_position);
            radius=b[3]; phase=pi*b[4]/wave;
            if (2*radius*std::abs(b[4])*pitch>=wave/2) {
                unresolved=true;
                warn("Source wavefront may be undersampled. Increase samples at fixed width_mm.");
            }
        } else require(input>=s.waist_diameter);
        Grid data(n*n);
        scalar::launch(data.data(),n,pitch,s.power,radius,phase,gaussian,workers);
        sampled=power(data);
        require(std::abs(sampled-s.power)<=s.power*.01);
        return data;
    }
    void leg(Grid& data,double distance,double medium,double target=0) {
        const double lam=wave/medium,phase=2*pi*distance/lam;
        require(std::isfinite(phase) && distance>=0 && pitch>0);
        if (target) {
            require(distance>0 && distance*lam>0);
            buffer.resize(n*n);
            auto r=scalar::scaled(data.data(),buffer.data(),n,n,n*pitch,target,distance,lam,workers);
            data.swap(buffer);
            pitch=target/n;
            unresolved |= r.aliased || r.error>.01;
            if (r.aliased) warn("Scaled Fresnel phase or frequency range exceeds Nyquist. Increase samples.");
            if (r.error>1e-4) warn("Scaled Fresnel power reaches the grid edge or fails the power check. Check both widths and sample counts.");
            if (r.quartic>.1) warn("Fresnel phase error can exceed 0.1 rad over the illuminated area. Check against nonparaxial propagation.");
            return;
        }
        auto r=scalar::advance(data.data(),data.data(),n,n*padding,phase,lam/pitch,distance,n*pitch*padding,workers,&buffer);
        auto a=r.spectrum;
        unresolved |= std::max({a.high,a.wrapped,r.edge})>.01;
        if (a.high>1e-4) warn("Field spectrum approaches Nyquist. Increase samples at fixed width_mm.");
        if (a.wrapped>1e-4) warn("Angular spectrum may wrap over "+number(distance)+" mm. Increase padding or widen the grid at fixed pitch.");
        if (a.evanescent>1e-4) warn("Evanescent components decay with distance. Check sampling and scalar validity.");
        if (r.edge>1e-4) warn("Field power reaches or leaves the grid edge over "+number(distance)+" mm. Increase width_mm and samples together.");
    }

    double coord(std::size_t i) const {return (i-.5*(n-1))*pitch;}
    void mask(Grid& data,const Step& step) const {
        const auto& f=step.face;
        const bool stop=f.kind()==KIND_ABSORBER;
        for (std::size_t i=0;i<n;++i) for (std::size_t j=0;j<n;++j) {
            auto [x,y]=step.local(coord(j),coord(i));
            if (train.inside(f,x,y)==stop || (stop && f.f[STOPRAD]>0 && x*x+y*y<=square(f.f[STOPRAD])))
                data[i*n+j]=0;
        }
    }

    void apply(Grid& data,const Step& step,double& medium) {
        const auto& f=step.face;
        const auto& p=train.p;
        const auto kind=f.kind();
        const double cosine=dot3(step.frame[2],f.axis());
        require(!f.flags[I_SP] && !f.flags[I_PROF] && f.f[WY]==1 && !f.flags[I_TOR]);
        mask(data,step);
        if (kind==KIND_DETECTOR || kind==KIND_MONITOR) return;
        if (kind==KIND_ABSORBER) {
            if (f.flags[I_SHAPE]==3 && 2*f.f[AP0]<12*pitch)
                warn("Opening at '"+f.el->name+"' spans fewer than twelve pixels. Increase samples.");
            return;
        }
        Complex factor=1.;
        double contrast=0,incoming=medium;
        if (kind==KIND_SPLIT || kind==KIND_FILTER || kind==KIND_MIRROR) {
            require(f.el->faces==1);
            const I rows=I(p.names.size());
            const I channel=step.reflected ? 0 : 1;
            double fraction=f.t[step.reflected ? NT_REFL : NT_TRANS];
            if (f.flags[I_NSPEC+channel])
                fraction=spectral(f.k,channel,wave,std::max(0.,1-cosine*cosine),{p.sf.data(),{rows,NF}},
                                  {p.si.data(),{rows,NI}},{p.ss.data(),{8,p.n_spectrum}});
            factor=std::sqrt(fraction);
            if (kind==KIND_MIRROR) {
                factor=-factor;
                contrast=2*medium;
            }
            if (kind==KIND_SPLIT) {
                if (step.reflected) factor*=Complex(f.f[POL_C],f.f[POL_S]);
                path<<R"(,"branch":)"<<quote(step.reflected ? "reflected" : "transmitted");
            }
        } else if (kind==KIND_REFRACT) {
            require(f.el->type=="lens" && std::abs(medium-f.t[cosine<0])<1e-9);
            medium=f.t[cosine>0];
            contrast=incoming-medium;
            const double reflect=f.t[2]>=0 ? f.t[2] : square(contrast/(incoming+medium));
            factor=std::sqrt(1-reflect);
        } else require(kind==KIND_IDEAL);
        for (auto& v:data) v*=factor;
        const bool curved=(f.f[C] || f.flags[I_NASPH]) && contrast;
        if (kind==KIND_REFRACT || curved)
            path<<R"(,"surface":)"<<quote(p.names[f.k])<<R"(,"index_in":)"<<incoming<<R"(,"index_out":)"<<medium;
        if (!curved && kind!=KIND_IDEAL) return;
        const double k=2*pi/wave;
        double threshold=0;
        for (const auto& v:data) threshold=std::max(threshold,std::abs(v));
        threshold*=.01;
        const om::radial::Face profile{p.names[f.k],0,1.,f.f[APRAD],f.f[C],f.f[K1]-1.,
                                      {f.terms,f.terms+f.flags[I_NASPH]},1,1,0,false};
        bool steep=false,aliased=false;
        std::vector<double> above(n);
        std::vector<Complex> prev(n);
        for (std::size_t i=0;i<n;++i) {
            Complex last{};
            double left=0;
            for (std::size_t j=0;j<n;++j) {
                auto& value=data[i*n+j];
                const double x=coord(j),y=coord(i);
                const double sag=curved && value!=Complex{} ? std::get<0>(profile.profile(std::hypot(x,y))) : 0.;
                const double phi=curved ? k*std::copysign(1.,cosine)*contrast*sag :
                                         scalar::lens_phase(x,y,f.f[FOCAL],s.wavelength_nm);
                auto inspect=[&](Complex old,double before) {
                    if (std::abs(old)<=threshold || std::abs(value)<=threshold) return;
                    const double change=phi-before;
                    aliased |= std::abs(change)>=pi;
                    if (!curved) return;
                    const double inc=std::arg(value*std::conj(old)),out=inc+change;
                    aliased |= std::abs(out)>=pi;
                    const double a=inc/(pitch*k*incoming),b=out/(pitch*k*medium);
                    steep |= std::abs(a-b)>.2 || .5*k*std::abs(sag)*(incoming*a*a+medium*b*b)>.1;
                };
                inspect(prev[j],above[j]); inspect(last,left);
                prev[j]=last=value; above[j]=left=phi;
                value*=std::polar(1.,phi);
            }
        }
        unresolved |= aliased;
        if (aliased) warn("Phase changes by at least pi per pixel at '"+(curved ? p.names[f.k] : f.el->name)+"'. Increase samples.");
        if (steep) warn("Large sag or deflection at '"+p.names[f.k]+"'. The vertex-plane phase screen and normal-incidence coefficients may be inaccurate even on a finer grid.");
    }

    static std::string kind(I type) {
        switch(type) {
            case KIND_REFRACT:return "refract";
            case KIND_DETECTOR:return "detector";
            case KIND_MONITOR:return "monitor";
            case KIND_SPLIT:return "split";
            case KIND_IDEAL:return "ideal";
            case KIND_MIRROR:return "mirror";
            case KIND_FILTER:return "filter";
            case KIND_ABSORBER:return "absorber";
            default:throw std::invalid_argument("Unsupported surface");
        }
    }

    void entry(const Step& step,const Grid& data) {
        path<<R"({"element":)"<<quote(step.face.el->name)<<R"(,"kind":)"<<quote(kind(step.face.kind()))
            <<R"(,"distance_mm":)"<<step.z<<R"(,"incident_power":)"<<power(data);
    }

    Grid follow(const std::vector<Step>& steps,const Grid& initial,const std::map<std::string,double>& planes) {
        pitch=input/n;
        Grid data=initial;
        double medium=1;
        path<<'[';
        for (auto& step:steps) {
            double destination=&step==&steps.back() ? output : 0.;
            auto plane=planes.find(step.face.el->name);
            if (plane!=planes.end() && plane->second!=n*pitch) destination=plane->second;
            leg(data,step.z,medium,destination);
            if (&step!=&steps.front()) path<<',';
            entry(step,data);
            if (!planes.empty()) path<<R"(,"width_mm":)"<<n*pitch<<R"(,"propagation":)"<<quote(destination ? "scaled":"angular_spectrum");
            const auto before=power(data);
            apply(data,step,medium);
            const auto received=power(data);
            if (before && !received) warn("No sampled light passes '"+train.p.names[step.face.k]+"'. Check the aperture and grid pitch.");
            path<<R"(,"power":)"<<received<<'}';
        }
        path<<']';
        require(std::abs(medium-1)<1e-9);
        return data;
    }

    // Each surface group uses the same radial transport as a sequential
    // prescription. Reverse the final group to evaluate its adjoint.
    om::radial::Pupil pupil(const std::vector<Step>& steps,std::size_t start,std::size_t stop,
                            double z,bool reverse) {
        const auto& name=steps[start].face.el->name;
        auto bore=train.bores.find(name);
        std::vector<om::radial::Face> faces;
        double vertex=0;
        for (std::size_t i=0;i<stop-start;++i) {
            auto j=reverse ? stop-1-i : start+i;
            auto& step=steps[j];
            require(!step.reflected && step.face.el->name==name && step.face.el->faces==stop-start);
            if (i) vertex+=steps[reverse ? j+1 : j].z;
            const double sign=std::copysign(1.,dot3(step.frame[2],step.face.axis()));
            faces.push_back(step.face.meridian(vertex,reverse ? -sign : sign,bore==train.bores.end() ?
                                             std::numeric_limits<double>::infinity() : bore->second));
        }
        auto p=om::radial::transport(faces,z,2048);
        require(p.radius.back()<=coord(n-1));
        double max_step=0;
        for (double v:p.exit_sine) max_step=std::max(max_step,std::abs(v)*pitch/wave);
        require(max_step<.5);
        if (max_step>.15) warn("Rapid pupil phase variation. Check convergence with a finer pupil grid.");
        return p;
    }

    scalar::Radial view(const om::radial::Pupil& p) const {
        return {p.radius.data(),p.sine.data(),p.opl.data(),p.transmission.data(),p.amplitude.data(),p.radius.size(),wave};
    }

    bool has_reciprocal=false;
    double reciprocal=0;
    Grid relay(const std::vector<Step>& steps) {
        require(steps.size()>1);
        const auto& end=steps.back();
        auto receiver=steps.size()-2;
        while (receiver && steps[receiver-1].face.el==steps[receiver].face.el) --receiver;
        double span=steps[receiver].z;
        Grid beam;
        path<<R"(,"pupil_width_mm":)"<<input<<R"(,"path":[)";
        if (receiver) {
            require(s.type=="gaussian" && !s.waist_position && steps[0].z>=10*pi*square(s.waist_diameter/2)/wave);
            auto p=pupil(steps,0,receiver,steps[0].z,false);
            beam.resize(n*n);
            sampled=s.power;
            scalar::project(view(p),beam.data(),nullptr,n,pitch,s.waist_diameter/2,s.power,0,0,workers);
            const auto projected=power(beam);
            require(projected<=sampled*1.001);
            span-=p.distance;
            path<<R"({"element":)"<<quote(steps[0].face.el->name)<<R"(,"kind":"surface_group","incident_power":)"
                <<sampled<<R"(,"power":)"<<projected<<R"(,"pupil_radius_mm":)"<<p.radius.back()<<"},";
        } else beam=launch();
        auto back=pupil(steps,receiver,steps.size()-1,end.z,true);
        leg(beam,span-back.distance,1.);
        const double dx=-dot3(end.offset,end.frame[0]),dy=-dot3(end.offset,end.frame[1]);
        has_reciprocal=mfd && end.face.flags[I_SHAPE]<0 && end.face.f[APRAD]>=2*mfd;
        auto measured=scalar::project(view(back),nullptr,beam.data(),n,pitch,has_reciprocal ? mfd/2 : 0.,0,dx,dy,workers);
        reciprocal=measured[1];
        path<<R"({"element":)"<<quote(steps[receiver].face.el->name)<<R"(,"kind":"surface_group","incident_power":)"
            <<power(beam)<<R"(,"power":)"<<measured[0]<<R"(,"pupil_radius_mm":)"<<back.radius.back()<<"},";
        if (!output) output=std::max(12*wave/back.sine.back(),10*mfd+2*std::hypot(dx,dy));
        buffer.resize(n*n);
        scalar::focus(view(back),beam.data(),buffer.data(),n,pitch,output,workers);
        pitch=output/n;
        const double error=std::abs(power(buffer)-measured[0])/std::max(measured[0],1e-300);
        if (error>.001) {
            std::ostringstream percent;
            percent.imbue(std::locale::classic());
            percent<<std::fixed<<std::setprecision(2)<<100*error;
            warn("Focal window power differs from the pupil integral by "+percent.str()+"%. Check both grid widths and sampling.");
        }
        unresolved |= error>.01;
        entry(end,buffer);
        mask(buffer,end);
        metrics.values["pupil_power"]=measured[0];
        path<<R"(,"power":)"<<power(buffer)<<R"(}],"focus_power_error":)"<<error;
        if (!train.bores.empty()) {
            path<<R"(,"mount_bore_radius_mm":{)";
            for (auto it=train.bores.begin();it!=train.bores.end();++it)
                path<<(it==train.bores.begin()?"":",")<<quote(it->first)<<':'<<it->second;
            path<<'}';
        }
        return std::move(buffer);
    }

    void coupling(const Step& end,const std::map<int,Grid>& channels,double received,double reference) {
        if (!mfd) return;
        path<<R"(,"mode_field_diameter_mm":)"<<mfd;
        auto& error=coupling_error;
        double coupled=0;
        bool dark=false;
        if (mfd<4*pitch)
            error="The "+number(mfd)+" mm mode diameter spans fewer than four samples. Increase samples at fixed detector window size.";
        else if (unresolved)
            error="The field is unresolved along the path. Check grid width, pitch and padding.";
        else {
            double norm2=0;
            for (auto& channel:channels) {
                Complex overlap{};
                norm2=0;
                for (std::size_t i=0;i<n;++i) for (std::size_t j=0;j<n;++j) {
                    auto [x,y]=end.local(coord(j),coord(i));
                    const double value=std::exp(-(x*x+y*y)/square(.5*mfd));
                    norm2+=value*value;
                    overlap+=channel.second[i*n+j]*value;
                }
                norm2*=pitch*pitch;
                coupled+=std::norm(overlap*(pitch*pitch/std::sqrt(norm2)));
            }
            if (std::abs(norm2/(pi*square(mfd/2)/2)-1)>2e-8)
                error="The fibre mode reaches outside the grid. Increase the detector window and samples together.";
            else if (!std::isfinite(coupled) || coupled>received*(1+1e-10))
                error="The projection is inconsistent with the sampled power. Refine the grid.";
            else if (received<=1e-12*reference) {
                dark=true;
                error="The port is dark or nearly cancelled. The coupled fraction is ill-conditioned.";
            }
        }
        if (error.empty() && has_reciprocal) {
            const double diff=std::abs(reciprocal-coupled);
            metrics.values["overlap_disagreement"]=diff;
            if (diff>std::max(1e-4*received,.005*coupled)) {
                error="Pupil and focal overlaps disagree. Refine both grids.";
                warn(error);
                return;
            }
            metrics.values["reciprocal_power"]=reciprocal;
        }
        if (error.empty() || dark) metrics.values["coupled_power"]=std::min(coupled,received);
        if (error.empty()) metrics.values["coupling"]=std::min(coupled,received)/received;
        else warn("Fibre coupling unavailable at '"+end.face.el->name+"'. "+error);
    }

    void refinement_report(const Refinement& check) {
        if (!check.converged) {
            warn(Refinement::failure);
            if (metrics.values.count("coupling")) {
                for (auto key:Refinement::coupling) metrics.values.erase(key);
                coupling_error=Refinement::failure;
            }
        }
        path<<R"(,"convergence":{"converged":)"<<(check.converged ? "true" : "false")
            <<R"(,"tolerance":)"<<check.tolerance<<R"(,"max_samples":)"<<check.limit
            <<R"(,"error":)"<<check.error<<R"(,"samples":[)";
        for (std::size_t i=0;i<check.history.size();++i) path<<(i ? "," : "")<<check.history[i];
        path<<R"(],"changes":{)";
        for (auto it=check.changes.begin();it!=check.changes.end();++it)
            path<<(it==check.changes.begin() ? "" : ",")<<quote(it->first)<<':'<<it->second;
        path<<"}}";
    }

    std::string run(const std::string& solver,const std::map<std::string,double>& planes,Refinement& check) {
        const bool surface=solver=="surface";
        double extent=surface ? input : std::max(input,planes.empty() ? 0. : output);
        for (const auto& spec:planes) extent=std::max(extent,spec.second);
        auto steps=train.steps(train.routes.front(),extent,surface);
        auto end=steps.back();
        std::map<int,Grid> channels;
        const auto& basis=end.frame;
        double reference=0;
        if (surface) {
            require(train.routes.size()==1);
            channels[0]=relay(steps);
            reference=power(channels[0]);
        } else {
            auto initial=launch();
            const bool multi=train.routes.size()>1;
            path<<(multi ? R"(,"paths":[)" : R"(,"path":)");
            std::set<std::string> seen;
            for (std::size_t branch=0;branch<train.routes.size();++branch) {
                if (branch) {
                    steps=train.steps(train.routes[branch],extent,false);
                    path<<',';
                }
                for (const auto& step:steps) seen.insert(step.face.el->name);
                auto field=follow(steps,initial,planes);
                reference+=power(field);
                if (!branch) { channels[0]=std::move(field); continue; }
                const auto& target=steps.back();
                require(norm(minus(target.offset,end.offset))<=1e-9);
                const auto& frame=target.frame;
                const bool swap=std::abs(dot3(frame[0],basis[1]))>.5;
                const bool x=dot3(frame[0],basis[swap])<0, y=dot3(frame[1],basis[!swap])<0;
                require(norm(minus(frame[0],basis[swap],x?-1:1))<1e-9 && norm(minus(frame[1],basis[!swap],y?-1:1))<1e-9);
                auto& dest=channels[2*int(swap)+int(x!=y)];
                dest.resize(n*n);
                for (std::size_t i=0;i<n;++i) for (std::size_t j=0;j<n;++j) {
                    const auto a=swap ? j : i, b=swap ? i : j;
                    dest[i*n+j]+=(x?-1.:1.)*field[(y?n-1-a:a)*n+(x?n-1-b:b)];
                }
            }
            for (const auto& plane:planes) require(seen.count(plane.first) && plane.first!=end.face.el->name);
            if (multi) path<<']';
            if (output) path<<R"(,"input_width_mm":)"<<input;
        }
        double received=0,peak=0,total=0;
        std::vector<double> px(n),py(n);
        for (const auto& channel:channels) received+=power(channel.second);
        if (train.routes.size()>1) {
            require(received<=sampled*(1+1e-6));
            path<<R"(,"incoherent_power":)"<<reference<<R"(,"interference_power":)"<<received-reference
                <<R"(,"field_components":)"<<channels.size();
        }
        if (norm(end.offset)>1e-9)
            path<<R"(,"detector_center_mm":[)"<<-dot3(basis[0],end.offset)<<','<<-dot3(basis[1],end.offset)<<']';
        coupling(end,channels,received,reference);
        for (std::size_t i=0;i<n;++i) for (std::size_t j=0;j<n;++j) {
            double v=0;
            for (auto& channel:channels) v+=std::norm(channel.second[i*n+j]);
            px[j]+=v; py[i]+=v; peak=std::max(peak,v); total+=v;
        }
        if (total && received>1e-12*reference) {
            auto profile=[&](const auto& values){
                double mean=0,var=0;
                for (std::size_t i=0;i<n;++i) mean+=coord(i)*(values[i]/total);
                for (std::size_t i=0;i<n;++i) var+=square(coord(i)-mean)*(values[i]/total);
                return Pair{mean,4*std::sqrt(var)};
            };
            auto x=profile(px),y=profile(py);
            metrics.spot=true;
            metrics.centroid={x[0],y[0]};
            metrics.width={x[1],y[1]};
            path<<R"(,"centroid_mm":[)"<<x[0]<<','<<y[0]<<R"(],"d4sigma_mm":[)"<<x[1]<<','<<y[1]<<']';
            if (std::min(x[1],y[1])<6*pitch) warn("Spot spans fewer than six pixels. Increase samples and check convergence.");
        }
        metrics.values["sampled_power"]=sampled;
        metrics.values["power"]=received;
        if (check.tolerance) {
            metrics.solver=solver;
            metrics.input=s.power;
            metrics.pitch=pitch;
            metrics.unresolved=unresolved || !coupling_error.empty();
            if (check.step(n,metrics)) return {};
            refinement_report(check);
        }
        if (!coupling_error.empty()) path<<R"(,"coupling_error":)"<<quote(coupling_error);
        for (const auto& value:metrics.values) path<<','<<quote(value.first)<<':'<<value.second;
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out<<std::setprecision(17)<<R"({"model":)"<<quote(solver)<<R"(,"solver":)"<<quote(solver)<<R"(,"source":)"
           <<quote(s.name)<<R"(,"detector":)"<<quote(end.face.el->name)<<R"(,"wavelength_nm":)"<<s.wavelength_nm
           <<R"(,"samples":)"<<n<<R"(,"padding":)"<<padding<<R"(,"width_mm":)"<<pitch*n
           <<R"(,"pitch_mm":)"<<pitch<<R"(,"input_power":)"<<s.power;
        for (int i=0;i<2;++i)
            out<<(i ? R"(,"y_axis_world":[)" : R"(,"x_axis_world":[)")<<basis[i][0]<<','<<basis[i][1]<<','<<basis[i][2]<<']';
        out<<path.str()<<R"(,"peak_irradiance":)"<<peak<<R"(,"diagnostics":[)";
        for (std::size_t i=0;i<diagnostics.size();++i) out<<(i?",":"")<<quote(diagnostics[i]);
        return out.str()+"]}";
    }
};
}
