#include "aberrations.h"
#include "ordered_design.h"
#include "surface_derivatives.h"
#include "buchdahl.h"
#include "surface_normal.h"
#include "ordered_variant.h"
#include "ordered_tilt.h"
#include <nanobind/stl/map.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include "image_bind.h"
#include <nanobind/stl/optional.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/tuple.h>

namespace nb = nanobind;

nb::list prescription_lenses(const optomech::Prescription& p);

namespace {
// Python keeps its existing BLAS reductions and SVD rank decisions. The
// prescription, trial geometry and acceptance policy are common to both hosts.
struct PythonAlgebra {
    nb::callable dot, gradient_fn, factor_fn;
    template<class F> auto compute(F f) const {
        nb::gil_scoped_release release;
        return f();
    }

    static auto array(const double* a,std::size_t n,std::size_t width=0) {
        om::Owned<double> out(n,width);
        std::copy_n(a,n*(width?width:1),out.data());
        return out.array();
    }

    double norm(const double* a,std::size_t n) const {
        return nb::cast<double>(dot(array(a,n)));
    }
    auto gradient(const double* r,const double* j,std::size_t rows,std::size_t n) const {
        auto g=nb::cast<std::vector<double>>(gradient_fn(array(j,n,rows),array(r,rows)));
        if (g.size()!=n) throw nb::value_error("Expected one gradient per variable");
        return g;
    }
    auto factor(const double* j,std::size_t rows,std::size_t n,const std::vector<std::size_t>& active,
                const std::vector<double>& gradient) const {
        auto fn=factor_fn(array(j,n,rows),active,gradient);
        return [fn=std::move(fn)](double d) {
            return nb::cast<std::vector<double>>(fn(d));
        };
    }
};
}

void bind_ordered(nb::module_& m) {
    m.def("ordered_memory",[] {
        const auto budget=om::ordered::ordered_memory();
        return nb::make_tuple(budget.workspace,budget.jacobian);
    });
    using namespace om::ordered;
    using namespace nb::literals;
    m.def("profile_clearance", [](double gap, double radius, double c, double conic,
                                  const std::vector<double>& terms, double d, double other_conic,
                                  const std::vector<double>& other_terms, double quadratic) {
        return optomech::profile_clearance(gap,radius,{conic,terms},c,{other_conic,other_terms},d,quadratic);
    });
    using Table = om::Array<const double, -1, -1>;
    using Mirrors=std::vector<bool>;
    using Frames=std::vector<Pose>;
    using Shapes=std::vector<std::tuple<std::optional<double>,double,double,int,double,double,double>>;
    auto table=[](Table data, bool direct=false, const Column& a2={}, const Mirrors& mirror={},
                  const Column& throughput={}, const Frames& frames={},const Shapes& shapes={}) {
        om::check_rows(data.shape(0), data);
        std::vector<Face> faces;
        const auto width=data.shape(1);
        if (width!=5 && width<7) throw nb::value_error("Invalid ordered face columns");
        for (auto n : {a2.size(),mirror.size(),throughput.size(),frames.size(),shapes.size()})
            if (n && n!=data.shape(0)) throw nb::value_error("Expected one setting per face including the image");
        bool reverse=false;
        for (std::size_t i=0; i<data.shape(0); ++i) {
            const double quadratic=a2.empty() ? 0. : a2[i];
            const double radius=data(i,2);
            // At an exactly sampled pupil rim two subtractions and projection
            // back to the surface can move a ray a few ulps beyond the edge.
            const double opening=direct ? radius*(1.+64*std::numeric_limits<double>::epsilon()) : radius;
            faces.push_back({data(i,0),data(i,1),physics::square(opening),data(i,3),data(i,3)/data(i,4)});
            auto& f=faces.back();
            if (direct) {
                if (!(radius>0 && f.index>0 && f.ratio>0 && std::isfinite(f.index) &&
                      std::isfinite(f.ratio) && std::isfinite(f.vertex) &&
                      std::isfinite(f.curvature) && std::isfinite(quadratic)))
                    throw nb::value_error("Invalid ordered surface geometry or refractive index");
                f.direct=true;
                f.reverse=reverse;
                f.mirror=!mirror.empty() && mirror[i];
                if (f.mirror) {
                    if (f.ratio!=1. || i+1==data.shape(0)) throw nb::value_error("Invalid mirror medium or image");
                    reverse=!reverse;
                }
                if (!throughput.empty()) {
                    f.throughput=throughput[i];
                    if (f.throughput!=-1. && !(0<=f.throughput && f.throughput<=1.))
                        throw nb::value_error("Invalid ordered surface throughput");
                    if (i+1==data.shape(0) && f.throughput!=-1.)
                        throw nb::value_error("Cannot assign a coating to the image plane");
                }
                if (!frames.empty()) {
                    const auto& p=frames[i];
                    for (auto v:p) if (!std::isfinite(v)) throw nb::value_error("Invalid ordered frame");
                    for (int j=3; j<12; j+=3) for (int k=j; k<12; k+=3) {
                        const double dot=p[j]*p[k]+p[j+1]*p[k+1]+p[j+2]*p[k+2];
                        if (!(std::abs(dot-(k==j))<1e-10)) throw nb::value_error("Expected orthonormal face axes");
                    }
                    f.pose=std::make_shared<const Pose>(p);
                }
            }
            optomech::Profile profile;
            if (width!=5) {
                const auto count=data(i,6);
                if (!(0<=count && count<=width-7 && std::floor(count)==count))
                    throw nb::value_error("Invalid ordered coefficient count");
                const auto* terms=data.data()+i*width+7;
                profile={data(i,5),Column(terms,terms+std::size_t(count))};
                if (!std::isfinite(profile.conic)) throw nb::value_error("Invalid ordered conic constant");
            }
            if (!shapes.empty()) {
                auto [cy,ky,inner,arms,arm_width,x,y]=shapes[i];
                if (cy) {
                    if (!std::isfinite(*cy) || !std::isfinite(ky) || quadratic || !profile.terms.empty()
                        || i+1==data.shape(0)) throw nb::value_error("Invalid ordered biconic");
                    using M=Biconic::Meridian;
                    f.biconic=std::make_shared<Biconic>(Biconic{M(f.curvature,profile.conic),M(*cy,ky)});
                }
                if (!(inner>=0 && inner<radius && arms>=0 && arms<=4096 && arm_width>=0 &&
                      std::isfinite(arm_width) && bool(arms)==bool(arm_width) && std::isfinite(x) && std::isfinite(y)))
                    throw nb::value_error("Invalid ordered aperture mask");
                if (inner || arms) {
                    // Keep the inner rim, including samples projected back to it within rounding error.
                    const double rim=inner*(1.-64*std::numeric_limits<double>::epsilon());
                    auto mask=std::make_shared<Obscuration>(Obscuration{rim*rim,arm_width*.5,x,y,{}});
                    for (int j=0;j<arms;++j) {
                        const double angle=6.28318530717958647692*j/arms;
                        mask->arms.push_back({std::cos(angle),std::sin(angle)});
                    }
                    f.obscuration=mask;
                }
            }
            if (!f.biconic) f.shape(profile,quadratic);
        }
        return faces;
    };
    m.def("ordered_pupil_z", [table](Table data, std::size_t stop, const Column& a2,const Mirrors& mirror) {
        return pupil_z(table(data,true,a2,mirror),stop);
    }, "faces"_a.noconvert(), "stop_index"_a=0, "a2"_a=Column{}, "mirror"_a=Mirrors{});
    // Measure unobstructed footprints before applying any physical aperture.
    // Stream the same disk as the merit trace, plus boundary probes aligned
    // with the field meridian. No per-ray histories are retained.
    m.def("ordered_footprint", [table](Table data, std::size_t stop, double launch,
            double pupil, std::array<double,2> field, std::size_t rays) {
        if (!rays || rays>100000000 || !(pupil>0 && std::isfinite(pupil) && std::isfinite(launch)))
            throw nb::value_error("Invalid footprint sampling");
        auto faces=table(data,true);
        const auto entrance=pupil_z(faces,stop);
        const Illumination beam(field,launch-entrance,false,faces.front().index);
        std::vector<double> radii(faces.size()-1);
        nb::gil_scoped_release release;
        auto probe=[&](double u,double v) {
            double z=launch;
            Ray ray=beam.start(u*pupil/2,v*pupil/2,1.);
            for (std::size_t j=0;j<faces.size();++j) {
                ray=step<true>(faces[j],j,j+1==faces.size(),z,ray);
                if (ray.status!=detected || !std::isfinite(ray.x) || !std::isfinite(ray.y))
                    throw std::invalid_argument("S"+std::to_string(j+1)+
                        (ray.status==tir ? " total internal reflection" : " no valid intersection"));
                if (j<radii.size()) radii[j]=std::max(radii[j],ray.x*ray.x+ray.y*ray.y);
            }
        };
        for (std::size_t i=0;i<rays;++i) {
            auto [x,y]=optomech::sunflower(i,rays);
            probe(x,y);
        }
        const double offset=std::atan2(beam.dy,beam.dx);
        for (int i=0;i<256;++i) {
            const double angle=offset+i*(2*3.14159265358979323846/256);
            probe(std::cos(angle),std::sin(angle));
        }
        for (double& r:radii) r=std::sqrt(r);
        return radii;
    }, "faces"_a.noconvert(), "stop_index"_a, "launch"_a, "pupil"_a, "field"_a, "rays"_a);
    // An Optiland imageFNO or EPD is a launch condition. The on-axis
    // marginal ray supplies target coordinates without creating a mask.
    m.def("ordered_stop_radius", [table](Table data, std::size_t stop, const Column& a2,
            const Mirrors& mirror, double launch, double distance, double pupil, const Frames& frames,
            const Shapes& shapes) {
        const auto faces=table(data,true,a2,mirror,{},frames,shapes);
        double scale,scale_y;
        const auto entrance=pupil_z(faces,stop,&scale);
        const auto entrance_y=pupil_z(faces,stop,&scale_y,true);
        const Illumination beam({},launch-entrance,std::isfinite(distance),faces.front().index,launch-entrance_y);
        const StopAimer probe(faces,stop,beam,launch,1.,scale,scale_y);
        const auto chief=probe.solve({0.,0.});
        Coordinates hit;
        if (!chief.converged || !probe.project(beam,chief.input[0],chief.input[1]+pupil/2,hit))
            throw nb::value_error("Cannot project the primary marginal ray to the stop");
        const auto radius=std::hypot(hit[0],hit[1]);
        if (!(radius>0 && std::isfinite(radius)))
            throw nb::value_error("Invalid marginal ray radius at the stop");
        return radius;
    });
    using Meridian=std::tuple<std::string,double,double,double,double,double,Column,double,double,double,bool>;
    m.def("radial_pupil", [](const std::vector<Meridian>& rows,double distance,std::size_t samples) {
        std::vector<om::radial::Face> faces;
        for (auto& [name,vertex,sign,rim,c,conic,terms,n1,n2,coat,mirror] : rows) {
            if (!(rim>0)) throw nb::value_error("Expected positive radial pupil radius");
            faces.push_back({name,vertex,sign,rim,c,conic,terms,n1,n2,coat,mirror});
        }
        auto p=[&] {
            nb::gil_scoped_release release;
            return om::radial::transport(faces,distance,samples);
        }();
        om::Owned<double> data(8,samples);
        auto dst=data.data();
        for (auto col : {&p.radius,&p.sine,&p.opl,&p.transmission,&p.amplitude,&p.launch,&p.exit_sine,&p.incidence})
            dst=std::copy(col->begin(),col->end(),dst);
        return nb::make_tuple(data.array(),p.distance);
    });
    using Vector=om::Array<const double,-1>;
    using Matrix=om::Array<const double,-1,-1>;
    auto side=[](const auto& a) {
        auto n=a.shape(0);
        om::check_rows(n,a);
        if (!n || n!=a.shape(1)) throw nb::value_error("Expected a nonempty square pupil or image");
        return n;
    };
    m.def("ordered_reference", [](Vector r,Vector opl,Vector amplitude,double z,double wave) {
        om::check_rows(r.size(),r,opl,amplitude);
        om::Owned<double> opd(r.size());
        om::Owned<om::radial::Complex> field(r.size());
        om::radial::reference(r.data(),opl.data(),amplitude.data(),r.size(),z,wave,opd.data(),field.data());
        return nb::make_tuple(opd.array(),field.array());
    });
    m.def("ordered_diffraction", [side](om::Array<om::radial::Complex,-1,-1> field,std::size_t workers) {
        const auto n=side(field);
        om::Owned<double> image(n,n);
        double peak;
        {
            nb::gil_scoped_release release;
            peak=om::radial::diffraction(field.data(),image.data(),n,workers);
        }
        return nb::make_tuple(image.array(),peak);
    });
    m.def("ordered_transfer", [side](Matrix image,double pixel,std::optional<double> strehl,bool full) {
        const auto n=side(image);
        auto out=om::radial::output();
        nb::gil_scoped_release release;
        if (strehl) om::radial::report(out,image.data(),n,pixel,*strehl,full);
        else om::radial::transfer(out,image.data(),n,pixel);
        return "{"+out.str()+"}";
    });
    m.def("ordered_tilt", [table](const std::vector<Table>& data,const std::vector<std::string>& names,
                                  const Column& waves,const Column& weights,const Column& offsets,
                                  double launch,double pupil,double distance,Angles field,std::size_t n,
                                  std::size_t workers) {
        if (n<32 || n>1024) throw nb::value_error("Expected 32 to 1024 samples");
        Tables tables;
        for (const auto& t : data) tables.push_back(table(t));
        om::Owned<double> psf(n,n);
        std::string report;
        {
            nb::gil_scoped_release release;
            report=om::radial::tilted(tables,names,waves,weights,offsets,launch,pupil,distance,field,n,workers,psf.data());
        }
        return nb::make_tuple(report,psf.array());
    });
    using Band=std::tuple<std::string,double,double,double,Vector,Vector,Vector,Vector,Vector>;
    m.def("ordered_imaging", [](const std::vector<Band>& bands,double distance,double entrance,const Column& weights,
                                const Column& offsets,std::size_t n,std::size_t workers) {
        if (n<32 || n>1024) throw nb::value_error("Expected 32 to 1024 samples");
        std::vector<om::radial::Spectrum> inputs;
        for (const auto& [name,wave,weight,dz,r,opl,amplitude,launch,transmission] : bands) {
            om::check_rows(r.size(),r,opl,amplitude,launch,transmission);
            if (r.size()<2) throw nb::value_error("Invalid pupil map");
            om::radial::Pupil p(r.size());
            p.distance=dz;
            std::copy_n(r.data(),r.size(),p.radius.data());
            std::copy_n(opl.data(),r.size(),p.opl.data());
            std::copy_n(amplitude.data(),r.size(),p.amplitude.data());
            std::copy_n(launch.data(),r.size(),p.launch.data());
            std::copy_n(transmission.data(),r.size(),p.transmission.data());
            inputs.push_back(om::radial::spectrum(name,wave,weight,std::move(p),entrance));
        }
        om::Owned<double> psf(n,n);
        std::string report;
        {
            nb::gil_scoped_release release;
            report=om::radial::imaging(inputs,distance,weights,offsets,n,workers,psf.data());
        }
        return nb::make_tuple(report,psf.array());
    });
    m.def("ordered_aberrations", [table](const std::vector<Table>& tables, double launch, double pupil,
                                         std::array<double,2> field) {
        std::vector<FieldData> values;
        for (const auto& t : tables) values.push_back(field_data(table(t),launch,pupil,field));
        std::vector<Aberrations> rows;
        for (const auto& value : values) rows.push_back(aberrations(value,values[values.size()/2]));
        return rows;
    });
    nb::class_<Design>(m, "OrderedDesign")
        .def(nb::new_([table](const std::string& json, const std::vector<Table>& data, std::size_t rays,
                              std::size_t batch,std::size_t workers,std::vector<Angles> fields) {
            Tables tables;
            for (const auto& t : data) tables.push_back(table(t));
            return new Design(optomech::prescription(optomech::parse_yaml(json)),std::move(tables),
                              rays,batch,workers,std::move(fields));
        }))
        .def_ro("initial",&Design::initial)
        .def("lenses", [](const Design& p,const Column& x) {
            return prescription_lenses(p.prescription_at(x));
        })
        .def("evaluate", [](const Design& p,const Column& x,bool derivatives) {
            Evaluation result;
            {
                nb::gil_scoped_release release;
                result=p.evaluate(x,derivatives);
            }
            om::Owned<double> out(result.data.size()/p.rows,p.rows);
            std::copy(result.data.begin(),result.data.end(),out.data());
            return nb::make_tuple(out.array(),p.objectives_json(result.measured));
        })
        .def("solve_v", [](const Design& p,bool trust,nb::object callback) {
            const bool observe=!callback.is_none();
            auto [x,report]=[&] {
                nb::gil_scoped_release release;
                if (!observe) return p.solve_v(trust);
                return solve_variant(p,[&](const VariantEvent& e) {
                    nb::gil_scoped_acquire lock;
                    nb::dict row;
                    row["event"]=e.kind;
                    row["iteration"]=e.iteration;
                    row["attempt"]=e.attempt;
                    row["values"]=e.x;
                    row["merit"]=e.merit;
                    row["damping"]=e.damping;
                    row["rejected"]=e.rejected;
                    if (e.reason) row["reason"]=e.reason;
                    if (std::isfinite(e.pred)) row["predicted_reduction"]=e.pred;
                    if (std::isfinite(e.rho)) row["agreement"]=e.rho;
                    if (std::string(e.kind)=="stop") row["stop"]=e.status;
                    callback(row);
                },trust);
            }();
            return nb::make_tuple(x,report);
        },nb::arg("trust")=false,"callback"_a=nb::none())
        .def("solve", [](const Design& p,nb::callable dot,nb::callable gradient,nb::callable factor,nb::object callback) {
            PythonAlgebra math{dot,gradient,factor};
            auto [x,report]=p.solve(math,[&](const char* event,int i,const Column& values,
                                            double merit,double damping,int rejected) {
                if (callback.is_none()) return;
                nb::dict row;
                row["event"]=event;
                row["iteration"]=i;
                row["values"]=values;
                row["merit"]=merit;
                row["damping"]=damping;
                row["rejected"]=rejected;
                callback(row);
            });
            return nb::make_tuple(x,report);
        },"dot"_a,"gradient"_a,"factor"_a,"callback"_a=nb::none());
    auto open_stop=[](std::vector<Face>& faces, std::size_t stop_index, double radius) {
        if (faces.size()<2 || stop_index>=faces.size()-1 || !std::isfinite(radius))
            throw nb::value_error("Expected a finite optical surface as aperture stop");
        // A converged solution on the rim can lie outside by the aiming tolerance.
        auto& stop=faces[stop_index];
        const double rim=radius+2e-12*std::max(1.,radius);
        stop.radius_sq=physics::square(rim);
        if (stop.profile) {
            auto p=std::make_shared<Asphere>(*stop.profile);
            p->f[physics::APRAD]=rim;
            stop.profile=p;
        }
    };
    using Slopes=om::Array<const double,-1,-1,3>;
    m.def("surface_reduce", [](Matrix rays,Slopes slopes,Coordinates center,double power,
                              std::optional<Matrix> mean,bool gram,std::size_t workers) {
        const auto n=rays.shape(0),m=slopes.shape(0);
        if (!workers || !n || !m || m>256 || rays.shape(1)!=9 || slopes.shape(1)!=n ||
            !(power>0) || (mean && (mean->shape(0)!=m || mean->shape(1)!=3)))
            throw nb::value_error("Invalid surface reduction dimensions or power");
        om::check_rows(n,rays);
        om::check_rows(m,slopes);
        if (mean) om::check_rows(m,*mean);
        om::Owned<double> out(m,mean ? (gram ? m+1 : 1) : 3);
        {
            nb::gil_scoped_release release;
            if (mean) surface::normal(rays.data(),slopes.data(),n,m,center[0],center[1],power,
                                      mean->data(),gram,out.data(),workers);
            else surface::moments(rays.data(),slopes.data(),n,m,center[0],center[1],out.data(),workers);
        }
        return out.array();
    },"rays"_a.noconvert(),"slopes"_a.noconvert(),"center"_a,"power"_a,"mean"_a,"gram"_a,"workers"_a=1);
    using Change=std::tuple<std::size_t,int,double>;
    m.def("model_glass_gradient", [](double nd,double vd,double wavelength) {
        using om::ad::Dual;
        const double d=wavelength/1000-.5875618;
        if (!(nd>1 && vd>0 && 1+2.5*d>0)) throw nb::value_error("Invalid model glass or wavelength");
        return Coordinates{optomech::buchdahl(Dual(nd,1),Dual(vd),d).derivative,
                           optomech::buchdahl(Dual(nd),Dual(vd,1),d).derivative};
    });
    m.def("surface_focal_gradient", [table](Table data,const Column& a2,const Mirrors& mirrors,
                                             const std::vector<Change>& changes,bool back) {
        if (data.shape(0)<2) throw nb::value_error("Expected a surface table");
        const auto faces=table(data,true,a2,mirrors);
        Column gradient;
        for (auto [index,kind,scale]:changes) {
            auto v=surface::variable(faces,index,kind,scale);
            om::ad::Dual y=1,slope=0;
            surface::paraxial(faces,v,faces.size()-1,y,slope);
            if (slope.value==0.) throw nb::value_error("Afocal system");
            gradient.push_back(((back ? y : om::ad::Dual(1)) / (0-slope)).derivative);
        }
        return gradient;
    });
    m.def("surface_bundle", [table,open_stop](Table data,double launch,double distance,double pupil,
              double power,Coordinates field,std::size_t stop,bool iterative,const Column& a2,
              const Mirrors& mirrors,const Column& throughput,std::size_t count,std::size_t batch,
              std::size_t workers,const std::vector<Change>& changes,std::optional<Matrix> points,
              std::optional<Matrix> cached,bool save,std::size_t offset,std::size_t total,
              std::size_t group,std::optional<std::size_t> dependent,const Column& dc,
              bool full,bool vignette,const Frames& frames,std::optional<Matrix> motions,
              std::optional<Matrix> launches) -> nb::object {
        if (!total) total=count;
        if (!count || count>5000000 || !batch || !workers || changes.empty() || changes.size()>256 ||
            !group || group>64 || total>5000000 || offset>total || count>total-offset ||
            count*changes.size()>4000000 || (!launches && (data.shape(0)<2 || stop>=data.shape(0)-1)) ||
            !(distance>0 && pupil>0 && power>0))
            throw nb::value_error("Invalid surface bundle dimensions or launch");
        const auto stride=6*changes.size();
        if (bool(motions)!=!frames.empty() || ((motions || vignette || launches) && !full) ||
            (full && (save || cached)) || (motions && motions->shape(1)!=stride) ||
            (launches && (launches->shape(1)!=6 || !motions || iterative || stop)))
            throw nb::value_error("Invalid differential path inputs");
        if (motions) om::check_rows(data.shape(0),*motions);
        if (launches) om::check_rows(count,*launches);
        auto faces=table(data,true,a2,mirrors,throughput,frames);
        const auto radius=iterative ? data(stop,2) : 0.;
        if (iterative) open_stop(faces,stop,radius);
        std::size_t first=faces.size();
        std::vector<surface::Variable> vars;
        bool coupled=dependent.has_value();
        if (dependent) {
            if (*dependent>=faces.size()-1 || dc.size()!=changes.size())
                throw nb::value_error("Invalid dependent curvature");
            first=*dependent;
        }
        for (auto [index,kind,scale]:changes) {
            auto v=surface::variable(faces,index,kind,scale);
            if (dependent) {
                v.dependent=*dependent;
                v.dc=dc[vars.size()];
            }
            coupled|=kind==surface::glass;
            first=std::min(first,index);
            vars.push_back(v);
        }
        if (((save || cached) && first<=stop) ||
            (cached && (save || cached->shape(1)!=8)) || (points && points->shape(1)!=2))
            throw nb::value_error("Inconsistent stop or prefix for surface derivatives");
        if (cached) om::check_rows(count,*cached);
        if (points) {
            om::check_rows(count,*points);
            for (std::size_t i=0;i<count;++i) {
                const auto x=(*points)(i,0),y=(*points)(i,1);
                if (!(x*x+y*y<=1.+1e-14)) throw nb::value_error("Expected points within unit pupil disk");
            }
        }
        const std::size_t outputs=full ? 7 : 3;
        om::Owned<double> rays(count,9),columns(count*vars.size(),outputs),prefix(save ? count : 0,8);
        bool ok;
        {
            nb::gil_scoped_release release;
            // Every group starts at the same earliest changed face. Never
            // reuse a prefix that could depend on a different group.
            ok=true;
            for (std::size_t j=0;j<vars.size() && ok;j+=group) {
                const std::vector<surface::Variable> part(vars.begin()+j,vars.begin()+std::min(j+group,vars.size()));
                const double* prior=cached ? cached->data() : (save && j ? prefix.data() : nullptr);
                const auto trace=full ? surface::bundle<true,true> :
                                 coupled ? surface::bundle<true> : surface::bundle<false>;
                const surface::Path path{motions ? motions->data()+6*j : nullptr,stride,
                                         launches ? launches->data() : nullptr,vignette};
                ok=trace(faces,part,launch,distance,pupil,power,field,stop,radius,
                    points ? points->data() : nullptr,count,std::min(count,batch),std::min(workers,std::size_t(256)),
                    full ? 0 : first,prior,save && !j ? prefix.data() : nullptr,rays.data(),
                    columns.data()+outputs*j*count,offset,total,path);
            }
        }
        if (!ok) return nb::none();
        return nb::make_tuple(rays.array(),columns.array(),prefix.array());
    },"data"_a.noconvert(),"launch"_a,"distance"_a,"pupil"_a,"power"_a,"field"_a,"stop"_a,
      "iterative"_a,"a2"_a,"mirrors"_a,"throughput"_a,"count"_a,"batch"_a,"workers"_a,"changes"_a,
      "points"_a=nb::none(),"cached"_a=nb::none(),"save"_a=false,
      "offset"_a=0,"total"_a=0,"group"_a=64,"dependent"_a=nb::none(),"dc"_a=Column{},
      "full"_a=false,"vignette"_a=false,"frames"_a=Frames{},"motions"_a=nb::none(),"launches"_a=nb::none());
    m.def("ordered_trace", [table,open_stop](Table data, double launch, double pupil,
                              double power, double wavelength, std::size_t rays, std::size_t batch,
                              std::size_t workers, std::size_t offset, bool detailed,
                              std::optional<nb::tuple> image, std::array<double,2> field_deg,bool geometry_only,
                              std::optional<double> object_distance, std::size_t stop_index,
                              const Column& a2,const Mirrors& mirror,const Column& throughput,const Frames& frames,
                              bool iterative,std::optional<Matrix> samples,bool aim_detail,double aiming_radius,
                              const Shapes& shapes) {
        if (!rays || rays > 100000000 || ((detailed || aim_detail || samples) && rays > 5000000))
            throw nb::value_error("Invalid sequential ray count");
        if (!object_distance && (iterative || stop_index || !a2.empty() || !mirror.empty() || !throughput.empty() || !frames.empty()))
            object_distance=physics::Infinity;
        if (object_distance && !(*object_distance>0))
            throw nb::value_error("Expected a positive object distance or infinity");
        auto faces=table(data,object_distance.has_value(),a2,mirror,throughput,frames,shapes);
        if (aim_detail && !iterative) throw nb::value_error("Aiming diagnostics require iterative aiming");
        double radius=0.;
        if (iterative) {
            if (faces.size()<2 || stop_index>=faces.size()-1)
                throw nb::value_error("Expected an optical surface as aperture stop");
            const auto aperture=data(stop_index,2);
            radius=aiming_radius ? aiming_radius : aperture;
            if (!(radius>0 && std::isfinite(radius)))
                throw nb::value_error("Expected a finite optical surface as aperture stop");
            // An inferred pupil defines target coordinates only. Respect
            // any independent physical stop, including an unrestricted one.
            if (std::isfinite(aperture)) open_stop(faces,stop_index,aperture);
        }
        std::vector<Coordinates> points;
        if (samples) {
            if (samples->shape(0)!=rays || samples->shape(1)!=2)
                throw nb::value_error("Expected one normalized pupil pair per ray");
            points.reserve(rays);
            for (std::size_t i=0; i<rays; ++i) {
                const double u=(*samples)(i,0), v=(*samples)(i,1);
                if (!(u*u+v*v<=1.+1e-14)) throw nb::value_error("Expected points within unit pupil disk");
                points.push_back({u,v});
            }
        }
        auto pixels = image ? optomech::make_image(*image) : optomech::Image{};
        om::Owned<double> detail(detailed ? rays : 0, 9);
        om::Owned<double> aiming(aim_detail ? rays : 0,9);
        Summary s;
        {
            nb::gil_scoped_release release;
            auto run=geometry_only ? trace<true> : trace<false>;
            s = run(faces, launch, pupil, power, wavelength, rays, batch, workers,
                      detailed ? detail.data() : nullptr, image ? &pixels : nullptr, offset, nullptr, nullptr,
                      field_deg,points.empty() ? nullptr : points.data(),{},object_distance,stop_index,
                      radius,aim_detail ? aiming.data() : nullptr);
        }
        const auto [w, x, y, rms, mean_opl] = s.metrics();
        auto result=nb::make_tuple(s.counts[detected], s.counts[clipped], s.counts[missed], s.counts[tir],
                              w, x, y, rms, mean_opl, optomech::finish_image(pixels),
                              detail.array());
        if (!iterative) return result;
        return nb::make_tuple(result,s.failed,s.max_iterations,s.max_residual,aiming.array(),s.recovered);
    }, "faces"_a.noconvert(), "launch"_a, "pupil"_a, "power"_a, "wavelength"_a, "rays"_a,
       "batch"_a, "workers"_a, "offset"_a, "detailed"_a=false, "image"_a=nb::none(),
       "field_deg"_a=std::array<double,2>{},"geometry_only"_a=false, "object_distance"_a=nb::none(),
       "stop_index"_a=0,"a2"_a=Column{},"mirror"_a=Mirrors{},"throughput"_a=Column{},"frames"_a=Frames{},
       "iterative"_a=false,"samples"_a=nb::none(),"aim_detail"_a=false,"aiming_radius"_a=0.,"shapes"_a=Shapes{});
}
