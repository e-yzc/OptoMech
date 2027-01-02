#include "wave/field_refinement.h"
#include "wave/scalar_grid.h"
#include "wave/scalar_relay.h"
#include "bindings/owned.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

template<class T>
static void grids(nb::module_& m) {
    using namespace nb::literals;
    using namespace optomech::scalar;
    m.def("field_fourier", [](om::Array<const T,-1,-1> field, om::Array<const double,-1> x,
                              om::Array<const double,-1> f, std::size_t workers) {
        auto n=x.shape(0), count=f.shape(0);
        om::check_rows(n,x,field);
        om::check_rows(count,f);
        if (n<2 || n>2048 || count<2 || count>2048 || field.shape(1)!=n || !workers)
            throw nb::value_error("Invalid Fourier grid");
        om::Owned<Complex> out(count,count);
        {
            nb::gil_scoped_release release;
            fourier(field.data(),out.data(),x.data(),f.data(),n,count,workers);
        }
        return out.array();
    }, "field"_a.noconvert(), "x"_a.noconvert(), "frequencies"_a.noconvert(), "workers"_a);
    m.def("scaled_step", [](om::Array<const T,-1,-1> field, std::size_t count, double width,
                            double target, double z, double wavelength, std::size_t workers) {
        auto n=field.shape(0);
        om::check_rows(n,field);
        if (n<8 || n>2048 || count<8 || count>2048 || field.shape(1)!=n || !workers ||
            !(width>0 && target>0 && z>0 && wavelength>0))
            throw nb::value_error("Invalid Fresnel grid");
        om::Owned<Complex> out(count,count);
        FresnelCheck result;
        {
            nb::gil_scoped_release release;
            result=scaled(field.data(),out.data(),n,count,width,target,z,wavelength,workers);
        }
        return nb::make_tuple(out.array(),result.aliased,result.error,result.quartic);
    }, "field"_a.noconvert(), "samples"_a, "width"_a, "target"_a, "distance"_a, "wavelength"_a, "workers"_a);
}

void bind_physical(nb::module_& m) {
    using namespace nb::literals;
    using namespace optomech::physical;
    nb::class_<Refinement>(m,"PhysicalRefinement")
        .def(nb::init<double,std::size_t>())
        .def("step",[](Refinement& check,nb::dict report,bool unresolved){
            GridSample grid;
            grid.solver=nb::cast<std::string>(report["solver"]);
            grid.input=nb::cast<double>(report["input_power"]);
            grid.pitch=nb::cast<double>(report["pitch_mm"]);
            grid.unresolved=unresolved || report.contains("coupling_error");
            for (auto key:Refinement::powers)
                if (report.contains(key)) grid.values[key]=nb::cast<double>(report[key]);
            if (report.contains("centroid_mm")) {
                grid.spot=true;
                grid.centroid=nb::cast<std::array<double,2>>(report["centroid_mm"]);
                grid.width=nb::cast<std::array<double,2>>(report["d4sigma_mm"]);
            }
            auto next=check.step(nb::cast<std::size_t>(report["samples"]),grid);
            if (!next) {
                nb::dict result;
                result["converged"]=check.converged;
                result["tolerance"]=check.tolerance;
                result["max_samples"]=check.limit;
                result["samples"]=check.history;
                result["changes"]=check.changes;
                result["error"]=check.error;
                report["convergence"]=result;
                if (!check.converged) {
                    nb::cast<nb::list>(report["diagnostics"]).append(Refinement::failure);
                    if (report.contains("coupling")) {
                        for (auto key:Refinement::coupling) report.attr("pop")(key,nb::none());
                        report["coupling_error"]=Refinement::failure;
                    }
                }
            }
            return next;
        });
    grids<double>(m);
    grids<std::complex<double>>(m);
    m.def("radial_projection", [](om::Array<const double,5,-1> map,
                                   om::Array<const std::complex<double>,-1,-1> beam,
                                   std::size_t n,double pitch,double wave,double waist,double power,
                                   double dx,double dy,double target,std::size_t workers){
        using namespace optomech::scalar;
        const auto count=map.shape(1);
        om::check_rows(5,map);
        const bool reverse=target>0;
        om::check_rows(reverse ? n : 0,beam);
        if (count<2 || count>65536 || n<8 || n>2048 || (reverse && beam.shape(1)!=n) ||
            !(pitch>0 && wave>0 && (reverse ? waist>=0 : waist>0)) || !workers)
            throw nb::value_error("Invalid radial projection");
        const auto r=map.data();
        Radial pupil{r,r+count,r+2*count,r+3*count,r+4*count,count,wave};
        om::Owned<Complex> out(n,n);
        std::array<double,2> result;
        {
            nb::gil_scoped_release release;
            result=project(pupil,reverse ? nullptr : out.data(),reverse ? beam.data() : nullptr,
                           n,pitch,waist,power,dx,dy,workers);
            if (reverse) focus(pupil,beam.data(),out.data(),n,pitch,target,workers);
        }
        return nb::make_tuple(out.array(),result[0],result[1]);
    }, "map"_a.noconvert(), "beam"_a.noconvert(), "n"_a, "pitch"_a, "wave"_a, "waist"_a, "power"_a,
       "dx"_a, "dy"_a, "target"_a, "workers"_a);
    m.def("scalar_launch", [](std::size_t n, double pitch, double power, double radius,
                             double phase, bool gaussian, std::size_t workers) {
        if (!n || n>2048 || !(radius>0) || !(pitch>0) || !(power>=0) || !workers)
            throw nb::value_error("Invalid source grid");
        om::Owned<std::complex<double>> out(n,n);
        {
            nb::gil_scoped_release release;
            optomech::scalar::launch(out.data(),n,pitch,power,radius,phase,gaussian,workers);
        }
        return out.array();
    });
    m.def("ideal_phase", [](om::Array<const double,-1,-1> x, om::Array<const double,-1,-1> y,
                           double focal, double nm) {
        const auto n=x.shape(0);
        om::check_rows(n,x,y);
        if (!n || n>2048 || x.shape(1)!=n || y.shape(1)!=n || !focal || !(nm>0))
            throw nb::value_error("Invalid ideal phase grid");
        om::Owned<double> out(n,n);
        {
            nb::gil_scoped_release release;
            for (std::size_t i=0;i<n*n;++i)
                out[i]=optomech::scalar::lens_phase(x.data()[i],y.data()[i],focal,nm);
        }
        return out.array();
    }, "x"_a.noconvert(), "y"_a.noconvert(), "focal"_a, "nm"_a);
    m.def("angular_step", [](om::Array<const std::complex<double>, -1, -1> input, std::size_t size,
                              double phase, double ratio, double distance, double width, std::size_t workers) {
        const auto n = input.shape(0);
        om::check_rows(input.shape(1),input);
        if (n<8 || n>size || size>2048 || !workers)
            throw nb::value_error("Expected a square grid and padding to at most 2048 samples");
        om::Owned<std::complex<double>> out(n,n);
        optomech::scalar::Sampling s;
        {
            nb::gil_scoped_release release;
            s=optomech::scalar::advance(input.data(),out.data(),n,size,phase,ratio,distance,width,workers);
        }
        return nb::make_tuple(out.array(),s.spectrum.high,s.spectrum.wrapped,s.spectrum.evanescent,s.edge);
    }, "input"_a.noconvert(), "size"_a, "phase"_a, "ratio"_a, "distance"_a, "width"_a, "workers"_a);
}
