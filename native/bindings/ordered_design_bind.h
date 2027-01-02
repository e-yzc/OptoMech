#pragma once
#include "sequential/ordered_design.h"
#include "sequential/ordered_variant.h"
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include "bindings/image_bind.h"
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

template<class Table,class Convert>
void bind_design(nb::module_& m,Convert table) {
    using namespace om::ordered;
    using namespace nb::literals;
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
}
} // namespace
