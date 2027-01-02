#pragma once

#include "optimization/bench_design.h"
#include "bindings/poll.h"
#include "bindings/owned.h"
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

inline void bind_damped_search(nanobind::module_& m) {
    namespace nb = nanobind;
    using Column = om::Array<const double,-1>;
    m.def("holds_target", [](Column r,Column g,bool quadratic) {
        om::check_rows(r.size(),r,g);
        return optomech::optimization::holds_target(r.data(),g.data(),r.size(),quadratic);
    });
    m.def("design_poll", [](const std::vector<double>& initial, const std::vector<double>& best, bool valid,
                             int maximum, double tolerance, nb::callable evaluate, nb::callable rotate,
                             nb::callable measures, nb::callable batch, bool model) {
        using namespace optomech::optimization;
        if (initial.empty() || best.empty()) throw nb::value_error("Missing design variables or rank");
        auto trial=[&](const Point& p) {return nb::cast<std::pair<Rank,std::string>>(evaluate(p));};
        auto basis=[&] {return nb::cast<Point>(rotate());};
        auto values=[&](const Point& p) {return nb::cast<Point>(measures(p));};
        auto prepare=[&](const std::vector<Point>& points) {batch(points);};
        auto result=poll(initial, best, valid, maximum, tolerance, trial, basis,values,prepare,model);
        return std::make_tuple(result.x,result.status,result.iterations);
    });
    m.def("bench_step",&optomech::optimization::bench_step);
    m.def("placement_search", [](Column initial, Column lo, Column hi, Column scale, double merit,
                                  std::int64_t maximum, nb::callable linearize, nb::callable solve,
                                  nb::callable evaluate, nb::callable affordable, nb::callable accept,
                                  nb::callable rejected) {
        const auto n=initial.size();
        om::check_rows(n,initial,lo,hi,scale);
        std::vector<double> x(initial.data(),initial.data()+n);
        auto model=[&](double current,bool* free) -> std::string {
            auto result=linearize(current);
            if (nb::isinstance<nb::str>(result)) return nb::cast<std::string>(result);
            auto mask=nb::cast<om::Array<const bool,-1>>(result);
            om::check_rows(n,mask);
            std::copy_n(mask.data(),n,free);
            return {};
        };
        // The callbacks keep optical trials and Jacobians in their original
        // representation. Only the step and candidate coordinates cross here.
        auto step=[&](double d) {
            return nb::cast<std::pair<std::vector<double>,double>>(solve(d));
        };
        auto score=[&](const auto& trial) {
            om::Owned<double> out(n);
            std::copy(trial.begin(),trial.end(),out.data());
            return nb::cast<double>(evaluate(out.array()));
        };
        return optomech::optimization::placement_search(std::move(x),lo.data(),hi.data(),scale.data(),
            merit,maximum,model,step,score,[&](int count){return nb::cast<bool>(affordable(count));},
            [&]{accept();},[&]{return nb::cast<int>(rejected());});
    });
}
