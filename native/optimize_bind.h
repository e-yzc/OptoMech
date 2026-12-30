#pragma once

#include "damped_search.h"
#include "poll.h"
#include "owned.h"
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

inline void bind_damped_search(nanobind::module_& m) {
    namespace nb = nanobind;
    using Column = om::Array<const double,-1>;
    m.def("design_poll", [](const std::vector<double>& initial, const std::vector<double>& best, bool valid,
                             int maximum, double tolerance, nb::callable evaluate, nb::callable rotate) {
        using namespace optomech::optimization;
        if (initial.empty() || best.empty()) throw nb::value_error("Missing design variables or rank");
        auto trial=[&](const Point& p) {return nb::cast<std::pair<Rank,std::string>>(evaluate(p));};
        auto basis=[&] {return nb::cast<Point>(rotate());};
        auto result=poll(initial, best, valid, maximum, tolerance, trial, basis);
        return std::make_tuple(result.x,result.status,result.iterations);
    });
    m.def("placement_search", [](Column initial, Column lo, Column hi, Column scale, double merit,
                                  std::int64_t maximum, nb::callable linearize, nb::callable solve,
                                  nb::callable evaluate, nb::callable affordable, nb::callable accept,
                                  nb::callable rejected) {
        const auto n=initial.size();
        om::check_rows(n,initial,lo,hi,scale);
        std::vector<double> x(initial.data(),initial.data()+n);
        std::vector<double> history{merit};
        double damping=1e-3;
        std::string status="iteration_limit";
        // The callbacks keep optical trials and Jacobians in their original
        // representation. Only the step and candidate coordinates cross here.
        auto step=[&](double d) {
            auto values=solve(d);
            auto column=nb::cast<Column>(values);
            om::check_rows(column.size(),column);
            return std::vector<double>(column.data(),column.data()+column.size());
        };
        std::vector<double> candidate;
        auto score=[&](const auto& trial) {
            candidate=trial;
            om::Owned<double> out(n);
            std::copy(trial.begin(),trial.end(),out.data());
            return nb::cast<double>(evaluate(out.array()));
        };
        auto budget=[&] {return nb::cast<bool>(affordable(1));};
        for (std::int64_t i=0;i<maximum;++i) {
            if (history.back()<1e-12) {status="converged";break;}
            if (!nb::cast<bool>(affordable(0))) {status="ray_limit";break;}
            auto model=linearize(history.back());
            if (nb::isinstance<nb::str>(model)) {status=nb::cast<std::string>(model);break;}
            auto free=nb::cast<om::Array<const bool,-1>>(model);
            om::check_rows(n,free);
            const auto result=optomech::optimization::search(n,x.data(),lo.data(),hi.data(),scale.data(),
                free.data(),damping,history.back(),false,step,score,budget);
            if (!result.accepted) {
                if (result.limited) status="ray_limit";
                else if (result.trials && nb::cast<int>(rejected())==result.trials) status="collision_limit";
                else status=result.trials && !result.finite ? "numerical_error" : "converged";
                break;
            }
            accept();
            x.swap(candidate);
            damping=result.damping;
            const double gain=history.back()-result.score;
            history.push_back(result.score);
            if (gain<1e-9*std::max(result.score,1e-9)) {status="converged";break;}
        }
        return std::make_pair(history,status);
    });
}
