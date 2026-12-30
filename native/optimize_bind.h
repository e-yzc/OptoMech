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
    m.def("damped_search", [](Column x, Column lo, Column hi, Column scale, om::Array<const bool,-1> free,
                              double damping, double merit, bool prescription, nb::callable solve,
                              nb::callable evaluate, nb::object affordable) {
        om::check_rows(x.size(),x,lo,hi,scale,free);
        // The parent solver owns the factorization and the optical model.
        // The native loop needs only the free components and each trial score.
        auto step=[&](double d) {
            auto column=nb::cast<Column>(solve(d));
            om::check_rows(column.size(),column);
            return std::vector<double>(column.data(),column.data()+column.size());
        };
        auto score=[&](const auto& trial) {
            om::Owned<double> out(trial.size());
            std::copy(trial.begin(),trial.end(),out.data());
            return nb::cast<double>(evaluate(out.array()));
        };
        auto budget=[&] { return affordable.is_none() || nb::cast<bool>(affordable()); };
        auto result=optomech::optimization::search(x.size(),x.data(),lo.data(),hi.data(),scale.data(),
                                                   free.data(),damping,merit,prescription,step,score,budget);
        return std::make_tuple(result.accepted,result.limited,result.trials,result.finite,result.damping,result.score);
    });
}
