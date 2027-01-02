#include "tolerancing/tolerance.h"
#include "bindings/optimize_bind.h"
#include "tracing/geometric.h"
#include "reports/ghost_report.h"
#include "bindings/image_bind.h"
#include "scene/records.h"
#include "reports/report.h"
#include "tracing/spot.h"
#include "bindings/owned.h"
#include <map>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace optomech;
using Column = om::Array<const double, -1>;

void bind_geometric(nb::module_& m) {
    using tolerance::Study;
    m.def("tolerance_report", &tolerance::render_report, nb::call_guard<nb::gil_scoped_release>());
    nb::class_<Study>(m, "ToleranceStudy")
        .def("search", &Study::search, nb::call_guard<nb::gil_scoped_release>())
        .def("run", &Study::run, nb::arg("samples"), nb::arg("seed"), nb::arg("first"), nb::arg("details"),
             nb::arg("workers"), nb::arg("compensate")=false, nb::call_guard<nb::gil_scoped_release>());
    m.def("prepare_tolerance", [](const std::string& text, nb::callable part, nb::callable material) {
        Records records([&](const std::string& key){return nb::cast<std::string>(part(key));},
                        [&](const std::string& key){return nb::cast<std::string>(material(key));});
        return Study(parse_scene_yaml(text), records);
    });
    m.def("design_barrel", [](const std::string& text,nb::callable part,nb::callable material,
                              std::size_t rays,const std::vector<std::array<double,2>>& fields,std::size_t workers) {
        Records records([&](const std::string& key){return nb::cast<std::string>(part(key));},
                        [&](const std::string& key){return nb::cast<std::string>(material(key));});
        auto p=prescription(parse_yaml(text));
        if (!p.barrel || p.barrel->thermal_plan.empty()) throw std::invalid_argument("missing thermal design plan");
        auto report=Study::design_barrel(p,records,rays,fields,workers);
        return nb::make_tuple(p.json(),report);
    });
    m.def("thermal", [](const std::string& text, nb::callable part, nb::callable material) {
        Records records([&](const std::string& key){return nb::cast<std::string>(part(key));},
                        [&](const std::string& key){return nb::cast<std::string>(material(key));});
        Study study(parse_scene_yaml(text),records,true);
        nb::gil_scoped_release release;
        return study.sweep();
    });
    bind_damped_search(m);
    m.def("default_depths", &default_depths);
    using namespace nb::literals;
    m.def("missed_message", &missed_message);
    m.def("stop_message", &stop_message);
    m.def("clipped_message", &clipped_message);
    m.def("inline_optimize", [](std::string text, nb::callable part, nb::callable material,
                                 std::size_t workers, const std::string& mode, int maximum, bool installed) {
        Records records([&](const std::string& key){return nb::cast<std::string>(part(key));},
                        [&](const std::string& key){return nb::cast<std::string>(material(key));});
        auto root=parse_scene_yaml(text);
        auto report=inline_optimize(root, records, workers, mode, maximum, &text, installed);
        return nb::make_tuple(report,text);
    });
    m.def("ghost_summary", [](Column x,Column y,Column w,om::Array<const physics::I,-1> orders,
                              om::Array<const physics::I,-1,2> via,int order,const std::vector<std::string>& names,
                              double power,double rms,const std::string& detector,bool alerts) {
        om::check_rows(w.size(),x,y,orders,via);
        Spot signal;
        signal.power=power;
        signal.rms=rms;
        GhostPaths paths;
        for (std::size_t i=0;i<w.size();++i)
            paths.add(x.data()[i],y.data()[i],w.data()[i],orders.data()[i],{via.data()[2*i],via.data()[2*i+1]});
        std::vector<std::string> notes,details;
        auto report=paths.report(order,names,signal,detector,detector.empty() ? nullptr : &notes,
                                 alerts ? &details : nullptr);
        return nb::make_tuple(report,notes,details);
    });
    m.def("inline_report", [](const std::string& text, nb::callable part, nb::callable material,
                               std::size_t workers, bool primitives) {
        Records records([&](const std::string& key){return nb::cast<std::string>(part(key));},
                        [&](const std::string& key){return nb::cast<std::string>(material(key));});
        return inline_report(parse_scene_yaml(text), records, workers, primitives);
    });
    m.def("image_edges", [](double center, double size, std::size_t n) {
        if (n > 16384) throw nb::value_error("Too many image bins");
        om::Owned<double> edges(n+1);
        image_edges(center,size,n,edges.data());
        return edges.array();
    });
    m.def("normalize_image", [](om::Array<double,-1,-1> image, double area) {
        om::check_rows(image.shape(0), image);
        auto [power,peak] = normalize_image(image.data(), image.size(), area);
        return nb::make_tuple(power,peak);
    }, "image"_a.noconvert(), "area"_a);
    m.def("bin_power", [](Column x, Column y, Column w, om::Array<const Image::I,-1> ray,
                          Column nm, om::Array<const double,-1,3> dir, nb::tuple request) {
        om::check_rows(w.size(),x,y,w,ray,nm,dir);
        const auto image = make_image(request);
        nb::gil_scoped_release release;
        return bin_power(w.size(),x.data(),y.data(),w.data(),ray.data(),nm.data(),dir.data(),image);
    });
    m.def("geometric_image", [](const std::string& text, nb::callable part, nb::callable material,
                                 const std::string& detector, const std::vector<std::string>& options,
                                 std::size_t workers) {
        Records records([&](const std::string& key){return nb::cast<std::string>(part(key));},
                        [&](const std::string& key){return nb::cast<std::string>(material(key));});
        auto scene = build_scene(parse_yaml(text), records, LaunchMode::Batched);
        nb::gil_scoped_release release;
        return geometric_image(std::move(scene), detector, options, workers);
    });
    m.def("geometric_report", [](const std::string& text, nb::callable part, nb::callable material,
                                  bool hits, std::size_t workers, std::optional<int> ghosts, bool no_field) {
        Records records([&](const std::string& key){return nb::cast<std::string>(part(key));},
                        [&](const std::string& key){return nb::cast<std::string>(material(key));});
        auto scene = build_scene(parse_yaml(text), records);
        nb::gil_scoped_release release;
        return geometric_report(std::move(scene), {hits, no_field, ghosts}, workers);
    });
    m.def("dispersion", [](int formula, const std::vector<double>& c, Column w) {
        check_formula(formula, c.size());
        om::check_rows(w.size(),w);
        om::Owned<double> out(w.size());
        for (std::size_t i=0;i<w.size();++i) out[i]=dispersion(formula,c,w(i));
        return out.array();
    });
    using Ids = om::Array<const std::int64_t, -1>;
    m.def("grouped_sums", [](Ids a, Ids b, Column w) {
        om::check_rows(w.size(), a, b, w);
        using Key = std::pair<std::int64_t, std::int64_t>;
        std::map<Key, std::pair<std::size_t, double>> sums;
        {
            nb::gil_scoped_release release;
            for (std::size_t i = 0; i < w.size(); ++i) {
                auto &item = sums[{a(i), b(i)}];
                ++item.first;
                item.second += w(i);
            }
        }
        nb::list out;
        for (const auto &[key, value] : sums)
            out.append(nb::make_tuple(nb::make_tuple(key.first,key.second),value.first,value.second));
        return out;
    });
    m.def("source_rows", [](Ids ids, Ids starts) {
        om::check_rows(ids.size(), ids);
        om::check_rows(starts.size(), starts);
        if (!starts.size() || !std::is_sorted(starts.data(), starts.data()+starts.size()))
            throw nb::value_error("Expected sorted source offsets");
        std::vector<std::vector<std::int64_t>> groups(starts.size());
        {
            nb::gil_scoped_release release;
            for (std::size_t i=0; i<ids.size(); ++i) {
                auto past = std::upper_bound(starts.data(),starts.data()+starts.size(),ids(i));
                if (past == starts.data()) throw std::invalid_argument("Invalid launch id");
                groups[past-starts.data()-1].push_back(i);
            }
        }
        nb::list out;
        for (const auto &rows : groups) {
            om::Owned<std::int64_t> indices(rows.size());
            std::copy(rows.begin(), rows.end(), indices.data());
            out.append(indices.array());
        }
        return out;
    });
    m.def("measure_direction", [](om::Array<const double,-1,3> d, Column w) {
        om::check_rows(w.size(),d,w);
        nb::gil_scoped_release release;
        double power = reduction::sum(0,w.size(),[&](auto i){ return w(i); });
        return measure_direction(w.size(),d.data(),w.data(),power,false).mean;
    });
    m.def("measure_position", [](Column x, Column y, Column w, bool radii) {
        om::check_rows(w.size(),x,y,w);
        nb::gil_scoped_release release;
        auto s=measure_position(w.size(),x.data(),y.data(),w.data(),radii);
        return std::make_tuple(s.x,s.y,s.rms,s.power);
    });
    m.def("spot_deviations", [](Column x, Column y, Column w) {
        om::check_rows(w.size(),x,y,w);
        om::Owned<double> out(w.size(),2);
        {
            nb::gil_scoped_release release;
            auto s=measure_position(w.size(),x.data(),y.data(),w.data(),false);
            for (std::size_t i=0;i<w.size();++i) {
                out[2*i]=x(i)-s.x;
                out[2*i+1]=y(i)-s.y;
            }
        }
        return out.array();
    });
    m.def("ray_report", [](Column x, Column y, om::Array<const double,-1,3> d, Column w, Column opl,
                           Column nm, std::size_t count, bool fit) {
        om::check_rows(w.size(),x,y,d,w,opl,nm);
        nb::gil_scoped_release release;
        auto r=ray_report(w.size(),x.data(),y.data(),d.data(),w.data(),opl.data(),nm.data(),fit);
        return ray_json(count,r,fit && r.waves.has_value());
    });
}
