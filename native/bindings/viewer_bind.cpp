#include "bindings/owned.h"
#include "tracing/viewer.h"

namespace nb = nanobind;
namespace {
using om::viewer::Index;
using Indices = om::Array<const Index, -1>;
using Points = om::Array<const double, -1, 3>;

using Status = om::Array<const std::int8_t, -1>;
using Clipped = om::Array<const std::int32_t, -1>;

void checked_rows(Indices rows, std::size_t n) {
    om::check_rows(rows.size(), rows);
    for (std::size_t i=0; i<rows.size(); ++i)
        if (rows(i)<0 || std::size_t(rows(i))>=n) throw nb::value_error("Invalid segment row");
}

auto viewer_fates(Indices ray, Indices bounce, Points start, Points end, Status status, Clipped clip,
                  Indices rows) {
    om::check_rows(ray.size(), ray, bounce, start, end, status, clip);
    checked_rows(rows, ray.size());
    om::Owned<unsigned char> out(rows.size());
    {
        nb::gil_scoped_release release;
        om::viewer::fates(ray.data(),bounce.data(),start.data(),end.data(),status.data(),
                          clip.data(),rows.data(),rows.size(),out.data());
    }
    return out.array();
}

auto viewer_branches(Indices ray, Indices bounce, Indices surface, Status status, Indices rows, Indices multi) {
    om::check_rows(ray.size(),ray,bounce,surface,status);
    om::check_rows(multi.size(),multi);
    checked_rows(rows,ray.size());
    std::vector<Index> links;
    {
        nb::gil_scoped_release release;
        links = om::viewer::branch_rows(ray.data(),bounce.data(),surface.data(),status.data(),
                                        rows.data(),rows.size(),multi.data(),multi.size());
    }
    om::Owned<Index> out(links.size());
    std::copy(links.begin(),links.end(),out.data());
    return out.array();
}

void pack_line(double *line, const double *start, const double *end, double channel) {
    std::copy_n(start, 3, line);
    std::copy_n(end, 3, line + 3);
    line[6] = channel;
}

nb::tuple viewer_ghosts(Indices ray, Indices surface, Indices order, Points start, Points end,
                        Indices ids, std::size_t cap) {
    om::check_rows(ray.size(), ray, surface, order, start, end);
    om::check_rows(ids.size(), ids);
    om::viewer::GhostSelection sel;
    {
        nb::gil_scoped_release release;
        sel = om::viewer::select_ghosts(ray.data(), order.data(), ray.size(), ids.data(), ids.size(), cap);
    }
    om::Owned<Index> info(sel.rows.size(), 2);
    om::Owned<double> lines(sel.rows.size(), 7);
    {
        nb::gil_scoped_release release;
        for (std::size_t j = 0; j < sel.rows.size(); ++j) {
            const auto i = sel.rows[j];
            pack_line(lines.data() + 7*j, start.data() + 3*i, end.data() + 3*i, double(order(i)));
            info[2*j] = ray(i);
            info[2*j + 1] = surface(i);
        }
    }
    nb::dict orders;
    for (const auto& [key, counts] : sel.orders)
        orders[nb::int_(key)] = nb::make_tuple(counts[0], counts[1]);
    return nb::make_tuple(lines.array(), info.array(), sel.total, sel.drawn, sel.rays, orders);
}

nb::tuple viewer_segments(Indices ray, Indices surface, Indices bounce, Points start, Points end,
                          om::Array<const double, -1> nm, std::size_t cap, bool polarized) {
    om::check_rows(ray.size(), ray, surface, bounce, start, end, nm);
    om::viewer::Selection sel;
    {
        nb::gil_scoped_release release;
        sel = om::viewer::select(ray.data(), bounce.data(), start.data(), end.data(), nm.data(),
                                 ray.size(), cap, polarized);
    }
    const auto n = sel.rows.size();
    om::Owned<Index> ids(sel.ids.size()), rows(n), info(n, 3);
    om::Owned<double> lines(n, 7);
    {
        nb::gil_scoped_release release;
        std::copy(sel.ids.begin(), sel.ids.end(), ids.data());
        for (std::size_t j = 0; j < n; ++j) {
            const auto i = rows[j] = sel.rows[j];
            pack_line(lines.data() + 7*j, start.data() + 3*i, end.data() + 3*i, nm(i));
            info[3*j] = ray(i);
            info[3*j + 1] = surface(i);
            info[3*j + 2] = bounce(i);
        }
    }
    return nb::make_tuple(ids.array(), rows.array(), lines.array(), info.array());
}
} // namespace

void bind_viewer(nb::module_ &m) {
    using namespace nb::literals;
    using Values = om::Array<const double,-1>;
    m.def("viewer_parents", [](Indices bounce, Points start, Points end, Values opl, Values arrival) {
        const auto n=bounce.size();
        om::check_rows(n,bounce,start,end,opl,arrival);
        om::Owned<Index> out(n);
        {
            nb::gil_scoped_release release;
            om::viewer::parents(bounce.data(),start.data(),end.data(),opl.data(),arrival.data(),n,out.data());
        }
        return out.array();
    });
    m.def("viewer_spots", [](Values x, Values y, Values nm, std::size_t limit) {
        const auto n=x.size();
        om::check_rows(n,x,y,nm);
        if (!limit) throw nb::value_error("Expected positive sample limit");
        const auto step=n ? 1+(n-1)/limit : 1, count=n ? 1+(n-1)/step : 0;
        om::Owned<double> u(count),v(count),w(count);
        for (std::size_t i=0;i<count;++i) {
            u[i]=om::viewer::spot_coordinate(x(i*step));
            v[i]=om::viewer::spot_coordinate(y(i*step));
            w[i]=nm(i*step);
        }
        return nb::make_tuple(u.array(),v.array(),w.array());
    });
    m.def("viewer_summary", [](Indices ray, Indices surface, Status status, Clipped clip, Indices ids, Indices phase) {
        om::check_rows(ray.size(),ray,surface,status,clip);
        om::check_rows(ids.size(),ids);
        om::check_rows(phase.size(),phase);
        om::Owned<unsigned char> out(ids.size());
        {
            nb::gil_scoped_release release;
            om::viewer::summary(ray.data(),surface.data(),status.data(),clip.data(),ray.size(),
                                ids.data(),ids.size(),phase.data(),phase.size(),out.data());
        }
        return out.array();
    });
    m.def("viewer_fates", viewer_fates);
    m.def("viewer_branches", viewer_branches);
    m.def("viewer_ghosts", viewer_ghosts, "ray"_a.noconvert(), "surface"_a.noconvert(),
          "order"_a.noconvert(), "start"_a.noconvert(), "end"_a.noconvert(),
          "ids"_a.noconvert(), "cap"_a);
    m.def("viewer_segments", viewer_segments, "ray"_a.noconvert(), "surface"_a.noconvert(),
          "bounce"_a.noconvert(), "start"_a.noconvert(), "end"_a.noconvert(),
          "nm"_a.noconvert(), "cap"_a, "polarized"_a);
}
