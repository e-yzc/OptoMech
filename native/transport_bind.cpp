// The scalar scheduler borrows the same packed tables as the batch kernels.
// An owning capsule moves each finished column into NumPy exactly once.
#include "owned.h"
#include "transport.h"

#include <memory>

namespace nb = nanobind;
namespace {
using namespace physics;
using namespace om::transport;
using om::Array;
using om::Owned;
using Indices = Array<const I, -1>;
using Scalar = Array<const double, -1>;
using Vector = Array<const double, -1, 3>;

template <class A> auto view(A a) {
    using T = std::remove_pointer_t<decltype(a.data())>;
    constexpr size_t rank = A::Config::N;
    if (reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T))
        throw nb::value_error("Expected aligned transport table");
    View<T, rank> result{a.data(), {}};
    for (size_t i = 0; i < rank; ++i)
        result.shape[i] = I(a.shape(i));
    return result;
}

template <class T> auto take(std::vector<T> &values) {
    using ScalarType = std::conditional_t<std::is_same_v<T, Vec>, double, T>;
    constexpr bool xyz = std::is_same_v<T, Vec>;
    static_assert(!xyz || sizeof(Vec) == 3 * sizeof(double));
    auto data = std::make_unique<std::vector<T>>(std::move(values));
    if (data->empty())
        data->reserve(1);
    const size_t shape[]{data->size(), 3};
    nb::capsule owner(data.get(), [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    return nb::ndarray<nb::numpy, ScalarType>(data.release()->data(), xyz ? 2 : 1, shape, owner);
}

nb::tuple detector_columns(const std::vector<Hit> &hits) {
    const size_t n = hits.size();
    Owned<I> surfaces(n), rays(n), paths(n);
    Owned<double> records(n, 5), opl(n), power(n), wavelength(n);
    for (size_t i = 0; i < n; ++i) {
        const Hit &h = hits[i];
        surfaces[i] = h.surface;
        rays[i] = I(h.id);
        paths[i] = h.path;
        records[i * 5] = h.x;
        records[i * 5 + 1] = h.y;
        std::copy(h.dir.begin(), h.dir.end(), records.data() + i * 5 + 2);
        opl[i] = h.opl;
        power[i] = h.power;
        wavelength[i] = h.wavelength_nm;
    }
    return nb::make_tuple(surfaces.array(), records.array(), opl.array(), power.array(),
                          rays.array(), wavelength.array(), paths.array());
}

nb::dict transport(Vector pos, Vector dir, Scalar power, Scalar medium, Scalar opl, Scalar wavelength,
                   Indices wi, Indices chiefs, Array<const double, -1, NF> sf, Array<const I, -1, NI> si,
                   Array<const double, -1, -1> sa, Array<const double, -1, -1, 2> sp,
                   Array<const double, -1, -1> bf, Array<const double, -1, -1, NTAB_COLS> nt,
                   Array<const double, 8, -1> ss, Array<const double, -1, NX> xf,
                   Array<const I, -1, NXI> xi, Indices xo, I bounces, I limit, double cutoff,
                   double length, int recording, size_t workers, bool cull) {
    const size_t n = pos.shape(0);
    om::check_rows(n, pos, dir, power, medium, opl, wavelength, wi);
    om::check_rows(chiefs.size(), chiefs);
    if (recording < 0 || recording > int(Recording::All))
        throw nb::value_error("Invalid segment recording mode");
    Tables tables{view(sf), view(si), view(sa), view(sp), view(bf), view(nt), view(ss), view(xf), view(xi), view(xo)};
    Params params{bounces, limit, cutoff, length, Recording(recording), workers, cull};
    Result result;
    {
        nb::gil_scoped_release release;
        std::vector<State> live;
        live.reserve(n);
        for (size_t i = 0; i < n; ++i)
            live.push_back({{pos(i, 0), pos(i, 1), pos(i, 2)}, {dir(i, 0), dir(i, 1), dir(i, 2)},
                            power(i), medium(i), opl(i), wavelength(i), I(i), wi(i)});
        for (size_t i = 0; i < chiefs.size(); ++i)
            live.at(size_t(chiefs(i))).chief = true;
        result = propagate(std::move(live), tables, params);
    }

    nb::dict out;
    out["hits"] = detector_columns(result.hits);
    out["counts"] = nb::make_tuple(take(result.surface_hits), take(result.surface_wrong_medium),
        take(result.surface_stopped), take(result.surface_from_behind), take(result.surface_clipped));
    out["weights"] = nb::make_tuple(take(result.hit_power), take(result.stopped_power),
        take(result.from_behind_power), take(result.clipped_power));
    out["bodies"] = nb::make_tuple(take(result.body_hits), take(result.body_power));
    out["chief_stops"] = nb::make_tuple(take(result.chief_body), take(result.chief_ray));
    out["escapes"] = nb::make_tuple(take(result.escape_ray), take(result.escape_last), take(result.escape_power));
    out["tirs"] = result.total_internal_reflections;
    out["at_limit"] = result.stopped_at_bounce_limit;
    out["ray_limit"] = result.ray_limit;
    auto &s = result.segments;
    if (!s.ray.empty())
        out["segments"] = nb::make_tuple(take(s.start), take(s.end), take(s.ray), take(s.surface),
            take(s.wavelength_nm), take(s.bounce), take(s.blocker), take(s.status), take(s.opl),
            take(s.index), take(s.power), take(s.clipped));
    return out;
}
} // namespace

void bind_transport(nb::module_ &m) {
    using namespace nb::literals;
    m.def("transport", &transport,
          "pos"_a.noconvert(), "dir"_a.noconvert(), "power"_a.noconvert(), "medium"_a.noconvert(),
          "opl"_a.noconvert(), "wl"_a.noconvert(), "wi"_a.noconvert(), "chiefs"_a.noconvert(),
          "sf"_a.noconvert(), "si"_a.noconvert(), "sa"_a.noconvert(), "sp"_a.noconvert(),
          "bf"_a.noconvert(), "nt"_a.noconvert(), "ss"_a.noconvert(), "xf"_a.noconvert(),
          "xi"_a.noconvert(), "xo"_a.noconvert(), "max_bounces"_a, "max_rays"_a,
          "min_child_power"_a, "escape_length"_a, "recording"_a, "workers"_a, "cull"_a);
}
