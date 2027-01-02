// Single-scene transport borrows the same packed tables as the batch kernels.
// An owning capsule moves each finished column into NumPy exactly once.
#include "bindings/owned.h"
#include "tracing/transport.h"
#include "bindings/image_bind.h"

#include <memory>
#include <optional>

namespace nb = nanobind;
namespace {
using namespace physics;
using namespace om::transport;
using om::Array;
using om::Owned;
using Indices = Array<const I, -1>;
using Scalar = Array<const double, -1>;
using Vector = Array<const double, -1, 3>;
using Field = Array<const double, -1, 6>;
using Copies = Array<const std::int8_t, -1>;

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
    constexpr size_t columns = std::is_same_v<T, Vec> ? 3 : std::is_same_v<T, std::array<double, 6>> ? 6 : 0;
    using ScalarType = std::conditional_t<columns != 0, double, T>;
    static_assert(!columns || sizeof(T) == columns * sizeof(double));
    auto data = std::make_unique<std::vector<T>>(std::move(values));
    if (data->empty())
        data->reserve(1);
    const size_t shape[]{data->size(), columns};
    nb::capsule owner(data.get(), [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    return nb::ndarray<nb::numpy, ScalarType>(data.release()->data(), columns ? 2 : 1, shape, owner);
}

// A nominal scene can keep its topology for later refits. Give each caller
// independent arrays so a later pose never changes an in-flight trace.
nb::tuple pack_index(Array<const double, -1, NF> sf, Array<const double, -1, -1> bf,
                     I minimum, I leaf, SceneIndex *cache) {
    SceneIndex local;
    auto &index = cache ? *cache : local;
    index.build(view(sf), view(bf), minimum, leaf);
    const size_t rows = index.nodes.size() / NXI;
    Owned<double> bounds(rows, NX);
    Owned<I> nodes(rows, NXI), order(index.order.size());
    std::copy(index.bounds.begin(), index.bounds.end(), bounds.data());
    std::copy(index.nodes.begin(), index.nodes.end(), nodes.data());
    std::copy(index.order.begin(), index.order.end(), order.data());
    return nb::make_tuple(bounds.array(), nodes.array(), order.array());
}

struct HitArrays {
    Owned<I> surfaces, rays, paths;
    Owned<double> records, opl, power, wavelength;
    DetectorColumns columns;

    explicit HitArrays(size_t n)
        : surfaces(n), rays(n), paths(n), records(n,5), opl(n), power(n), wavelength(n),
          columns{surfaces.data(), rays.data(), paths.data(), records.data(), opl.data(),
                  power.data(), wavelength.data()} {}

    nb::list release() {
        nb::list result;
        result.append(surfaces.array());
        result.append(records.array());
        result.append(opl.array());
        result.append(power.array());
        result.append(rays.array());
        result.append(wavelength.array());
        result.append(paths.array());
        return result;
    }
};

nb::tuple detector_columns(const std::vector<Hit> &hits, bool ghost, bool polarized) {
    const size_t n = hits.size();
    HitArrays arrays(n);
    for (size_t i = 0; i < n; ++i) arrays.columns.store(i, hits[i]);
    auto columns = arrays.release();
    if (ghost) {
        Owned<I> order(n), via(n);
        for (size_t i = 0; i < n; ++i) {
            order[i] = hits[i].order;
            via[i] = hits[i].via;
        }
        columns.append(order.array());
        columns.append(via.array());
    }
    if (polarized) {
        Owned<double> field(n, 6);
        Owned<std::int8_t> copies(n);
        for (size_t i = 0; i < n; ++i) {
            double *p = field.data() + 6 * i;
            std::tie(p[0], p[1], p[2], p[3], p[4], p[5]) = hits[i].field;
            copies[i] = hits[i].copy;
        }
        columns.append(field.array());
        columns.append(copies.array());
    }
    return nb::tuple(columns);
}

nb::dict transport(Vector pos, Vector dir, Scalar power, Scalar medium, Scalar opl, Scalar wavelength,
                   Indices wi, Indices chiefs, Array<const double, -1, NF> sf, Array<const I, -1, NI> si,
                   Array<const double, -1, -1> sa, Array<const double, -1, -1, 2> sp,
                   Array<const double, -1, -1> bf, Array<const double, -1, -1, NTAB_COLS> nt,
                   Array<const double, 8, -1> ss, Array<const double, -1, NX> xf,
                   Array<const I, -1, NXI> xi, Indices xo, I bounces, I limit, double cutoff,
                   double length, int recording, size_t workers, bool cull,
                   I ghosts, I budget, Indices ids, Indices path, Field field, Copies copies,
                   nb::tuple image, size_t batch_size, BatchBudget *budget_state) {
    const size_t n = pos.shape(0);
    const bool polarized = field.shape(0) != 0;
    om::check_rows(n, pos, dir, power, medium, opl, wavelength, wi, ids, path);
    om::check_rows(polarized ? n : 0, field, copies);
    om::check_rows(chiefs.size(), chiefs);
    if (recording < 0 || recording > int(Recording::All))
        throw nb::value_error("Invalid segment recording mode");
    Tables tables{view(sf), view(si), view(sa), view(sp), view(bf), view(nt), view(ss), view(xf), view(xi), view(xo)};
    Params params{bounces, limit, cutoff, length, Recording(recording), workers, cull, ghosts, budget, polarized};
    std::optional<optomech::Image> sink;
    BatchBudget local;
    if (image.size()) {
        if (recording || chiefs.size())
            throw nb::value_error("Image-only transport cannot retain segment or chief histories");
        sink.emplace(optomech::make_image(image));
        params.sink = &*sink;
    } else if (batch_size) {
        throw nb::value_error("Batched transport requires a detector image");
    }
    if (budget_state) local = *budget_state;
    if (sink || budget_state) params.budget = &local;
    Result result;
    std::optional<HitArrays> direct;
    {
        nb::gil_scoped_release release;
        params.allocate_columns = [&](size_t rows) { return &direct.emplace(rows).columns; };
        const bool global_keys = polarized || budget_state;
        if (global_keys && !std::is_sorted(chiefs.data(), chiefs.data() + chiefs.size()))
            throw std::invalid_argument("Expected sorted chief ray keys");
        auto run = [&](size_t first, size_t stop) {
            std::vector<State> live;
            live.reserve(stop - first);
            std::vector<Polarization> pol;
            if (polarized) pol.reserve(stop - first);
            for (size_t i = first; i < stop; ++i) {
                if (polarized && (path(i) < 0 || path(i) >= 2147483647))
                    throw std::invalid_argument("Invalid launch path");
                const bool chief = global_keys && std::binary_search(chiefs.data(), chiefs.data() + chiefs.size(), ids(i));
                live.push_back({{pos(i, 0), pos(i, 1), pos(i, 2)}, {dir(i, 0), dir(i, 1), dir(i, 2)},
                                power(i), medium(i), opl(i), wavelength(i), ids(i), wi(i), polarized ? path(i) : 0,
                                -1, chief});
                if (polarized)
                    pol.push_back({{field(i,0), field(i,1), field(i,2), field(i,3), field(i,4), field(i,5)}, copies(i)});
            }
            if (!global_keys)
                for (size_t i = 0; i < chiefs.size(); ++i)
                    live.at(size_t(chiefs(i))).chief = true;
            auto batch = propagate(std::move(live), tables, params, std::move(pol));
            if (params.budget && (batch.ray_limit || batch.ghost_dropped))
                throw std::invalid_argument("Streamed trace exceeds max_rays");
            if (!params.sink) {
                result = std::move(batch);
                return;
            }
            result.stopped_at_bounce_limit += batch.stopped_at_bounce_limit;
            result.total_internal_reflections += batch.total_internal_reflections;
        };
        if (batch_size) for_launch_batches(n, batch_size, run);
        else run(0, n);
    }

    nb::dict out;
    if (budget_state) *budget_state = std::move(local);
    if (sink) {
        out["image"] = optomech::finish_image(*sink);
        out["tirs"] = result.total_internal_reflections;
        out["at_limit"] = result.stopped_at_bounce_limit;
        out["ray_limit"] = false;
        return out;
    }
    if (!result.wrote_columns) direct.reset();
    if (result.wrote_columns) out["hits"] = nb::tuple(direct->release());
    else if (!result.hits.empty()) out["hits"] = detector_columns(result.hits, false, polarized);
    if (!result.ghost_hits.empty()) out["ghost_hits"] = detector_columns(result.ghost_hits, true, polarized);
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
    if (polarized) out["polarizers"] = nb::make_tuple(take(result.pol_met), take(result.pol_passed));
    if (ghosts) {
        out["ghost_budget_exceeded"] = result.ghost_budget_exceeded;
        out["ghost_limits"] = nb::make_tuple(result.light_at_drop, result.ghost_dropped);
    }
    auto &s = result.segments;
    if (!s.ray.empty())
        out["segments"] = nb::make_tuple(take(s.start), take(s.end), take(s.ray), take(s.surface),
            take(s.wavelength_nm), take(s.bounce), take(s.blocker), take(s.status), take(s.opl),
            take(s.index), take(s.power), take(s.clipped), take(s.field));
    auto &g = result.ghost_segments;
    if (!g.ray.empty())
        out["ghost_segments"] = nb::make_tuple(take(g.start), take(g.end), take(g.ray), take(g.surface),
            take(g.wavelength_nm), take(g.bounce), take(g.blocker), take(g.order));
    return out;
}
} // namespace

void bind_transport(nb::module_ &m) {
    using namespace nb::literals;
    nb::class_<SceneIndex>(m, "SceneIndex").def(nb::init<>());
    m.attr("INDEX_MIN_OBJECTS") = SceneIndex::min_objects;
    m.attr("INDEX_LEAF") = SceneIndex::leaf_size;
    m.def("pack_index", &pack_index, "sf"_a.noconvert(), "bf"_a.noconvert(), "minimum"_a,
          "leaf"_a, "cache"_a = nullptr);
    nb::class_<BatchBudget>(m, "BatchBudget").def(nb::init<>()).def("record", &BatchBudget::record);
    m.def("transport", &transport,
          "pos"_a.noconvert(), "dir"_a.noconvert(), "power"_a.noconvert(), "medium"_a.noconvert(),
          "opl"_a.noconvert(), "wl"_a.noconvert(), "wi"_a.noconvert(), "chiefs"_a.noconvert(),
          "sf"_a.noconvert(), "si"_a.noconvert(), "sa"_a.noconvert(), "sp"_a.noconvert(),
          "bf"_a.noconvert(), "nt"_a.noconvert(), "ss"_a.noconvert(), "xf"_a.noconvert(),
          "xi"_a.noconvert(), "xo"_a.noconvert(), "max_bounces"_a, "max_rays"_a,
          "min_child_power"_a, "escape_length"_a, "recording"_a, "workers"_a, "cull"_a,
          "ghost_order"_a, "ghost_budget"_a, "ids"_a.noconvert(), "path"_a.noconvert(),
          "field"_a.noconvert(), "copies"_a.noconvert(),
          "image"_a = nb::tuple(), "batch_size"_a = 0, "budget_state"_a = nullptr);
}
