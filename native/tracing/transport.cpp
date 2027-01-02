// Nonsequential transport for one scene. The Python adapter supplies views
// into the existing packed arrays. A standalone caller owns the same tables.
#include "tracing/transport.h"
#include "tracing/interaction.h"
#include "tracing/intersection.h"
// Use explicit two-lane packs for non-sequential packet columns.
#define OM_TRANSPORT_SIMD
#include "sequential/ordered_simd.h"
#undef OM_TRANSPORT_SIMD
#include "core/parallel.h"
#include "tracing/transport_check.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace om::transport {
namespace {
using namespace physics;
using std::size_t;
constexpr double epsilon = 1e-9;

void validate(const Tables &t) {
    const auto &[sf, si, sa, sp, bf, nt, ss, xf, xi, xo, direction] = t;
    const I n = sf.shape[0], b = bf.shape[0];
    require(n <= std::numeric_limits<std::int32_t>::max() && sf.shape[1] == NF &&
            si.shape[0] == n && si.shape[1] == NI && sa.shape[0] == n &&
            sp.shape[0] == n && sp.shape[2] == 2 && bf.shape[1] >= NB &&
            nt.shape[0] == n && nt.shape[2] == NTAB_COLS && ss.shape[0] == 8,
            "Inconsistent transport tables");
    for (I k = 0; k < n; ++k) {
        const I kind = si(k, I_KIND);
        require(kind >= KIND_REFRACT && kind <= KIND_PBS &&
                si(k, I_SP) >= 0 &&
                si(k, I_SP) <= 1 && si(k, I_SHAPE) >= -1 && si(k, I_SHAPE) <= 4, "Unsupported transport surface");
        if (kind == KIND_PHASE || kind == KIND_PHASE_R) {
            const I phase = si(k, I_NPHASE);
            require(si(k, I_NORD) > 0 && si(k, I_NORD) <= NORD_MAX && phase >= 0 &&
                    phase <= sa.shape[1] && phase <= 2*sa.shape[1]/(phase+1), "Invalid diffraction table");
        }
        require(si(k, I_NASPH) >= 0 && si(k, I_NASPH) <= sa.shape[1] &&
                si(k, I_NPOLY) >= 0 && si(k, I_NPOLY) <= sp.shape[1], "Invalid asphere or polygon count");
        const I form = si(k, I_PROF), samples = si(k, I_NPROF);
        require(form >= 0 && form <= 4 && (form != 4 || (samples > 0 && samples <= sa.shape[1] / 2)),
                "Invalid filter profile");
        const I offset = si(k, I_SPEC_OFFSET);
        require(offset >= 0 && offset <= ss.shape[1], "Invalid spectrum offset");
        for (I column : {I_NSPEC, I_NSPEC + 1, I_NSPEC_P, I_NSPEC_P + 1})
            require(si(k, column) >= 0 && si(k, column) <= ss.shape[1] - offset, "Invalid spectrum size");
    }
    for (I j = 0; j < b; ++j) {
        const double front = bf(j, B_FRONT);
        require(front >= 0 && front <= n && front == std::floor(front), "Invalid blocker front surface");
        if (bf.shape[1] > NB) {
            const double planes = bf(j, NB);
            require(planes >= 0 && planes <= (bf.shape[1] - NB - 1) / 4 && planes == std::floor(planes),
                    "Invalid blocker plane count");
        }
    }
    const I nodes = xi.shape[0];
    if (nodes) {
        require(xf.shape[0] == nodes && xf.shape[1] == NX && xi.shape[1] == NXI, "Invalid spatial index");
        for (I i = 0; i < nodes; ++i) {
            const I skip = xi(i, X_SKIP), first = xi(i, X_FIRST), count = xi(i, X_COUNT);
            require(skip > i && skip <= nodes && first >= 0 && first <= xo.shape[0] &&
                    count >= 0 && count <= xo.shape[0] - first, "Invalid spatial index node");
        }
        for (I i = 0; i < xo.shape[0]; ++i)
            require(xo(i) >= 0 && xo(i) < n + b, "Invalid spatial index object");
    }
}

#include "tracing/transport_packet.h"
#include "tracing/transport_step.h"
} // namespace

void BatchBudget::record(size_t bounce, I count, I ghost_count, I max_rays, I ghost_budget) {
    require(bounce <= active.size() && count >= ghost_count && ghost_count >= 0 &&
            max_rays >= 0 && ghost_budget >= 0, "Invalid streamed trace counts");
    if (bounce == active.size()) active.push_back(0);
    require(count <= max_rays - active[bounce], "Streamed trace exceeds max_rays");
    require(ghost_count <= ghost_budget - ghosts, "Streamed trace exceeds ghost_budget");
    active[bounce] += count;
    ghosts += ghost_count;
}

Result propagate(std::vector<State> live, const Tables &t, const Params &params,
                 std::vector<Polarization> pol) {
    using namespace physics;
    validate(t);
    require(params.workers > 0 && params.max_bounces >= 0 && params.max_rays >= 0 &&
            params.min_child_power >= 0 && params.min_child_power <= 1, "Invalid transport limits");
    require(live.size() <= size_t(params.max_rays), "Initial launch exceeds ray limit");
    require(params.ghost_order >= 0 && params.ghost_order <= max_ghost_order && params.ghost_budget >= 0,
            "Invalid ghost limits");
    require(pol.size() == (params.polarized ? live.size() : 0), "Invalid polarization rows");
    for (const auto &ray : live)
        require(ray.wi >= 0 && ray.wi < t.ntab.shape[1], "Wavelength outside transport table");

    const I n = t.sf.shape[0], b = t.bf.shape[0];
    Result out;
    out.surface_hits.resize(n);
    out.surface_clipped.resize(n);
    out.surface_wrong_medium.resize(n);
    out.surface_stopped.resize(n);
    out.surface_from_behind.resize(n);
    out.body_hits.resize(b);
    out.hit_power.resize(n);
    out.clipped_power.resize(n);
    out.stopped_power.resize(n);
    out.from_behind_power.resize(n);
    out.body_power.resize(b);
    std::vector<I> holes;
    if (params.report_tallies) {
        for (I k=0; k<n; ++k) if (t.si(k,I_SHAPE)==3) holes.push_back(k);
        if (!holes.empty()) {
            out.through.resize(n);
            out.through_power.resize(n);
        }
    }
    std::vector<I> polarizer;
    if (params.polarized) {
        polarizer.resize(n);
        out.pol_met.resize(n);
        out.pol_passed.resize(n);
        for (I k = 0, bit = 0; k < n && bit < 63; ++k)
            if (t.si(k, I_KIND) == KIND_POLARIZER) polarizer[k] = I(1) << bit++;
    }
    const PacketSearch packets(t, params, live.size());
    if (trace_route(packets, t, params, live, out)) return out;
    Totals totals(n, b, params.polarized);
    if (!holes.empty()) totals.through.resize(n);
    std::vector<std::vector<State>> children(n);
    std::vector<std::vector<Polarization>> child_pol(params.polarized ? n : 0);
    std::array<std::vector<Segment>, 3> segments;
    std::array<std::vector<std::array<double, 6>>, 3> fields;
    if (params.recording == Recording::All)
        segments[2].reserve(live.size());
    std::vector<Step> steps;
    std::vector<unsigned char> clipping;
    I nhits = 0;
    for (I k = 0; k < n; ++k)
        if (t.si(k, I_KIND) == KIND_MONITOR) nhits = n + b;
    std::vector<double> scratch;
    const size_t chunk = std::max<size_t>(1, (8u << 20) / (sizeof(Step) + n));
    I order_limit = params.ghost_order, remaining = params.ghost_budget;

    // Both limits spare every primary, dropping the last ghosts in stable
    // order. A truncated bounce disables further Fresnel branches.
    auto retain = [&](I ghosts) {
        size_t kept = 0;
        for (size_t i = 0; i < live.size(); ++i) {
            if (live[i].order && ghosts-- <= 0) continue;
            if (kept != i) {
                live[kept] = live[i];
                if (params.polarized) pol[kept] = pol[i];
            }
            ++kept;
        }
        live.resize(kept);
        if (params.polarized) pol.resize(kept);
        order_limit = 0;
    };

    for (I bounce = 0; !live.empty(); ++bounce) {
        I ghosts = 0;
        if (params.ghost_order && bounce)
            ghosts = std::count_if(live.begin(), live.end(), [](const State &s) { return s.order; });
        if (params.budget)
            params.budget->record(bounce, I(live.size()), ghosts, params.max_rays, params.ghost_budget);
        if (params.ghost_order && bounce) {
            if (ghosts > remaining) {
                if (order_limit) out.ghost_budget_exceeded = true;
                retain(remaining);
                if (live.empty()) break;
            }
            remaining -= std::min(remaining, ghosts);
        }
        if (bounce == params.max_bounces) {
            out.stopped_at_bounce_limit = I(live.size());
            break;
        }
        // Most rays meet optical faces. After the first crossing we also
        // know how much of the launch survived. Avoid repeatedly copying
        // a long history, with a bounded estimate for the remaining rows.
        if (params.recording == Recording::All && bounce == 1) {
            const auto depth = std::min<I>({n, params.max_bounces - bounce, 12});
            const auto budget = (24u << 20) / sizeof(Segment);
            reserve_history(out.segments, std::min(budget, live.size() * size_t(depth)));
        }
        size_t kept = 0, made = 0;
        for (size_t offset = 0; offset < live.size(); offset += chunk) {
            const size_t rows = std::min(chunk, live.size() - offset);
            steps.resize(rows);
            clipping.resize(rows * n);
            scratch.resize(std::min(rows, params.workers) * std::max<I>(n + nhits, 1));
            auto run = params.polarized ? advance<true> : advance<false>;
            run(t, params, live.data() + offset, params.polarized ? pol.data() + offset : nullptr,
                order_limit, rows, steps.data(), clipping.data(), scratch.data(), nhits, packets);
            for (size_t i = 0; i < rows; ++i) {
                const auto &r = live[offset + i];
                const auto distance = steps[i].distance;
                const auto k = steps[i].object;
                const auto &h = steps[i].hit;
                if (k == -3) throw std::invalid_argument("monitor coincides with another surface or body");
                std::int32_t first = -1;
                for (I c = steps[i].clips.first; !r.order && c < steps[i].clips.end; ++c) {
                    if (clipping[i * n + c]) {
                        if (params.solid && k>=0 && k<n && params.solid[k]>=0 &&
                            params.solid[k]==params.solid[c]) continue;
                        ++out.surface_clipped[c];
                        totals.clipped[c] += r.power;
                        if (first < 0)
                            first = std::int32_t(c);
                    }
                }
                // Crossing an opening makes no hit. Count the incoming
                // segment exactly once, including a coincident monitor plane.
                if (!holes.empty() && !r.order) for (I hole : holes) {
                    if (k == hole) continue;
                    const auto project = [&](int axis, const Vec& v) {
                        return v[0]*t.sf(hole,R0+axis)+v[1]*t.sf(hole,R0+3+axis)+v[2]*t.sf(hole,R0+6+axis);
                    };
                    const double dz=project(2,r.dir);
                    if (!dz) continue;
                    Vec at{};
                    for (int j=0;j<3;++j) at[j]=r.pos[j]-t.sf(hole,O+j);
                    const double travel=-project(2,at)/dz;
                    if (travel<=epsilon || (k>=0 && (h.status==MONITORED ?
                        travel-distance>epsilon : travel>=distance))) continue;
                    for (int j=0;j<3;++j) at[j]+=travel*r.dir[j];
                    const double x=project(0,at),y=project(1,at),limit=t.sf(hole,AP0);
                    if (x*x+y*y<limit*limit) {
                        ++out.through[hole];
                        totals.through[hole]+=r.power;
                    }
                }
                // The monitor gate changes recorded light only. Counting, carrying the
                // field and following rays through either side are independent of it.
                const int gate = h.status == MONITORED && t.monitor_direction ? t.monitor_direction[k] : 0;
                if (h.status == DETECTED || (h.status == MONITORED && (!gate || gate*h.record.dz > 0))) {
                    const auto &m = h.record;
                    Hit hit{{}, {}, size_t(r.id), m.x, m.y, r.power, h.opl,
                                    {m.dx, m.dy, m.dz}, r.wavelength_nm, h.path, k, h.field,
                                    params.polarized ? pol[offset+i].copy : std::int8_t(0),
                                    r.order, r.via, nhits ? (r.path-r.path_bias+modulus)%modulus :
                                        (h.path-r.path_bias*multiplier%modulus+modulus)%modulus};
                    if (params.sink) {
                        params.sink->add(hit);
                    } else {
                        auto &hits = r.order ? out.ghost_hits : out.hits;
                        if (hits.empty() && !r.order)
                            hits.reserve(live.size());
                        hits.push_back(std::move(hit));
                    }
                }
                if (r.order) {
                    // Ghosts contribute only to their own detector hits and drawing.
                } else if (k < 0) {
                    ++out.escaped;
                    if (!params.sink) {
                        out.escape_ray.push_back(r.id);
                        out.escape_last.push_back(r.last);
                        out.escape_power.push_back(r.power);
                    }
                } else if (k >= n) {
                    ++out.blocked;
                    ++out.body_hits[k - n];
                    totals.body[k - n] += r.power;
                    if (r.chief) {
                        out.chief_body.push_back(k - n);
                        out.chief_ray.push_back(r.id);
                    }
                } else {
                    if (h.status == RING) {
                        ++out.surface_stopped[k];
                        totals.ring[k] += r.power;
                    } else {
                        ++out.surface_hits[k];
                        totals.hit[k] += r.power;
                        if (h.status == FROM_BEHIND) {
                            ++out.surface_from_behind[k];
                            totals.behind[k] += r.power;
                        }
                    }
                    out.surface_wrong_medium[k] += h.wrong;
                    out.total_internal_reflections += h.tir;
                    if (params.polarized && polarizer[k] && !(pol[offset+i].visited & polarizer[k])) {
                        pol[offset+i].visited |= polarizer[k];
                        totals.met[k] += r.power;
                        if (h.status == CONTINUES) totals.passed[k] += h.power;
                    }
                }

                const auto mode = params.recording;
                if (mode == Recording::All || (mode == Recording::Chief && r.chief) ||
                    (mode == Recording::Report && !r.order && (r.chief || k >= n || (k >= 0 && t.si(k, I_PROF))))) {
                    Vec end{h.x, h.y, h.z};
                    if (k < 0 || k >= n)
                        for (int j = 0; j < 3; ++j)
                            end[j] = r.pos[j] + r.dir[j] * (k < 0 ? params.escape_length : distance);
                    const int group = k >= n ? 0 : k < 0 ? 1 : 2;
                    segments[group].push_back({
                        r.pos, end, r.id, k >= n ? -2 : k, k >= n ? k - n : -1, r.wavelength_nm,
                        r.opl, r.medium, r.power, std::int8_t(h.status), first, r.order});
                    if (params.polarized && !r.order) {
                        const auto &[a, b0, c, d, e, f] = pol[offset+i].field;
                        fields[group].push_back({a, b0, c, d, e, f});
                    }
                }
                auto diffract = [&](I slot) {
                    const auto [a,b0,c,d,e,f] = params.polarized ? pol[offset+i].field : RayField{};
                    const I path = (r.path*multiplier+k+1)%modulus;
                    return physics::order(k,slot,h.x,h.y,h.z,r.dir[0],r.dir[1],r.dir[2],r.medium,r.power,
                        r.opl+r.medium*distance,path,r.wi,multiplier,modulus,
                        params.polarized && tracked(a,b0,c,d,e,f),a,b0,c,d,e,f,t.sf,t.si,t.sa,t.ntab);
                };
                if (params.report_tallies && h.lost && !r.order) {
                    for (I slot=0; slot<t.si(k,I_NORD); ++slot) if (h.lost & (1 << slot)) {
                        auto& loss=out.evanescent[{k,slot,r.wavelength_nm}];
                        ++loss.first;
                        loss.second+=std::get<4>(diffract(slot));
                    }
                }
                const bool split = h.status == SPLIT || h.status == GHOST;
                const bool active = h.status == CONTINUES || h.status == DIFFRACTED;
                const bool keep = split || active || h.status == MONITORED;
                WaveStep* wave = nullptr;
                if (params.wave_history && !r.order) {
                    if (out.wave_steps.size() >= 4000000)
                        throw std::runtime_error("Field trace exceeds the differential history limit");
                    out.wave_steps.push_back({r.pos, r.dir, distance, r.id, r.path, h.path,
                        out.wave_children.size(), 0,
                        h.tir || (active && (t.si(k,I_KIND)==KIND_MIRROR || t.si(k,I_KIND)==KIND_PHASE_R)),
                        h.status == DETECTED || h.status == MONITORED,
                        keep, h.status == SPLIT, k});
                    wave = &out.wave_steps.back();
                }
                if (keep) {
                    const Vec pos{h.x, h.y, h.z};
                    // All children append two digits. The main ray also takes
                    // two digits if its first diffraction order was evanescent.
                    const I one = r.path_bias * multiplier % modulus;
                    const I two = one * multiplier % modulus;
                    const I bias = h.status == MONITORED ? (r.path_bias+h.path-r.path+modulus)%modulus :
                                   (h.lost & 1) ? two : one;
                    auto add_child = [&](const Interaction::Secondary& c, double opl, const RayField& field) {
                        bool made_cut = c.power > params.min_child_power * r.power;
                        if (wave && h.status != GHOST) {
                            const auto key = std::make_pair(r.id, c.path);
                            if (params.decisions) {
                                auto decision = params.decisions->find(key);
                                if (decision != params.decisions->end()) made_cut = decision->second;
                            } else out.decisions.emplace(key, made_cut);
                            if (made_cut) {
                                out.wave_children.push_back(c.path);
                                ++wave->children;
                            }
                        }
                        if (!made_cut) return;
                        const auto via = h.status == GHOST ? ghost_route(r.order, r.via, k, via_radix) : r.via;
                        children[k].push_back({pos, {c.dx, c.dy, c.dz}, c.power, r.medium, opl,
                                               r.wavelength_nm, r.id, r.wi, c.path, k, r.chief,
                                               std::int8_t(r.order + (h.status == GHOST)), std::int32_t(via),
                                               std::int32_t(two)});
                        if (params.polarized)
                            child_pol[k].push_back({field, pol[offset+i].copy, pol[offset+i].visited});
                        ++made;
                    };
                    if (split) add_child(h.secondary, h.opl, h.child_field);
                    if (h.status == DIFFRACTED) {
                        for (I slot=1; slot<t.si(k,I_NORD); ++slot) {
                            const auto [flag,dx,dy,dz,power,opl,key,x0,x1,y0,y1,z0,z1] = diffract(slot);
                            if (flag == 1) add_child({dx,dy,dz,power,key},opl,{x0,x1,y0,y1,z0,z1});
                        }
                    }
                    // Compaction never overwrites an unvisited row.
                    if (params.polarized)
                        pol[kept] = {h.field, pol[offset+i].copy, pol[offset+i].visited};
                    live[kept++] = {pos, {h.dx, h.dy, h.dz}, h.power, h.index, h.opl,
                                    r.wavelength_nm, r.id, r.wi, h.path, k, r.chief, r.order, r.via,
                                    std::int32_t(bias)};
                }
            }
        }
        totals.finish(out);
        // Match the stable body/escape/surface grouping of segment histories.
        if (!params.ghost_order)
            reserve_history(out.segments, segments[0].size() + segments[1].size() + segments[2].size());
        for (auto &group : segments) {
            for (const auto &segment : group)
                segment.append(segment.order ? out.ghost_segments : out.segments, bounce);
            group.clear();
        }
        for (auto &group : fields) {
            out.segments.field.insert(out.segments.field.end(), group.begin(), group.end());
            group.clear();
        }
        if (!params.ghost_order && kept + made > size_t(params.max_rays)) {
            out.ray_limit = true;
            break;
        }
        live.resize(kept);
        if (params.polarized) pol.resize(kept);
        if (made) {
            // Children follow primary rays, by surface, parent and order slot.
            for (auto &group : children) {
                live.insert(live.end(), group.begin(), group.end());
                group.clear();
            }
            for (auto &group : child_pol) {
                pol.insert(pol.end(), group.begin(), group.end());
                group.clear();
            }
            if (live.size() > size_t(params.max_rays)) {
                const I primary = std::count_if(live.begin(), live.end(), [](const State &s) { return !s.order; });
                if (primary > params.max_rays) {
                    out.ray_limit = true;
                    break;
                }
                if (!out.ghost_dropped) {
                    out.ghost_dropped = I(live.size()) - params.max_rays;
                    out.light_at_drop = primary;
                }
                retain(params.max_rays - primary);
            }
        }
    }
    return out;
}

} // namespace om::transport
