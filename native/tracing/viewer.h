#pragma once

#include "core/physics.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <limits>
#include <stdexcept>
#include <set>
#include <unordered_map>
#include <vector>

namespace om::viewer {
using Index = std::int64_t;

// Match round(float, 5) at decimal half steps. The scaled product can
// round to a half even when the input lies just to one side of it.
inline double spot_coordinate(double v) {
    if (!std::isfinite(v) || std::abs(v)>=68719476736.) return v;
    const double scaled=std::abs(v)*100000.;
    const double lower=std::floor(scaled);
    bool up=scaled-lower>.5;
    if (scaled-lower==.5) {
        const double remainder=std::fma(std::abs(v),100000.,-scaled);
        up=remainder>0 || (remainder==0 && (static_cast<Index>(lower)&1));
    } else if (scaled>=4503599627370496.) {
        // ULP of the product is already one. Its nearest integer is exact.
        return std::copysign(scaled/100000.,v);
    }
    return std::copysign((lower+up)/100000.,v);
}

// A picked ray may have both polarization copies or several coincident
// branches. Match the displayed endpoints, then minimize the OPL jump.
// The input is sorted by bounce, with transport order preserved on ties.
inline void parents(const Index* bounce, const double* start, const double* end,
                    const double* opl, const double* arrival, std::size_t n, Index* out) {
    std::size_t previous=0, first=0;
    for (std::size_t i=0;i<n;++i) {
        if (bounce[i]<0 || (i && bounce[i]<bounce[i-1]))
            throw std::invalid_argument("Expected ordered nonnegative bounces");
        if (bounce[i]!=bounce[first]) {previous=first;first=i;}
        out[i]=-1;
        if (!first || bounce[previous]!=bounce[i]-1) continue;
        double nearest=std::numeric_limits<double>::infinity();
        for (auto j=previous;j<first;++j) {
            bool same=true;
            for (int k=0;k<3;++k) {
                const double v=start[3*i+k];
                same &= std::abs(end[3*j+k]-v)<=1e-3+1e-5*std::abs(v);
            }
            const double delta=std::abs(arrival[j]-opl[i]);
            if (same && delta<=nearest) {out[i]=Index(j);nearest=delta;}
        }
    }
}

// Use exact world endpoints, including the sign-insensitive equality of zero,
// to join a branch to its parent before any display rounding.
struct Node {
    Index ray, bounce;
    double x,y,z;
    bool operator==(const Node &v) const {
        return ray==v.ray && bounce==v.bounce && x==v.x && y==v.y && z==v.z;
    }
};
struct NodeHash {
    std::size_t operator()(const Node &v) const {
        auto h = std::hash<Index>{}(v.ray);
        auto mix = [&](auto value) {
            h ^= std::hash<decltype(value)>{}(value) + 0x9e3779b9u + (h<<6) + (h>>2);
        };
        mix(v.bounce); mix(v.x); mix(v.y); mix(v.z);
        return h;
    }
};

enum Fate : unsigned char { Arriving=1, Clipped=2, Escaped=4, Stopped=8, Unfinished=16 };

inline unsigned char terminal(std::int8_t status) {
    switch (status) {
        case physics::DETECTED: return Arriving;
        case physics::ESCAPED: return Escaped;
        case physics::BLOCKED: case physics::RING: case physics::EDGE_STOP:
        case physics::FROM_BEHIND: case physics::ABSORBED: case physics::EVANESCENT:
            return Stopped;
        default: return 0;
    }
}

// Include coincident polarization paths even if only one line is drawn.
// One byte per requested launch, independent of segment count or largest ID.
inline void summary(const Index* ray, const Index* surface, const std::int8_t* status,
                    const std::int32_t* clip, std::size_t n, const Index* ids, std::size_t count,
                    const Index* phase, std::size_t phases, unsigned char* out) {
    if (!count) return;
    std::unordered_map<Index, unsigned char> masks;
    masks.reserve(count);
    for (std::size_t j=0; j<count; ++j) masks.emplace(ids[j],0);
    for (std::size_t i=0; i<n; ++i) {
        auto it = masks.find(ray[i]);
        if (it==masks.end()) continue;
        auto& mask = it->second;
        mask |= terminal(status[i]);
        if (clip[i]>=0) mask |= Clipped;
        if (phases && std::find(phase,phase+phases,surface[i])!=phase+phases) mask |= 32;
    }
    for (std::size_t j=0; j<count; ++j) out[j] = masks.at(ids[j]);
}

inline void fates(const Index *ray, const Index *bounce, const double *start, const double *end,
                  const std::int8_t *status, const std::int32_t *clip, const Index *rows,
                  std::size_t count, unsigned char *out) {
    auto node = [&](Index i, bool after) {
        auto xyz = (after ? end : start) + 3*i;
        return Node{ray[i], bounce[i]+after, xyz[0],xyz[1],xyz[2]};
    };
    std::unordered_map<Node, unsigned char, NodeHash> paths;
    paths.reserve(count);
    // Propagate clipping forward, then merge downstream fates onto shared prefixes.
    for (std::size_t j=0; j<count; ++j) {
        auto i = rows[j];
        bool clipped = clip[i]>=0 || (!paths.empty() && paths.count(node(i,false)));
        out[j] = clipped ? Clipped : 0;
        if (clipped) paths[node(i,true)] = Clipped;
    }
    paths.clear();
    for (std::size_t j=count; j--;) {
        auto i = rows[j];
        if (auto fate = terminal(status[i])) out[j] |= fate;
        else {
            auto child = paths.find(node(i,true));
            out[j] |= child == paths.end() ? static_cast<unsigned char>(Unfinished) : child->second;
        }
        paths[node(i,false)] |= out[j];
    }
}

inline std::vector<Index> branch_rows(const Index *ray, const Index *bounce, const Index *surface,
                                      const std::int8_t *status, const Index *rows, std::size_t n,
                                      const Index *multi, std::size_t count) {
    std::unordered_map<Index,Index> first;
    for (std::size_t j=0; j<n; ++j) {
        auto i = rows[j];
        if (status[i]!=physics::SPLIT && status[i]!=physics::DIFFRACTED &&
            (!count || !std::binary_search(multi,multi+count,surface[i]))) continue;
        auto item = first.emplace(ray[i],bounce[i]).first;
        item->second = std::min(item->second,bounce[i]);
    }
    std::vector<Index> branches;
    if (!first.empty()) for (std::size_t j=0; j<n; ++j) {
        auto i = rows[j];
        auto split = first.find(ray[i]);
        if (split != first.end() && bounce[i] > split->second) branches.push_back(j);
    }
    return branches;
}

struct Selection {
    std::vector<Index> ids, rows;
};

struct GhostSelection {
    std::vector<Index> rows;
    std::size_t total = 0, drawn = 0, rays = 0;
    std::map<Index, std::array<std::size_t, 2>> orders;
};

// Count each complete tree before choosing the stride. Never truncate a tree
// to fit the segment cap.
inline GhostSelection select_ghosts(const Index *ray, const Index *order, std::size_t n,
                                    const Index *ids, std::size_t count, std::size_t cap) {
    GhostSelection out;
    if (!count || !n) return out;
    std::unordered_map<Index, std::size_t> counts;
    counts.reserve(count);
    // A byte mask keeps scans of large launches cheap even when very few
    // rays are displayed. Never allocate according to an arbitrary sparse ID.
    auto [lo, hi] = std::minmax_element(ids, ids + count);
    std::vector<unsigned char> visible;
    if (*lo >= 0 && std::uint64_t(*hi) < n) visible.resize(*hi + 1);
    for (std::size_t i = 0; i < count; ++i) {
        counts.emplace(ids[i], 0);
        if (!visible.empty()) visible[ids[i]] = 1;
    }
    auto skip = [&](Index id) {
        return !visible.empty() && (std::uint64_t(id) >= visible.size() || !visible[id]);
    };
    for (std::size_t i = 0; i < n; ++i) {
        if (skip(ray[i])) continue;
        auto it = counts.find(ray[i]);
        if (it == counts.end()) continue;
        ++it->second;
        ++out.orders[order[i]][1];
        ++out.total;
    }
    std::vector<Index> launches;
    for (const auto& [id, size] : counts)
        if (size) launches.push_back(id);
    out.rays = launches.size();
    if (!cap || !out.total) return out;
    if (out.total > cap) {
        std::sort(launches.begin(), launches.end());
        // Preserve the viewer's initial average-size stride, then increase
        // until even unequal tree sizes fit, always starting at the first ID.
        std::size_t stride = 1 + (out.total - 1) / cap;
        for (; stride <= launches.size(); ++stride) {
            std::size_t sum = 0;
            for (std::size_t j = 0; j < launches.size() && sum <= cap; j += stride)
                sum += counts.at(launches[j]);
            if (sum <= cap) break;
        }
        if (stride > launches.size()) return out;
        for (std::size_t j = 0; j < launches.size(); ++j) {
            if (j % stride == 0) continue;
            if (visible.empty()) counts.erase(launches[j]);
            else visible[launches[j]] = 0;
        }
        out.drawn = 1 + (out.rays - 1) / stride;
    } else {
        out.drawn = out.rays;
    }
    out.rows.reserve(std::min(cap, out.total));
    for (std::size_t i = 0; i < n; ++i) {
        if (visible.empty() ? !counts.count(ray[i]) : skip(ray[i])) continue;
        out.rows.push_back(i);
        ++out.orders.at(order[i])[0];
    }
    return out;
}

// Sample sorted launch IDs before deduplicating coincident polarization copies.
// Keep the first segment and its original row index for fates, branches and pins.
template<class Position,class Endpoint>
inline Selection select_rows(const Index *ray, const Index *bounce, Position start, Endpoint end,
                        const double *nm, std::size_t n, std::size_t cap, bool polarized) {
    Selection out;
    if (!n || !cap) return out;

    // Full traces have dense nonnegative launch IDs. Never size a table from
    // the largest ID in a filtered trace, which can be arbitrarily sparse.
    const auto [lo, hi] = std::minmax_element(ray, ray + n);
    std::vector<unsigned char> drawn;
    if (*lo >= 0 && std::uint64_t(*hi) < n) {
        drawn.resize(*hi + 1);
        for (std::size_t i = 0; i < n; ++i) drawn[ray[i]] = 1;
        const auto count = std::count(drawn.begin(), drawn.end(), 1);
        const auto stride = 1 + (count - 1) / cap;
        std::size_t rank = 0;
        for (std::size_t i = 0; i < drawn.size(); ++i) {
            if (!drawn[i]) continue;
            if (rank++ % stride == 0) out.ids.push_back(i);
            else drawn[i] = 0;
        }
    } else {
        std::vector<Index> ids(ray, ray + n);
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        const auto stride = 1 + (ids.size() - 1) / cap;
        for (std::size_t i = 0; i < ids.size(); i += stride) out.ids.push_back(ids[i]);
    }

    std::set<std::array<double, 9>> seen;
    for (std::size_t i = 0; i < n; ++i) {
        if (drawn.empty() ? !std::binary_search(out.ids.begin(), out.ids.end(), ray[i]) : !drawn[ray[i]])
            continue;
        if (polarized) {
            const auto *a = start(i), *b = end(i);
            const std::array<double, 9> key{double(ray[i]), double(bounce[i]), a[0], a[1], a[2],
                                            b[0], b[1], b[2], nm[i]};
            // NaN rows remain distinct. Signed zeros on coincident paths compare equal.
            if (std::none_of(key.begin(), key.end(), [](double x){ return std::isnan(x); })
                && !seen.insert(key).second) continue;
        }
        out.rows.push_back(i);
    }
    return out;
}

inline Selection select(const Index *ray, const Index *bounce, const double *start, const double *end,
                        const double *nm, std::size_t n, std::size_t cap, bool polarized) {
    return select_rows(ray, bounce, [start](auto i){ return start+3*i; },
                       [end](auto i){ return end+3*i; }, nm, n, cap, polarized);
}
} // namespace om::viewer
