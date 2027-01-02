#pragma once
#include "mechanics/mechanics.h"
#include "tracing/intersection.h"
#include "scene/records.h"
#include "scene/scene.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace optomech::mount_stack {
using namespace mech;

inline const Value& mechanical(Records& records, const std::string& pn, const std::string& kind) {
    const auto& record = records.part(pn);
    if (record.get("kind").text() != kind)
        throw std::invalid_argument(pn + ": expected a " + kind);
    return record.get("mechanical");
}

inline XY pair(const Value& value) {
    const auto& items = value.list();
    if (items.size() != 2) throw std::invalid_argument("expected a pair of coordinates");
    return {items[0].number(), items[1].number()};
}

inline double dimension(const Value& m, const std::string& key) { return m.get(key).number(true); }

struct Stack {
    const Element& el;
    std::string part;
    double yaw, offset, length, diameter, bore_depth;
    XY center;
    Mount mount;
    double pitch = 0, front = 0;
    bool placeholder = false;
    std::optional<std::array<Body,3>> clamp;
    double ring_face = none;
    CellFit fit{};
    std::optional<Shoulder> shoulder;
};

Stack resolve(const Element& e, Records& records, std::vector<Support>& supports, Scene& scene);
} // namespace optomech::mount_stack
