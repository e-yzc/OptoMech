// Bounds used both to build the scene index and to refine its leaves.
#pragma once
#include "core/physics.h"

namespace physics {
struct IndexObject {
    std::array<double, 3> center, extent;

    bool set(I k, View<const double, 2> sf, View<const double, 2> bf) {
        const I j = k - sf.shape[0];
        const double radius = std::sqrt(j < 0 ? sf(k, BR2) : bf(j, B_BR2));
        if (!std::isfinite(radius)) return false;
        for (I a = 0; a < 3; ++a) {
            center[a] = j < 0 ? sf(k, O + a) : bf(j, B_C + a);
            if (!std::isfinite(center[a])) return false;
            extent[a] = radius;
            if (j >= 0) {
                double half = 0;
                for (I d = 0; d < 3; ++d) {
                    const I h = d == 1 && bf(j, B_ROUND) == 1.0 ? 0 : d;
                    half += std::abs(bf(j, B_AX + 3 * d + a)) * bf(j, B_H + h);
                }
                if (half >= 0) extent[a] = std::min(radius, half);
            }
        }
        return true;
    }
};
} // namespace physics
