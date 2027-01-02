#pragma once
#include "scene/scene.h"
#include <algorithm>
#include <stdexcept>

namespace optomech {
// The image consumer and column export share launch validation, pupil
// normalization and a single bounce / split budget across all ranges.
struct LaunchBatches {
    std::size_t total = 0;
    om::transport::Params params;
    om::transport::BatchBudget budget;
    std::vector<om::transport::Ray> rays;

    LaunchBatches(Scene& scene, std::size_t override_count, std::size_t limit, bool large,
                  bool blocking, std::size_t workers) {
        for (auto& src : scene.sources) {
            if (override_count) src.count = override_count;
            if (src.count > limit-total) throw std::invalid_argument("launch exceeds max_rays");
            src.first_ray = total;
            total += src.count;
        }
        if (!large && total > 200000) throw std::invalid_argument("use --allow-large for this launch");
        if (!blocking) scene.packed.bf.clear();
        params.workers = workers;
        params.max_rays = limit;
        params.min_child_power = scene.min_child_power;
    }

    template<class Consumer>
    void run(const Scene& scene, std::size_t batch, Consumer consume) {
        params.budget = &budget;
        rays.reserve(std::min({total,batch,std::size_t(65536)}));
        std::size_t next = 0;
        om::transport::for_launch_batches(total,batch,[&](auto first, auto stop) {
            rays.clear();
            while (first+rays.size() < stop) {
                const auto& src = scene.sources.at(next);
                auto local = first+rays.size()-src.first_ray;
                auto end = std::min(stop-src.first_ray,src.count);
                emit_pupil(src,local,end,rays);
                if (end == src.count) ++next;
            }
            consume(first,stop,rays,params);
        });
    }
};
} // namespace optomech
