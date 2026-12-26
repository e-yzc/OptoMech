#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace om {
// The caller releases the GIL. Each task owns a disjoint range and joins before return.
template <class Fn>
void parallel_for(std::size_t count, std::size_t workers, Fn fn) {
    if (!count) return;
    static const auto cores = std::thread::hardware_concurrency();
    workers = std::min({count, workers, std::size_t(cores)});
    if (workers <= 1) {
        fn(0, count);
        return;
    }
    const auto size = count / workers, extra = count % workers;
    auto task = [&](std::size_t job) {
        const auto start = job * size + std::min(job, extra);
        fn(start, start + size + (job < extra));
    };
#ifdef __APPLE__
    dispatch_apply_f(workers, dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0),
                     &task, [](void *context, std::size_t job) {
                         (*static_cast<decltype(task)*>(context))(job);
                     });
#else
    const int n = static_cast<int>(workers);
#pragma omp parallel for schedule(static) num_threads(n)
    for (int job = 0; job < n; ++job) task(job);
#endif
}
}
