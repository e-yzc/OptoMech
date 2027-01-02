#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#elif defined(_MSC_VER)
#include <execution>
#include <numeric>
#include <vector>
#endif

#ifdef OPTOMECH_INSPECT_CANCEL
#include <functional>
#include <stdexcept>
#include <utility>
#endif

namespace om {
#ifdef OPTOMECH_INSPECT_CANCEL
// Check for a superseded viewer request only on its dispatch thread. Nested
// loops must never throw through a platform thread-pool callback.
inline thread_local const std::function<bool()>* disconnected=nullptr;
struct ScopedProbe {
    const std::function<bool()>* saved;
    explicit ScopedProbe(const std::function<bool()>* probe):saved(std::exchange(disconnected,probe)) {}
    ~ScopedProbe(){ disconnected=saved; }
};
#endif
// The caller releases the GIL. Each task owns a disjoint range and joins before return.
template <class Fn>
void parallel_for(std::size_t count, std::size_t workers, Fn fn) {
    if (!count) return;
#ifdef OPTOMECH_INSPECT_CANCEL
    ScopedProbe scope(nullptr);
    if (scope.saved && (*scope.saved)()) throw std::runtime_error("Viewer request cancelled");
#endif
#ifdef __EMSCRIPTEN__
    // The offline viewer already runs in a dedicated browser worker.
    fn(0, count);
#else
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
#elif defined(_MSC_VER)
    // MSVC implements parallel algorithms on the Windows thread pool.
    std::vector<std::size_t> jobs(workers);
    std::iota(jobs.begin(), jobs.end(), std::size_t{0});
    std::for_each(std::execution::par, jobs.begin(), jobs.end(), task);
#else
    const int n = static_cast<int>(workers);
#pragma omp parallel for schedule(static) num_threads(n)
    for (int job = 0; job < n; ++job) task(job);
#endif
#endif
}
}
