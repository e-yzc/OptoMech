#include "wave/fft.h"
#include "core/parallel.h"
#include <exception>
#include <mutex>

// https://github.com/mreineck/pocketfft/tree/2b80f5e8f323e5c5f5aa8f4f579265d9c364728d
// See LICENSE.pocketfft. Use the engine thread budget, including the
// single-worker WebAssembly build. Cache a bounded set of immutable plans.
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 8
#define POCKETFFT_NAMESPACE om_pocketfft
#include "vendor/pocketfft/pocketfft_hdronly.h"

namespace om {
namespace {
using Complex = std::complex<double>;

void axis(Complex* data, std::size_t rows, std::size_t cols, bool along_rows,
          bool inverse, std::size_t workers) {
    if (!rows || !cols || !workers ||
        rows > std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(Complex) / cols)
        throw std::invalid_argument("Expected nonempty FFT grid and positive worker count");
    const auto length = along_rows ? cols : rows;
    const auto count = along_rows ? rows : cols;
    if (length == 1) return;
    const auto pitch = std::ptrdiff_t(sizeof(Complex));
    const om_pocketfft::stride_t stride{pitch * std::ptrdiff_t(cols), pitch};
    // A worker shares its temporary transform buffers across the whole strip.
    // Exceptions must stay on the originating thread until the join.
    std::exception_ptr failure;
    std::mutex lock;
    parallel_for(count, std::min(workers, 1 + rows * cols / 16384), [&](auto first, auto stop) {
        try {
            auto* begin = data + first * (along_rows ? cols : 1);
            om_pocketfft::shape_t shape{rows, cols};
            shape[along_rows ? 0 : 1] = stop - first;
            om_pocketfft::c2c(shape, stride, stride, {along_rows ? 1u : 0u}, !inverse,
                               begin, begin, inverse ? 1. / length : 1.);
        } catch (...) {
            std::lock_guard<std::mutex> guard(lock);
            failure = std::current_exception();
        }
    });
    if (failure) std::rethrow_exception(failure);
}
} // namespace

void fft_rows(Complex* data, std::size_t rows, std::size_t cols, bool inverse, std::size_t workers) {
    axis(data, rows, cols, true, inverse, workers);
}

void fft2(Complex* data, std::size_t rows, std::size_t cols, bool inverse, std::size_t workers) {
    fft_rows(data, rows, cols, inverse, workers);
    axis(data, rows, cols, false, inverse, workers);
}
} // namespace om
