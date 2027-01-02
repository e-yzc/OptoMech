#pragma once

#include <complex>
#include <cstddef>

namespace om {
// In-place, row-major complex transforms. Forward has the negative sign,
// inverse divides by the length of each transformed dimension.
void fft_rows(std::complex<double>* data, std::size_t rows, std::size_t cols,
              bool inverse, std::size_t workers);
void fft2(std::complex<double>* data, std::size_t rows, std::size_t cols,
          bool inverse, std::size_t workers);
} // namespace om
