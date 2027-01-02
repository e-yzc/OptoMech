#pragma once

#include "bindings/buffers.h"

#include <limits>
#include <memory>
#include <stdexcept>

namespace om {
template <typename... A> void check_rows(size_t n, const A &...a) {
    if (((a.shape(0) != n || reinterpret_cast<std::uintptr_t>(a.data()) % alignof(decltype(*a.data()))) || ...))
        throw nb::value_error("Expected aligned arrays with matching row counts");
}

// Allocate uninitialized output columns without the GIL. Hand storage to
// NumPy once, with the GIL held. A returned slice keeps the owner alive.
template <typename T> class Owned {
    size_t rows_, columns_;
    std::unique_ptr<T[]> storage_;

  public:
    explicit Owned(size_t rows, size_t columns = 0) : rows_(rows), columns_(columns) {
        const size_t width = columns ? columns : 1;
        if (rows > std::numeric_limits<size_t>::max() / sizeof(T) / width)
            throw std::length_error("Ray column is too large");
        storage_.reset(new T[rows * width]);
    }

    T *data() { return storage_.get(); }
    T &operator[](size_t i) { return storage_[i]; }

    auto array(size_t rows) {
        if (!storage_ || rows > rows_)
            throw std::logic_error("Invalid output column transfer");
        nb::capsule owner(storage_.get(), [](void *p) noexcept { delete[] static_cast<T *>(p); });
        const size_t shape[] = {rows, columns_};
        return nb::ndarray<nb::numpy, T>(storage_.release(), columns_ ? 2 : 1, shape, owner);
    }

    auto array() { return array(rows_); }
};
} // namespace om
