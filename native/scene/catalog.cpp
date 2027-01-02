// One opportunistic CLI read during imports. Python verifies the names, order and
// contents and handles any failure through the ordinary catalog loader.
#include <nanobind/nanobind.h>

#ifdef __EMSCRIPTEN__
void bind_catalog(nanobind::module_ &) {}  // Browser installs use the bundled snapshot.
#else
#include "scene/catalog_files.h"

namespace nb = nanobind;
namespace {
nb::dict read_catalog(const char *directory) {
    Files files;
    {
        nb::gil_scoped_release release;
        scan(directory, files);
    }
    nb::dict result;
    for (const auto &[name, data] : files)
        result[nb::str(name.c_str())] = nb::bytes(data.data(), data.size());
    return result;
}
} // namespace

void bind_catalog(nb::module_ &m) {
    m.def("read_catalog", &read_catalog, nb::arg("directory"));
}
#endif
