#include <nanobind/nanobind.h>

void bind_field(nanobind::module_ &m);
void bind_turn(nanobind::module_ &m);

NB_MODULE(_optomech_native, m) {
    m.attr("ABI_VERSION") = 1;
    bind_field(m);
    bind_turn(m);
}
