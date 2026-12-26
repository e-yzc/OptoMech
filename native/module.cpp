#include <nanobind/nanobind.h>

void bind_field(nanobind::module_ &m);
void bind_turn(nanobind::module_ &m);
void bind_focus(nanobind::module_ &m);
void bind_power(nanobind::module_ &m);
void bind_phases(nanobind::module_ &m);
void bind_clip(nanobind::module_ &m);

NB_MODULE(_optomech_native, m) {
    m.attr("ABI_VERSION") = 2;
    bind_field(m);
    bind_turn(m);
    bind_clip(m);
    bind_phases(m);
    bind_power(m);
    bind_focus(m);
}
