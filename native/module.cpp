#include <nanobind/nanobind.h>

void bind_attach(nanobind::module_ &m);
void bind_geometric(nanobind::module_ &m);
void bind_mechanics(nanobind::module_ &m);
void bind_scene(nanobind::module_ &m);
void bind_transport(nanobind::module_ &m);
void bind_catalog(nanobind::module_ &m);
void bind_field(nanobind::module_ &m);
void bind_physical(nanobind::module_ &m);
void bind_viewer(nanobind::module_ &m);
void bind_ordered(nanobind::module_ &m);
void bind_fft(nanobind::module_ &m);
void bind_mesh_map(nanobind::module_ &m);
void bind_turn(nanobind::module_ &m);
void bind_focus(nanobind::module_ &m);
void bind_power(nanobind::module_ &m);
void bind_phases(nanobind::module_ &m);
void bind_clip(nanobind::module_ &m);
void bind_nearest(nanobind::module_ &m);
void bind_interact(nanobind::module_ &m);
void bind_bookkeeping(nanobind::module_ &m);
void bind_segments(nanobind::module_ &m);
void bind_regroup(nanobind::module_ &m);
void bind_trace_power(nanobind::module_ &m);
void bind_spatial(nanobind::module_ &m);

NB_MODULE(_optomech_native, m) {
    m.attr("ABI_VERSION") = 22;
    bind_geometric(m);
    bind_attach(m);
    bind_mechanics(m);
    bind_scene(m);
    bind_transport(m);
    bind_catalog(m);
    bind_trace_power(m);
    bind_spatial(m);
    bind_field(m);
    bind_physical(m);
    bind_viewer(m);
    bind_ordered(m);
    bind_fft(m);
    bind_mesh_map(m);
    bind_turn(m);
    bind_interact(m);
    bind_nearest(m);
    bind_clip(m);
    bind_phases(m);
    bind_power(m);
    bind_focus(m);
    bind_regroup(m);
    bind_segments(m);
    bind_bookkeeping(m);
}
