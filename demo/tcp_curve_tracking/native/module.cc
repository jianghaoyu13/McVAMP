#include <nanobind/nanobind.h>

void init_trajectory_simulation(nanobind::module_ &);
void init_waist_simulation(nanobind::module_ &);

NB_MODULE(_tcp_no_collision, m)
{
    // Reuse VAMP's existing settings/environment registrations and ABI domain.
    nanobind::module_::import_("vamp");
    init_trajectory_simulation(m);
    init_waist_simulation(m);
    m.attr("collision_check_status") = "skipped";
}
