#include <vamp/bindings/python/robot_helper.hh>
#include <vamp/robots/psi_r1_waist18.hh>
#include "no_collision.hh"

struct WaistSimulation : SimulationWithoutCollisions<vamp::robots::PsiR1waist18>
{
    static constexpr const char *name = "psi_r1_waist18_unchecked";
};

void init_waist_simulation(nanobind::module_ &m)
{
    vamp::binding::init_robot<WaistSimulation>(m);
}
