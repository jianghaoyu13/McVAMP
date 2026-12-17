#include <vamp/bindings/python/robot_helper.hh>
#include <vamp/robots/psi_r1_trajectory18.hh>
#include "no_collision.hh"

struct TrajectorySimulation : SimulationWithoutCollisions<vamp::robots::PsiR1Trajectory18Kinematics>
{
    static constexpr const char *name = "psi_r1_trajectory18_unchecked";
    static inline auto cost(const Configuration &a, const Configuration &b) noexcept -> float
    {
        return vamp::robots::PsiR1Trajectory18::cost(a, b);
    }
};

void init_trajectory_simulation(nanobind::module_ &m)
{
    vamp::binding::init_robot<TrajectorySimulation>(m);
}
