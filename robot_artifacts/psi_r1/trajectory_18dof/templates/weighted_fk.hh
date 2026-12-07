#pragma once

// Reuse the complete upstream kinematics template without copying it. Only the
// generated struct identifier is renamed; collision geometry and FK stay exact.
#define {{name}} {{name}}Kinematics
{% include "kinematics" %}
#undef {{name}}

namespace vamp::robots
{
struct {{name}} final : {{name}}Kinematics
{
    alignas(Configuration::S::Alignment) static constexpr std::array<float, dimension> metric_scales{
        2.F, 2.F, 2.F, 2.F, 1.F, 1.F, 1.F, 1.F, 1.F,
        1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F, 1.F
    };
    // Edge costs are shared by AORRTC and all native simplification routines.
    // A radian of waist motion counts twice as much as a radian of arm motion.
    static inline auto cost(const Configuration &a, const Configuration &b) noexcept -> float
    {
        auto delta = (a - b) * Configuration(metric_scales);
        return delta.l2_norm();
    }
};
}
