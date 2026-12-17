#pragma once

// Demo-only robot facade. All kinematics, bounds, TSR kernels and weighted
// distances are inherited verbatim. Only the two collision dispatches change.
// The production robot headers, SRDF and installed VAMP module stay untouched.
template <class Base>
struct SimulationWithoutCollisions : Base
{
    template <std::size_t rake, std::size_t stride = Base::dimension>
    static inline bool fkcc(
        const vamp::collision::Environment<vamp::FloatVector<rake>> &,
        const vamp::FloatVector<rake, stride> &) noexcept
    {
        return true;
    }

    template <std::size_t rake, std::size_t stride = Base::dimension>
    static inline bool fkcc_attach(
        const vamp::collision::Environment<vamp::FloatVector<rake>> &,
        const vamp::FloatVector<rake, stride> &) noexcept
    {
        return true;
    }
};
