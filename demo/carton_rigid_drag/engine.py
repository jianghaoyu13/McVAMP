"""Shared continuous IK with a recorded-pose native float convergence setting."""

from dataclasses import replace
import time

from demo.bimanual_rigid_drag.engine import Engine as DragEngine
from .geometry import carton_grasp


class Engine(DragEngine):
    def __init__(self, model, options=None):
        super().__init__(model, options, grasp=carton_grasp(model.kinematics.poses(model.home)))
        # This compiled trajectory variant stalls at a tighter squared native
        # residual on pure rotations. Only the numerical convergence threshold
        # changes: independent palm/edge acceptance tolerances stay unchanged.
        self.settings.tolerance = 1e-9

    def step(self, start, target):
        began = time.perf_counter()
        result = super().step(start, target)
        # Float projection can stall before the stricter visual deadband. A stop
        # counts as reached only if independent FK already passes the advertised
        # final target AND relative-pose tolerances; never accept invalid states.
        if not result.moved and result.reason in (
                "局部求解无法继续接近目标", "局部求解未收敛，目标可能不可达或接近奇异位形"):
            goal, relative = self.errors(result.points[-1], target)
            o = self.options
            if (goal[0] <= o.position_tolerance and goal[1] <= o.orientation_tolerance
                    and relative[0] <= o.relative_position_tolerance
                    and relative[1] <= o.relative_orientation_tolerance):
                return replace(result, reason="已到达目标", elapsed_ms=(time.perf_counter()-began)*1000)
        return result
