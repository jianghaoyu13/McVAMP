"""Shared weighted path objective and continuous-curve motion measurements."""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad_vec

from replanning.limits import ACTIVE_NAMES

# Must match the trajectory variant's native weighted_fk.hh edge cost.
JOINT_SCALES = np.array([2.] * 4 + [1.] * 14)


@dataclass(frozen=True)
class Objective:
    priority: str = "short"
    goal_weight: float = .5
    max_goal_deviation_rad: float | None = np.pi / 3

    def __post_init__(self):
        if self.priority not in ("short", "time"):
            raise ValueError("优化目标必须是 short 或 time")
        if not np.isfinite(self.goal_weight) or self.goal_weight < 0:
            raise ValueError("终点姿态代价权重必须为非负有限值")
        if self.max_goal_deviation_rad is not None and (
                not np.isfinite(self.max_goal_deviation_rad) or self.max_goal_deviation_rad <= 0):
            raise ValueError("终点单关节偏差上限必须为正有限值，或关闭限制")

    def as_dict(self):
        return {"priority": self.priority, "goal_weight": float(self.goal_weight),
                "max_goal_deviation_rad": float(self.max_goal_deviation_rad) if self.max_goal_deviation_rad is not None else None,
                "joint_scales": dict(zip(ACTIVE_NAMES, JOINT_SCALES.tolist())),
                "cost": "weighted_joint_arc_length + goal_weight * weighted_goal_deviation",
                "native_edge_cost": "weighted_l2_waist2_arms1"}

    def allows_goal(self, q, reference):
        return self.max_goal_deviation_rad is None or np.max(abs(q - reference)) <= self.max_goal_deviation_rad + 1e-7

    def goal_cost(self, q, reference):
        return float(np.linalg.norm((q - reference) * JOINT_SCALES))

    def rank(self, details):
        score, duration = details["motion"]["objective_cost"], details["duration_s"]
        return (score, duration) if self.priority == "short" else (duration, score)


def path_length(points):
    return float(np.linalg.norm(np.diff(np.asarray(points), axis=0) * JOINT_SCALES, axis=1).sum())


def curve_metrics(curve, reference_goal, objective):
    """Integrate arc length and find each joint's turning points per interval.

    Normalized interval coordinates avoid ill-conditioned millisecond powers.
    Travel uses polynomial critical points, while arc lengths use adaptive
    quadrature (with its numerical error estimate recorded), not rendering FPS.
    """
    lengths, error = np.zeros(2), 0.
    travel = np.zeros(len(ACTIVE_NAMES))
    for i, width in enumerate(np.diff(curve.poly.x)):
        if width <= 0:
            continue
        degree = curve.poly.c.shape[0] - 1
        c = curve.poly.c[:, i] * width ** np.arange(degree, -1, -1)[:, None]
        derivative = c[:-1] * np.arange(degree, 0, -1)[:, None]
        if not len(derivative):
            continue
        def speed(u):
            dq = np.polynomial.polynomial.polyval(u, derivative[::-1])
            return np.array([np.linalg.norm(dq), np.linalg.norm(dq * JOINT_SCALES)])
        part, estimate = quad_vec(speed, 0., 1., epsabs=1e-9, epsrel=1e-7)
        lengths += part
        error += float(estimate)
        for j in range(len(ACTIVE_NAMES)):
            d = derivative[:, j]
            significant = np.flatnonzero(abs(d) > max(np.max(abs(d)), 1.) * 1e-12)
            roots = np.roots(d[significant[0]:]) if len(significant) else []
            turns = sorted([0., 1.] + [float(r.real) for r in roots if abs(r.imag) < 1e-8 and 0 < r.real < 1])
            travel[j] += np.abs(np.diff(np.polyval(c[:, j], turns))).sum()
    lower, upper = curve.extrema()
    goal_delta = curve.evaluate(curve.duration) - reference_goal
    deviation = objective.goal_cost(curve.evaluate(curve.duration), reference_goal)
    return {"joint_path_length_rad": float(lengths[0]), "weighted_path_length_rad": float(lengths[1]),
            "length_quadrature_error": error,
            "joint_travel_rad": dict(zip(ACTIVE_NAMES, travel.tolist())),
            "joint_range_rad": dict(zip(ACTIVE_NAMES, (upper - lower).tolist())),
            "max_joint_range_rad": float(np.max(upper - lower)),
            "goal_delta_rad": dict(zip(ACTIVE_NAMES, goal_delta.tolist())),
            "max_goal_deviation_rad": float(np.max(abs(goal_delta))),
            "weighted_goal_deviation_rad": deviation,
            "objective_cost": float(lengths[1] + objective.goal_weight * deviation)}
