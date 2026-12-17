"""Versioned reproducible scenes. Coordinates are world-frame metres."""

from dataclasses import replace

from .curves import CurveSpec

SCENES = ("free", "arm_obstacle", "blocked", "reconfigure")


def preset(name, side=1):
    if name not in SCENES:
        raise ValueError(f"Unknown scene: {name}")
    curve = CurveSpec()
    if name == "blocked":
        curve = replace(curve, kind="line", length=.18)
    return curve


def obstacles_for(name, model, curve, side):
    if name in ("free", "reconfigure"):
        return []
    if name == "blocked":
        return [{"center": curve.position(.8).tolist(), "radius": .045, "label": "TCP 路径阻挡"}]
    # Numerical fixture checked with the documented bent-arm start; mirror for left.
    center = [.33848557116999445, -.6436609888103919, 1.4304648005365692]
    if side == 0:
        center[1] *= -1
    return [{"center": center, "radius": .025, "label": "手臂障碍物"}]
