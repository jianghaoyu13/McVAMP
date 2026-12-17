"""Parametric curves and conservative chord-error subdivision (metres/radians)."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

KINDS = ("line", "arc", "circle", "sine", "helix", "spline", "polyline")


@dataclass(frozen=True)
class CurveSpec:
    kind: str = "sine"
    length: float = 0.08
    radius: float = 0.035
    amplitude: float = 0.015
    angle_deg: float = 180.0
    turns: float = 1.0
    scale: float = 1.0
    offset: tuple = (0.0, 0.0, 0.0)
    rotation_deg: tuple = (0.0, 0.0, 0.0)
    start_position: tuple | None = None
    end_position: tuple | None = None
    waypoints: tuple | None = None  # Ordered world-frame vertices, for polylines.
    control_points: tuple = ((0., 0., 0.), (.025, .025, 0.), (.055, -.025, .01), (.08, 0., 0.))

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Unknown curve: {self.kind}")
        for name in ("length", "radius", "amplitude", "angle_deg", "turns", "scale"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("offset", "rotation_deg"):
            a = np.asarray(getattr(self, name))
            if a.shape != (3,) or not np.isfinite(a).all():
                raise ValueError(f"{name} must contain three finite coordinates")
        if (self.start_position is None) != (self.end_position is None):
            raise ValueError("曲线起点和终点必须同时提供")
        for point in (self.start_position, self.end_position):
            if point is not None and (np.asarray(point).shape != (3,) or not np.isfinite(point).all()):
                raise ValueError("曲线端点必须是三个有限的世界坐标")
        p = np.asarray(self.control_points)
        minimum = 2 if self.kind == "polyline" else 3
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < minimum or not np.isfinite(p).all():
            raise ValueError(f"至少需要 {minimum} 个有限的三维控制点")
        if np.any(np.linalg.norm(np.diff(p, axis=0), axis=1) < 1e-8):
            raise ValueError("Consecutive control points must differ")
        if self.waypoints is not None:
            if self.kind != "polyline":
                raise ValueError("waypoints 仅用于折线类型")
            points = np.asarray(self.waypoints, dtype=float)
            if points.ndim != 2 or points.shape[1] != 3 or not 2 <= len(points) <= 64 or not np.isfinite(points).all():
                raise ValueError("折线需要 2～64 个有限的三维世界坐标")
            if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < 1e-5):
                raise ValueError("相邻路径点不能重合，间距至少为 0.01 毫米")
            if self.start_position is not None and (
                    not np.allclose(points[0], self.start_position, atol=1e-8, rtol=0)
                    or not np.allclose(points[-1], self.end_position, atol=1e-8, rtol=0)):
                raise ValueError("折线首末路径点必须与起点、终点坐标一致")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Segment:
    index: int
    a: float
    b: float
    start: np.ndarray
    end: np.ndarray
    chord_error_bound: float

    @property
    def frame(self):
        x = self.end - self.start
        x = x / np.linalg.norm(x)
        helper = np.eye(3)[np.argmin(np.abs(x))]
        z = np.cross(x, helper)
        z /= np.linalg.norm(z)
        return np.column_stack((x, np.cross(z, x), z))


class Curve:
    def __init__(self, spec, anchor, orientation):
        self.spec = spec
        self.anchor = np.asarray(anchor, dtype=float)
        self.orientation = np.asarray(orientation, dtype=float)
        self.rotation = Rotation.from_euler("xyz", spec.rotation_deg, degrees=True).as_matrix()
        self.polyline_points = np.asarray(spec.waypoints if spec.waypoints is not None else spec.control_points, dtype=float)
        if spec.kind == "polyline":
            distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.polyline_points, axis=0), axis=1))]
            self.knots = distances / distances[-1]
            self.spline = None
        else:
            self.knots = np.linspace(0, 1, len(spec.control_points))
            self.spline = CubicSpline(self.knots, spec.control_points, axis=0, bc_type="natural")
        self.zero = self.local(0.)
        self.local_chord = self.local(1.) - self.zero
        self.mapping = self.rotation * spec.scale
        if spec.kind == "polyline" and spec.waypoints is not None:
            self.origin = self.polyline_points[0].copy()
            self.world_chord = self.polyline_points[-1] - self.origin
            self.mapping = np.eye(3)
            return
        if spec.start_position is not None:
            self.origin = np.asarray(spec.start_position, dtype=float)
            self.world_chord = np.asarray(spec.end_position) - self.origin
            distance = np.linalg.norm(self.world_chord)
            if spec.kind == "circle":
                if distance > 1e-8:
                    raise ValueError("完整圆的起点和终点必须重合；拖动任一端点会平移整个圆")
            else:
                length = np.linalg.norm(self.local_chord)
                if distance < 1e-5 or length < 1e-8:
                    raise ValueError("非闭合曲线的起点和终点不能重合；完整圆请使用圆形模式")
                a, b = self.rotation @ self.local_chord / length, self.world_chord / distance
                cross = np.cross(a, b)
                sine, cosine = np.linalg.norm(cross), float(np.clip(a @ b, -1, 1))
                if sine > 1e-8:
                    align = Rotation.from_rotvec(cross / sine * np.arctan2(sine, cosine)).as_matrix()
                elif cosine < 0:
                    axis = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
                    align = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.pi).as_matrix()
                else:
                    align = np.eye(3)
                shape_scale = 1. if spec.kind == "arc" else spec.scale
                self.mapping = align @ self.rotation * (distance / length * shape_scale)
        else:
            self.origin = self.anchor + spec.offset
            self.world_chord = self.mapping @ self.local_chord

    def local(self, s):
        s = np.asarray(s)
        p = np.zeros((*s.shape, 3))
        c = self.spec
        if c.kind == "polyline":
            return np.stack([np.interp(s, self.knots, self.polyline_points[:, axis]) for axis in range(3)], axis=-1)
        if c.kind == "spline":
            return self.spline(s)
        p[..., 0] = c.length * s
        if c.kind == "sine":
            p[..., 1] = c.amplitude * np.sin(2 * np.pi * c.turns * s)
        elif c.kind in ("arc", "circle", "helix"):
            theta = (np.deg2rad(c.angle_deg) if c.kind == "arc" else 2 * np.pi * c.turns) * s
            if c.kind == "circle":
                theta = 2 * np.pi * s
            p[..., 0] = c.radius * np.sin(theta)
            p[..., 2] = c.radius * (1 - np.cos(theta))
            if c.kind == "helix":
                p[..., 1] = c.length * s
        return p

    def position(self, s):
        s = np.asarray(s)
        if self.spec.kind == "polyline" and self.spec.waypoints is not None:
            return self.local(s)
        if self.spec.start_position is None or self.spec.kind == "circle":
            return (self.local(s) - self.zero) @ self.mapping.T + self.origin
        residual = self.local(s) - self.zero - s[..., None] * self.local_chord
        return self.origin + s[..., None] * self.world_chord + residual @ self.mapping.T

    def local_control_point(self, index, world_position):
        """Invert the endpoint deformation for a draggable interior spline point."""
        s = self.knots[index]
        residual = np.linalg.solve(self.mapping, np.asarray(world_position) - self.origin - s * self.world_chord)
        return self.zero + s * self.local_chord + residual

    def pose(self, s):
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = self.orientation, self.position(s)
        return t

    def second_derivative_bound(self, a, b):
        c = self.spec
        if c.kind == "polyline":
            # A corner has no finite classical second-derivative bound. Split at
            # every vertex before treating the individual straight edges.
            return float("inf") if np.any((self.knots > a + 1e-12) & (self.knots < b - 1e-12)) else 0.
        if c.kind == "line":
            bound = 0.
        elif c.kind == "sine":
            bound = c.amplitude * (2 * np.pi * c.turns) ** 2
        elif c.kind == "spline":
            # Spline second derivatives are affine on every knot interval; the norm
            # attains its maximum at an endpoint of each interval.
            samples = np.r_[a, self.knots[(self.knots > a) & (self.knots < b)], b]
            bound = np.linalg.norm(self.spline(samples, 2), axis=1).max()
        else:
            angle = np.deg2rad(c.angle_deg) if c.kind == "arc" else 2 * np.pi * c.turns
            if c.kind == "circle":
                angle = 2 * np.pi
            bound = c.radius * angle ** 2
        return float(np.linalg.norm(self.mapping, ord=2) * bound)

    def subdivide(self, position_tolerance=.003, max_chord=.02):
        if not 0 < position_tolerance <= .02 or max_chord <= 0:
            raise ValueError("Position tolerance must be in (0, 0.02] m; chord length must be positive")
        intervals = []

        def split(a, b, depth=0):
            p, q = self.position(a), self.position(b)
            bound = self.second_derivative_bound(a, b) * (b - a) ** 2 / 8
            length = np.linalg.norm(q - p)
            if bound <= position_tolerance / 4 and 1e-8 < length <= max_chord * (1 + 1e-10):
                intervals.append((a, b, p, q, bound))
            elif depth >= 16:
                raise ValueError("Degenerate or excessively complex curve; change its parameters")
            else:
                middle = (a + b) / 2
                split(a, middle, depth + 1)
                split(middle, b, depth + 1)

        if self.spec.kind == "polyline":
            for a, b in zip(self.knots[:-1], self.knots[1:]):
                split(float(a), float(b))
        else:
            split(0., 1.)
        if len(intervals) > 2048:
            raise ValueError("Curve exceeds the 2048-segment demo budget")
        return [Segment(i, *data) for i, data in enumerate(intervals)]

    def nearest(self, point, a, b):
        # Always bounded to the assigned segment: self intersections cannot jump branches.
        if self.spec.kind == "polyline":
            start, end = self.position(a), self.position(b)
            direction = end - start
            fraction = float(np.clip((np.asarray(point) - start) @ direction / (direction @ direction), 0, 1))
            return a + fraction * (b - a), float(np.linalg.norm(start + fraction * direction - point))
        def error(s):
            return float(np.sum((self.position(s) - point) ** 2))
        opt = minimize_scalar(error, bounds=(a, b), method="bounded", options={"xatol": 1e-8})
        s = min((a, float(opt.x), b), key=error)
        return s, np.sqrt(error(s))

    def display_parameters(self, count=401):
        values = np.linspace(0, 1, count)
        return np.unique(np.r_[values, self.knots]) if self.spec.kind == "polyline" else values
