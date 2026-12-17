"""Local, immutable recorded joint data and independently reconstructed TCP poses.

The reference matches the old viewer's joint-linear interpolation. No TCP spline
is fitted, no recorded values are clamped, and no source-directory fallback exists.
"""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from demo.diaplay_trajctory.data import RobotSpec, parse_trajectory
from .curves import CurveSpec, Segment

DIRECTORY = Path(__file__).resolve().parent / "recorded_trajectories"
EXCLUDED = {"shoe_lift.yaml", "shoe_lift_lower.yaml"}
TRACKING_MODES = {"dual": "双 TCP 跟踪", "left": "左 TCP 跟踪（右侧保持初始位姿）",
                  "right": "右 TCP 跟踪（左侧保持初始位姿）"}


def available_recordings():
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    return tuple(item["name"] for item in manifest["files"] if item.get("selectable"))


def load_recording(name):
    if name not in available_recordings():
        raise ValueError("请选择完整的 20 轴录制轨迹；两条仅腰部轨迹不参与选择")
    path = DIRECTORY / name
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    expected = next(item["sha256"] for item in manifest["files"] if item["name"] == name)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"录制文件校验失败：{name}")
    return _parse_recording(name, content)


@lru_cache(maxsize=36)
def _parse_recording(name, content):
    import yaml
    clip = parse_trajectory(name, yaml.load(content, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)), RobotSpec.load())
    if clip is None or len(clip.names) != 20 or len(clip.times) < 2 or clip.duration <= 0:
        raise ValueError("录制轨迹必须包含完整的 20 轴和至少两个不同时间的采样点")
    clip.positions.setflags(write=False)
    clip.times.setflags(write=False)
    return clip


class RecordedReference:
    def __init__(self, model, name, mode="dual", expected_sha256=None):
        if mode not in TRACKING_MODES:
            raise ValueError("未知的录制跟踪模式")
        self.model, self.name, self.mode = model, name, mode
        self.clip = load_recording(name)
        self.sha256 = hashlib.sha256((DIRECTORY / name).read_bytes()).hexdigest()
        if expected_sha256 is not None and expected_sha256 != self.sha256:
            raise ValueError("报告引用的录制文件已改变")
        if not set(model.names).issubset(self.clip.names):
            raise ValueError("录制关节与规划模型不匹配")
        for joint in set(self.clip.names) - set(model.names):
            values = self.clip.positions[:, self.clip.names.index(joint)]
            if not np.allclose(values, model.defaults[joint], atol=1e-6, rtol=0):
                raise ValueError(f"{joint} 与轨迹模型固定值不一致；不能忽略头部运动")
        self.q = self.clip.positions[:, [self.clip.names.index(n) for n in model.names]].copy()
        self.knots = self.clip.times / self.clip.duration
        self.start = self.q[0].astype(np.float32)
        self.fixed = model.kinematics.poses(self.start)
        self.sides = (0, 1) if mode == "dual" else ((0,) if mode == "left" else (1,))
        self.side = 0 if mode == "left" else 1
        self.spec = CurveSpec(kind="line")  # compatibility; reports identify the recorded source separately
        self.orientation = self.fixed[self.side][:3, :3]
        self._cache = {}

    def configuration(self, s):
        return np.array([np.interp(s, self.knots, self.q[:, j]) for j in range(18)])

    def original_poses(self, s):
        key = float(s)
        if key not in self._cache:
            self._cache[key] = self.model.kinematics.poses(self.configuration(key))
        return self._cache[key]

    def poses(self, s):
        original = self.original_poses(s)
        return [original[i] if i in self.sides else self.fixed[i] for i in range(2)]

    def pose(self, s):
        return self.poses(float(s))[self.side]

    def position(self, s):
        values = np.asarray(s)
        if values.ndim == 0:
            return self.pose(float(values))[:3, 3]
        return np.array([self.position(float(v)) for v in values])

    def display_parameters(self, count=401):
        return np.unique(np.r_[self.knots, np.linspace(0, 1, count)])

    def metadata(self):
        full = dict(self.model.defaults)
        full.update(zip(self.clip.names, self.clip.positions[0].tolist()))
        return {"name": self.name, "sha256": self.sha256, "mode": self.mode,
                "duration_s": self.clip.duration, "samples": len(self.knots),
                "interpolation": "joint-linear at original nonuniform timestamps, then URDF FK",
                "full_initial_configuration": full, "warnings": self.clip.warnings}

    def subdivide(self, position_tolerance=.003, max_chord=.02, angle_tolerance=np.deg2rad(2.), match_orientation=True):
        """Small overlapping pose regions, with all original knots retained in validation.

        This subdivision is a sampled envelope, not an analytic curve certificate.
        Every produced motion is additionally audited at its assigned source time.
        Stationary and orientation-only intervals are valid segments too.
        """
        intervals = []
        def split(a, b, depth=0):
            interior = self.knots[(self.knots > a) & (self.knots < b)]
            samples = np.unique(np.r_[a, interior, (a + b) / 2, b])
            # Check midpoints of the original joint-linear reference edges as well.
            samples = np.unique(np.r_[samples, (samples[:-1] + samples[1:]) / 2])
            targets = [self.poses(float(s)) for s in samples]
            middle = self.poses((a + b) / 2)
            extent, turn = 0., 0.
            for side in self.sides:
                extent = max(extent, max(np.linalg.norm(p[side][:3, 3] - middle[side][:3, 3]) for p in targets))
                turn = max(turn, max(Rotation.from_matrix(middle[side][:3, :3].T @ p[side][:3, :3]).magnitude() for p in targets))
            travel = np.max(np.ptp(np.array([self.configuration(float(s)) for s in samples]), axis=0))
            if extent <= position_tolerance * .38 and (not match_orientation or turn <= angle_tolerance * .32) and travel <= .08:
                intervals.append((a, b, self.position(a), self.position(b), 0.))
            elif depth >= 20 or len(intervals) >= 16000:
                raise ValueError("录制轨迹超出分段预算，请检查文件或容差")
            else:
                m = (a + b) / 2
                split(a, m, depth + 1)
                split(m, b, depth + 1)
        split(0., 1.)
        if len(intervals) > 16000:
            raise ValueError("录制轨迹超出 16000 段预算")
        return [Segment(i, *values) for i, values in enumerate(intervals)]


def source_audit(reference, environment=None):
    model = reference.model
    env = environment if environment is not None else model.environment
    bounds = np.any((reference.q < model.lower) | (reference.q > model.upper), axis=1)
    if model.ignore_collisions:
        invalid = np.flatnonzero(bounds)
        first = int(invalid[0]) if len(invalid) else None
        return {"bounds_samples": int(bounds.sum()), "collision_samples": None, "collision_edges": None,
                "first_invalid_sample": first, "first_invalid_time_s": float(reference.clip.times[first]) if first is not None else None,
                "start_valid": bool(not bounds[0]), "model": model.robot_name, "collision_check_status": "skipped",
                "scope": "joint limits only; collision checks skipped for simulation"}
    collision = np.array([not model.module.validate(q.astype(np.float32), env, check_bounds=False) for q in reference.q])
    edges = [i + 1 for i, (a, b) in enumerate(zip(reference.q[:-1], reference.q[1:]))
             if not model.module.validate_motion(a.astype(np.float32), b.astype(np.float32), env, check_bounds=False)]
    invalid = np.flatnonzero(bounds | collision)
    first = min([*invalid.tolist(), *edges], default=None)
    return {"bounds_samples": int(bounds.sum()), "collision_samples": int(collision.sum()),
            "collision_edges": len(edges), "first_invalid_sample": first,
            "first_invalid_time_s": float(reference.clip.times[first]) if first is not None else None,
            "start_valid": bool(not bounds[0] and not collision[0]), "model": model.robot_name, "collision_check_status": "performed",
            "scope": "original samples and native sphere motion checks; no physical certificate"}
