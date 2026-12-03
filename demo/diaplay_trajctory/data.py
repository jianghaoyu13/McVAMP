"""Read named joint trajectories without depending on ROS or VAMP."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEMO_TITLE = "PSI R1 · 轨迹回放与重规划对比"
URDF_PATH = ROOT / "robot_description/psi_r1/urdf/Psi_R1.local.urdf"
DEFAULT_TRAJECTORY_DIR = Path(__file__).resolve().parent / "trajectory"
MOTION_EPS = 1e-5


@dataclass
class RobotSpec:
    names: tuple[str, ...]
    limits: dict[str, tuple[float, float]]

    @classmethod
    def load(cls, path=URDF_PATH):
        joints = [j for j in ET.parse(path).getroot().findall("joint")
                  if j.attrib["type"] != "fixed" and j.find("mimic") is None]
        limits = {}
        for joint in joints:
            limit = joint.find("limit")
            if limit is not None and joint.attrib["type"] != "continuous":
                limits[joint.attrib["name"]] = (
                    float(limit.attrib.get("lower", "-inf")),
                    float(limit.attrib.get("upper", "inf")))
        return cls(tuple(j.attrib["name"] for j in joints), limits)


@dataclass
class Trajectory:
    name: str
    group: str
    names: tuple[str, ...]
    times: np.ndarray
    positions: np.ndarray
    source: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    @property
    def duration(self):
        return float(self.times[-1])

    @property
    def moving_names(self):
        return tuple(n for n, span in zip(self.names, np.ptp(self.positions, axis=0))
                     if span > MOTION_EPS)


def parse_trajectory(name, data, spec):
    """Return None for configuration YAML; raise ValueError for bad trajectories."""
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层必须是映射")
    if "joint_names" not in data and "points" not in data:
        return None
    names = data.get("joint_names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError("joint_names 必须是非空关节名称列表")
    if len(set(names)) != len(names):
        raise ValueError("joint_names 包含重复名称")
    unknown = set(names) - set(spec.names)
    if unknown:
        raise ValueError(f"非独立关节或未知关节：{', '.join(sorted(unknown))}")
    points = data.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("points 必须包含至少一个采样点")
    times, positions = [], []
    for i, point in enumerate(points):
        try:
            if not isinstance(point, dict):
                raise ValueError("采样点必须是映射")
            t = float(point["time_from_start"])
            if not np.isfinite(t) or t < 0:
                raise ValueError("时间必须为有限非负数")
            times.append(t)
            for key in ("positions", "velocities", "accelerations", "jerks"):
                if key != "positions" and key not in point:
                    continue
                values = np.asarray(point[key], dtype=float)
                if values.shape != (len(names),) or not np.all(np.isfinite(values)):
                    raise ValueError(f"{key} 必须包含 {len(names)} 个有限数值")
                if key == "positions":
                    positions.append(values)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"采样点 {i}：{error}") from error
    times, positions = np.asarray(times), np.asarray(positions)
    if np.any(np.diff(times) <= 0):
        raise ValueError("time_from_start 必须严格递增")
    warnings = []
    for i, joint in enumerate(names):
        if joint in spec.limits:
            lower, upper = spec.limits[joint]
            values = positions[:, i]
            count = int(np.count_nonzero((values < lower - 1e-6) | (values > upper + 1e-6)))
            if count:
                warnings.append(f"{joint}：{count} 个点超出 [{lower:g}, {upper:g}] rad；保留原值")
    return Trajectory(name, str(data.get("group_name", "未分组")), tuple(names),
                      times - times[0], positions, data, warnings)


@dataclass
class Catalog:
    spec: RobotSpec
    trajectories: dict[str, Trajectory]
    errors: list[str]
    skipped: list[str]
    baseline: np.ndarray
    baseline_label: str


def load_catalog(directory=DEFAULT_TRAJECTORY_DIR, spec=None):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"轨迹目录不存在：{directory}")
    spec = spec or RobotSpec.load()
    trajectories, errors, skipped = {}, [], []
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in (".yaml", ".yml") or not path.is_file():
            continue
        try:
            trajectory = parse_trajectory(path.name, yaml.load(path.read_text(), Loader=loader), spec)
            if trajectory is None:
                skipped.append(path.name)
            else:
                trajectories[path.name] = trajectory
        except (OSError, UnicodeError, yaml.YAMLError, ValueError, TypeError) as error:
            errors.append(f"{path.name}：{error}")
    if not trajectories:
        raise ValueError("没有可播放的有效轨迹。\n" + "\n".join(errors))
    baseline = np.zeros(len(spec.names))
    home = trajectories.get("shoe_home.yaml")
    if home is None:
        # A custom directory still uses the repository's home pose when available.
        try:
            path = DEFAULT_TRAJECTORY_DIR / "shoe_home.yaml"
            home = parse_trajectory(path.name, yaml.load(path.read_text(), Loader=loader), spec)
        except (OSError, UnicodeError, yaml.YAMLError, ValueError, TypeError):
            pass
    label = "shoe_home 首帧；手指零位" if home is not None else "全零（未找到有效 shoe_home）"
    if home is not None:
        index = {n: i for i, n in enumerate(spec.names)}
        for name, value in zip(home.names, home.positions[0]):
            baseline[index[name]] = value
    return Catalog(spec, trajectories, errors, skipped, baseline, label)
