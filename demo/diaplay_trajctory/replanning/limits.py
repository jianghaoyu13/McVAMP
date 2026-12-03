"""Map the controller's ROS parameter arrays to named, intersected limits."""

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from data import URDF_PATH

LIMITS_PATH = Path(__file__).resolve().parents[1] / "config/psi_r1.yaml"
CONTROLLER_ORDER = tuple(["head_yaw_joint", "head_pitch_joint", "torso_yaw_joint",
                          "torso_pitch_joint", "knee_pitch_joint", "ankle_pitch_joint"] +
                         [f"{side}_arm_joint{i}" for side in ("left", "right") for i in range(1, 8)])
ACTIVE_NAMES = tuple(["ankle_pitch_joint", "knee_pitch_joint", "torso_pitch_joint", "torso_yaw_joint"] +
                     [f"{side}_arm_joint{i}" for side in ("left", "right") for i in range(1, 8)])
HEAD_VALUES = {"head_yaw_joint": -0.048717743095, "head_pitch_joint": 0.172785920083}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Limits:
    names: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    jerk: np.ndarray
    source_hash: str

    def select(self, names):
        indices = [self.names.index(n) for n in names]
        return Limits(tuple(names), *(getattr(self, field)[indices].copy() for field in
                      ("lower", "upper", "velocity", "acceleration", "jerk")),
                      self.source_hash)

    def position_violations(self, minimum, maximum, tolerance=1e-7):
        return [self.names[i] for i in range(len(self.names))
                if minimum[i] < self.lower[i] - tolerance or maximum[i] > self.upper[i] + tolerance]


def load_limits(path=LIMITS_PATH):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    robot = config["/**"]["ros__parameters"]["robot"]["joint_limits"]
    stream = config["joint_controller_node"]["ros__parameters"]["stream"]
    arrays = {}
    for key, values in {"lower": robot["lower"], "upper": robot["upper"],
                        "robot_velocity": robot["velocity"], "velocity": stream["max_velocity"],
                        "acceleration": stream["max_acceleration"], "jerk": stream["max_jerk"]}.items():
        a = np.asarray(values, dtype=float)
        if a.shape != (20,) or not np.isfinite(a).all():
            raise ValueError(f"{key} 必须是按控制器顺序排列的 20 个有限数值")
        if key not in ("lower", "upper") and np.any(a <= 0):
            raise ValueError(f"{key} 必须为正数")
        arrays[key] = a
    joints = {j.get("name"): j for j in ET.parse(URDF_PATH).getroot().findall("joint")}
    for i, name in enumerate(CONTROLLER_ORDER):
        limit = joints[name].find("limit")
        arrays["lower"][i] = max(arrays["lower"][i], float(limit.get("lower", "-inf")))
        arrays["upper"][i] = min(arrays["upper"][i], float(limit.get("upper", "inf")))
        arrays["velocity"][i] = min(arrays["velocity"][i], arrays["robot_velocity"][i],
                                     float(limit.get("velocity", "inf")))
    if np.any(arrays["lower"] >= arrays["upper"]):
        raise ValueError("URDF 与机器人位置限值交集为空")
    return Limits(CONTROLLER_ORDER, *(arrays[k] for k in
                  ("lower", "upper", "velocity", "acceleration", "jerk")), sha(path))
