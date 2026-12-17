"""Palm tool frames, expressed on fixed hand bases without changing the URDF."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from demo.dual_tcp_planning.kinematics import Kinematics


def load_tools(urdf_path, flange_fk, names, defaults, config_path=None):
    path = Path(config_path) if config_path else Path(__file__).with_name("config.json")
    data = json.loads(path.read_text())
    offsets, local_offsets, parent_fk = tool_frames(urdf_path, flange_fk, names, defaults, data["palm_tcps"])
    initial = data["initial_joints"]
    if set(initial) != set(names) or not np.isfinite(list(initial.values())).all():
        raise ValueError("initial_joints 必须提供全部 18 个活动关节的有限弧度值")
    return path.resolve(), data, offsets, local_offsets, parent_fk


def tool_frames(urdf_path, flange_fk, names, defaults, palm_tcps):
    """Resolve only fixed palm geometry, independently of a scene's initial pose."""
    definitions = [palm_tcps[side] for side in ("left", "right")]
    parents = [d["parent_frame"] for d in definitions]
    joints = ET.parse(urdf_path).getroot().findall("joint")
    by_child = {j.find("child").get("link"): j for j in joints}
    # Tool offsets must stay constant for all q and all finger postures. Reject
    # any non-fixed joint between the compiled flange and the chosen parent.
    for flange, parent in zip(("left_arm_ee_link", "right_arm_ee_link"), parents):
        child = parent
        while child != flange:
            joint = by_child.get(child)
            if joint is None or joint.get("type") != "fixed":
                raise ValueError(f"掌心基准 {parent} 必须通过固定关节连接到 {flange}")
            child = joint.find("parent").get("link")
    parent_fk = Kinematics(names, defaults, urdf_path, parents)
    zero = np.zeros(len(names))
    offsets, local_offsets = [], []
    for definition, flange, parent in zip(definitions, flange_fk.poses(zero), parent_fk.poses(zero)):
        xyz = np.asarray(definition["xyz_m"], dtype=float)
        rpy = np.asarray(definition["rpy_deg"], dtype=float)
        if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite([xyz, rpy]).all():
            raise ValueError("掌心偏移 xyz_m / rpy_deg 必须为有限三维向量")
        local = np.eye(4)
        local[:3, 3] = xyz
        local[:3, :3] = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()
        local_offsets.append(local)
        offsets.append(np.linalg.inv(flange) @ parent @ local)
    return tuple(offsets), tuple(local_offsets), parent_fk


class PalmKinematics:
    """Independent URDF FK followed by a rigid, flange-local tool transform."""

    def __init__(self, flange_fk, offsets):
        self.flange_fk = flange_fk
        self.offsets = offsets

    def pose(self, side, q):
        return self.flange_fk.pose(side, q) @ self.offsets[side]

    def poses(self, q):
        return [self.pose(side, q) for side in (0, 1)]
