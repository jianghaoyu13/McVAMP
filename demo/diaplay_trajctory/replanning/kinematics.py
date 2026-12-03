"""Small full-tree FK shared by the main process and the isolated Coal worker."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def transform(origin):
    value = np.eye(4)
    if origin is not None:
        value[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        value[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return value


class FullKinematics:
    def __init__(self, path):
        self.root = ET.parse(path).getroot()
        joints = list(self.root.findall("joint"))
        children = {j.find("child").get("link") for j in joints}
        self.roots = {l.get("name"): np.eye(4) for l in self.root.findall("link") if l.get("name") not in children}
        self.joints = []
        visited = set(self.roots)
        while joints:
            ready = [j for j in joints if j.find("parent").get("link") in visited]
            if not ready:
                raise ValueError("URDF 运动学树存在环或缺少父节点")
            for joint in ready:
                name = joint.get("name")
                axis = joint.find("axis")
                axis = np.fromstring(axis.get("xyz") if axis is not None else "1 0 0", sep=" ")
                norm = np.linalg.norm(axis)
                if norm == 0 and joint.get("type") != "fixed":
                    raise ValueError(f"非固定关节的轴为零：{name}")
                axis = axis / norm if norm else np.array([1., 0., 0.])
                x, y, z = axis
                skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
                mimic = joint.find("mimic")
                self.joints.append((name, joint.find("parent").get("link"), joint.find("child").get("link"),
                                    joint.get("type"), transform(joint.find("origin")), skew, skew @ skew,
                                    None if mimic is None else (mimic.get("joint"), float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0)))))
                visited.add(joint.find("child").get("link"))
                joints.remove(joint)

    def poses(self, configuration):
        poses = dict(self.roots)
        for name, parent, child, kind, origin, skew, skew2, mimic in self.joints:
            angle = configuration.get(name, 0.0)
            if mimic is not None:
                angle = configuration.get(mimic[0], 0.0) * mimic[1] + mimic[2]
            if kind in ("revolute", "continuous") and angle != 0:
                local = origin.copy()
                local[:3, :3] = origin[:3, :3] @ (np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew2)
            elif kind in ("revolute", "continuous", "fixed"):
                local = origin
            else:
                raise ValueError(f"不支持的关节：{name} ({kind})")
            poses[child] = poses[parent] @ local
        return poses
