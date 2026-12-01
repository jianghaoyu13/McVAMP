"""Independent URDF forward kinematics for display and goal-error validation."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


class Kinematics:
    """Stateless URDF FK with selected active joints and fixed values for the rest."""

    def __init__(self, names, defaults, urdf_path, tcp_frames):
        joints = ET.parse(urdf_path).getroot().findall("joint")
        by_child = {j.find("child").get("link"): j for j in joints}
        index = {name: i for i, name in enumerate(names)}
        self.chains = []
        for tcp_frame in tcp_frames:
            chain = []
            child = tcp_frame
            while child in by_child:
                j = by_child[child]
                origin = j.find("origin")
                transform = np.eye(4)
                if origin is not None:
                    transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    transform[:3, :3] = Rotation.from_euler(
                        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
                axis = j.find("axis")
                axis = np.fromstring(axis.get("xyz") if axis is not None else "1 0 0", sep=" ")
                if j.get("type") in ("revolute", "continuous"):
                    axis /= np.linalg.norm(axis)
                name = j.get("name")
                chain.append((transform, axis, index.get(name), defaults.get(name, 0), j.get("type")))
                child = j.find("parent").get("link")
            self.chains.append(list(reversed(chain)))

    def pose(self, side, q):
        transform = np.eye(4)
        for origin, axis, index, fixed, kind in self.chains[side]:
            transform = transform @ origin
            if kind in ("revolute", "continuous"):
                angle = q[index] if index is not None else fixed
                transform[:3, :3] = transform[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
            elif kind != "fixed":
                raise ValueError(f"Unsupported joint type: {kind}")
        return transform

    def poses(self, q):
        return [self.pose(side, q) for side in range(len(self.chains))]
