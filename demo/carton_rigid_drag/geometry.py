"""A five-wall carton attached at its open rim, with two immutable palm grips."""

from dataclasses import dataclass

import numpy as np

from demo.bimanual_rigid_drag.engine import Grasp


def carton_grasp(poses):
    y = poses[0][:3, 3] - poses[1][:3, 3]
    if np.linalg.norm(y) < .05:
        raise ValueError("两掌心距离过小，无法构造开口纸箱")
    y /= np.linalg.norm(y)
    forward = poses[0][:3, 2] + poses[1][:3, 2]
    forward -= y * (forward @ y)
    if np.linalg.norm(forward) < .1:
        raise ValueError("两掌心必须基本同向，才能确定箱体前伸方向")
    x = forward / np.linalg.norm(forward)
    z = np.cross(x, y)
    fingers = poses[0][:3, 0] + poses[1][:3, 0]
    if z @ fingers < 0:
        raise ValueError("掌心方向与左右顺序无法构造手指朝上的箱体坐标系")
    return Grasp(poses, rotation=np.column_stack([x, y, z]))


@dataclass(frozen=True)
class Wall:
    name: str
    center: tuple
    dimensions: tuple


class Carton:
    """Origin is the top-rim grip midpoint; +X is depth and the box hangs below."""

    def __init__(self, grasp, settings):
        self.depth = d = float(settings["depth_m"])
        self.height = h = float(settings["height_m"])
        self.thickness = t = float(settings["wall_m"])
        self.span = w = float(np.linalg.norm(grasp.offsets[0][:3, 3] - grasp.offsets[1][:3, 3]))
        self.grip_margin = margin = float(settings.get("grip_margin_m", .06))
        self.width = width = w + 2*margin + t
        self.top_z = t/2
        self.bottom_z = t/2 - h
        self.center_z = center_z = (t-h)/2
        self.opening_center = np.array([0., 0., center_z])
        if t >= w / 4:
            raise ValueError("箱体壁厚相对双掌间距过大")
        self.walls = (
            Wall("left", (d/2, (w+2*margin)/2, center_z), (d, t, h)),
            Wall("right", (d/2, -(w+2*margin)/2, center_z), (d, t, h)),
            Wall("top", (d/2, 0, 0), (d, width, t)),
            Wall("bottom", (d/2, 0, t-h), (d, width, t)),
            Wall("back", (d-t/2, 0, center_z), (t, width, h)),
        )
        self.grip_points = np.array([[0., w/2, 0.], [0., -w/2, 0.]])
        vertices = np.array([[x, y, z] for x in (0., d) for y in (-width/2, width/2)
                             for z in (self.bottom_z, self.top_z)], dtype=np.float32)
        self.edges = np.array([[a, b] for i, a in enumerate(vertices) for b in vertices[i+1:]
                               if np.count_nonzero(a != b) == 1], dtype=np.float32)
        self.opening_normal = np.array([-1., 0., 0.])
