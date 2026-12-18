"""Parametric AZ rev3 geometry. All internal transforms use metres."""
from copy import deepcopy
import math

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from viser.transforms import SO3

LEGS = (("body_link1", "knee_pitch_joint", 360),
        ("body_link2", "torso_pitch_joint", 400))
DEFAULT = (360, 400)


class Dimensions:
    def __init__(self, model):
        self.model = model
        self.source = [deepcopy(model.link_map[name].collisions) for name, _, _ in LEGS]

    def apply(self, lengths):
        for (name, joint, original), size, source in zip(LEGS, lengths, self.source):
            if not original <= size <= original + 240:
                raise ValueError("腿长超出实验范围")
            self.model.joint_map[joint].origin[0, 3] = size / 1000
            extra = (size-original) / 1000
            mid = original / 2000
            balls = []
            for ball in source:
                x = ball.origin[0, 3]
                r = ball.geometry.sphere.radius
                # Sweep balls intersecting the centre section along the extension.
                # Inflate for the half-step between consecutive sampled centres.
                steps = math.ceil(extra / .06) if abs(x-mid) <= r else 0
                for k in range(steps + 1):
                    new = deepcopy(ball)
                    new.origin[0, 3] += extra * (k/steps if steps else float(x > mid))
                    if steps:
                        new.geometry.sphere.radius = math.hypot(r, extra/(2*steps))
                    if k:
                        new.name += f"_ext{k}"
                    balls.append(new)
            self.model.link_map[name].collisions = balls
        self.model.update_cfg(self.model.cfg.copy())


class RobotView:
    """Attach visuals and local spheres to link frames shared by the same FK."""
    def __init__(self, scene, model):
        self.scene = scene
        self.model = model
        self.dimensions = Dimensions(model)
        self.visual = scene.add_frame("/robot/visual", show_axes=False)
        self.collision = scene.add_frame("/robot/collision", show_axes=False, visible=False)
        self.frames, self.vertices, self.leg_meshes = {}, {}, {}
        self.balls = []
        for key, mesh in model.scene.geometry.items():
            link = model.scene.graph.transforms.parents[key]
            local = mesh.copy().apply_transform(model.get_transform(key, link))
            path = "/robot/visual/" + link
            if link not in self.frames:
                self.frames[link] = scene.add_frame(path, show_axes=False)
            if link in ("body_link1", "body_link2"):
                self.leg_meshes[link] = local
            else:
                scene.add_mesh_trimesh(path + "/" + key, local)
                points = local.vertices
                self.vertices[key] = (link, points[ConvexHull(points).vertices])
        self.resize(DEFAULT)

    def resize(self, lengths):
        self.dimensions.apply(lengths)
        for (name, _, original), length in zip(LEGS, lengths):
            mesh = self.leg_meshes[name].copy()
            # Pin both joint housings and extend only the central shaft.
            mid = original / 2000
            mesh.vertices[:, 0] += (length-original)/1000 * np.clip(
                (mesh.vertices[:, 0] - mid + .04)/.08, 0, 1)
            self.vertices[name] = (name, mesh.vertices)
            self.scene.add_mesh_trimesh("/robot/visual/" + name + "/shaft", mesh)
        for _, _, handle in self.balls:
            handle.remove()
        self.balls.clear()
        for link in self.model.robot.links:
            for ball in link.collisions:
                handle = self.scene.add_icosphere(
                    "/robot/collision/" + ball.name, radius=ball.geometry.sphere.radius,
                    color=(13, 176, 242), opacity=.38, subdivisions=2)
                self.balls.append((link.name, ball.origin[:3, 3], handle))

    def update_cfg(self, q):
        self.model.update_cfg(q)
        transforms = {link: self.model.get_transform(link) for link in self.frames}
        for name, frame in self.frames.items():
            pose = transforms[name]
            frame.position = pose[:3, 3]
            frame.wxyz = SO3.from_matrix(pose[:3, :3]).wxyz
        for name, center, handle in self.balls:
            pose = transforms[name]
            handle.position = pose[:3, :3] @ center + pose[:3, 3]
        self.height = max(np.max(v @ transforms[n][2, :3]) + transforms[n][2, 3]
                          for n, v in self.vertices.values())
