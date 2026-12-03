"""Pair-only geometry and witnesses in the original full-URDF coordinate system."""

from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yourdfpy
from viser.extras import ViserUrdf
from viser.transforms import SO3

from data import ROOT, URDF_PATH
from replanning.kinematics import FullKinematics, transform
from replanning.mesh import SRDF_PATH, MESH_URDF_PATH
from replanning.model import SphereScene

SPHERE_URDF = ROOT / "robot_description/psi_r1/urdf/Psi_R1.spherized.urdf"
CURRENT_SPHERE_URDF = ROOT / "robot_description/psi_r1/urdf/Psi_R1.waist18.spherized.urdf"
COLORS = ((230, 75, 65), (45, 130, 240))


def sphere_witness(scene, values, pair):
    world = scene.world(values)
    if any(n not in world for n in pair):
        return None
    a, b = (world[n] for n in pair)
    delta = b[None, :, :3] - a[:, None, :3]
    distance = np.linalg.norm(delta, axis=2)
    clearance = distance - a[:, 3, None] - b[None, :, 3]
    i, j = np.unravel_index(np.argmin(clearance), clearance.shape)
    direction = delta[i, j] / distance[i, j] if distance[i, j] > 1e-12 else np.array([1., 0., 0.])
    return {"gap_m": float(clearance[i, j]), "sphere_indices": [int(i), int(j)],
            "points": [a[i, :3] + direction * a[i, 3], b[j, :3] - direction * b[j, 3]]}


class Geometry:
    def __init__(self, path=MESH_URDF_PATH):
        self.path = path
        self.root = ET.parse(path).getroot()
        self.links = {l.get("name"): l for l in self.root.findall("link")}

    @lru_cache(maxsize=100)
    def meshes(self, link, kind):
        output = []
        for element in self.links[link].findall(kind):
            geometry = element.find("geometry")
            if (m := geometry.find("mesh")) is not None:
                mesh = trimesh.load((self.path.parent / m.get("filename")).resolve(), force="mesh", process=False)
                mesh.apply_scale(np.fromstring(m.get("scale", "1 1 1"), sep=" "))
            elif (box := geometry.find("box")) is not None:
                mesh = trimesh.creation.box(np.fromstring(box.get("size"), sep=" "))
            elif (sphere := geometry.find("sphere")) is not None:
                mesh = trimesh.creation.icosphere(subdivisions=2, radius=float(sphere.get("radius")))
            elif (cylinder := geometry.find("cylinder")) is not None:
                mesh = trimesh.creation.cylinder(radius=float(cylinder.get("radius")), height=float(cylinder.get("length")))
            else:
                raise ValueError("不支持的诊断几何")
            mesh.apply_transform(transform(element.find("origin")))
            output.append(mesh)
        return output


class PairViewer:
    def __init__(self, server):
        self.server = server
        self.root = server.scene.add_frame("/diagnosis", show_axes=False, visible=False)
        self.geometry = Geometry()
        self.original_spheres = SphereScene(SPHERE_URDF, SRDF_PATH)
        self.current_spheres = SphereScene(CURRENT_SPHERE_URDF, SRDF_PATH)
        self.spheres = self.current_spheres
        self.fk = FullKinematics(URDF_PATH)
        self.handles, self.visuals, self.references, self.balls = [], [], [], []
        self.pair = None
        self.context = None
        self.witnesses = []

    def use_original(self, enabled):
        scene = self.original_spheres if enabled else self.current_spheres
        if self.spheres is not scene:
            self.spheres = scene
            self.pair = None

    def select(self, pair):
        if self.pair == pair:
            return
        self.pair = pair
        self.clear_witnesses()
        for handle in reversed(self.handles):
            handle.remove()
        self.handles, self.visuals, self.references, self.balls = [], [], [], []
        self.frames, self.labels = [], []
        for side, (name, color) in enumerate(zip(pair, COLORS)):
            prefix = f"/diagnosis/link{side}"
            frame = self.server.scene.add_frame(prefix, show_axes=False)
            self.frames.append(frame)
            self.handles.append(frame)
            for kind, target, opacity in (("visual", self.visuals, .65), ("collision", self.references, .9)):
                for i, mesh in enumerate(self.geometry.meshes(name, kind)):
                    h = self.server.scene.add_mesh_simple(prefix + f"/{kind}{i}", vertices=mesh.vertices, faces=mesh.faces,
                        color=color, opacity=opacity, wireframe=kind == "collision", side="double", cast_shadow=False)
                    self.handles.append(h)
                    target.append(h)
            current_balls = []
            for i, sphere in enumerate(self.spheres.local.get(name, [])):
                h = self.server.scene.add_icosphere(prefix + f"/ball{i}", radius=float(sphere[3]), position=sphere[:3],
                    color=color, opacity=.2, subdivisions=2, cast_shadow=False)
                self.handles.append(h)
                current_balls.append(h)
            self.balls.append(current_balls)
            meshes = self.geometry.meshes(name, "visual") or self.geometry.meshes(name, "collision")
            label_position = np.concatenate([m.bounds for m in meshes]).mean(axis=0) if meshes else np.zeros(3)
            h = self.server.scene.add_label(prefix + "/label", text=name, position=label_position + (0., 0., .04))
            self.handles.append(h)
            self.labels.append(h)

    def clear_witnesses(self):
        for h in self.witnesses:
            h.remove()
        self.witnesses.clear()

    def render(self, names, q, pair, show_visual, show_spheres, show_mesh, show_context):
        self.select(pair)
        values = dict(zip(names, q))
        poses = self.fk.poses(values)
        self.clear_witnesses()
        with self.server.atomic():
            for frame, name in zip(self.frames, pair):
                pose = poses[name]
                frame.position, frame.wxyz = pose[:3, 3], SO3.from_matrix(pose[:3, :3]).wxyz
            for h in self.visuals:
                h.visible = show_visual
            for h in self.references:
                h.visible = show_mesh
            witness = sphere_witness(self.spheres, values, pair)
            for side, balls in enumerate(self.balls):
                for i, h in enumerate(balls):
                    h.visible = show_spheres
                    h.opacity = .45 if witness and witness["sphere_indices"][side] == i else .16
            if witness and show_spheres:
                self.line("sphere_gap", witness["points"], (200, 40, 180))
            if show_context and self.context is None:
                urdf = yourdfpy.URDF.load(str(URDF_PATH))
                self.context = ViserUrdf(self.server, urdf, root_node_name="/diagnosis/context", mesh_color_override=(.6, .6, .6, .12))
            if self.context:
                self.context.show_visual = show_context
                if show_context:
                    self.context.update_cfg(q)

    def line(self, name, points, color):
        points = np.asarray(points, dtype=float)
        if points.shape == (2, 3) and np.isfinite(points).all():
            self.witnesses.append(self.server.scene.add_line_segments("/diagnosis/" + name,
                points=points[None].astype(np.float32), colors=color, thickness=4., thickness_units="screen"))

    def mesh_witness(self, result):
        geometry = result.get("geometry")
        if geometry is None:
            return
        self.line("mesh_gap", geometry["nearest_points"], (240, 75, 30) if geometry["raw_overlap"] else (30, 170, 80))
        if geometry.get("contact_position") is not None:
            self.witnesses.append(self.server.scene.add_icosphere("/diagnosis/contact", radius=.008,
                position=geometry["contact_position"], color=(255, 210, 20), cast_shadow=False))

    def focus(self, names, q, pair):
        poses = self.fk.poses(dict(zip(names, q)))
        points = []
        for name in pair:
            for mesh in self.geometry.meshes(name, "visual") or self.geometry.meshes(name, "collision"):
                points.append(trimesh.transform_points(trimesh.bounds.corners(mesh.bounds), poses[name]))
        if not points:
            return
        points = np.concatenate(points)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        span = max(.25, float(np.max(np.ptp(points, axis=0))))
        for client in self.server.get_clients().values():
            client.camera.look_at = center
            client.camera.position = center + np.array([1.2, .9, .6]) * span
            client.camera.up_direction = (0, 0, 1)
