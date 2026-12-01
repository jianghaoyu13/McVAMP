"""Full-URDF rendering and independently sampled TCP curves."""

import numpy as np
import trimesh
import yourdfpy
from viser.extras import ViserUrdf
from viser.transforms import SO3

from data import URDF_PATH

TCP_NAMES = ("left_arm_ee_link", "right_arm_ee_link")
TCP_COLORS = ((35, 140, 245), (245, 145, 35))


def restore_colors(urdf):
    """OBJ textures can mask the material colors supplied by this URDF."""
    materials = {m.name: m for m in urdf.robot.materials}
    parents = urdf.scene.graph.transforms.parents
    for name, mesh in urdf.scene.geometry.items():
        owner = parents.get(name)
        while owner is not None and owner not in urdf.link_map:
            owner = parents.get(owner)
        if owner is None:
            continue
        visuals = urdf.link_map[owner].visuals
        if len(visuals) != 1 or visuals[0].material is None:
            continue
        material = visuals[0].material
        if material.color is None:
            material = materials.get(material.name, material)
        if material.color is not None:
            rgba = np.rint(np.asarray(material.color.rgba) * 255).astype(np.uint8)
            mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, face_colors=rgba)


def tcp_segments(fk, configurations, max_points=240):
    """Keep both endpoints; each returned curve belongs to exactly one clip."""
    indices = np.unique(np.linspace(0, len(configurations) - 1,
                                   min(len(configurations), max_points), dtype=int))
    if len(indices) < 2:
        return []
    positions = []
    for index in indices:
        fk.update_cfg(configurations[index])
        positions.append([fk.get_transform(name)[:3, 3] for name in TCP_NAMES])
    positions = np.asarray(positions)
    return [np.stack((positions[:-1, side], positions[1:, side]), axis=1).astype(np.float32)
            for side in (0, 1)]


class RobotViewer:
    def __init__(self, server, spec):
        self.server = server
        self.urdf = yourdfpy.URDF.load(str(URDF_PATH))
        if tuple(self.urdf.actuated_joint_names) != spec.names:
            raise ValueError("URDF 独立关节顺序与解析模型不一致")
        restore_colors(self.urdf)
        self.robot = ViserUrdf(server, self.urdf, root_node_name="/robot")
        self.fk = yourdfpy.URDF.load(str(URDF_PATH), load_meshes=False)
        server.scene.add_grid("/floor", width=4, height=4, plane="xy")
        self.frames = [server.scene.add_frame(f"/tcp/{side}", axes_length=0.08, axes_radius=0.003)
                       for side in ("left", "right")]
        self.curves = []
        server.on_client_connect(self.on_connect)

    @staticmethod
    def on_connect(client):
        client.camera.position = (2.3, 1.6, 1.6)
        client.camera.look_at = (0.1, 0.0, 0.85)
        client.camera.up_direction = (0, 0, 1)

    def render(self, q):
        with self.server.atomic():
            self.robot.update_cfg(q)
            for handle, name in zip(self.frames, TCP_NAMES):
                pose = self.urdf.get_transform(name)
                handle.position = pose[:3, 3]
                handle.wxyz = SO3.from_matrix(pose[:3, :3]).wxyz

    def draw_timeline(self, timeline, visible):
        for handle in self.curves:
            handle.remove()
        self.curves.clear()
        for i, q in enumerate(timeline.configurations):
            for side, segments, color in zip(("left", "right"), tcp_segments(self.fk, q), TCP_COLORS):
                self.curves.append(self.server.scene.add_line_segments(
                    f"/paths/clip_{i}/{side}", points=segments, colors=color,
                    thickness=3.0, thickness_units="screen", visible=visible))

    def show_curves(self, visible):
        for handle in self.curves:
            handle.visible = visible
