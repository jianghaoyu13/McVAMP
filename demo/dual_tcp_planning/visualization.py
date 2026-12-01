"""Robot appearance, draggable targets, TCP frames, and planned trajectory curves."""

import numpy as np
from scipy.spatial.transform import Rotation
import viser
from viser.extras import ViserUrdf
import yourdfpy


def quaternion(rotation):
    return np.roll(Rotation.from_matrix(rotation).as_quat(), 1)


def restore_urdf_colors(urdf):
    """Apply URDF colors even when OBJ loading produced TextureVisuals."""
    import trimesh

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


def tcp_path_segments(kinematics, joint_path):
    """Return left/right (segment, endpoint, xyz) arrays in the world frame."""
    if len(joint_path) < 2:
        raise ValueError("A trajectory needs at least two states")
    positions = np.array([[pose[:3, 3] for pose in kinematics.poses(q)] for q in joint_path])
    return [np.stack((positions[:-1, side], positions[1:, side]), axis=1).astype(np.float32)
            for side in (0, 1)]


class RobotViewer:
    def __init__(self, server, backend):
        self.server = server
        self.backend = backend
        self.settings = backend.config.data["viewer"]
        self.urdf = yourdfpy.URDF.load(str(backend.config.urdf_path))
        restore_urdf_colors(self.urdf)
        self.robot = ViserUrdf(server, self.urdf, root_node_name="/robot")
        server.scene.add_grid("/floor", width=4, height=4, plane="xy")
        self.targets = []
        self.tcp_frames = []
        self.trajectory_handles = []
        for side, pose in zip(("left", "right"), backend.kinematics.poses(backend.home)):
            self.targets.append(server.scene.add_transform_controls(
                f"/targets/{side}", scale=self.settings["target_scale"],
                position=pose[:3, 3], wxyz=quaternion(pose[:3, :3]), depth_test=False))
            server.scene.add_label(f"/targets/{side}/label", f"{side.title()} TCP target",
                                   position=(0.025, 0, 0.045))
            self.tcp_frames.append(server.scene.add_frame(
                f"/tcp/{side}", axes_length=0.07, axes_radius=0.003))
        self.sphere_handles = []
        self.set_backend(backend, self.settings["show_collision_spheres"])
        server.on_client_connect(self.on_connect)

    def set_backend(self, backend, show_spheres):
        """Different variants may have different dimensions and sphere counts."""
        self.clear_trajectory()
        self.backend = backend
        for handle in self.sphere_handles:
            handle.remove()
        self.sphere_handles = [self.server.scene.add_icosphere(
            f"/spheres/{i}", radius=s.r, position=tuple(s.position), color=(255, 145, 50),
            opacity=0.25, visible=show_spheres)
            for i, s in enumerate(backend.module.fk(backend.home))]
        self.render(backend.home)

    def on_connect(self, client):
        client.camera.position = tuple(self.settings["camera_position"])
        client.camera.look_at = tuple(self.settings["camera_target"])
        client.camera.up_direction = (0, 0, 1)

    def render(self, q):
        values = dict(self.backend.defaults)
        values.update(zip(self.backend.names, q))
        self.robot.update_cfg(np.array([values[n] for n in self.urdf.actuated_joint_names]))
        for handle, pose in zip(self.tcp_frames, self.backend.kinematics.poses(q)):
            handle.position, handle.wxyz = pose[:3, 3], quaternion(pose[:3, :3])
        for handle, sphere in zip(self.sphere_handles, self.backend.module.fk(q)):
            handle.position = tuple(sphere.position)

    def set_targets(self, poses):
        for handle, pose in zip(self.targets, poses):
            handle.position, handle.wxyz = pose[:3, 3], quaternion(pose[:3, :3])

    def get_targets(self):
        targets = []
        for handle in self.targets:
            target = np.eye(4)
            target[:3, 3] = np.asarray(handle.position).copy()
            target[:3, :3] = Rotation.from_quat(np.roll(np.asarray(handle.wxyz), -1)).as_matrix()
            targets.append(target)
        return targets

    def show_spheres(self, visible):
        for handle in self.sphere_handles:
            handle.visible = visible

    def clear_trajectory(self):
        for handle in self.trajectory_handles:
            handle.remove()
        self.trajectory_handles.clear()

    def draw_trajectory(self, joint_path, visible):
        self.clear_trajectory()
        for side, segments, color in zip(("left", "right"),
                tcp_path_segments(self.backend.kinematics, joint_path), self.settings["trajectory_colors"]):
            self.trajectory_handles.append(self.server.scene.add_line_segments(
                f"/planned_trajectory/{side}", points=segments, colors=tuple(color),
                thickness=self.settings["trajectory_width_px"], thickness_units="screen", visible=visible))

    def show_trajectory(self, visible):
        for handle in self.trajectory_handles:
            handle.visible = visible
