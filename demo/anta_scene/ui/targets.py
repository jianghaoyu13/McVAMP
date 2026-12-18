"""Ten editable palm frames above the upper basket."""
import numpy as np
from scipy.spatial.transform import Rotation
from viser.transforms import SO3

IDS = tuple(f"P{i:02}" for i in range(1, 11))


def top_targets(items, offset_mm):
    parts = {name: (mesh, pose) for _, name, mesh, pose, _ in items}
    poses = []
    for i in range(1, 11):
        prefix = f"basket_3/shoecase{i}/"
        mesh, pose = parts[prefix+"lid"]
        body, body_pose = parts[prefix+"body"]
        if not np.allclose(pose, body_pose):
            raise ValueError(prefix)
        # In the supplied upright boxes +Y points out of the bin and +Z away
        # from the robot. Palm X points forward and palm Z into the bin.
        target = pose.copy()
        top = max(mesh.bounds[1, 1], body.bounds[1, 1])
        target[:3, 3] += pose[:3, 1] * (top + offset_mm/1000)
        target[:3, :3] = np.column_stack((pose[:3, 2], -pose[:3, 0], -pose[:3, 1]))
        poses.append(target)
    return np.array(poses)


class Targets:
    def __init__(self, server, geoms, variant, which):
        self.on_change = None
        self.on_refresh = []
        self.geoms, self.variant = geoms, variant
        self.delta = np.tile(np.eye(4), (10, 1, 1))
        gui, scene = server.gui, server.scene
        with gui.add_folder("上层目标 · 世界坐标"):
            self.show = gui.add_checkbox("目标坐标系", True)
            self.offset = gui.add_slider("偏移 (mm)", 0, 300, 5, 100)
            self.which = which
            self.edit = gui.add_checkbox("拖动与旋转", False)
            self.xyz = gui.add_vector3("XYZ (m)", (0., 0., 0.), step=.001)
            self.rpy = gui.add_vector3("RPY (°)", (0., 0., 0.), step=1.)
            reset = gui.add_button_group("重置", ("当前点", "所有点"))
        self.root = scene.add_frame("/targets", show_axes=False)
        self.frames = []
        for key in IDS:
            path = "/targets/" + key
            frame = scene.add_frame(path, axes_length=.065, axes_radius=.0025,
                                    origin_radius=.009)
            scene.add_label(path+"/id", key, position=(0, 0, -.045),
                            font_screen_scale=.82, anchor="bottom-center")
            self.frames.append(frame)
        self.tool = scene.add_transform_controls("/editor", scale=.14, depth_test=False,
                                                 visible=False)
        self.highlight = scene.add_icosphere("/targets/active", radius=.014,
                                             color=(255, 162, 0))
        self.refresh()

        async def change(event):
            if event.client is not None:
                self.refresh(notify=event.target is self.which or event.target is self.offset)

        for control in (self.offset, self.show, self.which, self.edit, variant):
            control.on_update(change)

        @self.tool.on_update
        async def drag(_):
            self.set_pose(self.tool.position, SO3(self.tool.wxyz).as_matrix(), True)

        async def number(event):
            if event.client is not None:
                rot = Rotation.from_euler("xyz", self.rpy.value, degrees=True)
                self.set_pose(self.xyz.value, rot.as_matrix(), False)

        self.xyz.on_update(number)
        self.rpy.on_update(number)

        @reset.on_click
        async def restore(event):
            if event.target.value == "所有点":
                self.delta[:] = np.eye(4)
                self.offset.value = 100
            else:
                self.delta[IDS.index(self.which.value)] = np.eye(4)
            self.refresh()

    def defaults(self):
        return top_targets(self.geoms[self.variant.value], self.offset.value)

    def set_pose(self, position, rotation, dragging):
        i = IDS.index(self.which.value)
        pose = np.eye(4)
        pose[:3, 3] = position
        pose[:3, :3] = rotation
        self.delta[i] = np.linalg.inv(self.defaults()[i]) @ pose
        self.refresh(dragging)

    def refresh(self, dragging=False, notify=True):
        if notify and self.on_change:
            self.on_change()
        self.poses = self.defaults() @ self.delta
        for callback in self.on_refresh:
            callback()
        self.root.visible = self.show.value
        self.tool.visible = self.show.value and self.edit.value
        for frame, pose in zip(self.frames, self.poses):
            frame.position = pose[:3, 3]
            frame.wxyz = SO3.from_matrix(pose[:3, :3]).wxyz
        selected = self.poses[IDS.index(self.which.value)]
        self.highlight.position = selected[:3, 3]
        if not dragging:
            self.tool.position = selected[:3, 3]
            self.tool.wxyz = SO3.from_matrix(selected[:3, :3]).wxyz
        self.xyz.value = tuple(selected[:3, 3])
        self.rpy.value = tuple(Rotation.from_matrix(selected[:3, :3]).as_euler("xyz", degrees=True))
