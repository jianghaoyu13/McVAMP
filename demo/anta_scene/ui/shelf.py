"""Rigid upper-tier adjustment from the original 12-degree MJCF poses."""
import numpy as np
from scipy.spatial.transform import Rotation
from viser.transforms import SO3

from demo.anta_scene.core.parking import SceneSurfaces
from demo.anta_scene.core.scene import is_upper

PIVOTS = {"A": "A · 货架中心", "C": "C · 前端（靠机器人）"}
ORIGINAL = 12


def axis_line(items, pivot):
    """AZ parking faces world +X. The deck's local +X points toward the robot."""
    _, _, mesh, pose, _ = next(item for item in items if item[1].startswith("shelving_3/"))
    lo, hi = mesh.bounds
    ends = np.tile((lo + hi) / 2, (2, 1))
    if pivot == "C":
        ends[:, 0] = hi[0]
    elif pivot != "A":
        raise ValueError("未知旋转轴")
    ends[:, 2] = [lo[2], hi[2]]
    return ends @ pose[:3, :3].T + pose[:3, 3]


def tilted(items, degrees, pivot):
    if not ORIGINAL <= degrees <= 30:
        raise ValueError("上层倾角应在 12–30°")
    origin = axis_line(items, pivot).mean(axis=0)
    if degrees == ORIGINAL:
        return items
    transform = np.eye(4)
    rotation = Rotation.from_euler("y", ORIGINAL - degrees, degrees=True).as_matrix()
    transform[:3, :3] = rotation
    transform[:3, 3] = origin - rotation @ origin
    return [(group, name, mesh, transform @ pose if is_upper(name) else pose, color)
            for group, name, mesh, pose, color in items]


class ShelfPanel:
    def __init__(self, server, geoms, handles, surfaces):
        self.server = server
        self.original = geoms.copy()
        self.geoms, self.handles, self.surfaces = geoms, handles, surfaces
        self.angle, self.pivot = ORIGINAL, "A"
        self.axes = {}
        # Both layouts share the same upper shelf.
        items = next(iter(geoms.values()))
        for key in PIVOTS:
            ends = axis_line(items, key)
            ends[:, 1] += [-.10, .10]
            self.axes[key] = server.scene.add_line_segments(
                f"/shelf_axis/{key}", points=ends[None].astype(np.float32),
                colors=(255, 107, 16), thickness=5., thickness_units="screen", visible=False)
        with server.gui.add_folder("上层货架"):
            self.center = server.gui.add_dropdown("旋转轴", tuple(PIVOTS.values()))
            self.slider = server.gui.add_slider("倾角 (°)", ORIGINAL, 30, 1, ORIGINAL)
            self.quick = server.gui.add_button_group("快捷 (°)", ("12", "15", "20", "25", "30"))
            self.show = server.gui.add_checkbox("显示旋转轴", False)
            self.info = server.gui.add_markdown("")

    @property
    def key(self):
        # At the exported angle either pivot gives exactly the original scene.
        return self.angle, self.pivot if self.angle != ORIGINAL else "A"

    def show_axis(self):
        for key, handle in self.axes.items():
            handle.visible = self.show.value and self.pivot == key

    def heights(self):
        z = self.targets.poses[:, 2, 3] * 1000
        self.info.content = (f"近端 P01 / P02　{z[0]:.0f} / {z[1]:.0f} mm  \n"
                             f"远端 P09 / P10　{z[8]:.0f} / {z[9]:.0f} mm")

    def connect(self, targets, render):
        self.targets, self.render = targets, render
        targets.on_refresh.append(self.heights)
        self.heights()

        async def change(event):
            if event.client is not None:
                key = next(k for k, label in PIVOTS.items() if label == self.center.value)
                self.apply(self.slider.value, key)

        self.center.on_update(change)
        self.slider.on_update(change)

        @self.quick.on_click
        async def preset(event):
            self.apply(int(event.target.value), self.pivot)

        @self.show.on_update
        async def toggle(_):
            self.show_axis()

    def apply(self, angle, pivot):
        if (angle, pivot) == (self.angle, self.pivot):
            return
        updated = {k: tilted(items, angle, pivot) for k, items in self.original.items()}
        sites = {k: SceneSurfaces(items) for k, items in updated.items()}
        with self.server.atomic():
            self.angle, self.pivot = angle, pivot
            self.slider.value, self.center.value = angle, PIVOTS[pivot]
            self.show_axis()
            self.geoms.update(updated)
            self.surfaces.update(sites)
            for layout, items in updated.items():
                for _, name, _, pose, _ in items:
                    if is_upper(name):
                        handle = self.handles[layout][name]
                        handle.position = pose[:3, 3]
                        handle.wxyz = SO3.from_matrix(pose[:3, :3]).wxyz
            self.targets.refresh()
            self.render()
