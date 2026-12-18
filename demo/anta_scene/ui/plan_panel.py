"""Viser simulation controls. Discard paths when the task or starting pose changes."""
import asyncio

import numpy as np

from demo.anta_scene.ui.cloud import HANDS
from demo.anta_scene.planning.planner import plan
from demo.anta_scene.ui.targets import IDS
from viser.transforms import SO3

DOWN = "掌心竖直向下"
BOX = "掌心朝向鞋盒"
POSITION = "仅位置"
POSE = "位置和朝向"
HINTS = {
    DOWN: "紫箭头沿世界竖直向下，手指方向自由。",
    BOX: "紫箭头垂直指向盒盖，随货架倾角变化，手指方向自由。",
    POSITION: "只检查掌心位置，方向自由。",
    POSE: "按目标坐标系检查位置和完整朝向，含手指方向。",
}


class PlanPanel:
    def __init__(self, server):
        self.scene = server.scene
        gui = server.gui
        with gui.add_folder("单手目标规划"):
            self.which = gui.add_dropdown("上层目标", IDS)
            self.orient = gui.add_dropdown("约束", tuple(HINTS))
            self.method = gui.add_dropdown("规划方式", ("抛物线优先", "普通规划"))
            self.lift = gui.add_slider("中点抬升 mm", 10, 500, 5, 200)
            self.retry = gui.add_checkbox("自动尝试其他高度", True)
            self.fallback = gui.add_checkbox("允许回退普通规划", True)
            self.show_ref = gui.add_checkbox("显示参考轨迹", True)
            self.hint = gui.add_markdown("")
            self.solve = gui.add_button("从当前姿态规划")
            self.status = gui.add_markdown("选择工作手与目标，固定底盘。")
            self.play = gui.add_button_group("回放", ("起点", "播放", "暂停", "终点"), visible=False)
            self.progress = gui.add_slider("进度 %", 0, 100, 1, 0, visible=False)
        self.line = self.ref = self.failure = None
        self.path = None
        self.revision = self.play_id = 0
        self.applying = False

    def invalidate(self):
        if self.applying:
            return
        self.revision += 1
        self.play_id += 1
        self.path = None
        for handle in (self.line, self.ref, self.failure):
            if handle is not None:
                handle.remove()
        self.line = self.ref = self.failure = None
        self.play.visible = self.progress.visible = False
        self.status.content = "选择工作手与目标，固定底盘。"

    def connect(self, experiment, cloud, urdf, model, apply_pose):
        targets = experiment.targets
        targets.on_change = self.invalidate

        # Local +Z is the effective palm normal, independent of the editable TCP frame.
        arrow = self.scene.add_line_segments(
            "/targets/palm_normal",
            points=np.array([[[0,0,0],[0,0,.105]],
                             [[.014,0,.08],[0,0,.105]], [[-.014,0,.08],[0,0,.105]],
                             [[0,.014,.08],[0,0,.105]], [[0,-.014,.08],[0,0,.105]]], np.float32),
            colors=(177, 45, 255), thickness=4., thickness_units="screen")

        def direction():
            if self.orient.value == DOWN:
                return np.array([0., 0., -1.])
            if self.orient.value == BOX:
                return targets.defaults()[IDS.index(self.which.value), :3, 2].copy()
            return None

        def show_direction():
            normal = direction()
            arrow.visible = normal is not None
            if normal is not None:
                arrow.position = targets.poses[IDS.index(self.which.value), :3, 3]
                x = np.cross(normal, [0., 1., 0.])
                x /= np.linalg.norm(x)
                arrow.wxyz = SO3.from_matrix(np.column_stack((x, np.cross(normal, x), normal))).wxyz

        targets.on_refresh.append(show_direction)

        def configure():
            self.method.visible = self.orient.value != POSE
            arc = self.method.visible and self.method.value == "抛物线优先"
            for widget in (self.lift, self.retry, self.fallback, self.show_ref):
                widget.visible = arc
            hint = HINTS[self.orient.value]
            if arc:
                hint += "  \n蓝虚线为参考，绿线为实际路径，红点为跟踪失败处。抬升量会按高差调高。"
            self.hint.content = hint
            show_direction()

        configure()

        async def changed(_):
            configure()
            self.invalidate()

        for control in (self.orient, self.method, self.lift, self.retry, self.fallback):
            control.on_update(changed)

        @self.show_ref.on_update
        async def toggle_reference(_):
            for handle in (self.ref, self.failure):
                if handle is not None:
                    handle.visible = self.show_ref.value

        @self.solve.on_click
        async def solve(_):
            if self.solve.disabled:
                return
            self.invalidate()
            side = HANDS.index(cloud.hand.value)
            if not cloud.enabled.value or side > 1:
                self.status.content = "请启用点云与底盘锁定，并选择左手或右手。"
                return
            revision = self.revision
            self.solve.disabled = True
            try:
                layout = cloud.variant.value
                goal = targets.poses[IDS.index(self.which.value)].copy()
                start = model.cfg.copy()
                label = f"{cloud.hand.value} · {self.which.value} · {self.orient.value}"
                self.status.content = label + " · 正在规划…"
                seeds = None
                if cloud.paths and cloud.current == (cloud.mode.value, layout, (side,)):
                    xyz, angles, _, _ = cloud.samples[side]
                    if len(xyz):
                        n = min(len(xyz), 48)
                        idx = np.argpartition(np.linalg.norm(xyz-goal[:3,3], axis=1), n-1)[:n]
                        seeds = angles[idx]
                orient = self.orient.value == POSE
                arc = not orient and self.method.value == "抛物线优先"
                result = await asyncio.to_thread(
                    plan, urdf, cloud.surfaces[layout], experiment.lengths, start, side,
                    cloud.mode.value, goal, orient, seeds,
                    self.lift.value if arc else None, self.retry.value, self.fallback.value,
                    normal=direction())
                if revision != self.revision:
                    return
                self.status.content = f"**{label}**  \n{result.message}"
                if result.reference is not None:
                    ref = result.reference
                    self.ref = self.scene.add_line_segments(
                        "/arc_reference", points=np.stack([ref[:-1:2], ref[1::2]], axis=1).astype(np.float32),
                        colors=(30, 120, 255), thickness=6., thickness_units="screen",
                        visible=self.show_ref.value)
                if result.failed is not None:
                    self.failure = self.scene.add_icosphere(
                        "/arc_failure", radius=.018, position=result.failed, color=(238, 40, 40),
                        visible=self.show_ref.value)
                if result.path is None:
                    return
                self.path = result.path
                self.progress.value = 0
                self.play.visible = self.progress.visible = True
                pts = result.points
                self.line = self.scene.add_line_segments(
                    "/planned_tcp", points=np.stack([pts[:-1], pts[1:]], axis=1).astype(np.float32),
                    colors=(0, 190, 125), thickness=3.0, thickness_units="screen")
                if cloud.handle is not None:
                    cloud.handle.opacity = .06
            except Exception as exc:
                self.status.content = f"规划出错 · {exc}"
            finally:
                self.solve.disabled = False

        def display(percent):
            self.applying = True
            try:
                self.progress.value = percent
                apply_pose(self.path[round(percent * (len(self.path)-1) / 100)])
                if cloud.handle is not None:
                    cloud.handle.opacity = .06
            finally:
                self.applying = False

        @self.progress.on_update
        async def scrub(event):
            if event.client is not None and self.path is not None:
                self.play_id += 1
                display(self.progress.value)

        @self.play.on_click
        async def playback(event):
            self.play_id += 1
            token = self.play_id
            if self.path is None:
                return
            command = event.target.value
            if command in ("起点", "终点"):
                display(0 if command == "起点" else 100)
            elif command == "播放":
                for percent in range(self.progress.value % 100, 101):
                    if token != self.play_id:
                        return
                    display(percent)
                    await asyncio.sleep(.025)
