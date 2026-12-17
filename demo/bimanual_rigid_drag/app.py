"""Chinese Viser scene with one object manipulator and a bounded worker loop."""

import html
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation
import viser
from viser.extras import ViserUrdf
import yourdfpy

from demo.dual_tcp_planning.visualization import restore_urdf_colors
from .engine import Engine, Options, quaternion
from .model import Model
from .session import Session


class App:
    title = "双臂刚性夹持｜中点拖动"
    control_label = "拖动夹持物 · 平移 / 旋转"
    sphere_label = "显示碰撞球"
    metrics_prefix = ""

    def __init__(self, port=8083, options=None, config_path=None):
        self.options = options or Options()
        self.model = self.make_model(config_path)
        self.engine = self.make_engine()
        self.session = Session(self.engine)
        self.stop = threading.Event()
        self.ui_lock = threading.RLock()
        self.syncing = False
        self.last_target = None
        self.worker = None
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label=self.title)
        self.server.scene.add_grid("/floor", width=4, height=4, plane="xy")
        self.urdf = yourdfpy.URDF.load(str(self.model.config.urdf_path))
        restore_urdf_colors(self.urdf)
        self.robot = ViserUrdf(self.server, self.urdf, root_node_name="/robot")
        grasp = self.engine.grasp
        self.control = self.server.scene.add_transform_controls(
            "/target", scale=.20, position=grasp.home[:3, 3], wxyz=quaternion(grasp.home[:3, :3]), depth_test=False)
        self.server.scene.add_label("/target/label", self.control_label, position=(0, 0, .24))
        self.object_frame = self.server.scene.add_frame("/held", axes_length=.075, axes_radius=.0025)
        self.build_object(grasp)
        self.actual_line = self.server.scene.add_line_segments(
            "/actual_grasp", points=np.zeros((1, 2, 3), dtype=np.float32), colors=(255, 220, 100),
            thickness=2., thickness_units="screen")
        self.tcp_frames = []
        self.tcp_labels = []
        self.flange_frames = []
        self.flange_labels = []
        for side, label, color in (("left", "左掌心 TCP", (65, 148, 250)),
                                    ("right", "右掌心 TCP", (250, 158, 65))):
            self.tcp_frames.append(self.server.scene.add_frame(f"/tcp/{side}", axes_length=.065, axes_radius=.002))
            self.server.scene.add_icosphere(f"/tcp/{side}/point", radius=.009, color=color)
            self.tcp_labels.append(self.server.scene.add_label(f"/annotations/{side}", label))
            self.flange_frames.append(self.server.scene.add_frame(f"/calibration/{side}/flange",
                axes_length=.045, axes_radius=.0015, visible=False))
            self.flange_labels.append(self.server.scene.add_label(f"/calibration/{side}/label",
                "左腕部" if side == "left" else "右腕部", visible=False))
        self.offset_lines = self.server.scene.add_line_segments("/calibration/offsets",
            points=np.zeros((2, 2, 3), dtype=np.float32), colors=(170, 110, 235),
            thickness=2., thickness_units="screen", visible=False)
        self.normal_lines = self.server.scene.add_line_segments("/calibration/palm_normals",
            points=np.zeros((2, 2, 3), dtype=np.float32), colors=(70, 140, 250),
            thickness=3., thickness_units="screen", visible=False)
        self.spheres = [self.server.scene.add_icosphere(f"/spheres/{i}", radius=s.r,
                        position=tuple(s.position), color=(255, 145, 50), opacity=.22, visible=False)
                        for i, s in enumerate(self.model.module.fk(self.model.home))]
        self.add_mode_notice()
        with self.server.gui.add_folder("双臂刚性夹持"):
            self.server.gui.add_markdown(self.intro_text())
            self.pause = self.server.gui.add_checkbox("暂停跟随", False)
            self.align_button = self.server.gui.add_button("目标对齐当前位置")
            self.reset_button = self.server.gui.add_button("重置演示")
            self.show_spheres = self.server.gui.add_checkbox(self.sphere_label, False)
        with self.server.gui.add_folder("状态与误差"):
            self.metrics = self.server.gui.add_markdown("")
        with self.server.gui.add_folder("掌心校准", expand_by_default=False):
            self.show_calibration = self.server.gui.add_checkbox("显示腕部与掌心偏移", False)
            rows = []
            for side, label in (("left", "左手"), ("right", "右手")):
                d = self.model.tool_config["palm_tcps"][side]
                xyz = " / ".join(f"{v*1000:g}" for v in d["xyz_m"])
                rpy = " / ".join(f"{v:g}" for v in d["rpy_deg"])
                rows.append(f"| {label} | {xyz} | {rpy} |")
            self.server.gui.add_markdown(
                "掌心坐标系的 **Z 轴（蓝色）**指向物体，X 轴沿手指方向。"
                "紫色线连接腕部与掌心，蓝色线显示掌心法向。\n\n"
                "以下为相对各自手掌基座的固定偏移，安装段由模型自动计入：\n\n"
                "| 掌心 | XYZ（mm） | RPY（°） |\n|---|---|---|\n" + "\n".join(rows) +
                "\n\n修改本 demo 的 `config.json` 后重启，或用 `--config` 指定校准文件。"
                "偏移为当前网格的视觉校准值。")
        with self.server.gui.add_folder("演示说明", expand_by_default=False):
            self.server.gui.add_markdown(self.description_text())
        self.add_scene_gui()
        self.control.on_update(self.on_target)
        self.control.on_drag_end(self.on_drag_end)
        self.pause.on_update(self.on_pause)
        self.align_button.on_click(self.on_align)
        self.reset_button.on_click(self.on_reset)
        self.show_spheres.on_update(self.on_spheres)
        self.show_calibration.on_update(self.on_calibration)
        self.server.on_client_connect(self.on_connect)
        self.render()

    def make_model(self, config_path):
        return Model(config_path=config_path)

    def make_engine(self):
        return Engine(self.model, self.options)

    def build_object(self, grasp):
        # Express the box in the immutable object frame, aligned with the grasp line.
        left, right = [t[:3, 3] for t in grasp.offsets]
        axis = (right - left) / np.linalg.norm(right - left)
        helper = np.array([0., 0., 1.])
        if abs(axis @ helper) > .95:
            helper = np.array([1., 0., 0.])
        x = np.cross(axis, helper)
        x /= np.linalg.norm(x)
        box_rotation = np.column_stack([x, axis, np.cross(x, axis)])
        dimensions = (.09, float(np.linalg.norm(right - left)), .09)
        box_quaternion = quaternion(box_rotation)
        self.server.scene.add_box("/held/object", dimensions=dimensions,
                                  color=(61, 195, 170), opacity=.45, wxyz=box_quaternion)
        self.ghost = self.server.scene.add_box("/target/ghost", dimensions=dimensions,
                                              color=(245, 92, 105), wireframe=True, wxyz=box_quaternion,
                                              visible=False)
        self.server.scene.add_line_segments("/held/grasp", points=np.array([[left, right]], dtype=np.float32),
                                           colors=(63, 220, 180), thickness=3., thickness_units="screen")

    def intro_text(self):
        return ("拖动中点的**箭头 / 平面**平移，拖动**旋转环**整体旋转。\n\n"
                "绿色实体夹在两侧**掌心**之间，红色轮廓为尚未到达的目标。两掌保持初始相对位姿。")

    def description_text(self):
        return ("腰部＋双臂 18 自由度，使用原生连续受约束 IK。\n\n"
                "相对位姿容差：**1 mm / 0.5°**；目标跟随容差：**3 mm / 2°**。\n\n"
                "遇到局部不可达、碰撞或限位时停止；将目标拖回可达区域即可继续。\n\n"
                "碰撞采用现有 39 球模型；夹持物仅作可视化。TCP 位于掌心接触面附近，"
                "约束与误差均在掌心检查。此演示不包含接触、力控制或控制器时间参数化。")

    def add_mode_notice(self):
        pass

    def add_scene_gui(self):
        pass

    def on_connect(self, client):
        client.camera.position = (1.55, -1.3, 1.5)
        client.camera.look_at = (.4, 0., 1.1)
        client.camera.up_direction = (0., 0., 1.)

    def on_drag_end(self, event):
        with self.ui_lock:
            self.on_target(event)

    def on_target(self, _):
        with self.ui_lock:
            if self.syncing:
                return
            pose = np.eye(4)
            pose[:3, 3] = self.control.position
            pose[:3, :3] = Rotation.from_quat(np.roll(self.control.wxyz, -1)).as_matrix()
            if self.last_target is not None and np.allclose(pose, self.last_target, atol=1e-9, rtol=0):
                return
            self.last_target = pose.copy()
            self.session.set_target(pose)
            self.ghost.visible = True

    def sync_control(self):
        snapshot = self.session.snapshot()
        self.syncing = True
        try:
            with self.server.atomic():
                self.control.position = snapshot.target[:3, 3]
                self.control.wxyz = quaternion(snapshot.target[:3, :3])
                self.last_target = snapshot.target.copy()
        finally:
            self.syncing = False

    def on_pause(self, _):
        with self.ui_lock:
            self.session.set_paused(self.pause.value)
            self.render()

    def on_align(self, _):
        with self.ui_lock:
            self.session.align()
            self.sync_control()
            self.render()

    def on_reset(self, _):
        with self.ui_lock:
            self.session.reset()
            self.sync_control()
            self.render()

    def on_spheres(self, _):
        with self.ui_lock:
            for sphere in self.spheres:
                sphere.visible = self.show_spheres.value

    def on_calibration(self, _):
        with self.ui_lock:
            for handle in [*self.flange_frames, *self.flange_labels, self.offset_lines, self.normal_lines]:
                handle.visible = self.show_calibration.value

    def render(self):
        # UI callbacks and worker renders use the same lock, preventing an old
        # snapshot from repainting the scene after a reset callback has rendered.
        with self.ui_lock:
            s = self.session.snapshot()
            poses = self.model.kinematics.poses(s.q)
            flanges = self.model.flange_kinematics.poses(s.q)
            values = dict(self.model.defaults)
            values.update(zip(self.model.names, s.q))
            with self.server.atomic():
                self.robot.update_cfg(np.array([values[n] for n in self.urdf.actuated_joint_names]))
                self.object_frame.position = s.actual[:3, 3]
                self.object_frame.wxyz = quaternion(s.actual[:3, :3])
                self.actual_line.points = np.array([[t[:3, 3] for t in poses]], dtype=np.float32)
                for frame, pose in zip(self.tcp_frames, poses):
                    frame.position, frame.wxyz = pose[:3, 3], quaternion(pose[:3, :3])
                for i, (label, pose) in enumerate(zip(self.tcp_labels, poses)):
                    label.position = pose[:3, 3] + [0, 0, .065 if i == 0 else -.065]
                for frame, label, pose in zip(self.flange_frames, self.flange_labels, flanges):
                    frame.position, frame.wxyz = pose[:3, 3], quaternion(pose[:3, :3])
                    label.position = pose[:3, 3] + [0, 0, -.04]
                self.offset_lines.points = np.array([[f[:3, 3], p[:3, 3]] for f, p in zip(flanges, poses)], dtype=np.float32)
                self.normal_lines.points = np.array([[p[:3, 3], p[:3, 3] + .07*p[:3, 2]] for p in poses], dtype=np.float32)
                for handle, sphere in zip(self.spheres, self.model.module.fk(s.q)):
                    handle.position = tuple(sphere.position)
                self.ghost.visible = bool(s.target_error[0] > .0003 or s.target_error[1] > np.deg2rad(.15))
            self.metrics.content = (
                self.metrics_prefix + f"**{html.escape(s.status)}**\n\n"
                "| 指标 | 位置 | 姿态 |\n|---|---:|---:|\n"
                f"| 双掌心相对误差 | {s.relative_error[0]*1000:.3f} mm | {np.rad2deg(s.relative_error[1]):.3f}° |\n"
                f"| 本次最大相对误差 | {s.relative_max[0]*1000:.3f} mm | {np.rad2deg(s.relative_max[1]):.3f}° |\n"
                f"| 当前目标误差 | {s.target_error[0]*1000:.2f} mm | {np.rad2deg(s.target_error[1]):.2f}° |\n"
                f"| 运动中最大目标误差 | {s.target_max[0]*1000:.2f} mm | {np.rad2deg(s.target_max[1]):.2f}° |\n\n"
                f"单步求解与检查 **{s.solve_ms:.1f} ms** · 运动更新 **{s.update_hz:.1f} Hz**\n\n"
                f"最近目标首次响应 **{s.latency_ms:.1f} ms** · 已通过 **{s.accepted_steps}** 个运动步\n\n"
                "目标误差取左右掌心 TCP 较大值；最大相对误差包含中间检查状态。重置清零统计。")

    def worker_loop(self):
        period = 1 / self.options.fps
        while not self.stop.is_set():
            began = time.monotonic()
            self.session.tick()
            self.render()
            self.stop.wait(max(0, period - (time.monotonic() - began)))

    def start(self):
        if self.worker is None:
            self.worker = threading.Thread(target=self.worker_loop, name="rigid-grasp-solver", daemon=True)
            self.worker.start()

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join(timeout=5)
        self.server.stop()

    def run(self):
        self.start()
        try:
            while not self.stop.wait(.5):
                pass
        except KeyboardInterrupt:
            pass
        finally:
            self.close()
