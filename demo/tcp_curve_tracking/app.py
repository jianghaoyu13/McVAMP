"""Chinese Viser interface: curve editing, audits, comparisons and isolated solves."""

from dataclasses import asdict, replace
import html
import json
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation
import viser
from viser.extras import ViserUrdf

from demo.dual_tcp_planning.visualization import RobotViewer, quaternion, tcp_path_segments
from .curves import Curve, CurveSpec, KINDS
from .engine import METHODS, Options
from .jobs import Jobs
from .model import Model
from .motion import PlaybackAudit, joint_data, joint_plots_html, sample_motion
from .reports import output_directory, write_result, write_summary
from .scenes import SCENES, obstacles_for, preset
from .recordings import RecordedReference, TRACKING_MODES, available_recordings, source_audit

COLORS = {"original": (157, 145, 230), "mcvamp": (49, 192, 155), "continuous_ik": (245, 174, 56), "endpoint": (220, 83, 114)}
SCENE_NAMES = {"free": "自由曲线跟踪", "arm_obstacle": "手臂绕障", "blocked": "曲线被阻挡", "reconfigure": "保持末端并调姿"}
CURVE_NAMES = {"line": "直线", "arc": "圆弧", "circle": "完整圆", "sine": "正弦曲线", "helix": "空间螺旋线", "spline": "自由样条", "polyline": "多点折线"}
METHOD_NAMES = {"mcvamp": "McVAMP 约束规划", "continuous_ik": "连续 IK", "endpoint": "仅终点规划"}
METHOD_NAMES["original"] = "原始关节轨迹回放"
VIEW_METHODS = (*METHODS, "original")
PLANNER_NAMES = {"rrtc": "RRT-Connect（快速连接）", "aorrtc": "AORRTC（优化连接）"}


def key_for(mapping, label):
    return next(key for key, value in mapping.items() if value == label)


def reason_text(message):
    messages = {
        "All ordered curve segments passed the playback audit": "已完成全部曲线分段，跟踪路径通过验收",
        "Curve and fixed-TCP reconfiguration passed": "曲线跟踪与固定末端调姿均通过验收",
        "Endpoint reached; route constraints evaluated separately": "已到达终点；中间运动单独检查曲线误差",
        "No valid endpoint path found": "预算内未找到有效的终点路径",
        "Start is in collision or outside joint limits": "当前机器人姿态存在碰撞或关节越界",
        "Endpoint baseline does not perform the requested fixed-TCP reconfiguration": "仅终点规划未执行要求的固定末端调姿",
        "Curve solved, but no validated fixed-TCP reconfiguration found within budget": "曲线可解，但预算内未找到通过验收的固定末端调姿路径",
        "tracking not started": "尚未开始跟踪",
        "normalized joint arc length": "按归一化关节弧长关联参考进度",
        "ordered segment, bounded nearest point": "按曲线分段顺序计算有界最近点",
        "ordered segment with shared source-time progress for both TCPs": "按有序分段和同一源时间进度验收左右 TCP",
    }
    if message.startswith("No validated continuation at segment "):
        segment = message.split("segment ", 1)[1].split(";", 1)[0]
        return f"第 {segment} 段之后未找到通过验收的连接；搜索预算已用尽，不代表数学上无解"
    return messages.get(message, message)


def number_text(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def error_chart(result, tolerance_mm):
    """Self-contained SVG avoids adding a Plotly/browser network dependency."""
    if result is None:
        return "<p style='color:#94a3b8'>完成规划后查看跟踪阶段的 TCP 误差。</p>"
    x = result.progress
    y = result.errors[:, 0] * 1000
    if result.request.get("recording", {}).get("mode") == "dual":
        y = result.errors[:, [0, 2]].max(axis=1) * 1000
    tracking = result.phases == 1 if result.phases is not None else np.ones(len(x), dtype=bool)
    x, y = x[tracking], y[tracking]
    if not len(x):
        return "<p>尚未到达曲线起点，没有跟踪误差数据。</p>"
    top = max(tolerance_mm * 1.2, float(y.max()) * 1.1, .1)
    stride = max(1, len(x) // 1000)
    points = " ".join(f"{36 + 302 * s:.2f},{152 - 120 * e / top:.2f}" for s, e in zip(x[::stride], y[::stride]))
    threshold = 152 - 120 * tolerance_mm / top
    return (f'<svg viewBox="0 0 360 190" xmlns="http://www.w3.org/2000/svg" style="width:100%;background:#111827;border-radius:8px">'
            f'<path d="M36 24V152H340" fill="none" stroke="#64748b"/>'
            f'<path d="M36 {threshold:.2f}H340" stroke="#f87171" stroke-dasharray="4"/>'
            f'<polyline points="{points}" fill="none" stroke="#34d399" stroke-width="2"/>'
            f'<g fill="#cbd5e1" font-size="11"><text x="8" y="18">TCP 误差（毫米）</text>'
            f'<text x="2" y="36">{top:.1f}</text><text x="18" y="155">0</text>'
            f'<text x="36" y="172">0</text><text x="312" y="172">100%</text>'
            f'<text x="115" y="187">曲线跟踪进度</text></g></svg>')


class App:
    @property
    def is_recorded(self):
        return hasattr(self, "source") and self.source.value == "录制轨迹"

    @property
    def scene_key(self):
        return key_for(SCENE_NAMES, self.scene.value)

    @property
    def kind_key(self):
        return key_for(CURVE_NAMES, self.kind.value)

    @kind_key.setter
    def kind_key(self, value):
        self.kind.value = CURVE_NAMES[value]

    @property
    def side_index(self):
        return int(self.side.value == "右手 TCP")

    @property
    def method_key(self):
        return key_for(METHOD_NAMES, self.method.value)

    @property
    def display_key(self):
        return key_for(METHOD_NAMES, self.display.value)

    @display_key.setter
    def display_key(self, value):
        self.display.value = METHOD_NAMES[value]

    def __init__(self, port=8082, options=None, scene="free", curve_kind=None, recording=None, recording_mode="dual"):
        self.options = options or Options()
        self.model = Model(ignore_collisions=self.options.ignore_collisions)
        self.manual_model = self.model
        self.recorded_model = None
        self.recorded_reference = None
        self.recorded_handles = []
        self.start = self.model.home.copy()
        self.current = self.start.copy()
        self.jobs = Jobs()
        self.revision = None
        self.results = {}
        self.playback_auditors = {}
        self.handles = []
        self.comparison_roots = []
        self.comparison_robots = []
        self.lock = threading.RLock()
        self.syncing = False
        self.signature = None
        self.camera_comparing = False
        self.play_clock = time.monotonic()
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label="McVAMP｜TCP 曲线跟踪")
        self.robot_root = self.server.scene.add_frame("/robot", show_axes=False)
        self.viewer = RobotViewer(self.server, self.model)
        for target in self.viewer.targets:
            target.visible = False
        self.viewer.render(self.start)
        self.viewer.settings["camera_position"] = [2.4, -3., 2.1]
        self.viewer.settings["camera_target"] = [.25, 0., 1.2]
        poses = self.model.kinematics.poses(self.start)
        self.transform = self.server.scene.add_transform_controls(
            "/curve/start", scale=.12, position=poses[self.options.side][:3, 3], depth_test=False)
        self.end_control = self.server.scene.add_transform_controls(
            "/curve/end", scale=.12, position=poses[self.options.side][:3, 3] + [.08, 0, 0],
            disable_rotations=True, depth_test=False)
        self.endpoints = [np.array(self.transform.position), np.array(self.end_control.position)]
        self.last_open_chord = np.array([.08, 0., 0.])
        self.last_kind = "sine"
        self.start_marker = self.server.scene.add_icosphere("/curve/start/marker", radius=.009, color=(42, 195, 126))
        self.end_marker = self.server.scene.add_icosphere("/curve/end/marker", radius=.009, color=(235, 92, 95))
        self.control_points = np.asarray(CurveSpec().control_points)
        self.polyline_points = None
        self.waypoint_handles = []
        self.waypoint_markers = []
        self.waypoint_labels = []
        self.selected_waypoint = 0
        self.control_handles = [self.server.scene.add_transform_controls(
            f"/control_points/{i}", scale=.055, disable_rotations=True, visible=False,
            active_axes=(i != 0,) * 3) for i in range(len(self.control_points))]
        self.obstacle_controls = []
        self._build_ui(scene, curve_kind)
        self.transform.on_update(lambda _: self.endpoint_changed(0))
        self.end_control.on_update(lambda _: self.endpoint_changed(1))
        for i, handle in enumerate(self.control_handles):
            handle.on_update(lambda event, index=i: self.edit_control_point(index))
        self.apply_scene()
        if curve_kind is not None:
            self.kind_key = curve_kind
            self.change_kind()
        if recording is not None:
            self.syncing = True
            try:
                self.recording_select.value = recording
                self.record_mode.value = TRACKING_MODES[recording_mode]
                self.source.value = "录制轨迹"
            finally:
                self.syncing = False
            self.change_source()

    def _build_ui(self, scene, curve_kind):
        gui = self.server.gui
        gui.add_markdown("## McVAMP · TCP 曲线跟踪\n腰部与双臂 18 轴 · 手工曲线 / 录制 TCP 位姿")
        self.source = gui.add_dropdown("轨迹来源", ("手工曲线", "录制轨迹"), initial_value="手工曲线")
        self.ignore_collisions = gui.add_checkbox("忽略碰撞（仅仿真）", initial_value=self.options.ignore_collisions)
        self.collision_note = gui.add_markdown(self.collision_description())
        with gui.add_folder("录制轨迹", expand_by_default=True, visible=False) as self.recorded_folder:
            choices = available_recordings()
            self.recording_select = gui.add_dropdown("选择录制文件", choices, initial_value="shoe_home.yaml")
            self.record_mode = gui.add_dropdown("录制跟踪方式", tuple(TRACKING_MODES.values()), initial_value=TRACKING_MODES["dual"])
            self.record_orientation = gui.add_checkbox("跟踪录制 TCP 朝向", initial_value=True)
            self.original_button = gui.add_button("回放原始轨迹")
            self.include_original = gui.add_checkbox("规划时同时生成原始回放对照", initial_value=True)
            self.source_clock_button = gui.add_button("恢复原始录制时长")
            self.recorded_info = gui.add_markdown("选择文件后同步恢复该文件的完整初始姿态。")
            with gui.add_folder("完整初始姿态与源数据检查", expand_by_default=False):
                self.recorded_initial = gui.add_markdown("尚未加载。")
            gui.add_markdown("34 条完整轨迹可选；shoe_lift、shoe_lift_lower 已复制但不参与选择。"
                             "参考由原始关节记录和时间戳经 URDF 正运动学生成，包含变化的 TCP 朝向。"
                             "原始回放保留模型检查失败的状态；规划结果须通过验收。")
        with gui.add_folder("曲线与端点", expand_by_default=True) as self.manual_folder:
            self.scene = gui.add_dropdown("演示场景", tuple(SCENE_NAMES.values()), initial_value=SCENE_NAMES[scene])
            self.kind = gui.add_dropdown("曲线类型", tuple(CURVE_NAMES.values()), initial_value=CURVE_NAMES[curve_kind or preset(scene).kind])
            self.side = gui.add_dropdown("跟踪末端", ("左手 TCP", "右手 TCP"), initial_value=("左手 TCP", "右手 TCP")[self.options.side])
            self.orientation = gui.add_checkbox("保持跟踪末端朝向", initial_value=self.options.match_orientation)
            self.length = gui.add_number("端点间距（米）", initial_value=.08, disabled=True)
            self.start_input = gui.add_vector3("起点坐标（米）", initial_value=tuple(self.transform.position), step=.005)
            self.end_input = gui.add_vector3("终点坐标（米）", initial_value=tuple(self.end_control.position), step=.005)
            self.endpoint_info = gui.add_markdown("起点与终点确定曲线的位置和跨度。")
            self.waypoint_select = gui.add_dropdown("当前路径点", ("1：起点", "2：终点"), initial_value="1：起点")
            self.show_all_points = gui.add_checkbox("显示全部路径点", initial_value=False)
            gui.add_markdown("默认只显示所选点的标记、编号和拖动手柄；起点、终点也在列表中。曲线路径始终可见。")
            with gui.add_folder("折线路径点", expand_by_default=True, visible=False) as self.polyline_folder:
                self.waypoint_info = gui.add_markdown("按编号顺序逐段直线连接，拐角保持原样。")
                self.waypoint_input = gui.add_vector3("路径点坐标（米）", initial_value=tuple(self.transform.position), step=.005)
                self.waypoint_add = gui.add_button("插入路径点")
                self.waypoint_remove = gui.add_button("删除所选中间点")
                gui.add_markdown("支持 2～64 个路径点。选中一个点后，在它与下一点之间插入新点；选中终点时插入终点之前。"
                                 "中间点也可直接拖动，修改一个点只改变相邻两段。")
            self.radius = gui.add_slider("圆 / 螺旋半径（米）", .005, .12, .005, initial_value=.035)
            self.amplitude = gui.add_slider("波形幅度（米）", .005, .08, .005, initial_value=.015)
            self.angle = gui.add_slider("圆弧角度（度）", 15., 350., 5., initial_value=180.)
            self.turns = gui.add_slider("波形 / 螺旋圈数", .25, 3., .25, initial_value=1.)
            self.scale = gui.add_slider("曲线弯曲幅度", .25, 2., .05, initial_value=1.)
            self.reset = gui.add_button("重置机器人与曲线")
            gui.add_markdown("绿色为起点，红色为终点，均可拖动；也可输入世界坐标。机器人会先规划到起点，再沿曲线运动。"
                             "拖动起点的旋转环可调整曲线平面；样条的中间控制点可单独拖动。")
        with gui.add_folder("规划与验收", expand_by_default=True):
            self.method = gui.add_dropdown("规划方法", tuple(METHOD_NAMES[m] for m in METHODS), initial_value=METHOD_NAMES["mcvamp"])
            self.solve_all = gui.add_checkbox("同时计算三种方法", initial_value=True)
            self.planner = gui.add_dropdown("连接规划器", tuple(PLANNER_NAMES.values()), initial_value=PLANNER_NAMES[self.options.planner])
            self.position_tol = gui.add_number("位置容差（毫米）", initial_value=self.options.position_tolerance * 1000, min=.1, max=20., step=.1)
            self.angle_tol = gui.add_number("朝向容差（度）", initial_value=self.options.orientation_tolerance_deg, min=.1, max=10., step=.1)
            self.budget = gui.add_number("每段规划迭代预算", initial_value=self.options.budget, min=1, max=20000, step=100)
            self.attempts = gui.add_number("每个路径点的 IK 初值数", initial_value=self.options.attempts, min=1, max=128, step=1)
            self.seed = gui.add_number("随机种子", initial_value=self.options.seed, min=0, max=100000, step=1)
            self.pause_enabled = gui.add_checkbox("跟踪途中暂停调姿", initial_value=scene == "reconfigure")
            self.pause_at = gui.add_slider("暂停调姿位置", 0., 1., .01, initial_value=.5)
            self.solve_button = gui.add_button("规划到起点并跟踪")
            self.cancel_button = gui.add_button("取消计算")
            self.status = gui.add_markdown("就绪。")
        with gui.add_folder("回放与对照", expand_by_default=True):
            self.display = gui.add_dropdown("当前显示结果", tuple(METHOD_NAMES.values()), initial_value=METHOD_NAMES["mcvamp"])
            self.compare = gui.add_checkbox("并排显示结果", initial_value=False)
            self.play = gui.add_checkbox("播放", initial_value=False)
            self.to_start = gui.add_button("回到起点", disabled=True)
            self.replay = gui.add_button("从头回放")
            self.frame = gui.add_slider("完整运动回放进度", 0., 1., .001, initial_value=0.)
            self.speed = gui.add_slider("回放时长（秒）", .1, 120., .01, initial_value=10.)
            self.spheres = gui.add_checkbox("显示碰撞球", initial_value=False)
            self.failure = gui.add_button("跳到失败位置 / 最后有效状态")
            self.export = gui.add_button("导出全部结果")
            self.metrics = gui.add_markdown("暂无规划结果。")
            self.chart = gui.add_html(error_chart(None, 3.))
        with gui.add_folder("运动关节时间曲线", expand_by_default=True):
            self.joint_group = gui.add_dropdown("关节范围", ("全部运动关节", "躯干", "左臂", "右臂"), initial_value="全部运动关节")
            self.joint_relative = gui.add_checkbox("显示相对起点的角度变化", initial_value=False)
            self.joint_threshold = gui.add_number("运动判定阈值（度）", initial_value=.01, min=0., max=5., step=.01)
            self.joint_clock = gui.add_markdown("当前回放时间：0.00 秒。")
            self.joint_diagnostics = gui.add_markdown("规划完成后自动检查运动关节和分段速度变化。")
            self.joint_charts = gui.add_html(joint_plots_html(None))
            gui.add_markdown("曲线保留原始几何路径的分段变化，不用画图平滑掩盖折角。"
                             "时间轴为可调整的回放时间，尚未施加真实机器人的速度、加速度和 jerk 限制。")
        gui.add_markdown("**验证范围**\n\n使用有序分段约束与有限分辨率复核；碰撞检查范围以上方模式标注为准。"
                         "尚未进行实机碰撞、动态平衡或控制器计时验证；此对照不能单独证明 SIMD 加速。"
                         "紫色路径表示接近起点，误差图只统计开始跟踪后的数据。")
        for control in (self.orientation, self.radius, self.amplitude,
                        self.angle, self.turns, self.scale, self.method, self.solve_all, self.planner,
                        self.position_tol, self.angle_tol, self.budget, self.attempts, self.seed,
                        self.pause_enabled, self.pause_at):
            control.on_update(self.refresh)
        self.kind.on_update(self.change_kind)
        self.source.on_update(self.change_source)
        self.ignore_collisions.on_update(self.change_collision_mode)
        self.recording_select.on_update(self.change_source)
        self.record_mode.on_update(self.change_source)
        self.include_original.on_update(self.refresh)
        self.record_orientation.on_update(self.refresh)
        self.original_button.on_click(lambda _: self.submit("original"))
        self.source_clock_button.on_click(self.restore_source_clock)
        self.start_input.on_update(lambda _: self.edit_endpoint_input(0))
        self.end_input.on_update(lambda _: self.edit_endpoint_input(1))
        self.waypoint_select.on_update(self.select_waypoint)
        self.show_all_points.on_update(self.update_point_visibility)
        self.waypoint_input.on_update(self.edit_waypoint_input)
        self.waypoint_add.on_click(self.add_waypoint)
        self.waypoint_remove.on_click(self.remove_waypoint)
        self.scene.on_update(self.apply_scene)
        self.side.on_update(self.change_side)
        self.reset.on_click(self.reset_start)
        self.solve_button.on_click(lambda _: self.submit())
        self.cancel_button.on_click(self.cancel)
        self.display.on_update(self.draw_results)
        self.compare.on_update(self.draw_results)
        self.frame.on_update(self.render)
        self.to_start.on_click(self.return_to_start)
        self.play.on_update(self.on_play)
        self.replay.on_click(self.replay_motion)
        self.speed.on_update(self.update_joint_charts)
        self.joint_group.on_update(self.update_joint_charts)
        self.joint_relative.on_update(self.update_joint_charts)
        self.joint_threshold.on_update(self.update_joint_charts)
        self.spheres.on_update(lambda _: self.viewer.show_spheres(self.spheres.value and not self.compare.value))
        self.failure.on_click(self.show_failure)
        self.export.on_click(self.export_results)

    def curve_spec(self):
        waypoints = None
        if self.kind_key == "polyline":
            self.initialize_polyline()
            self.polyline_points[0] = self.transform.position
            self.polyline_points[-1] = self.end_control.position
            waypoints = tuple(map(tuple, self.polyline_points))
        return CurveSpec(kind=self.kind_key, length=.08, radius=self.radius.value,
                         amplitude=self.amplitude.value, angle_deg=self.angle.value, turns=self.turns.value,
                         scale=self.scale.value, start_position=tuple(self.transform.position), end_position=tuple(self.end_control.position),
                         waypoints=waypoints,
                         rotation_deg=tuple(Rotation.from_quat(np.roll(self.transform.wxyz, -1)).as_euler("xyz", degrees=True)),
                         control_points=tuple(map(tuple, self.control_points)))

    def solve_options(self):
        return replace(self.options, side=self.side_index, position_tolerance=self.position_tol.value / 1000,
                       ignore_collisions=self.ignore_collisions.value,
                       orientation_tolerance_deg=self.angle_tol.value,
                       match_orientation=self.record_orientation.value if self.is_recorded else self.orientation.value,
                       planner=key_for(PLANNER_NAMES, self.planner.value), budget=int(self.budget.value), attempts=int(self.attempts.value),
                       seed=int(self.seed.value), reconfigure_at=self.pause_at.value if self.pause_enabled.value else None)

    def collision_description(self):
        ignored = self.ignore_collisions.value if hasattr(self, "ignore_collisions") else self.options.ignore_collisions
        return ("**仅仿真 · 未检查碰撞**\n\n规划、简化、验收和回放均跳过自碰撞与障碍物检测；仍检查关节限位和 TCP 误差。"
                if ignored else "**球模型碰撞检查已启用** · 检查自碰撞、场景障碍和关节限位。")

    def change_collision_mode(self, _=None):
        if self.is_recorded:
            self.change_source()
            return
        with self.lock:
            if self.syncing:
                return
            self.cancel()
            self.results.clear()
            self.playback_auditors.clear()
            self.clear_results()
            try:
                backend = Model(ignore_collisions=self.ignore_collisions.value)
                self.model = self.manual_model = backend
                self.current = self.start.copy()
                self.viewer.set_backend(backend, self.spheres.value)
                self.viewer.render(self.current)
                self.frame.value = 0.
                self.signature = None
                self.collision_note.content = self.collision_description()
                self.refresh()
                self.solve_button.disabled = False
            except (RuntimeError, ValueError) as error:
                self.solve_button.disabled = True
                self.status.content = f"**碰撞模式切换失败** · {html.escape(str(error))}"

    def restore_source_clock(self, _=None):
        if self.recorded_reference is not None:
            duration = self.recorded_reference.clip.duration
            self.speed.max = max(120., duration)
            self.speed.value = duration

    def change_source(self, _=None):
        with self.lock:
            if self.syncing:
                return
            self.cancel()
            self.results.clear()
            self.playback_auditors.clear()
            self.clear_results()
            self.metrics.content = "正在切换轨迹，旧结果已清除。"
            self.chart.content = error_chart(None, self.position_tol.value)
            self.update_joint_charts()
            for handle in reversed(self.recorded_handles):
                handle.remove()
            self.recorded_handles.clear()
            self.signature = None
            self.collision_note.content = self.collision_description()
            self.manual_folder.visible = not self.is_recorded
            self.recorded_folder.visible = self.is_recorded
            self.pause_enabled.disabled = self.pause_at.disabled = self.is_recorded
            self.solve_button.label = "跟踪所选录制轨迹" if self.is_recorded else "规划到起点并跟踪"
            try:
                if self.is_recorded:
                    self.recorded_reference = None
                    if self.recorded_model is None or self.recorded_model.ignore_collisions != self.ignore_collisions.value:
                        self.recorded_model = Model(recorded=True, ignore_collisions=self.ignore_collisions.value)
                    self.model = self.recorded_model
                    self.recorded_reference = RecordedReference(self.model, self.recording_select.value,
                        key_for(TRACKING_MODES, self.record_mode.value))
                    self.start = self.current = self.recorded_reference.start.copy()
                    self.viewer.set_backend(self.model, self.spheres.value)
                    self.viewer.render(self.current)
                    self.restore_source_clock()
                    self.frame.value = 0.
                    audit = source_audit(self.recorded_reference)
                    metadata = self.recorded_reference.metadata()
                    collision_text = ("碰撞未检查（仅仿真）；原始采样越界 " + str(audit['bounds_samples']) + " 点。"
                        if self.ignore_collisions.value else
                        f"原始采样越界 {audit['bounds_samples']} 点、碰撞 {audit['collision_samples']} 点、碰撞边 {audit['collision_edges']} 条。")
                    check_text = "关节限位检查" if self.ignore_collisions.value else "模型检查"
                    self.recorded_info.content = (f"**{metadata['name']}** · {metadata['samples']} 个采样点 · "
                        f"原始时长 {metadata['duration_s']:g} 秒。\n\n"
                        f"初始姿态：{'通过' if audit['start_valid'] else '未通过'}{check_text}。{collision_text}\n\n"
                        "切换文件会恢复各自首帧；规划失败时保留失败位置，不修改源数据。")
                    rows = ["| 关节 | 初始角度（弧度） |", "|---|---:|"]
                    rows.extend(f"| {name} | {value:.9f} |" for name, value in metadata['full_initial_configuration'].items())
                    self.recorded_initial.content = "\n".join(rows) + "\n\n" + "\n\n".join(metadata["warnings"])
                    self.refresh_recorded()
                else:
                    if self.manual_model.ignore_collisions != self.ignore_collisions.value:
                        self.manual_model = Model(ignore_collisions=self.ignore_collisions.value)
                    self.model = self.manual_model
                    self.recorded_reference = None
                    self.start = self.current = self.model.home.copy()
                    self.viewer.set_backend(self.model, self.spheres.value)
                    self.apply_scene()
            except (ValueError, RuntimeError) as error:
                self.solve_button.disabled = self.original_button.disabled = True
                self.status.content = f"**录制轨迹加载失败** · {html.escape(str(error))}"
            else:
                self.solve_button.disabled = self.original_button.disabled = False
            self.set_comparing(False)

    def refresh_recorded(self):
        if self.recorded_reference is None:
            return
        request = self.request()
        signature = json.dumps(request, sort_keys=True)
        if signature == self.signature:
            return
        self.signature = signature
        self.cancel()
        self.results.clear()
        self.playback_auditors.clear()
        self.clear_results()
        self.start = self.current = self.recorded_reference.start.copy()
        self.viewer.render(self.current)
        for handle, _, _ in self.obstacle_controls:
            handle.visible = False
        for handle in reversed(self.recorded_handles):
            handle.remove()
        self.recorded_handles.clear()
        self.draw_recorded_reference("/recorded_reference", self.recorded_handles)
        self.update_point_visibility()
        self.metrics.content = "所选轨迹已恢复初始姿态；尚无跟踪结果。"
        self.chart.content = error_chart(None, self.position_tol.value)
        self.update_joint_charts()
        self.status.content = "**录制轨迹已加载** · 可回放原始轨迹，或点击「跟踪所选录制轨迹」。"

    def draw_recorded_reference(self, root, handles, labels=True):
        reference = self.recorded_reference
        parameters = reference.display_parameters()
        poses = [reference.poses(float(s)) for s in parameters]
        for side, label, color in ((0, "左 TCP", (100, 166, 250)), (1, "右 TCP", (250, 180, 90))):
            points = np.array([pair[side][:3, 3] for pair in poses])
            handles.append(self.server.scene.add_line_segments(f"{root}/{side}",
                points=np.stack((points[:-1], points[1:]), axis=1), colors=color, thickness=3., thickness_units="screen"))
            if labels:
                handles.append(self.server.scene.add_frame(f"{root}/{side}/start", position=points[0],
                    wxyz=quaternion(poses[0][side][:3, :3]), axes_length=.04, axes_radius=.002))
                handles.append(self.server.scene.add_label(f"{root}/{side}/label", f"{label} 录制起点", position=points[0] + [0, 0, .05]))

    def request(self):
        if self.is_recorded:
            if self.recorded_reference is None:
                raise ValueError("请先加载录制轨迹")
            opts = replace(self.solve_options(), side=self.recorded_reference.side, reconfigure_at=None)
            methods = list(METHODS) if self.solve_all.value else [self.method_key]
            if self.include_original.value:
                methods.insert(0, "original")
            return {"recording": self.recorded_reference.metadata(), "options": asdict(opts),
                    "obstacles": [], "start": self.recorded_reference.start.tolist(),
                    "scene": "recorded_" + self.recorded_reference.name[:-5], "methods": methods}
        spec, opts = self.curve_spec(), self.solve_options()
        pose = self.model.kinematics.poses(self.start)[opts.side]
        curve = Curve(spec, pose[:3, 3], pose[:3, :3])
        if self.obstacle_controls:
            obstacles = [{"center": list(h.position), "radius": r, "label": label}
                         for h, r, label in self.obstacle_controls]
        else:
            obstacles = obstacles_for(self.scene_key, self.model, curve, opts.side)
        return {"curve": spec.to_dict(), "options": asdict(opts), "obstacles": obstacles,
                "start": self.current.tolist(), "scene": self.scene_key,
                "methods": list(METHODS) if self.solve_all.value else [self.method_key]}

    def refresh(self, _=None):
        with self.lock:
            if self.syncing:
                return
            if self.is_recorded:
                self.refresh_recorded()
                return
            try:
                request = self.request()
                signature = json.dumps(request, sort_keys=True)
                if signature == self.signature:
                    return
                self.signature = signature
                self.length.disabled = True
                self.scale.disabled = self.kind_key in ("line", "arc", "polyline")
                self.transform.disable_rotations = self.kind_key == "polyline"
                self.polyline_folder.visible = self.kind_key == "polyline"
                self.radius.disabled = self.kind_key not in ("circle", "helix")
                self.amplitude.disabled = self.kind_key != "sine"
                self.angle.disabled = self.kind_key != "arc"
                self.turns.disabled = self.kind_key not in ("sine", "helix")
                self.start = self.current.copy()
                self.cancel()
                self.results.clear()
                self.playback_auditors.clear()
                self.clear_results()
                self.metrics.content = "当前参数尚无规划结果。"
                self.chart.content = error_chart(None, self.position_tol.value)
                self.update_joint_charts()
                self.viewer.render(self.start)
                self.viewer.show_spheres(self.spheres.value)
                self.draw_curve(request)
                self.status.content = "**曲线已更新** · 点击「规划到起点并跟踪」。"
            except (ValueError, RuntimeError) as error:
                self.cancel()
                self.results.clear()
                self.playback_auditors.clear()
                self.clear_results()
                self.metrics.content = "当前参数无效，旧结果已清除。"
                self.chart.content = error_chart(None, self.position_tol.value)
                self.update_joint_charts()
                if hasattr(self, "reference_handle"):
                    self.reference_handle.visible = False
                    self.reference_start.visible = False
                self.status.content = f"**参数无效** · {html.escape(str(error))}"

    def draw_curve(self, request):
        opts = Options(**request["options"])
        pose = self.model.kinematics.poses(self.start)[opts.side]
        curve = Curve(CurveSpec(**request["curve"]), pose[:3, 3], pose[:3, :3])
        curve.subdivide(opts.position_tolerance, opts.max_chord)
        positions = curve.position(curve.display_parameters())
        self.reference_handle = self.server.scene.add_line_segments("/reference", points=np.stack((positions[:-1], positions[1:]), axis=1),
                                            colors=(120, 166, 250), thickness=3., thickness_units="screen")
        self.reference_start = self.server.scene.add_frame("/reference_start", position=positions[0], show_axes=False)
        start_label = "路径点 1（起点）" if self.kind_key == "polyline" else "起点（绿色）" if self.kind_key != "circle" else "闭环起点 / 终点"
        end_label = f"路径点 {len(self.polyline_points)}（终点）" if self.kind_key == "polyline" else "终点（红色）" if self.kind_key != "circle" else "闭环终点 / 起点"
        self.start_label = self.server.scene.add_label("/curve/start/label", start_label, position=(0, 0, .055))
        self.end_label = self.server.scene.add_label("/curve/end/label", end_label, position=(0, 0, -.055))
        self.syncing = True
        try:
            for i, handle in enumerate(self.control_handles):
                handle.visible = self.kind_key == "spline" and i not in (0, len(self.control_handles) - 1)
                handle.position = curve.position(curve.knots[i]) if self.kind_key == "spline" else positions[0]
            self.length.value = float(np.linalg.norm(positions[-1] - positions[0]))
            self.start_input.value = tuple(self.transform.position)
            self.end_input.value = tuple(self.end_control.position)
            self.sync_waypoint_controls()
            self.endpoint_info.content = ("完整圆的起点与终点重合，拖动任一端点会平移整个圆；半径可单独调整。"
                                          if self.kind_key == "circle" else "所有路径点按编号依次直线连接，可插入、删除和拖动中间点。"
                                          if self.kind_key == "polyline" else "起终点可独立拖动，曲线会保持通过这两个世界坐标。")
        finally:
            self.syncing = False

    def edit_control_point(self, index):
        with self.lock:
            if self.syncing or index in (0, len(self.control_handles) - 1) or self.kind_key != "spline":
                return
            spec = self.curve_spec()
            pose = self.model.kinematics.pose(self.side_index, self.start)
            curve = Curve(spec, pose[:3, 3], pose[:3, :3])
            local = curve.local_control_point(index, self.control_handles[index].position)
            if np.allclose(local, self.control_points[index], atol=1e-8):
                return
            self.control_points[index] = local
            self.selected_waypoint = index
            self.refresh()

    def initialize_polyline(self):
        if self.polyline_points is not None:
            return
        start, end = np.asarray(self.transform.position), np.asarray(self.end_control.position)
        template_end = end if np.linalg.norm(end - start) > 1e-5 else start + [.08, 0., 0.]
        spec = CurveSpec(kind="polyline", start_position=tuple(start), end_position=tuple(template_end),
                         control_points=tuple(map(tuple, self.control_points)))
        curve = Curve(spec, start, np.eye(3))
        self.polyline_points = curve.position(curve.knots)
        self.polyline_points[-1] = end
        self.selected_waypoint = 0

    def point_count(self):
        if self.kind_key == "polyline":
            return len(self.polyline_points) if self.polyline_points is not None else 2
        return len(self.control_handles) if self.kind_key == "spline" else 2

    def update_point_visibility(self, _=None, comparing=None):
        with self.lock:
            if comparing is None:
                comparing = self.compare.value and bool(self.results)
            active = not comparing and not self.is_recorded
            show_all = self.show_all_points.value
            selected = self.selected_waypoint
            self.transform.visible = active and (show_all or selected == 0)
            self.end_control.visible = active and (show_all or selected == self.point_count() - 1)
            self.start_marker.visible = self.transform.visible
            self.end_marker.visible = self.end_control.visible
            if hasattr(self, "start_label"):
                self.start_label.visible = self.transform.visible
                self.end_label.visible = self.end_control.visible
            for i, handle in enumerate(self.control_handles):
                handle.visible = (active and self.kind_key == "spline" and 0 < i < len(self.control_handles) - 1
                                  and (show_all or selected == i))
            for i, handle in enumerate(self.waypoint_handles, start=1):
                handle.visible = active and self.kind_key == "polyline" and (show_all or selected == i)
                self.waypoint_markers[i - 1].visible = handle.visible
                self.waypoint_labels[i - 1].visible = handle.visible

    def sync_waypoint_controls(self):
        active = self.kind_key == "polyline"
        self.polyline_folder.visible = active
        count = self.point_count()
        self.selected_waypoint = min(max(0, self.selected_waypoint), count - 1)
        labels = tuple(f"{i + 1}：{'起点' if i == 0 else '终点' if i == count - 1 else '中间点'}" for i in range(count))
        self.waypoint_select.options = labels
        self.waypoint_select.value = labels[self.selected_waypoint]
        if not active:
            self.update_point_visibility()
            return
        points = self.polyline_points
        if len(self.waypoint_handles) != len(points) - 2:
            for handle in self.waypoint_labels + self.waypoint_markers + self.waypoint_handles:
                handle.remove()
            self.waypoint_handles.clear()
            self.waypoint_markers.clear()
            self.waypoint_labels.clear()
            for i in range(1, len(points) - 1):
                handle = self.server.scene.add_transform_controls(f"/waypoints/{i}", scale=.12,
                    position=points[i], disable_rotations=True, depth_test=False)
                self.waypoint_markers.append(self.server.scene.add_icosphere(f"/waypoints/{i}/marker", radius=.005, color=(30, 180, 205)))
                self.waypoint_labels.append(self.server.scene.add_label(f"/waypoints/{i}/label", f"路径点 {i + 1}", position=(0, 0, .025)))
                handle.on_update(lambda event, index=i, target=handle: self.edit_waypoint_handle(index, target))
                self.waypoint_handles.append(handle)
        for handle, point in zip(self.waypoint_handles, points[1:-1]):
            handle.position = point
        self.waypoint_input.value = tuple(points[self.selected_waypoint])
        self.waypoint_remove.disabled = not (0 < self.selected_waypoint < len(points) - 1)
        self.waypoint_add.disabled = len(points) >= 64
        self.waypoint_info.content = f"**{len(points)} 个路径点，{len(points) - 1} 段直线**；按编号顺序跟踪，保留每个拐点。"
        self.update_point_visibility()

    def select_waypoint(self, _=None):
        with self.lock:
            if self.syncing:
                return
            self.selected_waypoint = int(self.waypoint_select.value.split("：", 1)[0]) - 1
            self.syncing = True
            try:
                self.sync_waypoint_controls()
            finally:
                self.syncing = False

    def edit_waypoint_handle(self, index, handle):
        with self.lock:
            if self.syncing or self.kind_key != "polyline" or not 0 < index < len(self.polyline_points) - 1:
                return
            if self.waypoint_handles[index - 1] is not handle:
                return  # A callback from an obsolete set of handles.
            if np.allclose(self.polyline_points[index], handle.position, atol=1e-10):
                return
            self.polyline_points[index] = handle.position
            self.selected_waypoint = index
            self.refresh()

    def edit_waypoint_input(self, _=None):
        with self.lock:
            if self.syncing or self.kind_key != "polyline":
                return
            index = self.selected_waypoint
            value = self.waypoint_input.value
            if np.allclose(self.polyline_points[index], value, atol=1e-10):
                return
            self.polyline_points[index] = value
            if index == 0:
                self.transform.position = value
            elif index == len(self.polyline_points) - 1:
                self.end_control.position = value
            self.refresh()

    def add_waypoint(self, _=None):
        with self.lock:
            if self.kind_key != "polyline" or self.polyline_points is None or len(self.polyline_points) >= 64:
                return
            index = min(self.selected_waypoint, len(self.polyline_points) - 2)
            a, b = self.polyline_points[index:index + 2]
            if np.linalg.norm(b - a) < 2e-5:
                self.status.content = "当前线段太短，请先拉开相邻路径点再插入。"
                return
            self.polyline_points = np.insert(self.polyline_points, index + 1, (a + b) / 2, axis=0)
            self.selected_waypoint = index + 1
            self.refresh()

    def remove_waypoint(self, _=None):
        with self.lock:
            if self.kind_key != "polyline" or self.polyline_points is None:
                return
            if not 0 < self.selected_waypoint < len(self.polyline_points) - 1:
                return
            self.polyline_points = np.delete(self.polyline_points, self.selected_waypoint, axis=0)
            self.selected_waypoint = min(self.selected_waypoint, len(self.polyline_points) - 2)
            self.refresh()

    def endpoint_changed(self, index):
        with self.lock:
            if self.syncing:
                return
            self.selected_waypoint = 0 if index == 0 else self.point_count() - 1
            handles = (self.transform, self.end_control)
            if self.kind_key == "circle":
                self.syncing = True
                try:
                    handles[1 - index].position = handles[index].position
                finally:
                    self.syncing = False
            self.endpoints = [np.asarray(handle.position).copy() for handle in handles]
            self.refresh()

    def edit_endpoint_input(self, index):
        with self.lock:
            if self.syncing:
                return
            handle = (self.transform, self.end_control)[index]
            value = (self.start_input, self.end_input)[index].value
            if np.allclose(handle.position, value, atol=1e-10):
                return
            handle.position = value
            self.endpoint_changed(index)

    def change_kind(self, _=None):
        with self.lock:
            if self.syncing:
                return
            current = self.kind_key
            self.syncing = True
            try:
                if current == "circle" and self.last_kind != "circle":
                    self.last_open_chord = np.asarray(self.end_control.position) - self.transform.position
                    self.end_control.position = self.transform.position
                elif self.last_kind == "circle" and current != "circle":
                    self.end_control.position = np.asarray(self.transform.position) + self.last_open_chord
                if self.last_kind != current:
                    self.selected_waypoint = 0
                self.last_kind = current
            finally:
                self.syncing = False
            self.refresh()

    def apply_scene(self, _=None):
        with self.lock:
            self.syncing = True
            try:
                spec = preset(self.scene_key)
                self.kind_key, self.length.value = spec.kind, spec.length
                self.radius.value, self.amplitude.value = spec.radius, spec.amplitude
                self.angle.value, self.turns.value, self.scale.value = spec.angle_deg, spec.turns, spec.scale
                self.pause_enabled.value = self.scene_key == "reconfigure"
                self.control_points = np.asarray(spec.control_points)
                self.polyline_points = None
                self.selected_waypoint = 0
                self.start = self.current.copy()
                pose = self.model.kinematics.poses(self.start)[self.side_index]
                template = Curve(spec, pose[:3, 3], pose[:3, :3])
                shift = np.array([.025, 0., 0.])
                self.transform.position, self.transform.wxyz = template.position(0) + shift, (1., 0., 0., 0.)
                self.end_control.position = template.position(1) + shift
                self.endpoints = [np.asarray(self.transform.position), np.asarray(self.end_control.position)]
                self.last_kind = spec.kind
                self.last_open_chord = np.asarray(self.end_control.position) - self.transform.position
                for handle, _, _ in self.obstacle_controls:
                    handle.remove()
                self.obstacle_controls.clear()
                obstacles = obstacles_for(self.scene_key, self.model, Curve(self.curve_spec(), pose[:3, 3], pose[:3, :3]), self.side_index)
                for i, obstacle in enumerate(obstacles):
                    handle = self.server.scene.add_transform_controls(f"/obstacles/{i}", scale=.1,
                        position=obstacle["center"], disable_rotations=True)
                    self.server.scene.add_icosphere(f"/obstacles/{i}/sphere", radius=obstacle["radius"], color=(235, 92, 95), opacity=.65)
                    self.server.scene.add_label(f"/obstacles/{i}/label", obstacle["label"], position=(0, 0, .06))
                    handle.on_update(self.refresh)
                    self.obstacle_controls.append((handle, obstacle["radius"], obstacle["label"]))
            finally:
                self.syncing = False
            self.signature = None
            self.refresh()

    def change_side(self, _=None):
        self.apply_scene()

    def reset_start(self, _=None):
        with self.lock:
            self.start = self.model.home.copy()
            self.current = self.start.copy()
            self.apply_scene()

    def cancel(self, _=None):
        with self.lock:
            self.jobs.cancel()
            self.revision = None
            self.play.value = False
            self.status.content = "计算已取消；当前显示姿态保持不变。"

    def submit(self, operation="solve"):
        with self.lock:
            try:
                self.refresh()
                request = self.request()
                request["operation"] = operation
                if self.is_recorded and operation == "original":
                    request["methods"] = ["original"]
                if self.is_recorded:
                    self.current = self.recorded_reference.start.copy()
                    self.viewer.render(self.current)
                self.play.value = False
                self.revision = self.jobs.submit(request)
                self.status.content = ("**正在计算** · 从所选录制轨迹的原始首帧开始；可随时取消。" if self.is_recorded else
                                       "**正在规划** · 先接近曲线起点，再开始跟踪；可随时取消。")
            except Exception as error:
                self.status.content = f"**无法开始规划** · {html.escape(str(error))}"

    def clear_results(self):
        self.to_start.disabled = not bool(self.results) and not self.is_recorded
        self.viewer.clear_trajectory()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for root in self.comparison_roots:
            root.visible = False
        self.robot_root.visible = True
        self.set_comparing(False)

    def set_comparing(self, comparing):
        self.robot_root.visible = not comparing
        if hasattr(self, "reference_handle"):
            self.reference_handle.visible = not comparing and not self.is_recorded
            self.reference_start.visible = not comparing and not self.is_recorded
        for handle in self.recorded_handles:
            handle.visible = not comparing and self.is_recorded
        self.update_point_visibility(comparing=comparing)
        for handle, _, _ in self.obstacle_controls:
            handle.visible = not comparing
        for handle in self.viewer.tcp_frames:
            handle.visible = not comparing
        if self.camera_comparing != comparing:
            self.camera_comparing = comparing
            position = (7.2, -6.8, 4.5) if comparing else (2.4, -3., 2.1)
            self.viewer.settings["camera_position"] = position
            self.viewer.settings["camera_target"] = (.25, 0., 1.2)
            for client in self.server.get_clients().values():
                client.camera.position = position
                client.camera.look_at = (.25, 0., 1.2)

    def draw_results(self, _=None):
        with self.lock:
            self.clear_results()
            if not self.results:
                return
            if self.display_key not in self.results:
                self.display_key = next(iter(self.results))
            selected = self.results[self.display_key]
            if self.compare.value:
                self.ensure_comparison_robots()
                self.robot_root.visible = False
                self.viewer.show_spheres(False)
                for i, method in enumerate(VIEW_METHODS):
                    root = self.comparison_roots[i]
                    root.position = (0., (i - (1.5 if "original" in self.results else 1.)) * 2.25, 0.)
                    root.visible = method in self.results
                    if method not in self.results:
                        continue
                    result = self.results[method]
                    for side, segments in enumerate(tcp_path_segments(self.model.kinematics, result.points)) if len(result.points) > 1 else []:
                        self.handles.append(self.server.scene.add_line_segments(f"/comparison/{method}/path/{side}",
                            points=segments, colors=COLORS[method], thickness=3., thickness_units="screen"))
                    self.draw_approach(result, f"/comparison/{method}/approach")
                    request = result.request
                    if request.get("recording"):
                        self.draw_recorded_reference(f"/comparison/{method}/reference", self.handles, labels=False)
                    else:
                        pose = self.model.kinematics.poses(np.asarray(request["start"]))[request["options"]["side"]]
                        curve = Curve(CurveSpec(**request["curve"]), pose[:3, 3], pose[:3, :3])
                        points = curve.position(curve.display_parameters())
                        self.handles.append(self.server.scene.add_line_segments(f"/comparison/{method}/reference",
                            points=np.stack((points[:-1], points[1:]), axis=1), colors=(120, 166, 250), thickness=2., thickness_units="screen"))
                    for j, obstacle in enumerate(result.obstacles):
                        self.handles.append(self.server.scene.add_icosphere(f"/comparison/{method}/obstacle/{j}",
                            radius=obstacle["radius"], position=obstacle["center"], color=(235, 92, 95), opacity=.65))
                    self.handles.append(self.server.scene.add_label(f"/comparison/{method}/label",
                        f"{METHOD_NAMES[method]}｜{'通过' if result.metrics['success'] else '未完成 / 未通过'}"
                        + ("｜未检碰撞" if self.model.ignore_collisions else ""), position=(.2, 0., 2.)))
            else:
                if len(selected.points) > 1:
                    self.viewer.draw_trajectory(selected.points, True)
                    self.draw_approach(selected, "/approach_path")
                self.viewer.show_spheres(self.spheres.value)
            self.set_comparing(self.compare.value)
            rows = ["| 方法 | 任务 | 跟踪最大误差 | 总计算耗时 |", "|---|---|---:|---:|"]
            for method, result in self.results.items():
                m = result.metrics
                max_error = m['position_max_mm']
                if result.request.get("recording", {}).get("mode") == "dual" and max_error is not None:
                    max_error = max(max_error, m['held_position_max_mm'])
                rows.append(f"| {METHOD_NAMES[method]} | {'通过' if m['success'] else '未通过'} | {number_text(max_error)} 毫米 | {m['total_ms']:.1f} 毫秒 |")
            m = selected.metrics
            self.metrics.content = "\n".join(rows) + (f"\n\n**{METHOD_NAMES[self.display_key]}** · {html.escape(reason_text(m['reason']))}\n\n"
                f"接近起点：{'完成' if m.get('approach_completed') else '未完成'}；跟踪完成度：{m['completion_fraction']:.1%}。\n\n"
                f"跟踪 RMS：{number_text(m['position_rms_mm'], 3)} 毫米；最大朝向误差：{number_text(m['orientation_max_deg'])}°；"
                f"另一侧 TCP 最大位置误差：{m['held_position_max_mm']:.3f} 毫米。\n\n"
                f"投影 / 规划 / 验收：{m['projection_ms']:.1f} / {m['planning_ms']:.1f} / {m['validation_ms']:.1f} 毫秒。\n\n"
                f"接近阶段耗时：{m.get('approach_ms', 0):.1f} 毫秒；曲线误差仅统计跟踪阶段。\n\n"
                f"参考进度关联：{reason_text(m['reference_association'])}。")
            if self.model.ignore_collisions:
                self.metrics.content += "\n\n**仅仿真 · 碰撞未检查；通过仅表示关节限位与 TCP 跟踪约束通过。**"
            self.chart.content = error_chart(selected, self.position_tol.value)
            self.update_joint_charts()
            self.render()

    def update_joint_charts(self, _=None):
        with self.lock:
            result = self.results.get(self.display_key)
            common = max((len(r.points) for r in self.results.values()), default=1)
            group = "全部" if self.joint_group.value == "全部运动关节" else self.joint_group.value
            self.joint_charts.content = joint_plots_html(result, self.speed.value, common,
                self.joint_threshold.value, group, self.joint_relative.value)
            if result is None:
                self.joint_diagnostics.content = "暂无关节曲线数据。"
                self.joint_clock.content = "当前回放时间：0.00 秒。"
                return
            data = joint_data(result, self.speed.value, common, self.joint_threshold.value)
            worst = max(data["diagnostics"], key=lambda x: x["max_velocity_jump_deg_s"], default=None)
            if worst is None:
                self.joint_diagnostics.content = "没有超过阈值的运动关节。"
            else:
                from .motion import joint_label
                boundary = data["tracking_time_s"]
                self.joint_diagnostics.content = (f"**{len(data['indices'])} 个运动关节**；"
                    f"{'尚未开始跟踪' if boundary is None else f'开始跟踪时间 {boundary:.3f} 秒'}。\n\n"
                    f"区间速度变化最大：{joint_label(worst['name'])}，{worst['max_velocity_jump_deg_s']:.2f}°/秒。"
                    "这是几何路径分段斜率的变化，不是控制器实测加速度。")

    def return_to_start(self, _=None):
        with self.lock:
            if self.is_recorded:
                self.cancel()
                self.frame.value = 0.
                self.current = self.start = self.recorded_reference.start.copy()
                self.viewer.render(self.current)
                if self.results:
                    self.render()
                self.status.content = "**已恢复所选录制轨迹的完整初始姿态** · 播放已暂停。"
                return
            if not self.results:
                return
            if self.revision is not None:
                self.cancel()
            self.play.value = False
            self.frame.value = 0.
            self.play_clock = time.monotonic()
            self.render()
            self.status.content = "**已回到运动起点** · 回放 0.00 秒，播放已暂停。"

    def replay_motion(self, _=None):
        with self.lock:
            if not self.results:
                return
            self.frame.value = 0.
            self.render()
            self.play_clock = time.monotonic()
            self.play.value = True

    def on_play(self, _=None):
        with self.lock:
            self.play_clock = time.monotonic()

    def draw_approach(self, result, name):
        end = result.metrics.get("tracking_start_frame")
        end = len(result.points) - 1 if end is None else end
        if end < 1:
            return
        segments = tcp_path_segments(self.model.kinematics, result.points[:end + 1])[result.request["options"]["side"]]
        self.handles.append(self.server.scene.add_line_segments(name, points=segments,
            colors=(177, 102, 245), thickness=4., thickness_units="screen"))

    def ensure_comparison_robots(self):
        if self.comparison_robots:
            return
        for i, method in enumerate(VIEW_METHODS):
            root = self.server.scene.add_frame(f"/comparison/{method}", show_axes=False, position=(0., (i - 1.5) * 2.25, 0.))
            robot = ViserUrdf(self.server, self.viewer.urdf, root_node_name=f"/comparison/{method}/robot")
            self.comparison_roots.append(root)
            self.comparison_robots.append(robot)

    def render(self, _=None):
        with self.lock:
            if not self.results:
                return
            longest = max(len(r.points) for r in self.results.values())
            for i, method in enumerate(VIEW_METHODS):
                if method not in self.results:
                    continue
                if not self.compare.value and method != self.display_key:
                    continue
                result = self.results[method]
                sample = sample_motion(result, self.frame.value, self.speed.value, longest)
                auditor = self.playback_auditors.get(method)
                if auditor is None or auditor.result is not result:
                    auditor = self.playback_auditors[method] = PlaybackAudit(self.model, result)
                valid, errors, reason = auditor.check(sample)
                if not valid:
                    self.play.value = False
                    self.status.content = f"**回放已停止** · {METHOD_NAMES[method]}：{reason}。保持最后有效姿态。"
                    return
                q = sample.q
                if self.compare.value and self.comparison_robots:
                    values = dict(self.model.defaults)
                    values.update(zip(self.model.names, q))
                    self.comparison_robots[i].update_cfg(np.array([values[n] for n in self.viewer.urdf.actuated_joint_names]))
                if method == self.display_key:
                    self.current = q.copy()
                    self.viewer.render(q)
                    stage = (f"接近起点 · 距起点 {errors[0] * 1000:.2f} 毫米" if sample.phase == 0 else
                             f"曲线跟踪 {sample.progress:.1%} · TCP 误差 {errors[0] * 1000:.3f} 毫米")
                    self.status.content = f"**{METHOD_NAMES[method]}** · {sample.time_s:.2f} 秒 · {stage}"
                    if self.model.ignore_collisions:
                        self.status.content += " · 仅仿真，未检碰撞"
                    if method == "original" and not result.metrics["success"]:
                        self.status.content += " · 原始记录存在模型检查问题，当前为原值回放"
                    self.joint_clock.content = f"当前回放时间：**{sample.time_s:.2f} / {self.speed.value:g} 秒**。"

    def show_failure(self, _=None):
        with self.lock:
            result = self.results.get(self.display_key)
            if result is None:
                return
            longest = max(len(r.points) for r in self.results.values())
            self.play.value = False
            frame = result.metrics.get("failure_frame")
            self.frame.value = (len(result.points) - 1 if frame is None else frame) / max(1, longest - 1)
            self.render()

    def export_results(self, _=None):
        with self.lock:
            if not self.results:
                self.status.content = "暂无可导出的结果。"
                return
            directory = output_directory()
            rows = []
            for result in self.results.values():
                result.request["playback"] = {"duration_s": self.speed.value,
                    "common_states": max(len(r.points) for r in self.results.values()),
                    "movement_threshold_deg": self.joint_threshold.value,
                    "clock": "source timestamps scaled for playback, controller timing unverified" if self.is_recorded else "viewer playback, not controller time"}
                write_result(result, directory)
                rows.append({"scene": result.request["scene"], "method": result.method,
                             "repeat": 0, "seed": result.request["options"]["seed"], **result.metrics})
            write_summary(rows, directory)
            self.status.content = f"JSON、CSV 和轨迹数据已导出到 `{directory}`。"

    def tick(self):
        with self.lock:
            if self.revision is None:
                return
            for kind, payload in self.jobs.poll(self.revision):
                if kind == "progress":
                    self.status.content = html.escape(payload)
                elif kind == "done":
                    self.results = {r.method: r for r in payload}
                    self.playback_auditors.clear()
                    self.revision = None
                    self.jobs.cancel()
                    self.frame.value = 0.
                    self.draw_results()
                    self.play_clock = time.monotonic()
                    selected = self.results[self.display_key]
                    self.play.value = len(selected.points) > 1 and (selected.method == "original" or selected.metrics.get("tracking_started", True))
                    break
                elif kind == "error":
                    self.revision = None
                    self.jobs.cancel()
                    self.status.content = f"**计算失败**\n\n```\n{payload}\n```"
                    break

    def run(self):
        print("TCP 曲线演示运行中；按 Ctrl+C 退出。", flush=True)
        try:
            while True:
                self.tick()
                now = time.monotonic()
                with self.lock:
                    if self.play.value and self.results:
                        self.frame.value = min(1., self.frame.value + (now - self.play_clock) / self.speed.value)
                        self.render()
                        if self.frame.value >= 1.:
                            self.play.value = False
                    self.play_clock = now
                time.sleep(1 / 60)
        except KeyboardInterrupt:
            pass
        finally:
            self.jobs.cancel()
            self.server.stop()
