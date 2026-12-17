"""Playback clocks, validated continuous sampling, and per-joint time plots.

Time here is the viewer's explicit clock, not a velocity-limited robot command.
Interpolating within the original geometric edges preserves the path; newly
displayed configurations are independently checked before publication.
"""

from dataclasses import dataclass
import csv
import html
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .curves import Curve, CurveSpec
from .engine import Options


def joint_label(name):
    labels = {"ankle_pitch_joint": "踝部俯仰", "knee_pitch_joint": "膝部俯仰",
              "torso_pitch_joint": "躯干俯仰", "torso_yaw_joint": "躯干偏航"}
    if name in labels:
        return labels[name]
    for prefix, label in (("left_arm_joint", "左臂关节"), ("right_arm_joint", "右臂关节")):
        if name.startswith(prefix):
            return label + name[len(prefix):]
    return name


def joint_group(name):
    return "左臂" if name.startswith("left_arm_") else "右臂" if name.startswith("right_arm_") else "躯干"


def sample_times(states, duration_s, common_states=None):
    if not np.isfinite(duration_s) or duration_s <= 0 or states < 1:
        raise ValueError("回放时长必须为有限正数，轨迹至少包含一个状态")
    count = max(states, common_states or states)
    return np.arange(states, dtype=float) * duration_s / max(1, count - 1)


@dataclass(frozen=True)
class MotionSample:
    q: np.ndarray
    time_s: float
    phase: int
    progress: float
    segment: int
    left: int
    right: int
    blend: float


def sample_motion(result, fraction, duration_s=10., common_states=None):
    """Continuous position on the very same joint-linear edges already planned."""
    count = max(len(result.points), common_states or len(result.points))
    fraction = float(np.clip(fraction, 0, 1))
    if getattr(result, "request", {}).get("recording"):
        # Source progress carries the original nonuniform clock. Partial failed
        # results stop at their last validated source time, then hold that pose.
        grid = np.maximum.accumulate(result.progress)
        left = max(0, min(int(np.searchsorted(grid, fraction, side="right")) - 1, len(grid) - 1))
        right = min(left + 1, len(grid) - 1)
        delta = grid[right] - grid[left]
        weight = float(np.clip((fraction - grid[left]) / delta, 0, 1)) if delta > 1e-12 else 0.
        position = left + weight
    else:
        position = min(fraction * max(1, count - 1), len(result.points) - 1)
    left = int(np.floor(position))
    right = min(left + 1, len(result.points) - 1)
    blend = position - left
    q = result.points[left].astype(float) * (1 - blend) + result.points[right] * blend
    phases = result.phases if result.phases is not None else np.ones(len(result.points), dtype=int)
    phase = int(phases[left])
    segment = int(result.segment_ids[right if blend > 0 else left])
    progress = float(result.progress[left] * (1 - blend) + result.progress[right] * blend)
    return MotionSample(q.astype(np.float32), fraction * duration_s, phase, progress, segment, left, right, blend)


class PlaybackAudit:
    def __init__(self, model, result):
        self.model, self.result = model, result
        self.options = Options(**result.request["options"])
        if self.options.ignore_collisions != model.ignore_collisions:
            raise ValueError("回放结果与当前后端的碰撞模式不一致，请重新规划或切回对应模式")
        self.recorded = None
        if result.request.get("recording"):
            from .recordings import RecordedReference
            info = result.request["recording"]
            self.recorded = RecordedReference(model, info["name"], info["mode"], info["sha256"])
            self.env = model.environment_for(result.obstacles)
            return
        self.fixed = model.kinematics.poses(np.asarray(result.request["start"]))
        pose = self.fixed[self.options.side]
        self.curve = Curve(CurveSpec(**result.request["curve"]), pose[:3, 3], pose[:3, :3])
        self.segments = self.curve.subdivide(self.options.position_tolerance, self.options.max_chord)
        self.env = model.environment_for(result.obstacles)

    def check(self, sample):
        if self.recorded is not None:
            poses = self.model.kinematics.poses(sample.q)
            targets = self.recorded.poses(sample.progress)
            errors = [(np.linalg.norm(p[:3, 3] - t[:3, 3]),
                       Rotation.from_matrix(t[:3, :3] @ p[:3, :3].T).magnitude()) for p, t in zip(poses, targets)]
            side = self.options.side
            error = np.array([*errors[side], *errors[1 - side]])
            if self.result.method == "original":
                return True, error, "原始记录仅供检查，模型问题已单独列出"
            if not self.model.module.validate(sample.q, self.env, check_bounds=True):
                reason = "姿态存在非有限值或关节越界" if self.model.ignore_collisions else "姿态存在碰撞或关节越界"
                if not self.result.metrics.get("tracking_started", True):
                    reason = "初始" + reason + "，尚未开始规划"
                return False, error, reason
            if self.result.method != "endpoint" and any(
                    p > self.options.position_tolerance or
                    (a > np.deg2rad(self.options.orientation_tolerance_deg)
                     and (self.options.match_orientation or i not in self.recorded.sides))
                    for i, (p, a) in enumerate(errors)):
                return False, error, "插值姿态超过录制 TCP 位姿容差"
            return True, error, ""
        if not self.model.module.validate(sample.q, self.env, check_bounds=True):
            return False, None, "插值姿态存在关节越界" if self.model.ignore_collisions else "插值姿态存在碰撞或关节越界"
        poses = self.model.kinematics.poses(sample.q)
        side = self.options.side
        point = poses[side][:3, 3]
        if sample.phase == 0:
            position = float(np.linalg.norm(point - self.curve.position(0)))
        elif sample.segment >= 0:
            segment = self.segments[sample.segment]
            _, position = self.curve.nearest(point, segment.a, segment.b)
        else:
            position = float(np.linalg.norm(point - self.curve.position(sample.progress)))
        angles = [float(Rotation.from_matrix(goal[:3, :3] @ pose[:3, :3].T).magnitude())
                  for pose, goal in zip(poses, self.fixed)]
        passive = 1 - side
        held = float(np.linalg.norm(poses[passive][:3, 3] - self.fixed[passive][:3, 3]))
        error = np.array([position, angles[side], held, angles[passive]])
        # The endpoint baseline deliberately displays its measured task violations.
        if self.result.method != "endpoint":
            if (held > self.options.position_tolerance or angles[passive] > np.deg2rad(self.options.orientation_tolerance_deg)
                    or (self.options.match_orientation and angles[side] > np.deg2rad(self.options.orientation_tolerance_deg))
                    or (sample.phase == 1 and position > self.options.position_tolerance)):
                return False, error, "插值姿态超过 TCP 位置或朝向容差"
        return True, error, ""


def joint_data(result, duration_s=10., common_states=None, threshold_deg=.01):
    if not np.isfinite(threshold_deg) or threshold_deg < 0:
        raise ValueError("运动判定阈值必须为非负有限值")
    q = np.rad2deg(result.points.astype(float))
    original = None
    if result.request.get("recording") and result.method != "original":
        from .recordings import load_recording
        clip = load_recording(result.request["recording"]["name"])
        original = np.rad2deg(np.column_stack([np.interp(result.progress, clip.times / clip.duration,
            clip.positions[:, clip.names.index(name)]) for name in result.request["joint_names"]]))
    times = (np.maximum.accumulate(result.progress) * duration_s if result.request.get("recording")
             else sample_times(len(q), duration_s, common_states))
    indices = np.flatnonzero(np.ptp(q, axis=0) > max(threshold_deg, 1e-8))
    if original is not None:
        indices = np.union1d(indices, np.flatnonzero(np.ptp(original, axis=0) > max(threshold_deg, 1e-8)))
    phases = result.phases if result.phases is not None else np.ones(len(q), dtype=int)
    start = np.flatnonzero(phases == 1)
    tracking_time = float(times[start[0]]) if len(start) else None
    diagnostics = []
    for index in indices:
        steps = np.diff(q[:, index])
        directions = np.sign(steps[np.abs(steps) > 1e-4])
        velocity = np.divide(steps, np.diff(times), out=np.zeros_like(steps), where=np.diff(times) > 1e-12) if len(steps) else np.array([])
        diagnostics.append({"index": int(index), "name": result.request["joint_names"][index],
                            "range_deg": float(np.ptp(q[:, index])), "travel_deg": float(np.abs(steps).sum()),
                            "direction_changes": int(np.count_nonzero(directions[1:] != directions[:-1])),
                            "max_interval_velocity_deg_s": float(np.abs(velocity).max()) if len(velocity) else 0.,
                            "max_velocity_jump_deg_s": float(np.abs(np.diff(velocity)).max()) if len(velocity) > 1 else 0.})
    return {"times": times, "angles_deg": q, "original_angles_deg": original, "indices": indices, "phases": phases,
            "tracking_time_s": tracking_time, "duration_s": duration_s, "diagnostics": diagnostics}


def joint_plots_html(result, duration_s=10., common_states=None, threshold_deg=.01, group="全部", relative=False):
    if result is None:
        return "<p>规划完成后，显示实际发生运动的关节随回放时间变化的曲线。</p>"
    data = joint_data(result, duration_s, common_states, threshold_deg)
    cards = []
    for info in data["diagnostics"]:
        name, index = info["name"], info["index"]
        if group != "全部" and joint_group(name) != group:
            continue
        y = data["angles_deg"][:, index].copy()
        recorded_y = data["original_angles_deg"][:, index].copy() if data["original_angles_deg"] is not None else None
        if relative:
            y -= y[0]
            if recorded_y is not None:
                recorded_y -= recorded_y[0]
        times = data["times"]
        # Shorter comparison results hold their endpoint on the same viewer clock.
        if times[-1] < duration_s:
            times, y = np.r_[times, duration_s], np.r_[y, y[-1]]
            if recorded_y is not None:
                recorded_y = np.r_[recorded_y, recorded_y[-1]]
        low, high = float(y.min()), float(y.max())
        if recorded_y is not None:
            low, high = min(low, float(recorded_y.min())), max(high, float(recorded_y.max()))
        padding = max((high - low) * .12, .005)
        low, high = low - padding, high + padding
        xpixel = 62 + times / duration_s * 278
        ypixel = 103 - (y - low) / (high - low) * 76
        selected = np.unique(np.r_[np.linspace(0, len(y) - 1, min(1500, len(y))).astype(int), np.argmin(y), np.argmax(y)])
        path = " ".join(f"{xpixel[j]:.2f},{ypixel[j]:.2f}" for j in selected)
        recorded_line = ""
        if recorded_y is not None:
            ref_pixel = 103 - (recorded_y - low) / (high - low) * 76
            ref_path = " ".join(f"{xpixel[j]:.2f},{ref_pixel[j]:.2f}" for j in selected)
            recorded_line = f'<polyline points="{ref_path}" fill="none" stroke="#a78bfa" stroke-width="1.3" stroke-dasharray="4 3"/>'
        boundary = data["tracking_time_s"]
        split = 62 + (duration_s if boundary is None else boundary) / duration_s * 278
        boundary_line = (f'<path d="M{split:.2f} 25V104" stroke="#a78bfa" stroke-dasharray="3 3"/>'
                         if boundary is not None and 0 < boundary < duration_s else "")
        label = html.escape(joint_label(name))
        cards.append(f'<section class="joint-card"><div class="joint-name">{label}</div>'
                     f'<div class="joint-code">{html.escape(name)}</div>'
                     f'<svg viewBox="0 0 360 135" role="img" aria-label="{label}随回放时间的角度曲线">'
                     f'<rect x="62" y="25" width="{max(0., split - 62):.2f}" height="78" fill="#b166f5" opacity=".09"/>'
                     f'<path d="M62 25V103H340M62 65H340" fill="none" stroke="#64748b" stroke-width=".6"/>'
                     f'{boundary_line}{recorded_line}<polyline points="{path}" fill="none" stroke="#31c09b" stroke-width="1.7"/>'
                     f'<g fill="currentColor" font-size="14"><text x="3" y="30">{high:.2f}°</text>'
                     f'<text x="3" y="105">{low:.2f}°</text><text x="61" y="119">0</text>'
                     f'<text x="185" y="119">{duration_s / 2:g}</text><text x="320" y="119">{duration_s:g}</text>'
                     f'<text x="154" y="133">回放时间（秒）</text></g></svg>'
                     f'<div class="joint-stats">运动范围 {info["range_deg"]:.3f}° · 累计转角 {info["travel_deg"]:.3f}°<br>'
                     f'方向变化 {info["direction_changes"]} 次 · 最大区间速度变化 {info["max_velocity_jump_deg_s"]:.2f}°/秒</div></section>')
    if not cards:
        return "<p>当前范围内没有超过运动判定阈值的关节。</p>"
    return ('<style>.joint-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}'
            '.joint-card{padding:8px;background:rgba(127,127,127,.06);border-radius:6px;min-width:0}'
            '.joint-name{font-weight:600}.joint-code,.joint-stats{font-size:11px;opacity:.8;overflow-wrap:anywhere}'
            '.joint-card svg{display:block;width:100%}</style>'
            f'<p>共 {len(data["indices"])} 个运动关节；阈值 {threshold_deg:g}°。紫色区域为接近起点，虚线为开始跟踪。</p>'
            + ('<p>绿色：当前结果；紫色虚线：原始关节记录，按同一源时间对齐。失败后保持最后有效姿态。</p>' if data["original_angles_deg"] is not None else '') +
            '<p>横轴为回放时间；方向变化也可能来自正常转弯，不能单凭次数判定抖动。</p>'
            '<div class="joint-grid">' + "".join(cards) + '</div>')


def write_joint_report(result, directory, name, duration_s=10., common_states=None, threshold_deg=.01):
    directory = Path(directory)
    data = joint_data(result, duration_s, common_states, threshold_deg)
    with (directory / f"{name}_joints.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["playback_time_s", "phase"] + [result.request["joint_names"][i] + "_deg" for i in data["indices"]])
        for k, t in enumerate(data["times"]):
            writer.writerow([t, "approach" if data["phases"][k] == 0 else "tracking"] + data["angles_deg"][k, data["indices"]].tolist())
        if data["times"][-1] < duration_s:
            writer.writerow([duration_s, "approach" if data["phases"][-1] == 0 else "tracking"]
                            + data["angles_deg"][-1, data["indices"]].tolist())
    with (directory / f"{name}_joints.html").open("x") as stream:
        stream.write('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                     '<title>运动关节时间曲线</title><body style="font-family:system-ui,sans-serif;margin:24px">'
                     '<h1>运动关节随时间变化</h1><p>回放时间不代表真实控制器时间；尚未进行动力学时间参数化。</p>'
                     + ('<p><strong>仅仿真：碰撞检查已跳过。关节限位与 TCP 误差仍检查。</strong></p>'
                        if result.request["options"].get("ignore_collisions", False) else '')
                     + joint_plots_html(result, duration_s, common_states, threshold_deg) + '</body></html>')
    with (directory / f"{name}_motion.json").open("x") as stream:
        json.dump({"clock": "viewer playback, not controller time", "duration_s": duration_s,
                   "collision_mode": result.metrics.get("collision_mode", "sphere-only"),
                   "collision_check_status": result.metrics.get("collision_check_status", "performed"),
                   "tracking_start_time_s": data["tracking_time_s"], "movement_threshold_deg": threshold_deg,
                   "joints": data["diagnostics"]}, stream, indent=2, allow_nan=False)
