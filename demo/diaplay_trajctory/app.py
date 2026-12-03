"""Thread-safe event coordination; all timeline edits pause and rewind playback."""

import threading
import time

import numpy as np
import viser

from timeline import PlaybackClock, Timeline
from presets import load_presets
from ui import ControlPanel
from viewer import RobotViewer
from data import DEMO_TITLE


class TrajectoryApp:
    def __init__(self, catalog, port=8081, trajectory_dir=None, mesh_python=None):
        self.catalog = catalog
        self.server = viser.ViserServer(host="127.0.0.1", port=port, label=DEMO_TITLE)
        self.lock = threading.RLock()
        self.playlist = []
        self.presets = load_presets()
        self.active_preset = None
        self.playlist_baseline = catalog.baseline.copy()
        self.playlist_initial_pose = catalog.baseline_label
        self.timeline = Timeline([], catalog.spec.names, catalog.baseline)
        self.clock = PlaybackClock()
        self.exact_frame = None
        self.last_inspection = 0.0
        self.viewer = RobotViewer(self.server, catalog.spec)
        self.ui = ControlPanel(self.server, catalog, self.presets)
        self._bind()
        self.rebuild()
        self.update_preset_info()
        from data import DEFAULT_TRAJECTORY_DIR
        from replanning.panel import ComparisonPanel
        self.comparison = ComparisonPanel(self, trajectory_dir or DEFAULT_TRAJECTORY_DIR, mesh_python)
        from replanning.diagnostic_panel import DiagnosticPanel
        self.diagnostics = DiagnosticPanel(self, mesh_python)

    def _bind(self):
        # Viser invokes callbacks on programmatic value assignments too. Only
        # browser-originated updates should seek, edit, or reset the clock.
        def bind(handle, callback, click=False):
            def event(e):
                if e.client_id is None:
                    return
                with self.lock:
                    callback()
            (handle.on_click if click else handle.on_update)(event)

        u = self.ui
        bind(u.preset_category, self.select_preset_category)
        bind(u.preset, self.update_preset_info)
        bind(u.load_preset, lambda: self.load_preset(False), True)
        bind(u.play_preset, lambda: self.load_preset(True), True)
        bind(u.preset_pause, self.toggle_play, True)
        bind(u.mode, self.rebuild)
        bind(u.clip, self.select_clip)
        bind(u.add, self.add_clip, True)
        bind(u.items, self.update_queue_buttons)
        bind(u.up, lambda: self.edit_queue(-1), True)
        bind(u.down, lambda: self.edit_queue(1), True)
        bind(u.remove, lambda: self.edit_queue(0), True)
        bind(u.clear, self.clear_queue, True)
        bind(u.play, self.toggle_play, True)
        bind(u.reset, self.reset, True)
        bind(u.previous, lambda: self.step(-1), True)
        bind(u.next, lambda: self.step(1), True)
        bind(u.time, self.scrub)
        bind(u.speed, lambda: self.clock.set_speed(u.speed.value))
        bind(u.loop, lambda: setattr(self.clock, "loop", u.loop.value))
        bind(u.interpolation, lambda: self.render(force=True))
        bind(u.paths, lambda: self.viewer.show_curves(u.paths.value))
        bind(u.units, lambda: self.render(force=True))
        bind(u.seam, self.update_seam_details)

    def selected_preset(self):
        return next(p for p in self.presets if p.title == self.ui.preset.value)

    def select_preset_category(self):
        self.ui.preset.options = tuple(p.title for p in self.presets if p.category == self.ui.preset_category.value)
        self.update_preset_info()

    def update_preset_info(self):
        preset = self.selected_preset()
        missing = preset.missing_files(self.catalog)
        self.ui.load_preset.disabled = self.ui.play_preset.disabled = bool(missing)
        header = f"### 待选：{preset.title}\n{preset.description}\n\n起始状态：{preset.initial_pose}\n\n"
        if missing:
            self.ui.preset_info.content = header + "**当前轨迹目录缺少文件，无法载入：**\n\n" + "、".join(missing)
            return
        timeline = preset.timeline(self.catalog)
        gaps = [float(np.max(np.abs(d))) for d in timeline.seams]
        max_gap = max(gaps, default=0.0)
        gap_summary = ("录制关节端点连续（最大差 ≤ 1e-5 rad）。" if max_gap <= 1e-5 else
                       f"**存在关节接缝：最大 {max_gap:.6f} rad**；保留跳变，未补线上关节衔接。")
        lines = []
        for i, (step, clip) in enumerate(zip(preset.steps, timeline.clips)):
            lines.append(f"{i + 1}. **{step.label}** · `{step.file}` · "
                         f"{timeline.starts[i]:.3f}–{timeline.starts[i] + clip.duration:.3f} s\n\n"
                         f"   未回放的线上环节：{step.omitted}")
        self.ui.preset_info.content = (header + f"共 **{len(preset.steps)}** 段，录制片段总时长 "
            f"**{timeline.duration:.3f} s**。\n\n{gap_summary}\n\n" + "\n\n".join(lines))

    def load_preset(self, play):
        preset = self.selected_preset()
        if preset.missing_files(self.catalog):
            self.update_preset_info()
            return
        self.clock.pause()
        self.active_preset = preset
        self.playlist_baseline = preset.baseline(self.catalog)
        self.playlist_initial_pose = preset.initial_pose
        self.playlist = [step.file for step in preset.steps]
        self.ui.mode.value = "顺序组合"
        self.refresh_queue()
        self.ui.preset_status.content = f"正在载入：**{preset.title}** · 正在绘制 TCP 路径。"
        self.rebuild()
        if play:
            self.exact_frame = None
            self.clock.play()
            self.render(force=True)

    def selected_queue_index(self):
        options = list(self.ui.items.options)
        return options.index(self.ui.items.value) if self.playlist and self.ui.items.value in options else 0

    def update_queue_buttons(self):
        count = len(self.playlist)
        index = self.selected_queue_index()
        self.ui.items.disabled = count == 0
        self.ui.up.disabled = index == 0
        self.ui.down.disabled = index >= count - 1
        self.ui.remove.disabled = self.ui.clear.disabled = count == 0

    def refresh_queue(self, index=0):
        self.ui.items.options = tuple(f"{i + 1:02d} · {name}" for i, name in enumerate(self.playlist)) or ("（空）",)
        self.ui.items.value = self.ui.items.options[min(index, len(self.ui.items.options) - 1)]
        self.update_queue_buttons()
        starts = 0.0
        lines = []
        for i, name in enumerate(self.playlist):
            duration = self.catalog.trajectories[name].duration
            lines.append(f"{i + 1}. `{name}` · {starts:.3f}–{starts + duration:.3f} s")
            starts += duration
        self.ui.playlist_info.content = ("\n".join(lines) + f"\n\n**组合录制时长：{starts:.3f} s**"
                                         f"\n\n起始补齐姿态：{self.playlist_initial_pose}"
                                         if lines else "组合列表为空。")

    def add_clip(self):
        self.active_preset = None
        self.playlist.append(self.ui.clip.value)
        self.ui.mode.value = "顺序组合"
        self.refresh_queue(len(self.playlist) - 1)
        self.rebuild()

    def edit_queue(self, direction):
        if not self.playlist:
            return
        self.active_preset = None
        index = self.selected_queue_index()
        if direction == 0:
            self.playlist.pop(index)
            index = min(index, max(0, len(self.playlist) - 1))
        elif 0 <= index + direction < len(self.playlist):
            other = index + direction
            self.playlist[index], self.playlist[other] = self.playlist[other], self.playlist[index]
            index = other
        self.refresh_queue(index)
        self.rebuild()

    def clear_queue(self):
        self.active_preset = None
        self.playlist_baseline = self.catalog.baseline.copy()
        self.playlist_initial_pose = self.catalog.baseline_label
        self.playlist.clear()
        self.refresh_queue()
        self.rebuild()

    def select_clip(self):
        self.update_clip_info()
        if self.ui.mode.value == "单条轨迹":
            self.rebuild()

    def rebuild(self):
        self.clock.pause()
        self.ui.queue_folder.visible = self.ui.mode.value == "顺序组合"
        names = [self.ui.clip.value] if self.ui.mode.value == "单条轨迹" else self.playlist
        baseline = self.catalog.baseline if self.ui.mode.value == "单条轨迹" else self.playlist_baseline
        self.timeline = Timeline([self.catalog.trajectories[n] for n in names], self.catalog.spec.names, baseline)
        self.clock.duration = self.timeline.duration
        self.clock.seek(0)
        self.exact_frame = None
        self.ui.time.value = 0.0
        self.ui.time.max = max(self.timeline.duration, 1e-6)
        self.ui.time.disabled = self.timeline.duration == 0
        self.ui.play.disabled = self.timeline.duration == 0
        self.ui.previous.disabled = self.ui.next.disabled = not names
        self.viewer.draw_timeline(self.timeline, self.ui.paths.value)
        self.update_clip_info()
        self.update_seams()
        self.render(force=True)

    def toggle_play(self):
        if self.clock.playing:
            self.clock.pause()
        else:
            self.exact_frame = None
            self.clock.play()
        self.render(force=True)

    def reset(self):
        self.clock.pause()
        self.clock.seek(0)
        self.exact_frame = None
        self.render(force=True)

    def scrub(self):
        self.clock.pause()
        self.clock.seek(self.ui.time.value)
        self.exact_frame = None
        self.render(force=True)

    def step(self, direction):
        if not self.timeline.clips:
            return
        self.clock.pause()
        frame = self.exact_frame or self.timeline.sample(self.clock.position, self.ui.interpolation.value)
        self.exact_frame = self.timeline.step(frame, direction)
        self.clock.seek(self.exact_frame.time)
        self.render(force=True)

    def update_clip_info(self):
        clip = self.catalog.trajectories[self.ui.clip.value]
        intervals = np.diff(clip.times)
        dt = f"{intervals.min():.6f}–{intervals.max():.6f} s" if len(intervals) else "单点姿态"
        fields = sorted(set().union(*(p.keys() for p in clip.source["points"])))
        self.ui.clip_info.content = (
            f"### 待选轨迹：{clip.name}\n"
            f"分组：`{clip.group}` · **{len(clip.times):,}** 点 · **{clip.duration:.3f} s**\n\n"
            f"采样间隔：{dt}；原始起始时间：{clip.source['points'][0]['time_from_start']} s。\n\n"
            f"记录 **{len(clip.names)}** 个关节，实际运动 **{len(clip.moving_names)}** 个。\n\n"
            "| 记录关节 | 整段运动 |\n|---|---|\n" +
            "\n".join(f"| `{n}` | {'是' if n in clip.moving_names else '保持'} |" for n in clip.names) +
            f"\n\n原始字段：{', '.join(fields)}。\n\n" +
            ("**位置限位告警：**\n\n" + "\n\n".join(clip.warnings) if clip.warnings else "位置限位检查通过。"))

    def update_seams(self):
        if not self.timeline.seams:
            self.ui.seam.options = ("（无接缝）",)
            self.ui.seam.disabled = True
            self.ui.seam_overview.content = "### 接缝检查\n当前时间轴没有片段接缝。"
            self.ui.seam_details.content = ""
            return
        rows = []
        for i, delta in enumerate(self.timeline.seams):
            largest = int(np.argmax(np.abs(delta)))
            rows.append(f"| {i + 1} → {i + 2} | {self.timeline.starts[i + 1]:.3f} | "
                        f"{abs(delta[largest]):.6f} | {np.count_nonzero(np.abs(delta) > 0.01)} |")
        self.ui.seam_overview.content = ("### 接缝检查\n原样跳变，不插值连接。超过 **0.01 rad** 标记为跳变。\n\n"
                                        "| 片段 | 时间 (s) | 最大差 (rad) | 跳变关节数 |\n|---|---|---|---|\n" + "\n".join(rows))
        self.ui.seam.options = tuple(f"{i + 1:02d} → {i + 2:02d}" for i in range(len(self.timeline.seams)))
        self.ui.seam.disabled = False
        self.update_seam_details()

    def update_seam_details(self):
        if not self.timeline.seams:
            return
        options = list(self.ui.seam.options)
        index = options.index(self.ui.seam.value) if self.ui.seam.value in options else 0
        delta = self.timeline.seams[index]
        left, right = self.timeline.clips[index:index + 2]
        used = set(left.names) | set(right.names)
        self.ui.seam_details.content = (f"`{left.name}` → `{right.name}`\n\n"
            "差值 = 下一段首帧 − 上一段末帧；未记录关节按继承值比较。\n\n"
            "| 关节 | 差值 (rad) | 标记 |\n|---|---|---|\n" +
            "\n".join(f"| `{n}` | {value:+.6f} | {'**跳变**' if abs(value) > 0.01 else '—'} |"
                      for n, value in zip(self.timeline.names, delta) if n in used))

    def render(self, force=False):
        u = self.ui
        u.preset_pause.disabled = self.timeline.duration == 0
        u.play.label = "暂停" if self.clock.playing else "播放"
        u.time.value = self.clock.position
        if not self.timeline.clips:
            self.viewer.render(self.catalog.baseline)
            u.status.content = "**组合列表为空** · 选择轨迹并添加到组合，或切换到单条轨迹。"
            u.preset_status.content = u.status.content
            u.joints.content = "当前显示基准姿态。"
            return
        frame = self.exact_frame or self.timeline.sample(self.clock.position, u.interpolation.value)
        self.viewer.render(frame.q)
        now = time.monotonic()
        if not force and now - self.last_inspection < 0.1:
            return
        self.last_inspection = now
        clip = self.timeline.clips[frame.segment]
        note = "原始采样点（单步）" if self.exact_frame is not None else ("采样点间插值" if frame.interpolated else "原始采样点/保持")
        u.status.content = (f"**{'播放中' if self.clock.playing else '已暂停'}** · "
            f"{frame.time:.4f} / {self.timeline.duration:.4f} s\n\n"
            f"片段 **{frame.segment + 1}/{len(self.timeline.clips)}**：`{clip.name}`\n\n"
            f"段内 {frame.local_time:.6f} / {clip.duration:.6f} s · "
            f"采样点 **{frame.point + 1}/{len(clip.times)}** · {note}\n\n"
            f"记录 {len(clip.names)} 关节 · 运动 {len(clip.moving_names)} 关节" +
            ("\n\n**位置限位告警：** " + "；".join(clip.warnings) if clip.warnings else ""))
        preset = self.active_preset if self.ui.mode.value == "顺序组合" else None
        if preset is not None:
            step = preset.steps[frame.segment]
            context = (f"**当前组合：{preset.title}**\n\n"
                       f"**当前阶段：{step.label}**\n\n"
                       f"**未回放的线上环节：** {step.omitted}\n\n")
            u.status.content = context + u.status.content
        else:
            context = "**当前回放：单条轨迹 / 自定义组合**\n\n"
        u.preset_status.content = u.status.content if preset is not None else context + u.status.content
        factor = 180 / np.pi if u.units.value == "°" else 1.0
        moving = set(clip.moving_names)
        rows = []
        for name, value in zip(self.timeline.names, frame.q):
            if name.startswith("joint_hand"):
                continue
            kind = "运动" if name in moving else ("记录·保持" if name in clip.names else "继承/基准")
            rows.append(f"| `{name}` | {value * factor:+.5f} | {kind} |")
        u.joints.content = (f"当前片段：`{clip.name}` · {frame.local_time:.4f} s\n\n"
                            f"| 关节 | 角度 ({u.units.value}) | 状态 |\n|---|---|---|\n" + "\n".join(rows) +
                            "\n\n另有 12 个独立手指关节固定为 0，10 个从动关节由 mimic 联动。")

    def run(self):
        try:
            while True:
                started = time.monotonic()
                with self.lock:
                    playing = self.clock.playing
                    self.clock.tick()
                    if playing:
                        self.render(force=not self.clock.playing)
                    self.comparison.tick()
                    self.diagnostics.tick()
                time.sleep(max(0.001, 1 / 30 - (time.monotonic() - started)))
        except KeyboardInterrupt:
            pass
        finally:
            self.diagnostics.close()
            self.comparison.close()
            self.server.stop()
