"""Viser comparison controls; native planning runs in a cancellable subprocess."""

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import yourdfpy
from data import ROOT, URDF_PATH
from timeline import PlaybackClock
from viewer import TCP_COLORS, TCP_NAMES, restore_colors, tcp_segments
from viser.extras import ViserUrdf
from viser.transforms import SO3

from replanning.model import make_case, NativeModel
from replanning.reports import estimate_combination, load_curve, write_json
from replanning.collision_rules import STATUS_LABELS


class ComparisonPanel:
    def __init__(self, app, trajectory_dir, mesh_python=None):
        self.app, self.server, self.catalog = app, app.server, app.catalog
        self.trajectory_dir, self.mesh_python = str(Path(trajectory_dir).resolve()), mesh_python
        self.job, self.retired, self.directory, self.reference = None, [], None, None
        self.reports, self.history, self.models, self.curves = [], [], [], []
        self.clock = PlaybackClock()
        self.last_poll = 0.
        self.normal_roots = [self.server.scene.add_frame(n, show_axes=False) for n in ("/robot", "/tcp", "/paths")]
        self.root = self.server.scene.add_frame("/comparison", show_axes=False, visible=False)
        gui = self.server.gui
        profile = json.loads((ROOT / "robot_description/psi_r1/waist_sphere_refinement.json").read_text())
        local_count = sum(len(link["replacement_spheres"]) for link in profile["links"].values())
        with app.ui.tabs.add_tab("重规划对比"):
            gui.add_markdown("只比较起终约束下的上身运动时间潜力；中间搬运、推箱效果需另行验证。底盘固定。")
            gui.add_markdown("**快速规划：仅用球模型，跳过精细复核。** 完整复核另用原始 visual OBJ，旧立方体不参与验收。")
            gui.add_markdown(f"**碰撞模型：{profile['sphere_count']} 球，18 个活动关节。** 保留 {profile['unchanged_original_spheres']} 个原始球，另有 {local_count} 个局部拟合球；没有新增 SRDF 忽略对。可到碰撞诊断页切换原始 35 球对照；未通过的起点不会进入规划。")
            names = tuple(self.catalog.trajectories)
            self.source = gui.add_dropdown("重规划轨迹", options=names, initial_value="shoe_home.yaml" if "shoe_home.yaml" in names else names[0])
            self.mode = gui.add_dropdown("终点约束", options=("两种模式", "Pose 固定", "Pose＋关节角固定"))
            self.planner = gui.add_dropdown("规划器", options=("RRT-Connect＋AORRTC", "RRT-Connect", "AORRTC"))
            self.repeats = gui.add_number("可复现试验次数", initial_value=3, min=1, max=20, step=1)
            self.budget = gui.add_number("规划预算", initial_value=5000, min=1, max=100000, step=1)
            self.objective = gui.add_dropdown("结果优先级", options=("短路径优先", "时间优先"))
            self.goal_weight = gui.add_number("终点姿态保持权重", initial_value=.5, min=0., max=10., step=.1)
            self.limit_goal = gui.add_checkbox("限制终点单关节偏差", initial_value=True)
            self.max_goal = gui.add_number("终点偏差上限 (°)", initial_value=60., min=1., max=360., step=5.)
            gui.add_markdown("短路径代价＝加权关节路径长度＋姿态保持权重×终点偏差。腰部转角按双臂的 2 倍计入距离。偏差相对原始末帧，限制在 IK 投影后再次检查；无解不自动放宽。")
            self.use_context = gui.add_button("采用当前业务片段首帧", hint="当前回放片段须与所选轨迹相同")
            self.default_context = gui.add_button("恢复文件默认起始补齐")
            with gui.add_folder("完整起始状态与活动关节", expand_by_default=False):
                self.initial = gui.add_markdown("")
            self.run_fast = gui.add_button("仅球模型快速规划（所选轨迹）", color="blue",
                                           hint="按上方终点约束、规划器和预算运行；跳过全部 visual OBJ 精细复核")
            self.run_one = gui.add_button("规划并完整复核（所选轨迹）")
            self.run_all = gui.add_button("批量规划并完整复核（全部轨迹）")
            self.cancel = gui.add_button("取消实验", disabled=True)
            self.status = gui.add_markdown("尚未运行。严格审计失败会报告拒绝原因，不生成提速结论。")
            self.import_path = gui.add_text("已有报告目录", initial_value="")
            self.import_button = gui.add_button("载入已有报告", hint="选择 CLI 或界面之前导出的实验目录")
            self.result = gui.add_dropdown("查看结果", options=("（尚无结果）",), disabled=True)
            self.candidate = gui.add_dropdown("新轨迹", options=("（无有效新轨迹）",), disabled=True)
            self.baseline = gui.add_dropdown("左侧播放基准", options=("原录制时间", "原曲线重新计时"))
            self.visible = gui.add_checkbox("显示并排对比", initial_value=False)
            self.paths = gui.add_checkbox("显示对比 TCP 路径", initial_value=True)
            self.play = gui.add_button("对比播放 / 暂停")
            self.reset = gui.add_button("对比回到起点")
            self.time = gui.add_slider("对比时间 (s)", min=0., max=1., initial_value=0., step=.001)
            self.speed = gui.add_slider("对比播放倍率", min=.1, max=3., step=.1, initial_value=1.)
            self.state = gui.add_markdown("")
            self.details = gui.add_markdown("")
            with gui.add_folder("所选新轨迹的关节运动量", expand_by_default=False):
                self.motion = gui.add_markdown("成功规划后显示累计转角、运动范围和终点偏差。")
            self.estimate = gui.add_button("估算当前组合的录制上身时间")
            self.estimate_info = gui.add_markdown("仅累计完整复核且起始状态、活动关节与模型限值均匹配的固定关节终点结果；快速规划结果不混入该估算。")
        def bind(handle, callback, click=False):
            def event(e):
                if e.client_id is not None:
                    with app.lock:
                        try:
                            callback()
                        except Exception as error:
                            self.status.content = f"**{type(error).__name__}：{error}**"
            (handle.on_click if click else handle.on_update)(event)
        bind(self.source, self.source_changed)
        for h in (self.mode, self.planner, self.repeats, self.budget, self.objective, self.goal_weight, self.max_goal):
            bind(h, self.invalidate)
        bind(self.limit_goal, self.goal_limit_changed)
        bind(self.use_context, self.capture_context, True)
        bind(self.default_context, self.clear_context, True)
        bind(self.run_fast, lambda: self.start(False, "sphere-only"), True)
        bind(self.run_one, lambda: self.start(False), True)
        bind(self.run_all, lambda: self.start(True), True)
        bind(self.cancel, self.stop, True)
        bind(self.import_button, self.import_report, True)
        bind(self.result, self.select_result)
        bind(self.candidate, self.load_playback)
        bind(self.baseline, self.load_playback)
        bind(self.visible, self.show)
        bind(self.paths, lambda: [setattr(h, "visible", self.paths.value) for h in self.curves])
        bind(self.play, lambda: self.clock.pause() if self.clock.playing else self.clock.play(), True)
        bind(self.reset, lambda: self.seek(0.), True)
        bind(self.time, lambda: self.seek(self.time.value))
        bind(self.speed, lambda: self.clock.set_speed(self.speed.value))
        bind(self.estimate, self.estimate_current, True)
        self.preview()

    def invalidate(self):
        if self.job:
            self.stop()

    def goal_limit_changed(self):
        self.max_goal.disabled = not self.limit_goal.value
        self.invalidate()

    def source_changed(self):
        self.invalidate()
        self.reference = None
        self.preview()

    def preview(self):
        try:
            case = make_case(self.catalog, self.source.value, self.reference)
        except ValueError as error:
            self.initial.content = f"当前文件不符合专用实验模型：**{error}**。普通回放仍可用。"
            return
        rows = [f"| `{n}` | {v:+.6f} | {'允许运动' if n in case.active else '锁定'} |"
                for n, v in zip(case.full_names, case.full_start)]
        context = "当前业务片段首帧" if self.reference is not None else "文件首帧；腰部文件用 shoe_home 末帧补齐头臂"
        self.initial.content = f"起始参考：**{context}**；允许 {len(case.active)} 轴。\n\n" + (
            "| 完整独立关节 | 起始角 (rad) | 设置 |\n|---|---|---|\n" + "\n".join(rows))

    def capture_context(self):
        self.invalidate()
        frame = self.app.timeline.sample(self.app.clock.position)
        clip = self.app.timeline.clips[frame.segment]
        if self.app.ui.mode.value != "顺序组合" or clip.name != self.source.value:
            raise ValueError("请先载入业务组合，并将主播放时间移至所选同名片段")
        self.reference = self.app.timeline.configurations[frame.segment][0].copy()
        self.preview()

    def clear_context(self):
        self.invalidate()
        self.reference = None
        self.preview()

    def stop(self):
        if self.job:
            self.job["process"].terminate()
            self.job["terminated_at"] = time.monotonic()
            self.retired.append(self.job)
            self.job = None
        self.cancel.disabled = True
        self.status.content = "已取消；旧请求的结果不会覆盖新的请求。已完成报告保存在各自实验目录。"

    def start(self, batch, collision_mode="full"):
        self.stop()
        parent = ROOT / "experiments/debug/replanning"
        parent.mkdir(parents=True, exist_ok=True)
        directory = parent / (time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8])
        command = [sys.executable, "-u", str(Path(__file__).resolve().parents[1] / "run.py"), "--benchmark",
                   "--trajectory-dir", self.trajectory_dir, "--output", str(directory), "--collision-mode", collision_mode, "--goal-mode",
                   {"两种模式": "both", "Pose 固定": "pose", "Pose＋关节角固定": "fixed"}[self.mode.value],
                   "--repeats", str(int(self.repeats.value)), "--budget", str(int(self.budget.value)), "--planners"]
        command += {"RRT-Connect＋AORRTC": ["rrtc", "aorrtc"], "RRT-Connect": ["rrtc"], "AORRTC": ["aorrtc"]}[self.planner.value]
        command += ["--objective", "short" if self.objective.value == "短路径优先" else "time",
                    "--goal-weight", str(self.goal_weight.value), "--max-goal-deviation-deg",
                    str(self.max_goal.value if self.limit_goal.value else 0.)]
        if not batch:
            command += ["--trajectory", self.source.value]
            if self.reference is not None:
                reference = parent / (directory.name + "_reference.json")
                write_json(reference, {"full_start": self.reference.tolist()})
                command += ["--reference", str(reference)]
        if self.mesh_python:
            command += ["--mesh-python", self.mesh_python]
        log = (parent / (directory.name + ".log")).open("w")
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        self.job = {"process": process, "directory": directory, "log": log, "collision_mode": collision_mode}
        self.cancel.disabled = False
        self.status.content = ("**仅球模型快速规划：跳过精细复核。**" if collision_mode == "sphere-only" else "**规划并完整复核。**") + " 正在后台运行，可以继续使用回放界面。"

    def tick(self):
        now = time.monotonic()
        for job in self.retired[:]:
            if job["process"].poll() is None and now - job["terminated_at"] > 3:
                job["process"].kill()
            if job["process"].poll() is not None:
                job["log"].close()
                self.retired.remove(job)
        if self.job and now - self.last_poll >= .4:
            self.last_poll = now
            job = self.job
            progress = job["directory"] / "progress.json"
            if progress.is_file():
                info = json.loads(progress.read_text())
                scope = "仅球模型 · 未进行精细复核" if job['collision_mode'] == 'sphere-only' else '完整复核'
                self.status.content = f"**{scope} · {info['completed']}/{info['total']}** · {info['message']}"
            if job["process"].poll() is not None:
                job["log"].close()
                self.job = None
                self.cancel.disabled = True
                path = job["directory"] / "report.json"
                if path.is_file():
                    try:
                        self.accept_report(job["directory"])
                    except Exception as error:
                        self.status.content = f"报告已保存，但载入失败：**{error}**；目录 `{job['directory']}`"
                else:
                    self.status.content = f"实验进程退出，查看日志：`{job['log'].name}`"
        self.clock.tick()
        if self.models and self.visible.value and hasattr(self, "playback_case"):
            self.render()

    def accept_report(self, directory):
        directory = Path(directory).resolve()
        data = json.loads((directory / "report.json").read_text())
        self.directory, self.reports = directory, data["results"]
        self.history.extend(self.reports)
        self.status.content = f"实验状态：**{data['status']}** · 报告目录：`{self.directory}`" + (
            f"\n\n{data['reason']}" if "reason" in data else "")
        if data.get("collision_mode") == "sphere-only":
            self.status.content += "\n\n**仅球模型验证，未进行 visual OBJ 精细复核。**"
        self.report_matches_current = data.get('model_hash') == NativeModel().hash
        if not self.report_matches_current:
            self.status.content += '\n\n**历史配置报告：当前模型或路径代价已变化，请重新运行后再比较。**'
        self.import_path.value = str(directory)
        self.result.options = tuple(r["file"] for r in self.reports) or ("（尚无结果）",)
        self.result.disabled = not self.reports
        self.select_result()

    def import_report(self):
        self.stop()
        path = Path(self.import_path.value).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        self.accept_report(path)

    def selected(self):
        return next((r for r in self.reports if r["file"] == self.result.value), None)

    def select_result(self):
        report = self.selected()
        if not report:
            return
        artifacts = report.get("artifacts", {})
        self.candidate.options = tuple(artifacts) or ("（无有效新轨迹）",)
        self.candidate.disabled = not artifacts
        audit = report.get("original_audit", {})
        retimed = report.get("original_retimed", {})
        sphere_only = report.get("collision_mode") == "sphere-only"
        mesh_pairs = audit.get("mesh_pairs") or []
        lines = [f"**{report['file']} · {report['status']}**", report.get("reason", ""),
                 "**仅球模型验证；visual OBJ 精细复核：未执行。**" if sphere_only else "**球模型＋visual OBJ 完整复核。**",
                 f"原录制：{report.get('recorded_duration_s', 0):.3f} s；原曲线重新计时：{retimed.get('duration_s', 0):.3f} s。",
                 f"{'球模型下有效空间基准' if sphere_only else '有效空间基准'}：**{retimed.get('valid_baseline', False)}**；原录制动态有效：{audit.get('dynamic_valid', False)}。",
                 f"区间越界关节：{', '.join(audit.get('position_violations', [])) or '无'}。",
                 ("mesh 碰撞对：未检查；" if sphere_only else f"mesh 碰撞对 {len(mesh_pairs)}；") + f"球模型拒绝 {audit.get('sphere_rejected_samples', 0)} 个检查点。",
                 "球检查覆盖全部曲线区间，间隔 ≤5 ms 且关节行程 ≤0.01 rad，并检查原生球模型运动边；限位与动态约束仍生效。" if sphere_only else
                 "碰撞复核包含全部曲线区间，间隔 ≤5 ms 且关节行程 ≤0.01 rad；mesh 为离散复核，并非精确连续碰撞证书。"]
        objective = report.get("objective")
        if objective:
            cap = objective['max_goal_deviation_rad']
            lines.append(f"**结果优先级：{'短路径优先' if objective['priority'] == 'short' else '时间优先'}**；姿态保持权重 {objective['goal_weight']:g}；终点单关节偏差上限：" + (
                f"{np.rad2deg(cap):g}°。" if cap is not None else "关闭。"))
        original_motion = report.get("original_motion")
        if original_motion:
            lines.append(f"原曲线关节路径长度：{original_motion['joint_path_length_rad']:.3f} rad；加权长度：{original_motion['weighted_path_length_rad']:.3f}；最大单关节运动范围：{np.rad2deg(original_motion['max_joint_range_rad']):.1f}°。")
        if not getattr(self, 'report_matches_current', True):
            lines.insert(1, '**历史模型或代价配置结果；请按当前配置重新计算。**')
        if not retimed.get("valid_baseline", False):
            lines.append("**原曲线空间无效；重新计时值仅作诊断，不提供有效基准加速比。**")
        if not sphere_only:
            lines.append("mesh 重叠按本次活动关节、锁定值及规则出处分类；未确认的参考包络接触仍阻断验收，不能直接当作真实机械干涉。到“碰撞诊断”页可突出显示两个 link、跳到首次重叠并调节腰部。")
        context = audit.get("mesh_policy_context") or {}
        if context:
            lines.append(f"本次 mesh 规则上下文：{len(context['active_joints'])} 个活动关节；沿已有装配路径派生排除 {len(context['derived_exclusions'])} 对；没有新增全局 SRDF 忽略对。")
        start = report.get("start_status", {})
        if start:
            mesh_state = "mesh：未检查" if sphere_only else f"待审查的 mesh 接触 {len(start['mesh_pairs'] or [])} 对"
            lines.append(f"**首帧检查：** 位置越界 {len(start['position_violations'])} 项；原生球模型 {'通过' if start['sphere_valid'] else '拒绝'}；{mesh_state}。")
            for hit in audit.get("sphere_endpoints", {}).get("start", []):
                lines.append(f"首帧球重叠 `{' / '.join(hit['pair'])}`：**{hit['overlap_m'] * 1000:.3f} mm**（球包络重叠量）。")
        goal = report.get("goal_status", {})
        if goal:
            lines.append(f"**原始终点检查：** 位置越界 {len(goal['position_violations'])} 项；原生球模型 {'通过' if goal['sphere_valid'] else '拒绝'}。Pose 固定模式可尝试其他终点关节解。")
            for hit in audit.get("sphere_endpoints", {}).get("goal", []):
                lines.append(f"原始终点球重叠 `{' / '.join(hit['pair'])}`：**{hit['overlap_m'] * 1000:.3f} mm**。")
        for e in report.get("experiments", []):
            if all(t["status"] == "start_rejected" for t in e["trials"]):
                lines.append(f"{e['mode']} / {e['planner']}：**起点被拒绝，规划器未执行。**")
            elif all(t["status"] == "goal_rejected" for t in e["trials"]):
                lines.append(f"{e['mode']} / {e['planner']}：**固定关节终点被拒绝，规划器未执行。**")
            elif all(t["status"] == "ik_failed" for t in e["trials"]):
                lines.append(f"{e['mode']} / {e['planner']}：**未找到满足 Pose 与当前碰撞约束的终点解，规划器未执行。**")
            else:
                best = f"{e['best_duration_s']:.3f} s" if e['best_duration_s'] is not None else "无有效结果"
                median = f"{e['median_duration_s']:.3f} s" if e['median_duration_s'] is not None else "无有效结果"
                lines.append(f"{e['mode']} / {e['planner']}：成功率 {e['success_rate']:.0%}；最优 {best}；中位 {median}。")
            search = e.get("goal_search", {})
            if search.get('attempted'):
                lines.append(f"IK 初值 {search['attempted']} 个；有效解 {search['valid_solutions']} 个，保留 {search['retained']} 个；投影后超过偏差上限 {search['deviation_rejected']} 个。" + search.get('reason', ''))
            motion = e.get("best_metrics", {}).get("motion")
            if motion:
                lines.append(f"**导出所选轨迹：{e['selected_duration_s']:.3f} s**；关节路径长度 {motion['joint_path_length_rad']:.3f} rad；加权长度 {motion['weighted_path_length_rad']:.3f}；终点加权偏差 {motion['weighted_goal_deviation_rad']:.3f}；代价 {motion['objective_cost']:.3f}。最优/中位用时统计独立于导出选择。")
            native_time = sum(c.get("planning_time_s", 0.) for t in e["trials"] for c in t["candidates"])
            lines.append(f"IK 计算 {e['ik_time_s']:.3f} s；规划与简化累计 {native_time:.3f} s；本文件全部审计与计算 {report['total_compute_time_s']:.3f} s。")
            for t in e["trials"]:
                for c in t["candidates"]:
                    if c["status"] == "success":
                        lines.append(f"候选用时 {c['duration_s']:.3f} s；TCP 误差 {c['tcp_errors']}；关节终点差 {c['joint_goal_error_rad']:.6g} rad；动态利用率 {c['audit']['dynamic_utilization']}。")
                    else:
                        lines.append(f"试验 {t['trial'] + 1} / 候选 {c['goal_index'] + 1}：**{c['status']}**" + (f" · {c['reason']}" if c.get('reason') else ""))
        for hit in mesh_pairs:
            classification = hit.get("classification", {}).get("status", "历史报告未分类")
            classification = STATUS_LABELS.get(classification, classification)
            lines.append(f"`{' / '.join(hit['pair'])}` · 首次 {hit['first']['time_s']:.4f} s · {hit['sample_count']} 点 · {classification}")
        if audit.get("sphere_pairs"):
            lines.append("**球重叠统计**（精细复核未执行）：" if sphere_only else "**球与 mesh 对照**（同一 link 对、同一检查时刻）：")
            for hit in audit["sphere_pairs"]:
                lines.append(f"`{' / '.join(hit['pair'])}` · 球重叠 {hit['sample_count']} 点" + (
                    "；mesh 未检查。" if sphere_only else f"，其中 mesh 无交叠 {hit['mesh_clear_samples']} 点。"))
        lines.append(f"原曲线动态利用率：{audit.get('dynamic_utilization', {})}；重新计时后：{retimed.get('dynamic_utilization', {})}。")
        self.details.content = "\n\n".join(line for line in lines if line)
        self.load_playback()

    def ensure_models(self):
        if self.models:
            return
        self.frames = []
        self.labels = []
        for i, offset in enumerate((np.array([0., .8, 0.]), np.array([0., -.8, 0.]))):
            prefix = f"/comparison/side{i}"
            self.server.scene.add_frame(prefix, position=offset, show_axes=False)
            urdf = yourdfpy.URDF.load(str(URDF_PATH))
            restore_colors(urdf)
            model = ViserUrdf(self.server, urdf, root_node_name=prefix + "/robot")
            root = self.server.scene.add_frame(prefix + "/robot", show_axes=False)
            self.models.append((model, urdf, root, prefix))
            self.frames.append([self.server.scene.add_frame(prefix + f"/tcp{side}", axes_length=.08, axes_radius=.003) for side in (0, 1)])
            self.labels.append(self.server.scene.add_label(prefix + "/label", text="原轨迹" if i == 0 else "新规划轨迹", position=(0., 0., 1.9)))

    def load_playback(self):
        report = self.selected()
        self.clock.pause()
        if not report or "full_start" not in report:
            self.visible.value = False
            self.show()
            return
        case = make_case(self.catalog, report["file"], report["full_start"])
        if case.context_hash != report["context_hash"] or list(case.full_names) != report["full_joint_names"]:
            self.visible.value = False
            self.show()
            raise ValueError("报告的输入文件或完整起始状态已改变，请重新运行该实验")
        self.playback_case = case
        self.left = self.playback_case.original
        if self.baseline.value == "原曲线重新计时":
            from replanning.curves import TimedCurve
            info = report["original_retimed"]
            self.left = TimedCurve(self.left.poly, info["duration_s"], info["scale"])
        self.right = None
        artifact = report.get("artifacts", {}).get(self.candidate.value)
        motion = next((e.get('best_metrics', {}).get('motion') for e in report.get('experiments', [])
                       if e.get('curve_key') == self.candidate.value), None)
        if motion:
            rows = [f"| `{n}` | {np.rad2deg(v):.2f} | {np.rad2deg(motion['joint_range_rad'][n]):.2f} | {np.rad2deg(motion['goal_delta_rad'][n]):+.2f} |"
                    for n, v in motion['joint_travel_rad'].items()]
            self.motion.content = "| 关节 | 累计转角 (°) | 运动范围 (°) | 终点偏差 (°) |\n|---|---:|---:|---:|\n" + "\n".join(rows)
        else:
            self.motion.content = "当前没有新轨迹运动量指标；历史报告需重新运行。"
        if artifact:
            self.right = load_curve(self.directory / artifact["curve"])
        self.clock.duration = max(self.left.duration, self.right.duration if self.right else 0.)
        self.time.max = max(.001, self.clock.duration)
        self.seek(0.)
        if self.visible.value:
            self.draw()

    def draw(self):
        self.ensure_models()
        for h in self.curves:
            h.remove()
        self.curves.clear()
        for i, curve in enumerate((self.left, self.right)):
            _, urdf, root, prefix = self.models[i]
            root.visible = curve is not None
            scope = "（仅球模型验证）" if self.selected().get("collision_mode") == "sphere-only" else ""
            self.labels[i].text = ("原轨迹" if i == 0 else "新规划轨迹" + scope) if curve is not None else "无有效新轨迹"
            for frame in self.frames[i]:
                frame.visible = curve is not None
            if curve is not None:
                q = self.playback_case.expand(curve.evaluate(np.linspace(0., curve.duration, 240)))
                for side, segments in enumerate(tcp_segments(urdf, q)):
                    self.curves.append(self.server.scene.add_line_segments(prefix + f"/path{side}", points=segments,
                        colors=TCP_COLORS[side], thickness=3., thickness_units="screen", visible=self.paths.value))

    def show(self):
        diagnostics = getattr(self.app, "diagnostics", None)
        if self.visible.value and diagnostics is not None and diagnostics.showing.value:
            diagnostics.showing.value = False
            diagnostics.show()
        if self.visible.value and not hasattr(self, "playback_case"):
            self.visible.value = False
            raise ValueError("请先运行实验并选中一条结果；被拒绝的轨迹也可查看原曲线")
        self.root.visible = self.visible.value
        for root in self.normal_roots:
            root.visible = not (self.visible.value or (diagnostics is not None and diagnostics.showing.value))
        if self.visible.value:
            self.app.clock.pause()
            self.draw()
            self.render()

    def seek(self, t):
        self.clock.pause()
        self.clock.seek(t)
        self.time.value = self.clock.position
        if self.models and hasattr(self, "playback_case"):
            self.render()

    def render(self):
        t = self.clock.position
        self.time.value = t
        with self.server.atomic():
            for i, curve in enumerate((self.left, self.right)):
                if curve is None:
                    continue
                model, urdf, _, _ = self.models[i]
                model.update_cfg(self.playback_case.expand(curve.evaluate(min(t, curve.duration))))
                for frame, name in zip(self.frames[i], TCP_NAMES):
                    pose = urdf.get_transform(name)
                    frame.position, frame.wxyz = pose[:3, 3], SO3.from_matrix(pose[:3, :3]).wxyz
        self.state.content = f"共同真实时间 **{t:.3f} / {self.clock.duration:.3f} s**；左侧 {min(t, self.left.duration):.3f} s；" + (
            f"右侧 {min(t, self.right.duration):.3f} s。先结束的一侧保持终点。" if self.right else "**没有通过模型复核的新轨迹。**")
        if self.selected().get("collision_mode") == "sphere-only":
            self.state.content += " **仅球模型验证，精细复核未执行。**"

    def estimate_current(self):
        if not self.history:
            raise ValueError("请先运行至少一条比较")
        from replanning.limits import load_limits
        model = NativeModel()
        estimate = estimate_combination(self.catalog, self.app.timeline, self.history, model.hash, load_limits().source_hash)
        self.estimate_info.content = f"**{estimate['label']}**：录制 {estimate['recorded_s']:.3f} s → {estimate['estimated_s']:.3f} s；" + (
            f"替换 {sum(r['replaced'] for r in estimate['segments'])}/{len(estimate['segments'])} 段；最大接缝 {estimate['seam_jump_max_rad']:.6f} rad。\n\n{estimate['scope']}")
        if self.directory:
            write_json(self.directory / "combination_estimate.json", estimate)

    def close(self):
        self.stop()
        for job in self.retired:
            job["process"].kill()
            job["process"].wait()
            job["log"].close()
