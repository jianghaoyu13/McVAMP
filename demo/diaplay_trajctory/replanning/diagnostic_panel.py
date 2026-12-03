"""Interactive pair inspection. Manual waist poses never alter planner inputs."""

from concurrent.futures import ThreadPoolExecutor
import json
import threading
from types import SimpleNamespace

import numpy as np

from data import ROOT
from viewer import RobotViewer
from replanning.audit import audit_curve
from replanning.diagnostic_viewer import PairViewer, SPHERE_URDF, sphere_witness
from replanning.limits import ACTIVE_NAMES, load_limits, sha
from replanning.mesh import MeshClient, Cancelled, MESH_URDF_PATH
from replanning.model import NativeModel, make_case
from replanning.collision_rules import STATUS_LABELS
PREFERRED = ("body_link2 ↔ body_link4", "body_link4 ↔ right_arm_link2", "left_arm_link3 ↔ left_arm_link5",
             "right_arm_link3 ↔ right_arm_link5", "body_link4 ↔ head_link1", "head_link1 ↔ head_link2",
             "base_link ↔ body_link1", "left_arm_base_link ↔ left_arm_link1", "left_arm_link5 ↔ left_arm_link7")


def pair_name(pair):
    return " ↔ ".join(sorted(pair))


def contact_index(audit):
    result = {}
    for hit in audit.get("sphere_pairs", []):
        result.setdefault(pair_name(hit["pair"]), {})["sphere"] = float(hit["first_time_s"])
    for hit in audit.get("mesh_pairs") or []:
        result.setdefault(pair_name(hit["pair"]), {})["mesh"] = float(hit["first"]["time_s"])
    return result


class DiagnosticPanel:
    def __init__(self, app, mesh_python=None):
        self.app, self.server, self.catalog, self.mesh_python = app, app.server, app.catalog, mesh_python
        self.viewer = PairViewer(self.server)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pair-inspection")
        self.scan_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pair-scan")
        self.stop_event = threading.Event()
        self.mesh, self.live_future, self.scan_future = None, None, None
        self.pending, self.pose_revision, self.scan_revision = None, 0, 0
        self.scan_cancel, self.progress = threading.Event(), None
        self.overrides, self.contacts, self.reference_pose = {}, {}, None
        path = ROOT / "robot_description/psi_r1/waist18_baseline_audit.json"
        self.samples = {}
        if path.is_file():
            saved = json.loads(path.read_text())
            if (saved.get("source_urdf_sha256") == sha(SPHERE_URDF) and
                    saved.get('mesh_reference_urdf_sha256') == sha(MESH_URDF_PATH) and
                    saved.get("full_joint_names") == list(self.catalog.spec.names)):
                self.samples = {s["label"]: s for s in saved.get("reference_samples", [])}
        gui = self.server.gui
        with app.ui.tabs.add_tab("碰撞诊断"):
            gui.add_markdown("当前规划使用腰部局部调整球模型。可切换原始 35 球对照；**显示切换和手动观察不改变规划输入。** 红色与蓝色分别对应两个选中 link。")
            names = tuple(self.catalog.trajectories)
            self.source = gui.add_dropdown("诊断轨迹", options=names, initial_value="shoe_home.yaml" if "shoe_home.yaml" in names else names[0])
            self.load = gui.add_button("显示所选轨迹进行诊断", color="blue")
            self.report = gui.add_button("读取重规划页选中的报告", hint="复用完整起始状态和首次重叠时间；当前姿态按新规则重新检查")
            self.showing = gui.add_checkbox("显示碰撞诊断场景", initial_value=False)
            self.pair = gui.add_dropdown("查看碰撞对", options=PREFERRED)
            self.focus_button = gui.add_button("定位到选中的两个 link")
            self.full_view = gui.add_button("查看全身视角")
            self.visual = gui.add_checkbox("显示选中 link 外观", initial_value=True)
            self.sphere_model = gui.add_dropdown("显示的球模型", options=("当前规划球（局部调整）", "原始 35 球（对照）"))
            self.spheres = gui.add_checkbox("显示碰撞球", initial_value=True)
            self.collision_mesh = gui.add_checkbox("显示 visual OBJ 碰撞参考", initial_value=True)
            self.context = gui.add_checkbox("显示半透明全身参考", initial_value=False)
            gui.add_markdown("碰撞参考已切换为原始 visual OBJ。紫线：球表面间隙；绿线：visual 网格表面间隙；橙线/黄点：三角面相交位置。")
            self.time = gui.add_slider("诊断时间 (s)", min=0., max=1., initial_value=0., step=.000001)
            self.jump_kind = gui.add_dropdown("首次重叠类型", options=("任一检查", "仅球", "仅参考 mesh"))
            self.first = gui.add_button("跳到首次重叠", disabled=True)
            self.scan = gui.add_button("扫描所选轨迹的所有碰撞对")
            self.cancel = gui.add_button("取消诊断扫描", disabled=True)
            self.scan_status = gui.add_markdown("无报告时可直接扫描；扫描与手动腰部姿态相互独立。")
            with gui.add_folder("手动调节腰部（仅用于观察）", expand_by_default=True):
                gui.add_markdown("调整后会检查当前手动姿态，不会改变轨迹或重规划起点。修改时间会恢复该时间的录制姿态。")
                self.waist = {}
                limits = load_limits().select(ACTIVE_NAMES[:4])
                for i, n in enumerate(ACTIVE_NAMES[:4]):
                    self.waist[n] = gui.add_slider(n, min=float(limits.lower[i]), max=float(limits.upper[i]), step=.00001,
                                                   initial_value=float(np.clip(0., limits.lower[i], limits.upper[i])))
                self.reset_waist = gui.add_button("恢复该时间的录制腰部角度")
            with gui.add_folder("腰部参考 mesh 重叠样本", expand_by_default=False):
                gui.add_markdown("原审计中的重叠姿态可逐个查看。它们是参考几何诊断样本，不是通过碰撞验证的规划输入。")
                self.reference_choice = gui.add_dropdown("参考姿态", options=tuple(self.samples) or ("（当前 visual 参考无已保存的此对重叠样本）",), disabled=not self.samples)
                self.reference_load = gui.add_button("显示此参考姿态", disabled=not self.samples)
            self.summary = gui.add_markdown("")
            with gui.add_folder("本次扫描及规则适配", expand_by_default=False):
                self.scan_details = gui.add_markdown("")
        def bind(handle, callback, click=False):
            def event(e):
                if e.client_id is None:
                    return
                with app.lock:
                    try:
                        callback()
                    except Exception as error:
                        self.summary.content = f"**诊断失败：{error}**"
            (handle.on_click if click else handle.on_update)(event)
        bind(self.source, self.load_clip)
        bind(self.load, lambda: self.load_clip(show=True), True)
        bind(self.report, self.from_report, True)
        bind(self.showing, self.show)
        bind(self.pair, lambda: self.refresh(focus=True))
        bind(self.sphere_model, self.change_sphere_model)
        for h in (self.visual, self.spheres, self.collision_mesh, self.context):
            bind(h, self.refresh)
        bind(self.focus_button, self.focus, True)
        bind(self.full_view, lambda: [RobotViewer.on_connect(c) for c in self.server.get_clients().values()], True)
        bind(self.time, self.seek)
        bind(self.jump_kind, self.update_first)
        bind(self.first, self.jump_first, True)
        bind(self.scan, self.start_scan, True)
        bind(self.cancel, self.cancel_scan, True)
        for name, handle in self.waist.items():
            bind(handle, lambda n=name: self.change_waist(n))
        bind(self.reset_waist, self.seek, True)
        bind(self.reference_load, self.load_reference, True)
        self.load_clip()

    def cancel_scan(self):
        self.scan_cancel.set()
        self.scan_revision += 1
        self.scan_future = None
        self.cancel.disabled = True
        self.scan_status.content = "已取消；旧扫描结果不会替换当前诊断。"

    def load_clip(self, show=False, reference=None):
        self.cancel_scan()
        self.reference_pose = None
        try:
            self.case = make_case(self.catalog, self.source.value, reference)
        except ValueError as error:
            self.summary.content = str(error)
            self.showing.value = False
            self.show()
            return
        self.curve, self.label = self.case.original, self.source.value
        self.contacts, self.overrides = {}, {}
        self.time.disabled, self.scan.disabled = False, False
        self.time.max, self.time.value = max(.001, self.curve.duration), 0.
        self.pair.options = PREFERRED
        self.scan_status.content = "尚未扫描本条轨迹；可读取对比报告或点击扫描。"
        self.seek()
        if show:
            self.showing.value = True
            self.show()

    def pose(self):
        if self.reference_pose is not None:
            full = self.reference_pose.copy()
        else:
            full = self.case.expand(self.curve.evaluate(self.time.value))
        for n, v in self.overrides.items():
            full[self.case.full_names.index(n)] = v
        return full

    def seek(self):
        self.overrides.clear()
        full = self.pose()
        for n, h in self.waist.items():
            value = float(full[self.case.full_names.index(n)])
            limit = load_limits().select((n,))
            h.min, h.max = min(float(limit.lower[0]), value), max(float(limit.upper[0]), value)
            h.value, h.disabled = value, n not in self.case.active
        self.refresh()

    def change_waist(self, name):
        if name not in self.case.active:
            raise ValueError("当前文件不允许运动该关节")
        self.overrides[name] = float(self.waist[name].value)
        self.refresh()

    def change_sphere_model(self):
        self.viewer.use_original(self.sphere_model.value == "原始 35 球（对照）")
        self.refresh()

    def show(self):
        if self.showing.value:
            if self.app.comparison.visible.value:
                self.app.comparison.visible.value = False
                self.app.comparison.show()
            self.app.clock.pause()
        self.viewer.root.visible = self.showing.value
        for root in self.app.comparison.normal_roots:
            root.visible = not (self.showing.value or self.app.comparison.visible.value)
        if self.showing.value:
            self.refresh(focus=True)

    def refresh(self, focus=False):
        if not hasattr(self, "case"):
            return
        self.update_first()
        self.pose_revision += 1
        if not self.showing.value:
            return
        pair = tuple(self.pair.value.split(" ↔ "))
        full = self.pose()
        self.viewer.render(self.case.full_names, full, pair,
            self.visual.value, self.spheres.value, self.collision_mesh.value, self.context.value)
        self.summary.content = f"**{self.label}** · 正在检查当前姿态。手动观察不会改变规划起点。"
        self.pending = (self.pose_revision, self.case, full.copy(), pair)
        if focus:
            self.focus()

    def focus(self):
        if self.showing.value:
            self.viewer.focus(self.case.full_names, self.pose(), tuple(self.pair.value.split(" ↔ ")))

    def _inspect(self, request):
        _, case, full, pair = request
        try:
            if self.mesh is None:
                self.mesh = MeshClient(self.stop_event, self.mesh_python)
            self.mesh.configure(case)
            return self.mesh.inspect(case.full_names, full, pair)
        except Exception:
            if self.mesh:
                self.mesh.close()
                self.mesh = None
            raise

    def tick(self):
        if self.live_future and self.live_future[1].done():
            request, future = self.live_future
            self.live_future = None
            if request[0] == self.pose_revision and self.showing.value:
                try:
                    self.render_result(request, future.result())
                except Exception as error:
                    self.summary.content = f"**当前姿态检查失败：{error}**"
        if self.pending and self.live_future is None:
            request, self.pending = self.pending, None
            self.live_future = (request, self.executor.submit(self._inspect, request))
        if self.scan_future:
            revision, future = self.scan_future
            if self.progress and self.progress[0] == revision:
                self.scan_status.content = self.progress[1]
            if future.done():
                self.scan_future = None
                self.cancel.disabled = True
                if revision == self.scan_revision:
                    try:
                        self.set_audit(future.result())
                        self.scan_status.content = "扫描完成。首次时间来自原曲线；手动腰部调整不会改写扫描结论。"
                    except Cancelled:
                        self.scan_status.content = "已取消扫描。"
                    except Exception as error:
                        self.scan_status.content = f"**扫描失败：{error}**"

    def render_result(self, request, result):
        _, case, full, pair = request
        self.viewer.mesh_witness(result)
        policy, geometry = result["policy"], result["geometry"]
        lines = [f"**{pair_name(pair)}** · {self.label} · {self.time.value:.6f} s",
                 "**当前是手动腰部观察姿态，未修改规划起点。**" if self.overrides else "当前为所选曲线/参考样本姿态。"]
        values = dict(zip(case.full_names, full))
        current = sphere_witness(self.viewer.current_spheres, values, pair)
        original = sphere_witness(self.viewer.original_spheres, values, pair)
        if current:
            lines.append(f"当前规划球表面间隙：**{current['gap_m'] * 1000:+.3f} mm**（负值表示球包络重叠）。")
            lines.append(f"原始 35 球对照间隙：**{original['gap_m'] * 1000:+.3f} mm**；当前显示：{self.sphere_model.value}。")
            lines.append(f"所选 pair 当前是否阻断球检查：**{'是' if current['gap_m'] < 0 and not policy['excluded'] else '否'}**。规划还需通过其他球对检查；完整模式另检查 mesh。")
        else:
            lines.append("**这对 link 至少有一个未单独配置球。** 球模型无法直接检查这一对几何。")
        if geometry:
            label = 'visual OBJ 三角面：相交' if geometry['raw_overlap'] else 'visual OBJ 三角面：分离'
            lines.append(f"{label}；表面距离 **{geometry['signed_distance_m'] * 1000:.3f} mm**。")
            if geometry['raw_overlap'] and geometry.get('distance_kind') == 'triangle_surface':
                lines.append('相交时表面距离记为 0，不把它当作实体穿透深度。')
        else:
            lines.append("此对没有可用于距离检查的完整 collision 几何。")
        lines.append(STATUS_LABELS[policy["status"]])
        lines.append("关节路径：" + (" → ".join(f"`{n}`" for n in policy["joint_path"]) or "固定连接"))
        lines.append("该路径上的活动关节：" + ("、".join(policy["active_joints_on_path"]) or "无"))
        evidence = policy["evidence"]
        if "source_srdf_pair" in evidence:
            lines.append("规则出处：原 SRDF 的 `" + " / ".join(evidence["source_srdf_pair"]) + "`。")
        if evidence.get("locked_joints_on_approved_path"):
            lines.append("派生所依据的锁定路径：" + "、".join(evidence["locked_joints_on_approved_path"]))
        lines.append(f"所选 pair 当前是否阻断 mesh 检查：**{'是' if result['blocks_mesh_gate'] else '否'}**。这不是整机通过结论。")
        sphere_contacts = self.viewer.current_spheres.collisions(values)
        mesh_contacts = result['state_mesh_pairs']
        lines.append(f"**当前整机几何：** 球重叠 {len(sphere_contacts)} 对；有效规则下 visual 网格相交 {len(mesh_contacts)} 对。关节限值另行检查。")
        if not sphere_contacts and mesh_contacts:
            lines.append("**完整复核的阻断来自 visual 网格相交，球几何已无重叠。** 需核实装配接触与实际干涉；仅球模型快速规划不由这些 mesh 接触阻断。")
        if mesh_contacts:
            lines.append("整机 mesh 待审查对：" + "；".join('`' + ' / '.join(p) + '`' for p in mesh_contacts))
        limits = load_limits()
        values = np.array([full[case.full_names.index(n)] for n in limits.names])
        violations = limits.position_violations(values, values)
        if violations:
            lines.append("**当前观察姿态越界：**" + "、".join(violations))
        lines.append("基准为原始 visual OBJ 三角表面；装配接触、开口网格内部包含及实机一致性仍需分别确认。")
        self.summary.content = "\n\n".join(lines)

    def set_audit(self, audit):
        self.contacts = contact_index(audit)
        current = self.pair.value
        self.pair.options = tuple(dict.fromkeys((*PREFERRED, *sorted(self.contacts))))
        if current in self.pair.options:
            self.pair.value = current
        mesh_state = "mesh 未检查（仅球模型报告）" if audit.get('mesh_check_status') == 'skipped' else f"有效规则下参考 mesh 重叠对 {len(audit.get('mesh_pairs') or [])}"
        lines = [f"检查 {audit.get('checked_samples', 0)} 个状态；球重叠对 {len(audit.get('sphere_pairs', []))}；{mesh_state}。"]
        for name, kinds in sorted(self.contacts.items()):
            lines.append(f"`{name}`：" + "；".join(f"{k} 首次 {t:.6f} s" for k, t in kinds.items()))
        context = audit.get("mesh_policy_context") or {}
        for exclusion in context.get("derived_exclusions", []):
            lines.append("上下文派生排除 `" + " / ".join(exclusion["pair"]) + "`；出处 `" +
                         " / ".join(exclusion["evidence"]["source_srdf_pair"]) + "`。")
        self.scan_details.content = "\n\n".join(lines)
        self.update_first()

    def first_time(self):
        values = self.contacts.get(self.pair.value, {})
        kinds = ("sphere", "mesh") if self.jump_kind.value == "任一检查" else ("sphere",) if self.jump_kind.value == "仅球" else ("mesh",)
        available = [values[k] for k in kinds if k in values]
        return min(available) if available else None

    def update_first(self):
        self.first.disabled = self.reference_pose is not None or self.first_time() is None

    def jump_first(self):
        t = self.first_time()
        if t is not None and self.reference_pose is None:
            self.time.value = t
            self.seek()

    def from_report(self):
        report = self.app.comparison.selected()
        if not report or "full_start" not in report:
            raise ValueError("请先在重规划页运行或载入报告并选中结果")
        self.source.value = report["file"]
        self.load_clip(reference=np.asarray(report["full_start"]))
        if self.case.context_hash != report["context_hash"]:
            raise ValueError("报告输入与当前轨迹不一致，不能复用首次时间")
        if report.get("model_hash") == NativeModel().hash:
            self.set_audit(report["original_audit"])
            self.scan_status.content = "已读取当前模型报告的首次时间；当前姿态会重新检查。"
        else:
            self.scan_status.content = "报告来自不同模型：只读取起始状态，不复用过期的首次重叠时间。请扫描当前模型。"
        self.showing.value = True
        self.show()

    def start_scan(self):
        if self.reference_pose is not None:
            raise ValueError("参考样本没有时间轨迹；请返回所选轨迹后扫描")
        self.cancel_scan()
        self.scan_cancel = threading.Event()
        self.scan_revision += 1
        revision, case, cancel = self.scan_revision, self.case, self.scan_cancel
        def scan():
            model = NativeModel()
            with MeshClient(cancel, self.mesh_python) as mesh:
                return audit_curve(case, case.original, model, mesh, load_limits().select(ACTIVE_NAMES), cancel,
                    lambda message: setattr(self, "progress", (revision, message)))
        self.scan_future = (revision, self.scan_executor.submit(scan))
        self.cancel.disabled = False
        self.scan_status.content = "正在后台扫描所选轨迹。"

    def load_reference(self):
        self.cancel_scan()
        sample = self.samples[self.reference_choice.value]
        self.reference_pose = np.asarray(sample["full_start"], dtype=float)
        self.case = SimpleNamespace(full_names=self.catalog.spec.names, active=tuple(sample["active_joints"]), full_start=self.reference_pose.copy())
        self.label = "参考几何样本：" + sample["label"]
        self.time.value, self.time.disabled, self.scan.disabled = 0., True, True
        self.contacts, self.overrides = {}, {}
        self.scan_status.content = "参考样本仅作单姿态诊断。点击“显示所选轨迹进行诊断”可返回录制轨迹并扫描。"
        self.pair.value = pair_name(sample["pair"])
        self.seek()
        self.showing.value = True
        self.show()

    def close(self):
        self.scan_cancel.set()
        self.stop_event.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.scan_executor.shutdown(wait=True, cancel_futures=True)
        if self.mesh:
            self.mesh.close()
