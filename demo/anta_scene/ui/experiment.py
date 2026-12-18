"""Experiment controls and reusable planning inputs."""
import asyncio
import json

import numpy as np
import yourdfpy

from demo.anta_scene import CONFIG_DIR
from demo.anta_scene.core.dimensions import DEFAULT, Dimensions
from demo.anta_scene.core.parking import PARK_XYZ, PARK_YAW_DEG
from demo.anta_scene.planning.reach import MODES, WAIST, workspace
from demo.anta_scene.ui.targets import IDS, Targets
from demo.anta_scene.ui.shelf import ORIGINAL, PIVOTS

CONFIG = CONFIG_DIR / "experiment.json"


class Experiment:
    def __init__(self, server, robot, variant, geoms, planner, shelf):
        self.shelf = shelf
        self.planner = planner
        self.robot, self.variant = robot, variant
        gui = server.gui
        with gui.add_folder("腿长实验 · mm"):
            self.lower = gui.add_slider("小腿", 360, 600, 5, 360)
            self.upper = gui.add_slider("大腿", 400, 640, 5, 400)
            self.quick = gui.add_button_group("总增量", ("+50", "+100", "+150", "+200"))
            self.reset = gui.add_button("恢复原始尺寸")
            self.info = gui.add_markdown("")
            self.compute = gui.add_button("重新计算可达空间")
            self.status = gui.add_markdown("")
        self.targets = Targets(server, geoms, variant, planner.which)
        self.files = gui.add_button_group("实验配置", ("保存", "读取"))
        self.note = gui.add_markdown("")

    @property
    def lengths(self):
        return self.lower.value, self.upper.value

    def heights(self):
        model = self.robot.model
        waist, shoulder = [model.get_transform(n)[2, 3] for n in ("body_link4", "left_arm_link1")]
        self.info.content = (f"腰高 **{waist*1000:.0f}** · 肩高 **{shoulder*1000:.0f}**  \n"
                             f"最高点 **{self.robot.height*1000:.0f}** · {len(self.robot.balls)} 个球")

    def connect(self, cloud, render, urdf, ready):
        indices = [self.robot.model.actuated_joint_names.index(n) for n in WAIST]
        ready = np.asarray(ready, float)
        self.shelf.connect(self.targets, render)
        cached = {(DEFAULT, MODES[0], (), self.shelf.key): cloud.paths,
                  (DEFAULT, MODES[1], tuple(ready[indices]), self.shelf.key): cloud.paths}
        current = DEFAULT

        def key():
            mode = cloud.mode.value
            waist = tuple(self.robot.model.cfg[indices]) if mode == MODES[1] else ()
            return current, mode, waist, self.shelf.key

        def sync_cloud():
            paths = cached.get(key())
            if paths is not cloud.paths:
                cloud.paths = paths
                cloud.current = None
                cloud.draw()
            if not self.compute.disabled:
                self.status.content = "点云已匹配" if paths else "请重算当前模式的点云"

        self.sync_cloud = sync_cloud

        def resize(lengths):
            nonlocal current
            if lengths == current:
                return
            self.lower.value, self.upper.value = lengths
            current = lengths
            self.robot.resize(lengths)
            render()

        async def slide(event):
            if event.client is not None:
                resize(self.lengths)

        self.lower.on_update(slide)
        self.upper.on_update(slide)

        @self.quick.on_click
        async def preset(event):
            extra = int(event.target.value) // 2
            resize(tuple(n + extra for n in DEFAULT))

        @self.reset.on_click
        async def reset(_):
            resize(DEFAULT)

        def sample(lengths, mode, waist, sites):
            pose = ready.copy()
            if waist:
                pose[indices] = waist
            model = yourdfpy.URDF.load(str(urdf), load_meshes=False)
            Dimensions(model).apply(lengths)
            return workspace(model, pose, sites, modes=(mode,))

        @self.compute.on_click
        async def compute(_):
            if self.compute.disabled:
                return
            request = key()
            lengths, mode, waist, _ = request
            self.compute.disabled = True
            self.status.content = f"计算中 · {mode} · {lengths[0]} / {lengths[1]} mm"
            try:
                cached[request] = await asyncio.to_thread(
                    sample, lengths, mode, waist, cloud.surfaces.copy())
                if key() == request:
                    cloud.enabled.value = True
                self.compute.disabled = False
                sync_cloud()
            except Exception as exc:
                self.status.content = f"计算失败 · {exc}"
            finally:
                self.compute.disabled = False

        @self.files.on_click
        async def config(event):
            t = self.targets
            try:
                if event.target.value == "保存":
                    data = dict(lengths_mm=current, layout=self.variant.value,
                                shelf_angle_deg=self.shelf.angle, shelf_pivot=self.shelf.pivot,
                                parking_xyz_m=PARK_XYZ, yaw_deg=PARK_YAW_DEG,
                                offset_mm=t.offset.value, frame="world",
                                palm_targets_m={k: p.tolist() for k, p in zip(IDS, t.poses)})
                    tmp = CONFIG.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
                    tmp.replace(CONFIG)
                    self.note.content = "已保存 experiment.json"
                else:
                    data = json.loads(CONFIG.read_text())
                    lengths = tuple(data["lengths_mm"])
                    angle = data.get("shelf_angle_deg", ORIGINAL)
                    pivot = data.get("shelf_pivot", "A")
                    poses = np.array([data["palm_targets_m"][k] for k in IDS], float)
                    if (len(lengths) != 2 or not all(isinstance(v, int) and n <= v <= n+240
                            for v, n in zip(lengths, DEFAULT)) or data["layout"] not in t.geoms
                            or not isinstance(angle, int) or not ORIGINAL <= angle <= 30 or pivot not in PIVOTS
                            or not 0 <= data["offset_mm"] <= 300 or poses.shape != (10,4,4)
                            or not np.isfinite(poses).all()):
                        raise ValueError("配置无效")
                    self.variant.value = data["layout"]
                    self.shelf.apply(angle, pivot)
                    t.offset.value = data["offset_mm"]
                    t.delta = np.linalg.inv(t.defaults()) @ poses
                    t.refresh()
                    resize(lengths)
                    self.note.content = "已读取 experiment.json"
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.note.content = f"配置操作失败 · {exc}"
