"""Named waist settings for simulation. Saved lengths are informational only."""
import json

import numpy as np
import yourdfpy

from demo.anta_scene import CONFIG_DIR
from demo.anta_scene.core.dimensions import Dimensions
from demo.anta_scene.planning.planner import Checker
from demo.anta_scene.core.parking import world_spheres
from demo.anta_scene.planning.reach import WAIST, robot_arrays

FILE = CONFIG_DIR / "waist_presets.json"


def load_presets(path):
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("预设文件格式错误")
    for name, item in data.items():
        if not name.strip() or not isinstance(item, dict):
            raise ValueError("预设名称或格式错误")
        values = np.asarray(item["angles_rad"], float)
        lengths = np.asarray(item["lengths_mm"], float)
        if (values.shape != (4,) or lengths.shape != (2,) or
                not np.isfinite(values).all() or not np.isfinite(lengths).all()):
            raise ValueError("预设参数错误")
    return data


def save_presets(path, entries):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def validate(urdf, lengths, site, base_pose, q):
    model = yourdfpy.URDF.load(str(urdf), load_meshes=False)
    Dimensions(model).apply(lengths)
    for value, joint in zip(q, model.actuated_joints):
        if not joint.limit.lower <= value <= joint.limit.upper:
            raise ValueError(f"{joint.name} 超限")
    arrays = robot_arrays(model)
    arrays[0][0, 4:] = base_pose.ravel()
    c, r, names = world_spheres(model, base_pose[:3,3], base_pose[:3,:3])
    fixed = arrays[1][:,0] == 0
    if site.nearest(c[fixed], r[fixed], np.asarray(names)[fixed])[0] <= 0:
        raise ValueError("底盘与场景碰撞")
    with Checker(arrays, site) as check:
        if not check(q[None])[0][0]:
            raise ValueError("目标姿态存在自碰撞、地面或场景碰撞")


class WaistPanel:
    def __init__(self, gui, sliders, initial, experiment, cloud, apply_pose, base_pose, urdf):
        model = experiment.robot.model
        indices = [model.actuated_joint_names.index(n) for n in WAIST]
        with gui.add_folder("腰部姿态管理"):
            for key, label in zip(WAIST, ("踝 Pitch", "膝 Pitch", "躯干 Pitch", "躯干 Yaw")):
                limit = model.joint_map[key].limit
                sliders[key] = gui.add_slider(label + " (rad)", limit.lower, limit.upper,
                                              .001, initial[key])
            self.height = gui.add_markdown("")
            self.name = gui.add_text("姿态名称", "")
            self.save = gui.add_button("保存当前腰部姿态")
            self.which = gui.add_dropdown("已保存姿态", ("暂无预设",))
            self.details = gui.add_markdown("")
            self.action = gui.add_button_group("预设", ("应用", "覆盖", "删除"))
            self.note = gui.add_markdown("")

        def describe():
            item = self.entries.get(self.which.value)
            if item:
                angles = " / ".join(f"{v:.3f}" for v in np.asarray(item["angles_rad"], float))
                lower, upper = item["lengths_mm"]
                self.details.content = f"预设角度 {angles} rad  \n保存时小腿 / 大腿 {lower} / {upper} mm"
            else:
                self.details.content = ""

        def refresh(entries, name=None):
            self.entries = entries
            self.which.visible = self.action.visible = bool(entries)
            self.which.options = tuple(entries) or ("暂无预设",)
            self.which.value = name if name in entries else self.which.options[0]
            describe()

        @self.which.on_update
        async def selected(_):
            describe()

        @self.save.on_click
        @self.action.on_click
        async def edit(event):
            op = "保存" if event.target is self.save else self.action.value
            name = self.name.value.strip() if op == "保存" else self.which.value
            try:
                entries = load_presets(FILE)
                if op == "保存":
                    if not name or len(name) > 48:
                        raise ValueError("名称需为 1–48 个字符")
                    if name in entries:
                        raise ValueError("名称已存在，请选择该预设并点击覆盖")
                elif name not in entries:
                    refresh(entries)
                    raise ValueError("预设已不存在")
                q = model.cfg.copy()
                if op == "应用":
                    q[indices] = entries[name]["angles_rad"]
                    validate(urdf, experiment.lengths, cloud.surfaces[cloud.variant.value],
                             base_pose(), q)
                    apply_pose(q)
                else:
                    if op == "删除":
                        del entries[name]
                    else:
                        entries[name] = dict(angles_rad=q[indices].tolist(),
                                             lengths_mm=experiment.lengths)
                    save_presets(FILE, entries)
                    refresh(entries, name)
                self.note.content = f"已{op} · {name}"
            except (KeyError, TypeError, ValueError, OSError) as exc:
                self.note.content = f"{op}失败 · {exc}"

        try:
            refresh(load_presets(FILE))
        except (KeyError, TypeError, ValueError, OSError) as exc:
            refresh({})
            self.note.content = f"读取失败 · {exc}"

    def update(self, model):
        waist, shoulder = (model.get_transform(n)[2,3] for n in ("body_link4", "left_arm_link1"))
        self.height.content = f"腰高 {waist*1000:.0f} mm · 左肩高 {shoulder*1000:.0f} mm"
