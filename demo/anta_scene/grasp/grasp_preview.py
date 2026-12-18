"""Inspect the right EE / box fit in a hole-centred view. Articulated finger preview."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
import viser
from viser.transforms import SO3

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from demo.anta_scene import ASSETS
from demo.anta_scene.core.robot import load_robot

DEFAULT_FILE = Path(__file__).with_name("shoe_box_grasp.json")
VIEWS = {
    "握持": ((.12, .54, .24), (.012, -.013, .035)),
    "孔位": ((-.14, -.195, .19), (.024, -.013, .005)),
    "侧面": ((.012, -.41, .045), (.02, 0, .025)),
    "全貌": ((.83, -.69, .45), (-.02, 0, -.015)),
}


def load_fit(path):
    data = json.loads(path.read_text())
    if data["frames"]["EE"] != "right_arm_ee_link":
        raise ValueError("需要 right_arm_ee_link 坐标系")
    def pose(key):
        t = np.array(data[key], float)
        if (t.shape != (4, 4) or not np.isfinite(t).all() or
                not np.allclose(t[3], [0,0,0,1]) or
                not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-7) or
                not np.isclose(np.linalg.det(t[:3,:3]), 1.)):
            raise ValueError(key)
        return t
    ee_box, ee_hole = pose("T_EE_from_box"), pose("T_EE_from_hole")
    hole_ee = np.linalg.inv(ee_hole)
    hole_box = hole_ee @ ee_box
    example = data["size_adjustment"]
    size = np.array(example["example_size_m_LWH"], float)
    # Width is unobservable from the two fitted centres. Use the example width.
    x, _, z = (np.linalg.inv(ee_box) @ ee_hole)[:3,3]
    options = {
        "平均位姿 · 推算尺寸": ("big", (2*z, size[1], 2*(x+.01275)), hole_box),
        "JSON 示例盒": ("big", size, hole_ee @ np.array(example["example_T_EE_from_box"])),
    }
    for name, asset, dims in (("现场大盒", "big", (.28,.22,.105)),
                              ("现场小盒", "small", (.22,.16,.09))):
        length, _, thickness = dims
        t = np.eye(4)
        t[:3,3] = [.01275-thickness/2, 0., -length/2]
        options[name] = asset, dims, t
    return data, hole_ee, options


def box_parts(asset, dimensions):
    parts = [trimesh.load_mesh(ASSETS / "object" / ("shoecase_"+asset) /
                               f"shoecase_{part}.stl") for part in ("body", "lid")]
    # STL +Z is the lid and +Y the hole end. Exported box +X is lid, +Z hole end.
    length, width, thickness = dimensions
    bounds = np.array([m.bounds for m in parts])
    scale = np.array([width,length,thickness]) / (bounds[:,1].max(0)-bounds[:,0].min(0))
    for mesh in parts:
        mesh.vertices = (mesh.vertices * scale)[:, [2,0,1]]
    return parts


def hand_parts(model, hole_ee):
    for key, mesh in model.scene.geometry.items():
        link = model.scene.graph.transforms.parents[key]
        if link.startswith("hand2_link_") or link in (
                "right_arm_link7", "force_sensor_link_2", "flange_link_2", "right_arm_ee_link"):
            t = hole_ee @ model.get_transform(key, "right_arm_ee_link")
            yield link, mesh.copy().apply_transform(t)


def view(camera, label):
    camera.position, camera.look_at = VIEWS[label]
    camera.up_direction = (0,0,1)
    camera.fov = np.deg2rad(40)


def build(path, port):
    data, hole_ee, options = load_fit(path)
    model = load_robot()
    link7 = model.get_transform("right_arm_ee_link", "right_arm_link7")
    if not np.allclose(link7 @ data["T_EE_from_box"], data["T_right_arm_link7_from_box"]):
        raise ValueError("腕部安装变换与输入不一致")
    parts = list(hand_parts(model, hole_ee))
    from demo.anta_scene.grasp.finger_fit import Fingers, DIGITS, LABELS, PRESETS, SAVE, preset, read_pose, shape

    fingers = Fingers(model, hole_ee, parts)
    server = viser.ViserServer(host="127.0.0.1", port=port, label="右手抓取 · AZ rev3")
    scene, gui = server.scene, server.gui
    gui.configure_theme(show_logo=False, show_share_button=False, brand_color=(22,107,137))
    gui.main_panel.dock_right()
    gui.main_panel.set_width(335)
    view(server.initial_camera, "握持")
    views = gui.add_button_group("视角", tuple(VIEWS))

    @views.on_click
    def change_view(event):
        view(event.client.camera, event.target.value)

    select = gui.add_dropdown("鞋盒", tuple(options))
    types = gui.add_button_group("手型", PRESETS)
    status = gui.add_markdown("")
    opacity = gui.add_slider("鞋盒不透明度", 0., 1., .05, .75)
    other = gui.add_checkbox("显示其余手指", True)
    show = gui.add_checkbox("孔心与贴近点", True)
    q0, shift0 = preset(0, PRESETS[1])
    with gui.add_folder("手指关节 · °"):
        sliders = [gui.add_slider(label, 0., limit, .1, value)
                   for label, limit, value in zip(LABELS, fingers.maximum, q0)]
    with gui.add_folder("右手相对原位平移 · mm", expand_by_default=False):
        shifts = [gui.add_slider(label, -30., 30., .1, value)
                  for label,value in zip(("X · 向盖", "Y · 沿宽", "Z · 向孔端"),shift0)]
        gui.add_markdown("使用扣孔坐标轴。伸直与原位弯指保持 JSON 位姿，入孔对照移动右手。")
    files = gui.add_button_group("手型文件", ("保存", "读取"))
    note = gui.add_markdown("")
    with gui.add_folder("静态网格检查"):
        metrics = gui.add_markdown("")
        gui.add_markdown("红点为孔心，绿点表示间隙 ≤ 0.2 mm。红色指节表示与盒相交。仅检查当前手型，不判断插入路径或受力。")
    frames = gui.add_checkbox("坐标系 · EE / 盒心 / 孔心", False)
    info = gui.add_markdown("")
    gui.add_markdown(f"基于 {data['source']['sampled_clips']} 段拟合。手型为 R1 关节联动仿真，非采集角度。")
    hand = scene.add_frame("/hand/other", show_axes=False)
    handles = []
    for i, (link, mesh) in enumerate(parts):
        digit = int(link.split("_")[2])-1 if link.startswith("hand2_link_") and not link.endswith("base") else None
        parent = "/hand/other" if digit is not None and digit != 2 else "/hand"
        color = (20,145,230) if digit == 2 else (186,201,219) if link.startswith("hand") else (66,82,105)
        handle = scene.add_mesh_simple(f"{parent}/{link}_{i}", mesh.vertices, mesh.faces,
                                       color=color, side="double")
        handles.append((link, digit, color, handle))
    marks = scene.add_frame("/measure", show_axes=False)
    scene.add_icosphere("/measure/hole", radius=.0035, color=(252,50,57))
    contacts = [scene.add_icosphere(f"/measure/{i}", radius=.0025, color=(19,199,99))
                for i in range(5)]
    axes = scene.add_frame("/frames", show_axes=False, visible=False)
    markers = {}
    for name in ("EE", "孔心", "盒心"):
        markers[name] = scene.add_frame("/frames/"+name, axes_length=.045, axes_radius=.0014)
        scene.add_label("/frames/"+name+"/caption", name, position=(0,0,.05),
                        font_screen_scale=.8)
    boxes = {}
    for j, (name, (asset, dims, pose)) in enumerate(options.items()):
        group = scene.add_frame(f"/boxes/{j}", show_axes=False, position=pose[:3,3],
                                wxyz=SO3.from_matrix(pose[:3,:3]).wxyz, visible=False)
        pieces = box_parts(asset, dims)
        meshes = [scene.add_mesh_simple(f"/boxes/{j}/{k}", mesh.vertices, mesh.faces,
                  color=((172,97,48),(239,168,87))[k], side="double", flat_shading=True, opacity=1.)
                  for k,mesh in enumerate(pieces)]
        boxes[name] = group, meshes, shape(trimesh.util.concatenate(pieces).apply_transform(pose))

    def set_pose(handle, t):
        handle.position = t[:3,3]
        handle.wxyz = SO3.from_matrix(t[:3,:3]).wxyz

    def display():
        marks.visible, hand.visible, axes.visible = show.value, other.value, frames.value
        for name,(group, meshes, _) in boxes.items():
            group.visible = name == select.value
            if group.visible:
                for mesh in meshes:
                    mesh.opacity = opacity.value

    def values(widgets):
        return np.array([w.value for w in widgets], float)

    def update():
        _,dims,pose = options[select.value]
        offset = values(shifts)
        transforms = fingers.transforms(values(sliders), offset)
        gaps, collisions, depth = fingers.check(transforms,boxes[select.value][2],pose,dims)
        base = transforms["hand2_link_base"]
        size = " × ".join(f"{d*1000:.1f}" for d in dims)
        gap_text = [f"{name} {'与盒相交' if d < 0 else f'{d:.2f} mm'}"
                    for name,(d,_) in zip(DIGITS,gaps)]
        hits = [name+"与盒" for name,(d,_) in zip(DIGITS,gaps) if d<0] + collisions
        state = f"中指入盒约 {depth:.1f} mm" if depth else "中指未确认入孔"
        shift_text = ("JSON 原位" if not offset.any() else
                      "手平移 ("+", ".join(f"{v:g}" for v in offset)+") mm")
        report = "相交 · "+"、".join(hits) if hits else "未检出相交"
        with server.atomic():
            display()
            for link,digit,color,handle in handles:
                set_pose(handle,transforms.get(link,base))
                handle.color = (230,60,53) if digit is not None and gaps[digit][0]<0 else color
            for i,(point,(gap,xyz)) in enumerate(zip(contacts,gaps)):
                point.visible = 0 <= gap <= .2 and (i == 2 or other.value)
                if point.visible:
                    point.position = xyz
            set_pose(markers["EE"],base @ hole_ee)
            set_pose(markers["盒心"],pose)
            near = sum(0 <= d <= .2 for d,_ in gaps)
            status.content = f"**{state} · {near}/5 指贴近**  \n{shift_text}  \n{report}"
            metrics.content = "  \n".join(gap_text)
            detail = "长厚反推，宽取示例值。" if select.value == next(iter(options)) else ""
            info.content = f"长 × 宽 × 厚 (mm)  \n{size}  \n{detail}"
        return status.content

    def apply(q, offset):
        with server.atomic():
            for w,v in zip(sliders+shifts,np.r_[q,offset]):
                w.value = float(v)
            update()

    def select_type(kind):
        apply(*preset(tuple(options).index(select.value),kind))

    @types.on_click
    async def switch(event):
        note.content = ""
        select_type(event.target.value)

    async def changed(event):
        if event.client is None:
            return
        note.content = ""
        if event.target is select:
            # Retune built-in poses to the new mesh; preserve manual edits.
            for kind in PRESETS:
                for index in range(len(options)):
                    q,off = preset(index,kind)
                    if np.allclose(q,values(sliders)) and np.allclose(off,values(shifts)):
                        select_type(kind)
                        return
        update()

    for widget in [select,other,*sliders,*shifts]:
        widget.on_update(changed)

    async def style(_):
        display()

    for widget in (opacity,show,frames):
        widget.on_update(style)

    @files.on_click
    async def save_load(event):
        try:
            if event.target.value == "保存":
                _,dims,pose = options[select.value]
                fingers.save(SAVE,select.value,dims,pose,values(sliders),values(shifts),update())
                note.content = "已保存 "+SAVE.name
            else:
                label,q,offset = read_pose(SAVE,options,fingers.maximum)
                select.value = label
                apply(q,offset)
                note.content = "已读取 "+SAVE.name
        except (OSError,ValueError,TypeError,KeyError) as exc:
            note.content = f"手型文件操作失败 · {exc}"

    update()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--port", type=int, default=8086)
    args = parser.parse_args()
    build(args.file, args.port).sleep_forever()
