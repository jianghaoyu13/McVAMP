"""Assemble the shelf viewer and connect its controls."""
import numpy as np
import viser
from viser.transforms import SO3

from demo.anta_scene.core.robot import URDF, load_robot, load_poses
from demo.anta_scene.core.dimensions import RobotView
from demo.anta_scene.ui.experiment import Experiment
from demo.anta_scene.core.parking import PARK_XYZ, PARK_YAW_DEG, SceneSurfaces, world_spheres
from demo.anta_scene.core.scene import VARIANTS, add_scene, load_scene
from demo.anta_scene.ui.waist import WaistPanel
from demo.anta_scene.planning.reach import WAIST, palm_tools, workspace, active_names
from demo.anta_scene.ui.cloud import PalmCloud
from demo.anta_scene.ui.plan_panel import PlanPanel
from demo.anta_scene.ui.shelf import ShelfPanel

VIEWS = {
    "上层": ((.66, -.75, 2.89), (1.43, .20, 1.87)),
    "全景": ((-0.65, -3.1, 2.13), (0.77, 0.15, 1.0)),
    "侧视": ((0.8, -3.1, 1.05), (0.8, 0.2, 1.05)),
    "俯视": ((0.8, 0.19, 4.1), (0.8, 0.2, 0.7)),
    "机器人": ((1.3, -2.15, 1.55), (0, 0, 0.9)),
}


def set_view(camera, view):
    camera.position, camera.look_at = VIEWS[view]
    camera.up_direction = (0, 1, 0) if view == "俯视" else (0, 0, 1)


async def fit_viewport(client):
    # Keep a minimum horizontal field of view with the sidebar open.
    @client.camera.on_update
    async def resize(camera):
        if camera.aspect > 0:
            camera.fov = 2 * np.arctan(max(0.47, 0.46 / camera.aspect))

    await resize(client.camera)


def add_pose_controls(server, model, robot, base, variant, surfaces, cloud, poses, experiment):
    gui = server.gui
    tools = list(palm_tools())
    frames = [server.scene.add_frame(f"/robot/tcp_{i}", axes_length=.09, axes_radius=.003)
              for i in range(2)]
    limits = np.array([(j.limit.lower, j.limit.upper) for j in model.actuated_joints])
    presets = gui.add_button_group("姿态", tuple(poses))
    status = gui.add_markdown("")
    with gui.add_folder("底盘位置", expand_by_default=False):
        x = gui.add_slider("X (m)", -1.5, 1.5, 0.001, PARK_XYZ[0])
        y = gui.add_slider("Y (m)", -1.5, 1.5, 0.001, PARK_XYZ[1])
        yaw = gui.add_slider("朝向 (°)", -180, 180, 1, PARK_YAW_DEG)
        reset = gui.add_button_group("定位", ("筐前准备位", "回到原点"))

    def update_clearance():
        c, r, names = world_spheres(model, base.position, SO3(base.wxyz).as_matrix())
        site = surfaces[variant.value]
        moving = np.array([link != model.base_link for link, _, _ in robot.balls])
        names = np.asarray(names)
        chassis, pair = site.nearest(c[~moving], r[~moving], names[~moving])
        gap, (sphere, obj) = site.nearest(c[moving], r[moving], names[moving])
        if chassis <= 0 and chassis < gap:
            sphere, obj = pair
        label = "与场景相交" if min(chassis, gap) <= 0 else "场景间隙"
        q = np.array([sliders[n].value for n in model.actuated_joint_names])
        margin = np.rad2deg(np.minimum(q - limits[:, 0], limits[:, 1] - q).min())
        status.content = (
            f"**{label} (mm)** · 底盘 {chassis*1000:.2f} · 上身 {gap*1000:.2f}  \n"
            f"{sphere} · {obj.split('/')[0]}  \n最小关节余量 {margin:.1f}°"
        )

    def move_base():
        with server.atomic():
            base.position = (x.value, y.value, 0.0)
            base.wxyz = SO3.from_z_radians(np.deg2rad(yaw.value)).wxyz
            update_clearance()

    async def change_base(event):
        if event.client is not None:
            move_base()

    for control in (x, y, yaw, variant):
        control.on_update(change_base)

    sliders = {}
    initial = dict(zip(model.actuated_joint_names, poses["准备"]))
    def render():
        experiment.planner.invalidate()
        with server.atomic():
            cloud.clear_selection()
            robot.update_cfg(np.array([sliders[n].value for n in model.actuated_joint_names]))
            experiment.heights()
            experiment.waist.update(model)
            experiment.sync_cloud()
            for frame, (name, offset) in zip(frames, tools):
                pose = model.get_transform(name) @ offset
                frame.position = pose[:3, 3]
                frame.wxyz = SO3.from_matrix(pose[:3, :3]).wxyz
            update_clearance()

    async def change_joint(event):
        if event.client is not None:  # Presets update all sliders in one pass.
            render()


    def apply_pose(q):
        with server.atomic():
            for name, angle in zip(model.actuated_joint_names, q):
                sliders[name].value = angle
            render()

    def base_pose():
        pose = np.eye(4)
        pose[:3, :3] = SO3(base.wxyz).as_matrix()
        pose[:3, 3] = base.position
        return pose

    experiment.waist = WaistPanel(gui, sliders, initial, experiment, cloud, apply_pose, base_pose, URDF)
    for title, prefix in (("头部", None), ("左臂", "left_arm"), ("右臂", "right_arm")):
        with gui.add_folder(f"{title} (rad)", expand_by_default=False):
            for name, angle in initial.items():
                group = name.split("_joint")[0] if "_arm_joint" in name else None
                if group == prefix and name not in WAIST:
                    limit = model.joint_map[name].limit
                    sliders[name] = gui.add_slider(
                        name.removesuffix("_joint"), limit.lower, limit.upper, 0.001, angle
                    )

    for slider in sliders.values():
        slider.on_update(change_joint)

    @presets.on_click
    async def select_pose(event):
        apply_pose(poses[event.target.value])

    @reset.on_click
    async def reset_base(event):
        with server.atomic():
            if event.target.value == "筐前准备位":
                x.value, y.value, _ = PARK_XYZ
                yaw.value = PARK_YAW_DEG
                apply_pose(poses["准备"])
            else:
                x.value = y.value = yaw.value = 0
            move_base()

    def lock_base(enabled):
        reset.visible = not enabled
        for control in (x, y, yaw):
            control.disabled = enabled
        if enabled:
            x.value, y.value = PARK_XYZ[:2]
            yaw.value = PARK_YAW_DEG
            move_base()

    experiment.connect(cloud, render, URDF, poses["准备"])
    def lock_arm(side, mode, enabled):
        experiment.planner.invalidate()
        # In comparison view wait until a point identifies the working side.
        active = active_names(side, mode) if side is not None else ()
        for name, slider in sliders.items():
            slider.disabled = enabled and name not in active and name not in WAIST
        presets.visible = not enabled

    experiment.planner.connect(experiment, cloud, URDF, model, apply_pose)
    def reset_arms():
        q = initial.copy()
        q.update({n: sliders[n].value for n in WAIST})
        apply_pose([q[n] for n in model.actuated_joint_names])

    cloud.connect(lock_base, apply_pose, poses["准备"], lock_arm, reset_arms)
    render()


def build_viewer(port):
    model = load_robot()
    poses = load_poses(model)
    geoms = {label: list(load_scene(layout)) for label, layout in VARIANTS.items()}
    surfaces = {label: SceneSurfaces(items) for label, items in geoms.items()}
    paths = workspace(model, poses["准备"], surfaces)
    server = viser.ViserServer(host="127.0.0.1", port=port, label="安踏现场 · AZ rev3")
    gui = server.gui
    gui.configure_theme(show_logo=False, show_share_button=False, brand_color=(20, 120, 124))
    gui.main_panel.dock_right()
    gui.main_panel.set_width(310)
    server.initial_camera.fov = np.deg2rad(55)
    set_view(server.initial_camera, "全景")
    server.on_client_connect(fit_viewport)
    scene = server.scene
    grid = scene.add_grid("/grid", width=6, height=6, cell_size=0.1, section_size=0.5,
                          cell_color=(223, 229, 235), section_color=(160, 176, 190),
                          plane_color=(242, 245, 248), plane_opacity=0.95)
    axes = scene.add_frame("/origin", axes_length=0.5, axes_radius=0.005, visible=False)
    base = scene.add_frame("/robot", show_axes=False)
    robot = RobotView(scene, model)
    upper = {label: {} for label in geoms}
    sites = {label: add_scene(scene, layout, geoms[label], upper[label]) for label, layout in VARIANTS.items()}

    variant = gui.add_dropdown("现场", tuple(sites))
    views = gui.add_button_group("视角", tuple(VIEWS))

    @views.on_click
    def change_view(event):
        set_view(event.client.camera, event.target.value)

    shelf = ShelfPanel(server, geoms, upper, surfaces)
    cloud = PalmCloud(server, paths, variant, surfaces)
    experiment = Experiment(server, robot, variant, geoms, PlanPanel(server), shelf)
    visual = gui.add_checkbox("机器人外观", True)
    collision = gui.add_checkbox("碰撞球", False)
    with gui.add_folder("场景图层", expand_by_default=False):
        layers = {key: gui.add_checkbox(label, True) for key, label in
                  (("shelves", "货架"), ("baskets", "料筐"), ("boxes", "鞋盒"))}
        floor = gui.add_checkbox("地面网格 · 10 cm", True)
        origin = gui.add_checkbox("世界坐标轴", False)

    def show_layers(_):
        with server.atomic():
            robot.visual.visible = visual.value
            robot.collision.visible = collision.value
            grid.visible = floor.value
            axes.visible = origin.value
            for label, groups in sites.items():
                for key, handle in groups.items():
                    handle.visible = variant.value == label and layers[key].value

    for widget in (variant, visual, collision, floor, origin, *layers.values()):
        widget.on_update(show_layers)
    show_layers(None)
    add_pose_controls(server, model, robot, base, variant, surfaces, cloud, poses, experiment)
    return server
