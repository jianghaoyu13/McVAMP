"""Independent carton scene using the proven drag controls and worker lifecycle."""

import numpy as np

from demo.bimanual_rigid_drag.app import App as DragApp
from .engine import Engine
from .geometry import Carton
from .model import Model

class App(DragApp):
    title = "开口纸箱｜末帧上沿抓持"
    control_label = "拖动箱子 · 上沿抓持中点"
    sphere_label = "显示碰撞球（仅观察）"

    def __init__(self, port=8084, options=None, config_path=None):
        super().__init__(port=port, options=options, config_path=config_path)

    def make_model(self, config_path):
        return Model(config_path=config_path)

    def make_engine(self):
        return Engine(self.model, self.options)

    def build_object(self, grasp):
        self.carton = Carton(grasp, self.model.tool_config["carton"])
        self.wall_handles = [self.server.scene.add_box(f"/held/carton/{wall.name}",
            dimensions=wall.dimensions, position=wall.center, color=(189, 139, 78), opacity=.48)
            for wall in self.carton.walls]
        self.server.scene.add_line_segments("/held/carton/edges", points=self.carton.edges,
            colors=(126, 85, 46), thickness=2., thickness_units="screen")
        self.ghost = self.server.scene.add_line_segments("/target/ghost", points=self.carton.edges,
            colors=(245, 85, 100), thickness=2., thickness_units="screen", visible=False)

    def intro_text(self):
        return ("双手固定抓住同一条 **箱子上沿**，箱体位于双掌下方，开口朝向机器人。\n\n"
                "拖动上沿抓持中点的箭头 / 平面进行平移，拖动旋转环整体旋转。"
                "纸箱实体显示实际位置，红色线框为未到达目标。")

    def description_text(self):
        return ("由 carton_upper_pick.yaml **末帧**恢复全部 20 轴，头部保持记录值，"
                "腰部与双臂 18 轴参与连续受约束 IK。轨迹只提供起点，拖动后生成新的运动。\n\n"
                "相对位姿容差：**1 mm / 0.5°**；目标跟随容差：**3 mm / 2°**。\n\n"
                "固定使用原生忽略碰撞仿真后端；自碰撞、环境和箱体碰撞均未检查，"
                "显示碰撞球不改变该模式。关节限位、掌心位置和朝向仍逐步检查。\n\n"
                "不可达、越界或投影失败时停在最后有效姿态。此演示只表达固定抓持几何关系，"
                "不包含接触、力控制或控制器时间参数化。")

    def add_scene_gui(self):
        source = self.model.recording
        collision_status = "通过" if self.model.source_collision_free else "判为碰撞"
        with self.server.gui.add_folder("录制末帧与箱体", expand_by_default=False):
            head = source.full_initial
            self.server.gui.add_markdown(
                f"**{source.clip.name} · 第 {source.frame_index} 帧 · {source.clip.times[source.frame_index]:.3f} s**\n\n"
                f"源文件 {len(source.clip.positions)} 帧 / {source.clip.duration:.3f} s；仅取末帧。\n\n"
                f"头部偏航 {np.rad2deg(head['head_yaw_joint']):.3f}°，"
                f"俯仰 {np.rad2deg(head['head_pitch_joint']):.3f}°。\n\n"
                f"掌心间距 **{self.carton.span*1000:.1f} mm**；箱宽 {self.carton.width*100:.1f} cm，"
                f"抓点距两侧各留 {self.carton.grip_margin*100:.1f} cm；深度 {self.carton.depth*100:.1f} cm，"
                f"高度 {self.carton.height*100:.1f} cm，壁厚 {self.carton.thickness*1000:.1f} mm。\n\n"
                f"末帧关节限位：通过；原球模型：{collision_status}；当前：忽略碰撞。\n\n"
                f"源 SHA-256：`{source.manifest['sha256']}`")

    def on_connect(self, client):
        viewer = self.model.tool_config["viewer"]
        client.camera.position = tuple(viewer["camera_position"])
        client.camera.look_at = tuple(viewer["camera_target"])
        client.camera.up_direction = (0., 0., 1.)
