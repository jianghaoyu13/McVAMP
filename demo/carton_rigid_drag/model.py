"""Exact recorded last pose with the matching native simulation robot variant."""

import hashlib
import json
from pathlib import Path

import numpy as np
import vamp

from demo.dual_tcp_planning.config import ROOT, load_config
from demo.dual_tcp_planning.kinematics import Kinematics
from demo.bimanual_rigid_drag.tools import PalmKinematics, tool_frames
from demo.tcp_curve_tracking.no_collision import load_backend
from .recording import load_recording


class Model:
    ignore_collisions = True
    collision_mode = "disabled_simulation"

    def __init__(self, config_path=None):
        self.config = load_config()
        self.tool_config_path = (Path(config_path) if config_path else Path(__file__).with_name("config.json")).resolve()
        self.tool_config = json.loads(self.tool_config_path.read_text())
        box = self.tool_config["carton"]
        dimensions = np.asarray([box["depth_m"], box["height_m"], box["wall_m"]], dtype=float)
        if not np.isfinite(dimensions).all() or np.any(dimensions <= 0) or dimensions[2] >= min(dimensions[:2]) / 4:
            raise ValueError("箱体深度、高度、壁厚必须为正数，壁厚须小于深度和高度的四分之一")
        margin = float(box.get("grip_margin_m", .06))
        if not np.isfinite(margin) or margin <= 0:
            raise ValueError("上沿抓持点与箱体两侧的余量必须为正数")
        for key in ("camera_position", "camera_target"):
            value = np.asarray(self.tool_config["viewer"][key], dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("相机位置与观察点必须为有限三维向量")
        self.recording = load_recording()
        self.base_module = vamp.psi_r1_trajectory18
        folder = ROOT / "robot_artifacts/psi_r1/trajectory_18dof"
        recipe = json.loads((folder / "recipe.json").read_text())
        metadata = json.loads((folder / "metadata.json").read_text())
        self.names = list(self.base_module.joint_names())
        if (self.names != metadata["joint_names"] or self.base_module.dimension() != 18
                or self.base_module.n_eef() != 2 or self.base_module.n_spheres() != metadata["sphere_count"]):
            raise RuntimeError("轨迹模型与 trajectory_18dof artifact 不匹配，请重新构建安装")
        for item in metadata["inputs"]:
            if hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise RuntimeError(f"轨迹机器人模型已变化，请重新生成 artifact：{item['path']}")
        self.defaults = json.loads(self.config.defaults_path.read_text())["default_configuration"]
        self.defaults.update(recipe["default_configuration"])
        source = self.recording.full_initial
        if set(source) != set(self.names) | {"head_yaw_joint", "head_pitch_joint"}:
            raise ValueError("录制末帧必须包含腰部、双臂和头部的完整 20 轴")
        for name in ("head_yaw_joint", "head_pitch_joint"):
            if not np.isclose(source[name], self.defaults[name], atol=1e-7, rtol=0):
                raise ValueError(f"录制头部姿态与原生轨迹模型不一致：{name}")
            self.defaults[name] = source[name]
        # Keep source double-precision values for reset/display. The native
        # projection takes float32 inputs only when generating subsequent motion.
        self.home = np.array([source[n] for n in self.names], dtype=float)
        self.flange_kinematics = Kinematics(self.names, self.defaults, self.config.urdf_path,
                                            self.config.data["robot"]["tcp_frames"])
        self.tool_offsets, self.palm_local_offsets, self.palm_parent_kinematics = tool_frames(
            self.config.urdf_path, self.flange_kinematics, self.names, self.defaults, self.tool_config["palm_tcps"])
        self.kinematics = PalmKinematics(self.flange_kinematics, self.tool_offsets)
        try:
            self.module = load_backend().psi_r1_trajectory18_unchecked
        except (RuntimeError, AttributeError) as exc:
            raise RuntimeError("纸箱 demo 需要原生忽略碰撞仿真后端，不能退回普通碰撞模型。"
                "请运行 python demo/tcp_curve_tracking/build_no_collision.py；" + str(exc)) from exc
        self.lower = np.asarray(self.module.lower_bounds())
        self.upper = np.asarray(self.module.upper_bounds())
        np.testing.assert_array_equal(self.lower, self.base_module.lower_bounds())
        np.testing.assert_array_equal(self.upper, self.base_module.upper_bounds())
        if (list(self.module.joint_names()) != self.names or self.module.dimension() != 18
                or not hasattr(self.module, "BimanualTaskSpaceConstraint")):
            raise RuntimeError("原生仿真后端缺少匹配的双掌心约束接口，请重新构建")
        self.environment = vamp.Environment()
        artifact_fk = Kinematics(self.names, self.defaults, (folder / recipe["urdf"]).resolve(), recipe["end_effector"])
        for q in (self.home, self.home + .01):
            np.testing.assert_allclose(self.module.eefk(q), self.base_module.eefk(q), atol=1e-6)
            np.testing.assert_allclose(self.module.eefk(q), self.flange_kinematics.pose(0, q), atol=1e-5)
            np.testing.assert_allclose(artifact_fk.poses(q), self.flange_kinematics.poses(q), atol=1e-5)
            expected = [parent @ offset for parent, offset in
                        zip(self.palm_parent_kinematics.poses(q), self.palm_local_offsets)]
            np.testing.assert_allclose(self.kinematics.poses(q), expected, atol=1e-9)
        if not self.module.validate(self.home, self.environment, check_bounds=True):
            raise RuntimeError("录制末帧违反关节限位，不能修改或夹紧原始姿态后继续")
        self.source_collision_free = bool(self.base_module.validate(self.home, self.environment, check_bounds=True))
