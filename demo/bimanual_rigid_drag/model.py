"""Existing PSI R1 artifact and an independent, full-URDF FK oracle."""

import hashlib
import json

import numpy as np
import vamp

from demo.dual_tcp_planning.config import ROOT, load_config
from demo.dual_tcp_planning.kinematics import Kinematics
from .tools import PalmKinematics, load_tools


class Model:
    def __init__(self, config_path=None):
        self.config = load_config()
        self.module = vamp.psi_r1_waist18
        folder = ROOT / "robot_artifacts/psi_r1/waist_18dof"
        recipe = json.loads((folder / "recipe.json").read_text())
        metadata = json.loads((folder / "metadata.json").read_text())
        self.names = list(self.module.joint_names())
        if (self.names != metadata["joint_names"] or self.module.dimension() != 18
                or self.module.n_eef() != 2 or self.module.n_spheres() != metadata["sphere_count"]):
            raise RuntimeError("PSI R1 原生模块与 waist_18dof artifact 不匹配，请重新构建安装")
        for item in metadata["inputs"]:
            if hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise RuntimeError(f"机器人模型已变化，请重新生成 artifact：{item['path']}")
        self.defaults = json.loads(self.config.defaults_path.read_text())["default_configuration"]
        self.defaults.update(recipe["default_configuration"])
        self.flange_kinematics = Kinematics(self.names, self.defaults, self.config.urdf_path,
                                            self.config.data["robot"]["tcp_frames"])
        (self.tool_config_path, self.tool_config, self.tool_offsets,
         self.palm_local_offsets, self.palm_parent_kinematics) = load_tools(
             self.config.urdf_path, self.flange_kinematics, self.names, self.defaults, config_path)
        self.kinematics = PalmKinematics(self.flange_kinematics, self.tool_offsets)
        # Also compare both TCPs with the collision artifact, whose mesh-free URDF
        # supplied the generated native kernels (not only native eefk's first TCP).
        artifact_fk = Kinematics(self.names, self.defaults, (folder / recipe["urdf"]).resolve(),
                                  recipe["end_effector"])
        self.home = np.array([self.tool_config["initial_joints"][name] for name in self.names], dtype=np.float32)
        self.lower = np.asarray(self.module.lower_bounds())
        self.upper = np.asarray(self.module.upper_bounds())
        self.environment = vamp.Environment()
        for q in (self.home, self.home + .01):
            np.testing.assert_allclose(self.module.eefk(q), self.flange_kinematics.pose(0, q), atol=1e-5)
            np.testing.assert_allclose(artifact_fk.poses(q), self.flange_kinematics.poses(q), atol=1e-5)
            expected = [parent @ offset for parent, offset in
                        zip(self.palm_parent_kinematics.poses(q), self.palm_local_offsets)]
            np.testing.assert_allclose(self.kinematics.poses(q), expected, atol=1e-9)
        if not self.module.validate(self.home, self.environment, check_bounds=True):
            raise RuntimeError("演示初始夹持姿态未通过碰撞或关节限位检查")
