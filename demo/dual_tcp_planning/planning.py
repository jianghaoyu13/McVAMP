"""Native projection IK, VAMP planner dispatch, and trajectory validation."""

import json
import time

import numpy as np
from config import ROOT, load_config
from ik import ProjectionIK
from kinematics import Kinematics

import vamp


class PlannerBackend:
    def __init__(self, config=None, preset_name=None):
        self.config = config or load_config()
        self.preset_name = preset_name or self.config.initial_poses["default"]
        preset = self.config.initial_poses["presets"][self.preset_name]
        self.preset = preset
        self.ik_settings = self.config.data["ik"]
        robot_name = preset["module"]
        if robot_name not in vamp.robots:
            raise RuntimeError(f"VAMP does not include {robot_name}. Build it using robot_description/psi_r1/README.md")
        self.module = getattr(vamp, robot_name)
        self.robot_name = robot_name
        self.names = list(self.module.joint_names())
        self.defaults = json.loads(self.config.defaults_path.read_text())["default_configuration"]
        if preset["zero_all_joints"]:
            self.defaults = dict.fromkeys(self.defaults, 0.0)
        self.collision_urdf_path = self.config.model_dir / "urdf/Psi_R1.spherized.urdf"
        self.collision_srdf_path = self.config.model_dir / "urdf/Psi_R1.srdf"
        if preset.get("artifact_variant"):
            folder = ROOT / "robot_artifacts" / preset["artifact_variant"]
            artifact = json.loads((folder / "recipe.json").read_text())
            metadata = json.loads((folder / "metadata.json").read_text())
            if (metadata["module"] != robot_name or metadata["dimension"] != self.module.dimension()
                    or metadata["sphere_count"] != self.module.n_spheres()):
                raise ValueError("Installed robot module does not match the artifact metadata. Rebuild and install the current wheel.")
            self.defaults.update(artifact["default_configuration"])
            self.collision_urdf_path = (folder / artifact["urdf"]).resolve()
            self.collision_srdf_path = (folder / artifact["srdf"]).resolve()
        self.defaults.update(preset.get("home_joints", {}))
        self.home = np.array([self.defaults[n] for n in self.names], dtype=np.float32)
        self.kinematics = Kinematics(self.names, self.defaults, self.config.urdf_path,
                                     self.config.data["robot"]["tcp_frames"])
        self.shared_joints = [i for i, name in enumerate(self.names)
                              if not name.startswith(("left_arm_", "right_arm_"))]
        self.environment = vamp.Environment()
        self.ik = ProjectionIK(self.module, self.kinematics, self.environment, self.home, self.ik_settings)

    def example_configuration(self):
        values = dict(self.defaults)
        values.update(self.config.data["robot"]["example_joints"])
        values.update(self.preset.get("example_joints", {}))
        return np.array([values[n] for n in self.names], dtype=np.float32)

    def errors(self, q, targets):
        return self.ik.errors(q, targets)

    def inverse(self, start, targets, match_orientation=None, attempts=None):
        if match_orientation is None:
            match_orientation = self.config.data["planning"]["match_orientation"]
        return self.ik.solve(start, targets, match_orientation, attempts)

    def solve(self, start, targets, planner_name=None, range_=None, budget=None,
              match_orientation=None, optimize=None):
        defaults = self.config.data["planning"]
        planner_name = planner_name or self.config.planners[defaults["default_planner"]]
        range_ = defaults["range"] if range_ is None else range_
        budget = defaults["budget"] if budget is None else budget
        match_orientation = defaults["match_orientation"] if match_orientation is None else match_orientation
        optimize = defaults["optimize"] if optimize is None else optimize
        if not self.module.validate(start, self.environment, check_bounds=True):
            raise ValueError("The current start violates joint limits or is self-colliding. Reset the robot.")
        started = time.perf_counter()
        goal = self.inverse(start, targets, match_orientation)
        ik_ms = (time.perf_counter() - started) * 1000
        module, planner, settings, simplify = vamp.configure_robot_and_planner_with_kwargs(self.robot_name, planner_name)
        settings.max_iterations = budget
        settings.max_samples = budget
        tree = settings.rrtc if planner_name == "aorrtc" else settings
        if hasattr(tree, "range"):
            tree.range = range_
        if hasattr(tree, "dynamic_domain"):
            tree.dynamic_domain = False
        if planner_name == "aorrtc":
            tree.max_iterations = budget
            tree.max_samples = budget
            settings.max_internal_iterations = budget
        if hasattr(settings, "optimize"):
            settings.optimize = optimize
        sampler = module.halton()
        started = time.perf_counter()
        if np.linalg.norm(goal - start) < 1e-6:
            points = np.repeat(np.asarray(start)[None, :], self.config.data["planning"]["playback_frames"], axis=0)
        else:
            result = planner(start, goal, self.environment, settings, sampler)
            if not result.solved:
                raise ValueError("IK succeeded, but no collision-free path was found within the budget. Increase the budget or adjust targets.")
            path = module.simplify(result.path, self.environment, simplify, sampler).path
            if not path.validate(self.environment):
                raise RuntimeError("The planned path failed collision validation")
            path.interpolate_to_n_states(max(self.config.data["planning"]["playback_frames"], len(path)))
            points = path.numpy().copy()
        if not all(module.validate(q, self.environment, check_bounds=True) for q in points):
            raise RuntimeError("Playback states failed collision or joint-limit validation")
        np.testing.assert_allclose(points[0], start, atol=1e-5)
        np.testing.assert_allclose(points[-1], goal, atol=1e-5)
        return {"points": points, "ik_ms": ik_ms, "planning_ms": (time.perf_counter() - started) * 1000,
                "errors": self.errors(goal, targets), "planner": planner_name}
