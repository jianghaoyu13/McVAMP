"""Bounded dual-arm IK, VAMP planner dispatch, and trajectory validation."""

import json
import time

import numpy as np
from config import load_config
from kinematics import Kinematics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import vamp


class PlannerBackend:
    def __init__(self, config=None, preset_name=None):
        self.config = config or load_config()
        self.preset_name = preset_name or self.config.initial_poses["default"]
        preset = self.config.initial_poses["presets"][self.preset_name]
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
        self.home = np.array([self.defaults[n] for n in self.names], dtype=np.float32)
        self.kinematics = Kinematics(self.names, self.defaults, self.config.urdf_path,
                                     self.config.data["robot"]["tcp_frames"])
        self.lower = np.asarray(self.module.lower_bounds(), dtype=float)
        self.upper = np.asarray(self.module.upper_bounds(), dtype=float)
        self.arms = [[i for i, name in enumerate(self.names) if name.startswith(side + "_arm_")]
                     for side in ("left", "right")]
        self.environment = vamp.Environment()

    def example_configuration(self):
        values = dict(self.defaults)
        values.update(self.config.data["robot"]["example_joints"])
        return np.array([values[n] for n in self.names], dtype=np.float32)

    def errors(self, q, targets):
        return [(float(np.linalg.norm(pose[:3, 3] - target[:3, 3])),
                 float(Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).magnitude()))
                for pose, target in zip(self.kinematics.poses(q), targets)]

    def inverse(self, start, targets, match_orientation=None, attempts=None):
        if match_orientation is None:
            match_orientation = self.config.data["planning"]["match_orientation"]
        attempts = self.ik_settings["attempts"] if attempts is None else attempts
        rng = np.random.default_rng(self.ik_settings["seed"])
        best = None
        for attempt in range(attempts):
            candidate = np.array(start, dtype=float)
            for side, indices in enumerate(self.arms):
                seed = (start[indices] if attempt == 0 else self.home[indices] if attempt == 1
                        else rng.uniform(self.lower[indices], self.upper[indices]))
                seed = np.clip(seed, self.lower[indices] + 1e-7, self.upper[indices] - 1e-7)

                def residual(arm_q):
                    full = candidate.copy()
                    full[indices] = arm_q
                    pose = self.kinematics.pose(side, full)
                    error = list(pose[:3, 3] - targets[side][:3, 3])
                    if match_orientation:
                        error.extend(self.ik_settings["rotation_weight"] * Rotation.from_matrix(
                            targets[side][:3, :3] @ pose[:3, :3].T).as_rotvec())
                    # Tiny preference for the seed resolves redundancy without imposing a posture.
                    return np.r_[error, self.ik_settings["seed_weight"] * (arm_q - seed)]

                solution = least_squares(residual, seed, bounds=(self.lower[indices], self.upper[indices]),
                                         max_nfev=self.ik_settings["max_evaluations"], ftol=1e-8, xtol=1e-8, gtol=1e-8)
                candidate[indices] = solution.x
            candidate = candidate.astype(np.float32)
            errors = self.errors(candidate, targets)
            score = max(p for p, _ in errors) + (self.ik_settings["rotation_weight"] * max(r for _, r in errors) if match_orientation else 0)
            if best is None or score < best[0]:
                best = score, errors
            if all(p <= self.ik_settings["position_tolerance_m"] and (not match_orientation
                    or r <= np.deg2rad(self.ik_settings["orientation_tolerance_deg"])) for p, r in errors):
                if self.module.validate(candidate, self.environment, check_bounds=True):
                    return candidate
        detail = " / ".join(f"{p * 1000:.1f} mm, {np.rad2deg(r):.1f}°" for p, r in best[1])
        raise ValueError("No collision-free IK solution found within the configured attempts. "
                         "The target may be unreachable, orientation-limited, or self-colliding. "
                         f"Best attempt (left / right): {detail}")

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
