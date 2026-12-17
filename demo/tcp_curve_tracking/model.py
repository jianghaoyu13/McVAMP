"""Shared PSI R1 assets, independent URDF FK and native task-space constraints."""

import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import vamp

from demo.dual_tcp_planning.config import ROOT, load_config
from demo.dual_tcp_planning.kinematics import Kinematics


def transform(t):
    return [*np.roll(Rotation.from_matrix(t[:3, :3]).as_quat(), 1), *t[:3, 3]]


class Model:
    def __init__(self, recorded=False, ignore_collisions=False):
        self.ignore_collisions = bool(ignore_collisions)
        self.config = load_config()
        self.robot_name = "psi_r1_trajectory18" if recorded else "psi_r1_waist18"
        self.module = getattr(vamp, self.robot_name)
        self.names = list(self.module.joint_names())
        folder = ROOT / "robot_artifacts/psi_r1" / ("trajectory_18dof" if recorded else "waist_18dof")
        recipe = json.loads((folder / "recipe.json").read_text())
        metadata = json.loads((folder / "metadata.json").read_text())
        if (metadata["joint_names"] != self.names or metadata["sphere_count"] != self.module.n_spheres()
                or self.module.dimension() != 18):
            raise RuntimeError(f"Installed {self.robot_name} module does not match robot artifact metadata")
        for item in metadata["inputs"]:
            if hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                raise RuntimeError(f"Robot artifact input changed: {item['path']}; regenerate/rebuild first")
        self.defaults = json.loads(self.config.defaults_path.read_text())["default_configuration"]
        self.defaults.update(recipe["default_configuration"])
        self.kinematics = Kinematics(self.names, self.defaults, self.config.urdf_path,
                                     self.config.data["robot"]["tcp_frames"])
        self.lower = np.asarray(self.module.lower_bounds())
        self.upper = np.asarray(self.module.upper_bounds())
        self.home = np.zeros(18, dtype=np.float32)
        self.environment = vamp.Environment()
        if not self.module.validate(self.home, self.environment, check_bounds=True):
            raise RuntimeError("The documented zero start is invalid; inspect the current model before planning")
        self.fingerprint = hashlib.sha256((folder / "metadata.json").read_bytes()).hexdigest()
        # Catch stale/incompatible wheels in addition to metadata input checks.
        for q in (self.home, self.home + .01):
            np.testing.assert_allclose(self.module.eefk(q), self.kinematics.pose(0, q), atol=1e-5)
        collision_urdf = (folder / recipe["urdf"]).resolve()
        links = ET.parse(collision_urdf).getroot().findall("link")
        sphere_defs = [(link.get("name"), c) for link in links for c in link.findall("collision")]
        sphere_fk = Kinematics(self.names, self.defaults, collision_urdf, [name for name, _ in sphere_defs])
        for q in (self.home, self.home + .01):
            expected = []
            for pose, (_, collision) in zip(sphere_fk.poses(q), sphere_defs):
                origin = collision.find("origin")
                center = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
                radius = float(collision.find("geometry/sphere").get("radius"))
                expected.append([*(pose[:3, :3] @ center + pose[:3, 3]), radius])
            actual = np.array([[*s.position, s.r] for s in self.module.fk(q)])
            expected = np.asarray(expected)
            rows, columns = linear_sum_assignment(cdist(expected, actual))
            np.testing.assert_allclose(expected[rows], actual[columns], atol=1e-5, rtol=0)
        # A documented bent-arm start avoids the fully extended zero-pose singularity.
        for name, value in {"left_arm_joint1": .6, "right_arm_joint1": -.6,
                            "left_arm_joint4": -1.05, "right_arm_joint4": 1.05}.items():
            self.home[self.names.index(name)] = value
        if not self.module.validate(self.home, self.environment, check_bounds=True):
            raise RuntimeError("Bent-arm demonstration start failed native validation")
        self.base_module, self.base_robot_name = self.module, self.robot_name
        if self.ignore_collisions:
            from .no_collision import BUILD, load_backend
            self.module = getattr(load_backend(), self.base_robot_name + "_unchecked")
            self.robot_name = self.base_robot_name + "_unchecked"
            self.fingerprint = hashlib.sha256((self.fingerprint + (BUILD / "manifest.json").read_text()).encode()).hexdigest()
            np.testing.assert_array_equal(self.module.lower_bounds(), self.lower)
            np.testing.assert_array_equal(self.module.upper_bounds(), self.upper)
            np.testing.assert_allclose(self.module.eefk(self.home), self.base_module.eefk(self.home), atol=1e-6)

    def configured_planner(self, planner):
        _, _, settings, simplify = vamp.configure_robot_and_planner_with_kwargs(self.base_robot_name, planner)
        return self.module, getattr(self.module, planner), settings, simplify

    def annotate_result(self, result):
        ignored = self.ignore_collisions
        result.metrics.update({"collision_mode": "disabled_simulation" if ignored else "sphere-only",
            "collision_check_status": "skipped" if ignored else "performed",
            "success_scope": "joint_limits_and_tcp_constraints" if ignored else "joint_limits_tcp_and_spheres"})
        if ignored:
            result.metrics["collision_violations"] = None
        result.request["collision_policy"] = {"ignore_collisions": ignored,
            "scope": "simulation only; self/environment/attachment collisions skipped" if ignored else "sphere model"}
        return result

    def settings(self, projection=False):
        cs = vamp.ConstraintSettings()
        cs.max_iterations = 100 if projection else 25
        cs.tolerance = 1e-10
        cs.descend_rate = .5 if projection else 1.
        cs.hold_satisfied_rows = False
        cs.perturbation_scale = .05
        return cs

    def pose_constraints(self, poses, position_tolerance, angle_tolerance, side, match_orientation=True,
                         free_tracking_position=False, free_orientation_sides=()):
        pos = position_tolerance / (12 * np.sqrt(3))
        angle = angle_tolerance / (12 * np.sqrt(3))
        bounds = [[pos] * 3 + ([angle] * 3 if (match_orientation or i != side) and i not in free_orientation_sides else [10.] * 3)
                  for i in range(2)]
        if free_tracking_position:
            bounds[side][:3] = [10.] * 3
        identity = [1., 0., 0., 0., 0., 0., 0.]
        # The generated float SO(3) logarithm can be undefined at an exactly
        # identity relative rotation. Evaluate around a nonzero log value instead;
        # shift its bounds by the same amount. Independent FK remains the oracle.
        references = []
        lower, upper = -np.asarray(bounds), np.asarray(bounds)
        for i, t in enumerate(poses):
            ref = t.copy()
            ref[:3, :3] = ref[:3, :3] @ Rotation.from_rotvec([.02, 0, 0]).as_matrix()
            references.append(transform(ref))
            lower[i, 3] -= .02
            upper[i, 3] -= .02
        return [self.module.TaskSpaceConstraint([identity] * 2, references, lower.tolist(), upper.tolist())]

    def segment_constraints(self, curve, segment, fixed_poses, side, position_tolerance,
                            angle_tolerance, match_orientation):
        # Put the task-space reference axes along the chord while preserving the
        # desired orientation by a fixed rotational offset on the tracked TCP.
        frame = segment.frame
        reference = np.eye(4)
        reference[:3, :3], reference[:3, 3] = frame, segment.start
        offset = np.eye(4)
        # Generated TSR kernels evaluate eef * rTe.inverse().
        bias = Rotation.from_rotvec([.02, 0, 0]).as_matrix()
        offset[:3, :3] = bias @ frame.T @ curve.orientation
        eps = position_tolerance / 6
        angle = angle_tolerance / (6 * np.sqrt(3))
        refs = []
        for t in fixed_poses:
            ref = t.copy()
            ref[:3, :3] = ref[:3, :3] @ bias
            refs.append(transform(ref))
        offsets = [[1., 0., 0., 0., 0., 0., 0.] for _ in range(2)]
        bounds = [[eps / np.sqrt(3)] * 3 + [angle] * 3 for _ in range(2)]
        lower = (-np.asarray(bounds)).tolist()
        upper = np.asarray(bounds).tolist()
        refs[side], offsets[side] = transform(reference), transform(offset)
        lower[side] = [-eps, -eps, -eps] + ([-angle] * 3 if match_orientation else [-10.] * 3)
        upper[side] = [float(np.linalg.norm(segment.end - segment.start)) + eps, eps, eps] + (
            [angle] * 3 if match_orientation else [10.] * 3)
        for i in range(2):
            lower[i][3] -= .02
            upper[i][3] -= .02
        return [self.module.TaskSpaceConstraint(offsets, refs, lower, upper)]

    def environment_for(self, obstacles):
        env = vamp.Environment()
        for obstacle in obstacles:
            env.add_sphere(vamp.Sphere(obstacle["center"], obstacle["radius"]))
        return env
