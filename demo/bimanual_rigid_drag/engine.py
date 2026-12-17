"""Local native projection with immutable grasp geometry and audited joint edges."""

from dataclasses import dataclass
import time

import numpy as np
from scipy.spatial.transform import Rotation
import vamp


def quaternion(rotation):
    return np.roll(Rotation.from_matrix(rotation).as_quat(), 1)


def transform(pose):
    return [*quaternion(pose[:3, :3]), *pose[:3, 3]]


def checked_pose(pose):
    pose = np.asarray(pose, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-6)):
        raise ValueError("目标必须为有限的刚体位姿")
    return pose.copy()


def pose_error(actual, target):
    return np.array([np.linalg.norm(actual[:3, 3] - target[:3, 3]),
                     Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude()])


def interpolate_pose(start, end, fraction):
    result = np.eye(4)
    result[:3, 3] = start[:3, 3] + fraction * (end[:3, 3] - start[:3, 3])
    delta = Rotation.from_matrix(start[:3, :3].T @ end[:3, :3]).as_rotvec()
    result[:3, :3] = start[:3, :3] @ Rotation.from_rotvec(delta * fraction).as_matrix()
    return result


@dataclass(frozen=True)
class Options:
    position_tolerance: float = .003
    orientation_tolerance: float = np.deg2rad(2.)
    relative_position_tolerance: float = .001
    relative_orientation_tolerance: float = np.deg2rad(.5)
    translation_step: float = .005
    rotation_step: float = np.deg2rad(1.)
    max_joint_step: float = .025
    audit_joint_step: float = .005
    fps: float = 30.

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("容差、步长和刷新率必须为正数")
        if self.audit_joint_step > .005 or self.max_joint_step > .05:
            raise ValueError("验收步长不能超过 0.005 rad，显示步长不能超过 0.05 rad")


class Grasp:
    """Fixed object-to-TCP transforms, captured only at demonstration start."""

    def __init__(self, poses, rotation=None):
        self.home = np.eye(4)
        self.home[:3, 3] = (poses[0][:3, 3] + poses[1][:3, 3]) / 2
        if rotation is not None:
            self.home[:3, :3] = rotation
            self.home = checked_pose(self.home)
        self.offsets = tuple(np.linalg.inv(self.home) @ t for t in poses)
        self.relative = np.linalg.inv(poses[0]) @ poses[1]

    def targets(self, object_pose):
        return [object_pose @ offset for offset in self.offsets]

    def actual(self, poses):
        # Orientation comes from the actual left TCP and its fixed grasp offset;
        # the origin is exactly the actual TCP midpoint, including residual error.
        pose = poses[0] @ np.linalg.inv(self.offsets[0])
        pose[:3, 3] = (poses[0][:3, 3] + poses[1][:3, 3]) / 2
        return pose

    def error(self, poses):
        return pose_error(np.linalg.inv(poses[0]) @ poses[1], self.relative)


@dataclass
class Step:
    points: np.ndarray
    reason: str
    elapsed_ms: float
    relative_max: np.ndarray
    moved: bool = False


class Engine:
    """One worker owns this engine; native constraints are never shared with UI."""

    def __init__(self, model, options=None, grasp=None):
        self.model = model
        self.options = options or Options()
        self.grasp = grasp if grasp is not None else Grasp(model.kinematics.poses(model.home))
        self.inverse_tools = tuple(np.linalg.inv(t) for t in model.tool_offsets)
        # The compiled native bimanual kernel still operates on flange frames.
        # P_L^-1 P_R = X_L^-1 (F_L^-1 F_R) X_R, so transform the immutable
        # palm grasp back to the equivalent flange relation once, never per frame.
        self.flange_relative = model.tool_offsets[0] @ self.grasp.relative @ self.inverse_tools[1]
        self.settings = vamp.ConstraintSettings()
        self.settings.max_iterations = 100
        self.settings.tolerance = 1e-10
        self.settings.descend_rate = .5
        self.settings.hold_satisfied_rows = True

    def constraints(self, object_pose):
        # Evaluate the generated float SO(3) log away from identity. Bounds shift
        # with the reference; independent FK still checks the original targets.
        bias = Rotation.from_rotvec([.02, 0, 0]).as_matrix()
        references = []
        for target in self.flange_targets(object_pose):
            reference = target.copy()
            reference[:3, :3] = target[:3, :3] @ bias
            references.append(transform(reference))
        pos = min(5e-5, self.options.position_tolerance / 20)
        angle = min(1e-4, self.options.orientation_tolerance / 20)
        lower = np.array([-pos] * 3 + [-angle] * 3)
        upper = -lower
        lower[3] -= .02
        upper[3] -= .02
        identity = [1., 0., 0., 0., 0., 0., 0.]
        absolute = self.model.module.TaskSpaceConstraint(
            [identity] * 2, references, [lower.tolist()] * 2, [upper.tolist()] * 2)
        # Bimanual kernel uses actual_relative * reference.inverse(), whereas
        # absolute TSR uses reference.inverse() * actual. Pre-multiply the FULL
        # relative transform to shift only its rotational residual at the grasp.
        shift = np.eye(4)
        shift[:3, :3] = bias
        reference = shift @ self.flange_relative
        p = min(1e-5, self.options.relative_position_tolerance / 50)
        # Rotation error in this kernel couples into translation via grasp span.
        span = max(1., np.linalg.norm(self.flange_relative[:3, 3]),
                   *(np.linalg.norm(t[:3, 3]) for t in self.model.tool_offsets))
        a = min(8e-5, self.options.relative_orientation_tolerance / 50,
                self.options.relative_position_tolerance / (50 * span))
        lo = np.array([-p] * 3 + [-a] * 3)
        hi = -lo
        lo[3] -= .02
        hi[3] -= .02
        relative = self.model.module.BimanualTaskSpaceConstraint(transform(reference), lo.tolist(), hi.tolist())
        return [absolute, relative]

    def flange_targets(self, object_pose):
        return [palm @ inverse for palm, inverse in zip(self.grasp.targets(object_pose), self.inverse_tools)]

    def errors(self, q, target):
        poses = self.model.kinematics.poses(q)
        return (np.max([pose_error(a, b) for a, b in zip(poses, self.grasp.targets(target))], axis=0),
                self.grasp.error(poses))

    def audit(self, start, end, object_start, object_end):
        """Audit the joint-linear edge that connects two displayed states."""
        o, m = self.options, self.model
        count = max(2, int(np.ceil(np.max(np.abs(end - start)) / o.audit_joint_step)) + 1)
        fractions = np.linspace(0, 1, count)
        points = (start[None, :] + fractions[:, None] * (end - start)[None, :]).astype(np.float32)
        maximum = np.zeros(2)
        for f, q in zip(fractions, points):
            if not np.isfinite(q).all() or np.any(q < m.lower) or np.any(q > m.upper):
                return None, "关节超出限位", maximum
            if not m.module.validate(q, m.environment, check_bounds=True):
                return None, "运动受到碰撞限制", maximum
            goal, relative = self.errors(q, interpolate_pose(object_start, object_end, f))
            maximum = np.maximum(maximum, relative)
            if (not np.isfinite([*goal, *relative]).all()
                    or relative[0] > o.relative_position_tolerance
                    or relative[1] > o.relative_orientation_tolerance):
                return None, "双 TCP 相对位姿误差超限", maximum
            if goal[0] > o.position_tolerance or goal[1] > o.orientation_tolerance:
                return None, "中间运动未满足夹持目标", maximum
        for a, b in zip(points[:-1], points[1:]):
            if not m.module.validate_motion(a, b, m.environment, check_bounds=True):
                return None, "中间运动受到碰撞或限位限制", maximum
        return points, "跟随中", maximum

    def step(self, start, target):
        began = time.perf_counter()
        start = np.asarray(start, dtype=np.float32).copy()
        if start.shape != self.model.home.shape or not np.isfinite(start).all():
            raise ValueError("当前关节姿态必须为有限的 18 维向量")
        target = checked_pose(target)
        poses = self.model.kinematics.poses(start)
        actual = self.grasp.actual(poses)
        relative = self.grasp.error(poses)

        def result(points, reason, maximum=relative, moved=False):
            return Step(points, reason, (time.perf_counter() - began) * 1000, maximum, moved)

        o, m = self.options, self.model
        if (not np.isfinite(start).all() or not m.module.validate(start, m.environment, check_bounds=True)
                or relative[0] > o.relative_position_tolerance
                or relative[1] > o.relative_orientation_tolerance):
            return result(start[None], "当前姿态无效，请重置演示")
        error = pose_error(actual, target)
        goal_error, _ = self.errors(start, target)
        if (error[0] < .0002 and error[1] < np.deg2rad(.1)
                and goal_error[0] <= o.position_tolerance and goal_error[1] <= o.orientation_tolerance):
            return result(start[None], "已到达目标")
        fraction = min(1., o.translation_step / max(error[0], 1e-12),
                       o.rotation_step / max(error[1], 1e-12))
        reason = "局部求解未收敛，目标可能不可达或接近奇异位形"
        guard_failure = None
        # Bounded backtracking reduces large joint moves and rejects discontinuous
        # branches. It never jumps to a random seed or publishes an invalid prefix.
        for backtrack in range(7):
            waypoint = interpolate_pose(actual, target, fraction / 2 ** backtrack)
            try:
                q = np.asarray(m.module.project(start, self.constraints(waypoint), self.settings), dtype=np.float32)
            except ValueError:
                continue
            if not np.isfinite(q).all():
                continue
            if np.max(np.abs(q - start)) > o.max_joint_step:
                reason = "局部关节变化过大，可能接近奇异位形"
                continue
            points, message, maximum = self.audit(start, q, actual, waypoint)
            if points is None:
                guard_failure = message
                continue
            next_actual = self.grasp.actual(m.kinematics.poses(q))
            old_distance = error[0] + .1 * error[1]
            next_error = pose_error(next_actual, target)
            if next_error[0] + .1 * next_error[1] >= old_distance - 1e-7:
                reason = "局部求解无法继续接近目标"
                continue
            return result(points, "跟随中", maximum, True)
        return result(start[None], guard_failure or reason)
