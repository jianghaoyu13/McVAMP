"""Bounded candidate search, native constrained planning, and playback audits.

Each Engine is private to one solve. Native constraints cache Jacobians and must
never be shared by concurrent requests. No unverified interpolation is published.
"""

from dataclasses import asdict, dataclass, field
import time

import numpy as np
from scipy.spatial.transform import Rotation
import vamp

from .curves import Curve

METHODS = ("mcvamp", "continuous_ik", "endpoint")


class Cancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class Options:
    ignore_collisions: bool = False
    side: int = 1
    position_tolerance: float = .003
    orientation_tolerance_deg: float = 2.
    match_orientation: bool = True
    planner: str = "rrtc"
    budget: int = 1500
    attempts: int = 12
    reconfiguration_attempts: int = 32
    candidates: int = 3
    backtracks: int = 4
    joint_step: float = .01
    max_chord: float = .02
    seed: int = 42
    reconfigure_at: float | None = None

    def __post_init__(self):
        if self.side not in (0, 1) or self.planner not in ("rrtc", "aorrtc"):
            raise ValueError("Choose left/right and rrtc/aorrtc")
        if not 0 < self.position_tolerance <= .02 or not 0 < self.orientation_tolerance_deg <= 10:
            raise ValueError("Tolerances must be positive (at most 20 mm and 10 degrees)")
        if min(self.budget, self.attempts, self.reconfiguration_attempts, self.candidates) < 1 or self.backtracks < 0:
            raise ValueError("Search budgets must be positive; backtracks must be nonnegative")
        if not 0 < self.joint_step <= .01 or not 0 < self.max_chord <= .05:
            raise ValueError("Audit joint step must be in (0, .01]; chord length in (0, .05]")
        if self.seed < 0 or not np.isfinite([self.position_tolerance, self.orientation_tolerance_deg,
                                           self.joint_step, self.max_chord]).all():
            raise ValueError("Settings must be finite; seed must be nonnegative")
        if self.reconfigure_at is not None and not 0 <= self.reconfigure_at <= 1:
            raise ValueError("Reconfiguration progress must be in [0, 1]")


@dataclass
class Result:
    method: str
    points: np.ndarray
    progress: np.ndarray
    segment_ids: np.ndarray
    errors: np.ndarray  # tracked metres, tracked radians, held metres, held radians
    metrics: dict
    request: dict
    obstacles: list
    events: list = field(default_factory=list)
    phases: np.ndarray | None = None  # 0: approach, 1: tracking


def dense_path(points, step):
    """Actual joint-linear playback samples; every emitted sample is audited."""
    points = np.asarray(points, dtype=np.float32)
    output = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        output.extend(a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:])
    return np.asarray(output, dtype=np.float32)


class Engine:
    def __init__(self, model, spec, options=None, obstacles=(), start=None, cancelled=lambda: False,
                 on_progress=lambda message: None):
        self.model, self.o = model, options or Options()
        if self.o.ignore_collisions != model.ignore_collisions:
            raise ValueError("规划请求与机器人后端的碰撞模式不一致")
        self.start = np.asarray(model.home if start is None else start, dtype=np.float32).copy()
        if self.start.shape != (18,) or not np.isfinite(self.start).all():
            raise ValueError("Start must contain 18 finite joint coordinates")
        self.fixed = model.kinematics.poses(self.start)
        self.curve = Curve(spec, self.fixed[self.o.side][:3, 3], self.fixed[self.o.side][:3, :3])
        self.segments = self.curve.subdivide(self.o.position_tolerance, self.o.max_chord)
        self.obstacles = [dict(x) for x in obstacles]
        self.env = model.environment_for(self.obstacles)
        self.cancelled, self.on_progress = cancelled, on_progress
        self.rng = np.random.default_rng(self.o.seed)
        self.sampler = model.module.halton()
        self.sampler.skip(self.o.seed * 4096)
        self.cs, self.ps = model.settings(), model.settings(projection=True)
        self.angle = np.deg2rad(self.o.orientation_tolerance_deg)
        self.timing = dict(projection_ms=0., planning_ms=0., validation_ms=0.)
        self.rejected = dict(projection=0, collision=0, constraints=0, planning=0)
        self.events = []
        self.backs = 0
        self._calls = 0

    def check_cancel(self):
        if self.cancelled():
            raise Cancelled("Request cancelled or superseded")

    def constraints(self, segment):
        return self.model.segment_constraints(self.curve, segment, self.fixed, self.o.side,
                                             self.o.position_tolerance, self.angle, self.o.match_orientation)

    def target_poses(self, s):
        poses = [t.copy() for t in self.fixed]
        poses[self.o.side] = self.curve.pose(s)
        return poses

    def pose_ok(self, q, poses, tight=False):
        errors = self.pose_errors(q, poses)
        factor = .2 if tight else 1.
        for i, (pos, angle) in enumerate(errors):
            if pos > self.o.position_tolerance * factor:
                return False
            if (i != self.o.side or self.o.match_orientation) and angle > self.angle * factor:
                return False
        return True

    def pose_errors(self, q, poses):
        return [(np.linalg.norm(t[:3, 3] - goal[:3, 3]),
                 Rotation.from_matrix(goal[:3, :3] @ t[:3, :3].T).magnitude())
                for t, goal in zip(self.model.kinematics.poses(q), poses)]

    def invalid_errors(self, errors):
        return ((errors[:, 0] > self.o.position_tolerance) | (errors[:, 2] > self.o.position_tolerance)
                | (errors[:, 3] > self.angle) | ((errors[:, 1] > self.angle) & self.o.match_orientation))

    def candidates(self, q, s, requirements=(), reconfigure=False):
        poses = self.target_poses(s) if not reconfigure else self.model.kinematics.poses(q)
        constraints = self.model.pose_constraints(poses, self.o.position_tolerance, self.angle,
                                                self.o.side, self.o.match_orientation or reconfigure)
        found = []
        began = time.perf_counter()
        try:
            attempts = self.o.reconfiguration_attempts if reconfigure else self.o.attempts
            for i in range(attempts):
                self.check_cancel()
                scale = (.6 if reconfigure else .08) * (1 + i / max(1, attempts - 1))
                seed = q if i == 0 else np.clip(q + self.rng.normal(0, scale, len(q)),
                                               self.model.lower, self.model.upper)
                try:
                    value = np.asarray(self.model.module.project(seed.astype(np.float32), constraints, self.ps))
                except ValueError:
                    self.rejected["projection"] += 1
                    continue
                if not np.isfinite(value).all() or not self.pose_ok(value, poses, tight=True):
                    self.rejected["projection"] += 1
                    continue
                if not self.model.module.validate(value, self.env, check_bounds=True):
                    self.rejected["collision"] += 1
                    continue
                if any(not self.model.module.satisfied(value, c, self.cs) for c in requirements):
                    self.rejected["constraints"] += 1
                    continue
                distance = np.linalg.norm(value - q)
                if reconfigure and distance < .15:
                    continue
                if any(np.linalg.norm(value - v) < .02 for v in found):
                    continue
                found.append(value.copy())
            span = self.model.upper - self.model.lower
            found.sort(key=lambda x: np.linalg.norm((x - q) / span), reverse=reconfigure)
            return found[:self.o.candidates]
        finally:
            self.timing["projection_ms"] += (time.perf_counter() - began) * 1000

    def connect(self, start, goal, constraints=None):
        self.check_cancel()
        began = time.perf_counter()
        projection_before = self.timing["projection_ms"]
        try:
            if np.max(np.abs(start - goal)) < 1e-7:
                return np.array([start, goal])
            module, planner, settings, simplify = self.model.configured_planner(self.o.planner)
            settings.max_iterations = settings.max_samples = self.o.budget
            tree = settings.rrtc if self.o.planner == "aorrtc" else settings
            tree.range, tree.dynamic_domain = .35, False
            if self.o.planner == "aorrtc":
                tree.max_iterations = tree.max_samples = self.o.budget
                settings.max_internal_iterations = self.o.budget
                settings.optimize = False
            kwargs = {} if constraints is None else {"constraints": constraints, "constraint_settings": self.cs}
            result = planner(start, goal, self.env, settings, self.sampler, **kwargs)
            if not result.solved:
                self.rejected["planning"] += 1
                return None
            simplify.max_iterations = 8
            path = module.simplify(result.path, self.env, simplify, self.sampler, **kwargs).path
            points = path.numpy().copy()
            if not (np.allclose(points[0], start, atol=1e-5) and np.allclose(points[-1], goal, atol=1e-5)):
                self.rejected["planning"] += 1
                return None
            return self.refine_projected_edges(points, constraints) if constraints is not None else points
        except ValueError:
            self.rejected["planning"] += 1
            return None
        finally:
            self.timing["planning_ms"] += ((time.perf_counter() - began) * 1000
                                           - (self.timing["projection_ms"] - projection_before))

    def refine_projected_edges(self, points, constraints):
        """Project additional native edge midpoints before joint-linear playback.

        Merely adding linear samples detects manifold drift but cannot repair it.
        Long posture-change edges need projected geometric refinement first.
        """
        output = [points[0]]
        began = time.perf_counter()

        def split(a, b, depth=0):
            self.check_cancel()
            if np.max(np.abs(b - a)) <= .025:
                output.append(b)
                return
            if depth >= 14:
                raise ValueError("Projected edge could not be refined continuously")
            middle = (a + b) / 2
            projected = np.asarray(self.model.module.project(middle.astype(np.float32), constraints, self.ps))
            if not np.isfinite(projected).all() or np.linalg.norm(projected - middle) > max(.1, np.linalg.norm(b - a)):
                raise ValueError("Midpoint projection left its local edge")
            split(a, projected, depth + 1)
            split(projected, b, depth + 1)

        try:
            for a, b in zip(points[:-1], points[1:]):
                split(a, b)
            return np.asarray(output, dtype=np.float32)
        finally:
            self.timing["projection_ms"] += (time.perf_counter() - began) * 1000

    def audit(self, points, segment=None, hold=None, enforce=True, approach=False):
        began = time.perf_counter()
        try:
            dense = dense_path(points, self.o.joint_step)
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
            progress, errors = [], []
            bounds_fail = collision_fail = constraint_fail = 0
            for i, q in enumerate(dense):
                self.check_cancel()
                poses = self.model.kinematics.poses(q)
                if approach:
                    s = 0.
                    pos_error = np.linalg.norm(poses[self.o.side][:3, 3] - self.curve.position(0))
                    targets = self.fixed
                elif hold is not None:
                    s = float(hold[0])
                    pos_error = max(np.linalg.norm(poses[self.o.side][:3, 3] - hold[1][self.o.side][:3, 3]),
                                    np.linalg.norm(poses[self.o.side][:3, 3] - self.curve.position(s)))
                    targets = self.fixed
                elif segment is not None:
                    s, pos_error = self.curve.nearest(poses[self.o.side][:3, 3], segment.a, segment.b)
                    targets = self.fixed
                else:
                    # Endpoint baseline has no ordered route; associate it with the
                    # reference by normalized joint arc length, explicitly in its report.
                    s = float(arc[i] / arc[-1]) if arc[-1] > 1e-9 else 0.
                    pos_error = np.linalg.norm(poses[self.o.side][:3, 3] - self.curve.position(s))
                    targets = self.fixed
                angle_errors = [Rotation.from_matrix(targets[j][:3, :3] @ poses[j][:3, :3].T).magnitude()
                                for j in range(2)]
                passive = 1 - self.o.side
                held_error = np.linalg.norm(poses[passive][:3, 3] - targets[passive][:3, 3])
                error = [pos_error, angle_errors[self.o.side], held_error, angle_errors[passive]]
                invalid = ((not approach and pos_error > self.o.position_tolerance) or held_error > self.o.position_tolerance
                           or angle_errors[passive] > self.angle
                           or (self.o.match_orientation and angle_errors[self.o.side] > self.angle))
                if hold is not None:
                    held_drift = self.pose_errors(q, hold[1])
                    invalid |= any(p > self.o.position_tolerance or r > self.angle for p, r in held_drift)
                constraint_fail += int(invalid)
                bounds_fail += int(np.any(q < self.model.lower) or np.any(q > self.model.upper))
                collision_fail += int(not self.model.module.validate(q, self.env, check_bounds=False))
                progress.append(s)
                errors.append(error)
            # Check actual interpolated edges as well as individual playback states.
            for a, b in zip(dense[:-1], dense[1:]):
                self.check_cancel()
                if not self.model.module.validate_motion(a, b, self.env, check_bounds=False):
                    collision_fail += 1
            if segment is not None:
                # Small projection noise is allowed, but substantial route reversal is not.
                physical_backtrack = (np.maximum.accumulate(progress) - progress) * np.linalg.norm(
                    segment.end - segment.start) / (segment.b - segment.a)
                constraint_fail += int(np.max(physical_backtrack) > self.o.position_tolerance)
            valid = bounds_fail == collision_fail == 0 and (constraint_fail == 0 or not enforce)
            return valid, dense, np.asarray(progress), np.asarray(errors), {
                "collision_violations": collision_fail, "bounds_violations": bounds_fail,
                "constraint_violations": constraint_fail}
        finally:
            self.timing["validation_ms"] += (time.perf_counter() - began) * 1000

    def solve(self, method="mcvamp"):
        """Plan to the world-frame curve start, then track without a posture jump."""
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        began = time.perf_counter()
        original = self.start.copy()
        approach = None
        need_approach = np.linalg.norm(self.fixed[self.o.side][:3, 3] - self.curve.position(0)) > 1e-6
        valid_start = self.model.module.validate(original, self.env, check_bounds=True)
        if need_approach and valid_start:
            self.on_progress("正在规划接近曲线起点…")
            held = self.model.pose_constraints(self.fixed, self.o.position_tolerance, self.angle,
                                              self.o.side, self.o.match_orientation, free_tracking_position=True)
            first = self.constraints(self.segments[0])
            for goal in self.candidates(original, 0., requirements=[first]):
                path = self.connect(original, goal, held)
                if path is None:
                    continue
                checked = self.audit(path, approach=True)
                if checked[0] and self.pose_ok(goal, self.target_poses(0), tight=True):
                    approach = checked
                    self.start = goal.copy()
                    break
        approach_ms = (time.perf_counter() - began) * 1000
        if need_approach and valid_start and approach is None:
            stationary = self.audit([original], approach=True)
            result = Result(method, stationary[1], stationary[2], np.full(len(stationary[1]), -2), stationary[3],
                            {"success": False, "completed": False, "reason": "无法规划到曲线起点；未开始跟踪，机器人保持原位",
                             "completion_fraction": 0., "failure_segment": None, "failure_frame": 0,
                             "failure_progress": None, "position_rms_mm": None, "position_max_mm": None,
                             "orientation_max_deg": None, "held_position_max_mm": float(stationary[3][:, 2].max() * 1000),
                             "held_orientation_max_deg": float(np.rad2deg(stationary[3][:, 3].max())),
                             "states": len(stationary[1]), "segments": len(self.segments), "backtracks": self.backs,
                             "joint_motion_rad": dict.fromkeys(self.model.names, 0.), "waist_motion_rad": 0., "arm_motion_rad": 0.,
                             "max_playback_joint_step_rad": 0., "rejected_candidates": self.rejected,
                             **stationary[4], **self.timing, "collision_mode": "sphere-only", "mesh_check_status": "skipped",
                             "reference_association": "tracking not started", "audit_joint_step_rad": self.o.joint_step,
                             "curve_approximation_bound_mm": max(s.chord_error_bound for s in self.segments) * 1000},
                            {}, self.obstacles, [])
        else:
            self.on_progress("已到达曲线起点，开始跟踪…")
            result = self._solve_tracking(method)
            result.phases = np.full(len(result.points), int(valid_start), dtype=np.int8)
            if approach is not None:
                prefix = approach[1][:-1]
                result.points = np.concatenate((prefix, result.points))
                result.progress = np.r_[np.zeros(len(prefix)), result.progress]
                result.segment_ids = np.r_[np.full(len(prefix), -2, dtype=int), result.segment_ids]
                result.errors = np.concatenate((approach[3][:-1], result.errors))
                result.phases = np.r_[np.zeros(len(prefix), dtype=np.int8), result.phases]
                if result.metrics["failure_frame"] is not None:
                    result.metrics["failure_frame"] += len(prefix)
                result.events.insert(0, {"type": "approach_completed", "tracking_start_frame": len(prefix)})
        if result.phases is None:
            result.phases = np.zeros(len(result.points), dtype=np.int8)
        tracking = np.flatnonzero(result.phases == 1)
        if not len(tracking):
            for metric in ("position_rms_mm", "position_max_mm", "orientation_max_deg"):
                result.metrics[metric] = None
        movement = np.abs(np.diff(result.points, axis=0)).sum(axis=0)
        result.metrics.update({"approach_completed": bool(valid_start and (not need_approach or approach is not None)),
                               "tracking_started": bool(len(tracking)),
                               "tracking_start_frame": int(tracking[0]) if len(tracking) else None,
                               "approach_states": int(np.count_nonzero(result.phases == 0)),
                               "tracking_states": int(len(tracking)), "states": len(result.points),
                               "max_playback_joint_step_rad": float(np.abs(np.diff(result.points, axis=0)).max()) if len(result.points) > 1 else 0.,
                               "held_position_max_mm": float(result.errors[:, 2].max() * 1000),
                               "held_orientation_max_deg": float(np.rad2deg(result.errors[:, 3].max())),
                               "approach_ms": approach_ms, "total_ms": (time.perf_counter() - began) * 1000,
                               "joint_motion_rad": dict(zip(self.model.names, movement.tolist())),
                               "waist_motion_rad": float(movement[:4].sum()), "arm_motion_rad": float(movement[4:].sum())})
        result.request.update({"curve": self.curve.spec.to_dict(), "options": asdict(self.o), "start": original.tolist(),
                               "pipeline": "approach_then_tracking",
                               "model_sha256": self.model.fingerprint, "robot": self.model.robot_name, "joint_names": self.model.names})
        self.start = original
        return self.model.annotate_result(result)

    def _solve_tracking(self, method="mcvamp"):
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        began = time.perf_counter()
        self.check_cancel()
        chunks = []
        reason, complete, failure_segment = "", False, None
        try:
            if not self.model.module.validate(self.start, self.env, check_bounds=True):
                reason = "Start is in collision or outside joint limits"
            elif np.linalg.norm(self.curve.position(0) - self.model.kinematics.pose(self.o.side, self.start)[:3, 3]) > self.o.position_tolerance:
                reason = "接近路径未达到曲线起点容差，已停止跟踪"
            elif method == "endpoint":
                for goal in self.candidates(self.start, 1.):
                    path = self.connect(self.start, goal)
                    if path is None:
                        continue
                    audit = self.audit(path, enforce=False)
                    if audit[0]:
                        chunks = [(audit, -1)]
                        complete = True
                        break
                reason = "Endpoint reached; route constraints evaluated separately" if complete else "No valid endpoint path found"
            else:
                chunks, complete, reason, failure_segment = self.follow_route(self.start, 0, method)
            if complete and self.o.reconfigure_at is not None:
                if method == "endpoint":
                    complete = False
                    reason = "Endpoint baseline does not perform the requested fixed-TCP reconfiguration"
                else:
                    chunks, complete, reason = self.insert_reconfiguration(chunks, method)
            if complete and method != "endpoint" and not reason:
                reason = "All ordered curve segments passed the playback audit"
        except Cancelled:
            raise
        if not chunks:
            s = self.segments[0]
            chunks = [(self.audit([self.start], s), 0)]
        points = np.concatenate([c[0][1] if i == 0 else c[0][1][1:] for i, c in enumerate(chunks)])
        progress = np.concatenate([c[0][2] if i == 0 else c[0][2][1:] for i, c in enumerate(chunks)])
        errors = np.concatenate([c[0][3] if i == 0 else c[0][3][1:] for i, c in enumerate(chunks)])
        ids = np.concatenate([np.full(len(c[0][1]) - (i != 0), c[1], dtype=int) for i, c in enumerate(chunks)])
        violations = {key: sum(c[0][4][key] for c in chunks) for key in chunks[0][0][4]}
        success = complete and all(value == 0 for value in violations.values())
        invalid_states = self.invalid_errors(errors)
        invalid_indices = np.flatnonzero(invalid_states)
        failure_frame = int(invalid_indices[0]) if len(invalid_indices) else (len(points) - 1 if not complete else None)
        # A closed endpoint-only task must not claim to have traversed an entire loop.
        if method == "endpoint" and progress[-1] < .999:
            success = False
            failure_frame = 0
        if not success and failure_frame is None:
            failure_frame = len(points) - 1
        movement = np.abs(np.diff(points, axis=0)).sum(axis=0)
        metrics = {"success": bool(success), "completed": bool(complete), "reason": reason,
                   "completion_fraction": 1. if complete and method != "endpoint" else float(progress[-1]), "failure_segment": failure_segment,
                   "failure_frame": failure_frame,
                   "failure_progress": float(progress[failure_frame]) if failure_frame is not None else None,
                   "position_rms_mm": float(np.sqrt(np.mean(errors[:, 0] ** 2)) * 1000),
                   "position_max_mm": float(errors[:, 0].max() * 1000),
                   "orientation_max_deg": float(np.rad2deg(errors[:, 1].max())),
                   "held_position_max_mm": float(errors[:, 2].max() * 1000),
                   "held_orientation_max_deg": float(np.rad2deg(errors[:, 3].max())),
                   "joint_motion_rad": dict(zip(self.model.names, movement.tolist())),
                   "waist_motion_rad": float(movement[:4].sum()), "arm_motion_rad": float(movement[4:].sum()),
                   "max_playback_joint_step_rad": float(np.abs(np.diff(points, axis=0)).max()) if len(points) > 1 else 0.,
                   "states": len(points), "segments": len(self.segments), "backtracks": self.backs,
                   "rejected_candidates": self.rejected, **violations, **self.timing,
                   "total_ms": (time.perf_counter() - began) * 1000,
                   "collision_mode": "sphere-only", "mesh_check_status": "skipped",
                   "audit_joint_step_rad": self.o.joint_step,
                   "curve_approximation_bound_mm": max(s.chord_error_bound for s in self.segments) * 1000,
                   "reference_association": "normalized joint arc length" if method == "endpoint" else "ordered segment, bounded nearest point"}
        return Result(method, points, progress, ids, errors, metrics,
                      {"curve": self.curve.spec.to_dict(), "options": asdict(self.o),
                       "start": self.start.tolist(), "model_sha256": self.model.fingerprint,
                       "robot": self.model.robot_name, "joint_names": self.model.names}, self.obstacles, self.events)

    def follow_route(self, initial, start_index, method):
        # Explicit bounded DFS avoids a recursion limit on finely divided curves.
        stack, chunks, best = [], [], []
        index, q = start_index, initial
        while index < len(self.segments):
            self.check_cancel()
            segment = self.segments[index]
            local_index = index - start_index
            label = {"mcvamp": "McVAMP 约束规划", "continuous_ik": "连续 IK", "endpoint": "仅终点规划"}[method]
            self.on_progress(f"{label}：正在跟踪第 {index + 1}/{len(self.segments)} 段")
            constraints = self.constraints(segment)
            if len(stack) <= local_index:
                following = self.constraints(self.segments[index + 1]) if index + 1 < len(self.segments) else None
                requirements = [constraints] + ([following] if following else [])
                stack.append(iter(self.candidates(q, segment.b, requirements=requirements)))
            advanced = False
            if self.model.module.satisfied(q, constraints, self.cs):
                for goal in stack[local_index]:
                    path = self.connect(q, goal, constraints) if method == "mcvamp" else np.array([q, goal])
                    if path is None:
                        continue
                    audit = self.audit(path, segment)
                    if not audit[0]:
                        self.rejected["constraints"] += 1
                        continue
                    chunks.append((audit, index))
                    q, index = goal, index + 1
                    if len(chunks) > len(best):
                        best = list(chunks)
                    advanced = True
                    break
            if advanced:
                continue
            if index == start_index or self.backs >= self.o.backtracks:
                frontier = start_index + len(best)
                reason = f"No validated continuation at segment {frontier}; search budget exhausted (not a proof of infeasibility)"
                return best, False, reason, frontier
            stack.pop()
            index -= 1
            chunks.pop()
            q = initial if index == start_index else chunks[-1][0][1][-1]
            self.backs += 1
        return chunks, True, "", None

    def insert_reconfiguration(self, chunks, method):
        # Use a curve vertex, then replan the remainder from the new posture.
        vertices = [0.] + [segment.b for segment in self.segments]
        vertex = min(range(len(vertices)), key=lambda i: abs(vertices[i] - self.o.reconfigure_at))
        prefix = chunks[:vertex]
        q, s = (prefix[-1][0][1][-1] if prefix else self.start), vertices[vertex]
        sid = max(0, vertex - 1)
        poses = self.model.kinematics.poses(q)
        constraints = self.model.pose_constraints(poses, self.o.position_tolerance, self.angle, self.o.side, True)
        requirements = [self.constraints(self.segments[vertex - 1])] if vertex > 0 else []
        if vertex < len(self.segments):
            requirements.append(self.constraints(self.segments[vertex]))
        for goal in self.candidates(q, s, requirements=requirements, reconfigure=True):
            path = self.connect(q, goal, constraints) if method == "mcvamp" else np.array([q, goal])
            if path is None:
                continue
            held = self.audit(path, hold=(s, poses))
            if not held[0]:
                continue
            suffix, solved, _, _ = self.follow_route(goal, vertex, method)
            if not solved:
                continue
            self.events.append({"type": "fixed_tcp_reconfiguration", "progress": s,
                                "joint_distance_rad": float(np.linalg.norm(goal - q)),
                                "resumed_from_new_posture": True})
            return prefix + [(held, sid)] + suffix, True, "Curve and fixed-TCP reconfiguration passed"
        self.events.append({"type": "reconfiguration_failed", "progress": s})
        return prefix, False, "Curve solved, but no validated fixed-TCP reconfiguration found within budget"
