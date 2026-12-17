"""Ordered two-TCP recorded-pose tracking using the existing native TSR API."""

from dataclasses import asdict, replace
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .curves import CurveSpec
from .engine import Engine, Options, Result, dense_path
from .model import transform
from .recordings import RecordedReference, source_audit


class RecordedEngine(Engine):
    def __init__(self, model, name, options=None, obstacles=(), mode="dual", cancelled=lambda: False,
                 on_progress=lambda message: None, expected_sha256=None):
        reference = RecordedReference(model, name, mode, expected_sha256)
        opts = replace(options or Options(), side=reference.side)
        super().__init__(model, CurveSpec(kind="line"), opts, obstacles, reference.start, cancelled, on_progress)
        self.curve = reference
        self.on_progress("正在按录制 TCP 位姿自适应分段…")
        self.segments = reference.subdivide(opts.position_tolerance, opts.max_chord, self.angle, opts.match_orientation)
        self._constraints = {}
        self.ps.tolerance = 1e-11

    def target_poses(self, s):
        return self.curve.poses(s)

    def pose_ok(self, q, poses, tight=False):
        factor = .2 if tight else 1.
        return all(p <= self.o.position_tolerance * factor
                   and (a <= self.angle * factor or (i in self.curve.sides and not self.o.match_orientation))
                   for i, (p, a) in enumerate(self.pose_errors(q, poses)))

    def constraints(self, segment):
        if segment.index in self._constraints:
            return self._constraints[segment.index]
        targets = self.target_poses((segment.a + segment.b) / 2)
        refs, lower, upper = [], [], []
        for side, pose in enumerate(targets):
            # A symmetric narrow pose region encloses this short reference interval.
            # Nonzero rotational bias avoids the native logarithm singularity at I.
            ref = pose.copy()
            ref[:3, :3] = ref[:3, :3] @ Rotation.from_rotvec([.02, 0, 0]).as_matrix()
            refs.append(transform(ref))
            pos = self.o.position_tolerance * (.47 if side in self.curve.sides else .12) / np.sqrt(3)
            # Endpoint displacements can be concentrated along one axis. Use a box
            # around their actual envelope rather than a spherical radius per axis.
            samples = np.unique(np.r_[segment.a, segment.b, (segment.a + segment.b) / 2,
                self.curve.knots[(self.curve.knots > segment.a) & (self.curve.knots < segment.b)]])
            local = np.array([ref[:3, :3].T @ (self.target_poses(float(s))[side][:3, 3] - ref[:3, 3]) for s in samples])
            margin = self.o.position_tolerance * .06 / np.sqrt(3)
            lo, hi = local.min(axis=0) - margin, local.max(axis=0) + margin
            if side not in self.curve.sides:
                lo, hi = np.full(3, -pos), np.full(3, pos)
            rotations = np.array([Rotation.from_matrix(ref[:3, :3].T @ self.target_poses(float(s))[side][:3, :3]).as_rotvec() for s in samples])
            angular_margin = self.angle * .06 / np.sqrt(3)
            rlo, rhi = rotations.min(axis=0) - angular_margin, rotations.max(axis=0) + angular_margin
            if side in self.curve.sides and not self.o.match_orientation:
                rlo, rhi = np.full(3, -10.), np.full(3, 10.)
            lower.append([*lo, *rlo])
            upper.append([*hi, *rhi])
        identity = [1., 0., 0., 0., 0., 0., 0.]
        result = [self.model.module.TaskSpaceConstraint([identity] * 2, refs, lower, upper)]
        self._constraints[segment.index] = result
        return result

    def candidates(self, q, s, requirements=(), reconfigure=False):
        if reconfigure:
            yield from super().candidates(q, s, requirements, reconfigure)
            return
        targets = self.target_poses(s)
        constraints = self.model.pose_constraints(targets, self.o.position_tolerance * .1, self.angle * .1,
            self.o.side, self.o.match_orientation,
            free_orientation_sides=self.curve.sides if not self.o.match_orientation else ())
        constraints += [constraint for group in requirements for constraint in group]
        found = []
        for i in range(self.o.attempts):
            self.check_cancel()
            # Previous posture first, the recorded posture as an additional IK
            # seed, then bounded random retries. Every candidate is reprojected
            # and connected by the planner; source data is never published as a solve.
            seed = q if i == 0 else self.curve.configuration(s) if i == 1 else np.clip(
                q + self.rng.normal(0, .08 * (1 + i / self.o.attempts), len(q)), self.model.lower, self.model.upper)
            began = time.perf_counter()
            local_candidate = None
            try:
                value = np.asarray(self.model.module.project(np.asarray(seed, dtype=np.float32), constraints, self.ps))
                if (np.isfinite(value).all() and self.pose_ok(value, targets, tight=True)
                        and self.model.module.validate(value, self.env, check_bounds=True)
                        and all(self.model.module.satisfied(value, c, self.cs) for c in requirements)):
                    if all(np.linalg.norm(value - previous) > 1e-6 for previous in found):
                        local_candidate = value.copy()
                else:
                    self.rejected["constraints"] += 1
            except ValueError:
                self.rejected["projection"] += 1
            finally:
                self.timing["projection_ms"] += (time.perf_counter() - began) * 1000
            if local_candidate is not None:
                found.append(local_candidate)
                yield local_candidate
                if len(found) >= self.o.candidates:
                    return

    def errors_at(self, q, s):
        pairs = self.pose_errors(q, self.target_poses(s))
        side = self.o.side
        return np.array([*pairs[side], *pairs[1 - side]])

    def invalid_errors(self, errors):
        side, passive = self.o.side, 1 - self.o.side
        return ((errors[..., 0] > self.o.position_tolerance) | (errors[..., 2] > self.o.position_tolerance)
            | ((errors[..., 1] > self.angle) & (self.o.match_orientation or side not in self.curve.sides))
            | ((errors[..., 3] > self.angle) & (self.o.match_orientation or passive not in self.curve.sides)))

    def audit(self, points, segment=None, hold=None, enforce=True, approach=False):
        began = time.perf_counter()
        try:
            dense = dense_path(points, self.o.joint_step)
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
            fraction = arc / arc[-1] if arc[-1] > 1e-10 else np.linspace(0, 1, len(dense))
            progress = (segment.a + fraction * (segment.b - segment.a)) if segment is not None else fraction
            if hold is not None:
                progress = np.full(len(dense), hold[0])
            errors = np.array([self.errors_at(q, float(s)) for q, s in zip(dense, progress)])
            constraints = int(np.count_nonzero(self.invalid_errors(errors)))
            if hold is not None:
                constraints += sum(any(p > self.o.position_tolerance or a > self.angle
                                       for p, a in self.pose_errors(q, hold[1])) for q in dense)
            bounds = sum(bool(np.any(q < self.model.lower) or np.any(q > self.model.upper)) for q in dense)
            collisions = sum(not self.model.module.validate(q, self.env, check_bounds=False) for q in dense)
            collisions += sum(not self.model.module.validate_motion(a, b, self.env, check_bounds=False)
                              for a, b in zip(dense[:-1], dense[1:]))
            self.check_cancel()
            return (bounds == collisions == 0 and (constraints == 0 or not enforce), dense, progress, errors,
                    {"collision_violations": int(collisions), "bounds_violations": int(bounds), "constraint_violations": constraints})
        finally:
            self.timing["validation_ms"] += (time.perf_counter() - began) * 1000

    def solve(self, method="mcvamp"):
        began = time.perf_counter()
        result = self.original_result() if method == "original" else self._solve_tracking(method)
        # No approach: recorded mode always starts at this file's original q(0).
        result.phases = np.ones(len(result.points), dtype=np.int8)
        result.request.update({"recording": self.curve.metadata(), "scene": "recorded_" + self.curve.name[:-5],
            "pipeline": "recorded_initial_pose_then_tracking", "reference_clock": "original source timestamps",
            "options": asdict(self.o), "start": self.start.tolist(), "joint_names": self.model.names,
            "robot": self.model.robot_name, "model_sha256": self.model.fingerprint})
        result.request["playback"] = {"duration_s": self.curve.clip.duration,
            "clock": "original source timestamps scaled by viewer duration; controller timing unverified"}
        valid_start = bool(self.model.module.validate(self.start, self.env, check_bounds=True))
        if not valid_start and method != "original":
            result.phases[:] = 0
            for metric in ("position_rms_mm", "position_max_mm", "orientation_max_deg"):
                result.metrics[metric] = None
        result.metrics.update({"approach_completed": valid_start, "tracking_started": valid_start, "tracking_start_frame": 0,
            "approach_states": 0, "tracking_states": len(result.points) if valid_start or method == "original" else 0, "approach_ms": 0.,
            "reference_association": "ordered segment with shared source-time progress for both TCPs",
            "curve_approximation_bound_mm": None, "reference_interpolation": self.curve.metadata()["interpolation"],
            "source_audit": source_audit(self.curve, self.env), "controller_timing_verified": False,
            "total_ms": (time.perf_counter() - began) * 1000})
        # Both moving TCPs determine success, including in position-only mode.
        if method != "original" and np.any(self.invalid_errors(result.errors)):
            result.metrics["success"] = False
        result.metrics["tcp_errors"] = {}
        for side, name in ((0, "left"), (1, "right")):
            column = 0 if side == self.o.side else 2
            values = result.errors[result.phases == 1]
            result.metrics["tcp_errors"][name] = {
                "position_rms_mm": float(np.sqrt(np.mean(values[:, column] ** 2)) * 1000) if len(values) else None,
                "position_max_mm": float(values[:, column].max() * 1000) if len(values) else None,
                "orientation_max_deg": float(np.rad2deg(values[:, column + 1].max())) if len(values) else None}
        return self.model.annotate_result(result)

    def original_result(self):
        # Original playback is an inspection baseline, even when this model rejects it.
        points, progress = [self.curve.q[0]], [0.]
        for i, (a, b) in enumerate(zip(self.curve.q[:-1], self.curve.q[1:])):
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / self.o.joint_step)))
            for t in np.linspace(0, 1, n + 1)[1:]:
                points.append(a + t * (b - a))
                progress.append(self.curve.knots[i] + t * (self.curve.knots[i + 1] - self.curve.knots[i]))
        points, progress = np.asarray(points, dtype=np.float32), np.asarray(progress)
        errors = np.array([self.errors_at(q, float(s)) for q, s in zip(points, progress)])
        bounds = np.array([np.any(q < self.model.lower) or np.any(q > self.model.upper) for q in points])
        collisions = np.array([not self.model.module.validate(q, self.env, check_bounds=False) for q in points])
        for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
            if not self.model.module.validate_motion(a, b, self.env, check_bounds=False):
                collisions[i + 1] = True
        invalid = np.flatnonzero(bounds | collisions | self.invalid_errors(errors))
        motion = np.abs(np.diff(points, axis=0)).sum(axis=0)
        metrics = {"success": not len(invalid), "completed": True, "reason": "原始关节记录回放；保留原值，未通过模型检查的位置仍可查看",
            "completion_fraction": 1., "failure_segment": None, "failure_frame": int(invalid[0]) if len(invalid) else None,
            "failure_progress": float(progress[invalid[0]]) if len(invalid) else None,
            "position_rms_mm": float(np.sqrt(np.mean(errors[:, 0] ** 2)) * 1000),
            "position_max_mm": float(errors[:, 0].max() * 1000), "orientation_max_deg": float(np.rad2deg(errors[:, 1].max())),
            "held_position_max_mm": float(errors[:, 2].max() * 1000), "held_orientation_max_deg": float(np.rad2deg(errors[:, 3].max())),
            "states": len(points), "segments": len(self.segments), "backtracks": 0,
            "joint_motion_rad": dict(zip(self.model.names, motion.tolist())), "waist_motion_rad": float(motion[:4].sum()),
            "arm_motion_rad": float(motion[4:].sum()), "max_playback_joint_step_rad": float(np.abs(np.diff(points, axis=0)).max()),
            "bounds_violations": int(bounds.sum()), "collision_violations": int(collisions.sum()),
            "constraint_violations": int(np.count_nonzero(self.invalid_errors(errors))), "rejected_candidates": {},
            **self.timing, "collision_mode": "sphere-only", "mesh_check_status": "skipped", "audit_joint_step_rad": self.o.joint_step}
        return Result("original", points, progress, np.searchsorted([s.b for s in self.segments], progress).clip(0, len(self.segments) - 1),
            errors, metrics, {}, self.obstacles, [])


def engine_from_request(model, request, **kwargs):
    if request.get("recording"):
        info = request["recording"]
        return RecordedEngine(model, info["name"], Options(**request["options"]), request["obstacles"],
                              info["mode"], expected_sha256=info.get("sha256"), **kwargs)
    return Engine(model, CurveSpec(**request["curve"]), Options(**request["options"]),
                  request["obstacles"], request["start"], **kwargs)
