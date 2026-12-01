"""Dual-TCP IK through the generated robot's native C++ constraint projection."""

import numpy as np
from scipy.spatial.transform import Rotation

import vamp


class ProjectionIK:
    def __init__(self, module, kinematics, environment, home, settings):
        self.module = module
        self.kinematics = kinematics
        self.environment = environment
        self.home = home.copy()
        self.settings = settings
        self.lower = np.asarray(module.lower_bounds(), dtype=float)
        self.upper = np.asarray(module.upper_bounds(), dtype=float)
        if module.n_eef() != 2:
            raise ValueError("Dual-TCP IK requires a generated module with two end effectors")
        self.projection = vamp.ConstraintSettings()
        self.projection.method = getattr(vamp.ProjMethod, settings.get("method", "InnerLM"))
        self.projection.max_iterations = settings.get("max_iterations", 120)
        self.projection.tolerance = settings.get("projection_tolerance", 1e-8)
        self.projection.descend_rate = settings.get("descend_rate", 0.5)
        # Position-only IK must drop satisfied orientation rows from the Jacobian.
        self.projection.hold_satisfied_rows = False
        if (self.projection.max_iterations < 1 or self.projection.tolerance <= 0
                or self.projection.descend_rate <= 0 or settings["attempts"] < 1
                or settings["position_tolerance_m"] <= 0 or settings["orientation_tolerance_deg"] <= 0
                or settings.get("seed_perturbation", 0.2) <= 0):
            raise ValueError("IK iterations, attempts, tolerances, step size, and seed perturbation must be positive")

    def constraints(self, targets, match_orientation):
        if len(targets) != 2:
            raise ValueError("Exactly two TCP targets are required")
        references = []
        for target in targets:
            target = np.asarray(target, dtype=float)
            if target.shape != (4, 4) or not np.isfinite(target).all():
                raise ValueError("TCP targets must be finite 4 x 4 transforms")
            quaternion = Rotation.from_matrix(target[:3, :3]).as_quat()
            references.append([*np.roll(quaternion, 1), *target[:3, 3]])
        # A small region avoids driving the generated float rotation log to exactly
        # zero. Each half-width is well inside the final Euclidean/angle tolerance;
        # native convergence alone never bypasses the independent acceptance check.
        position = self.settings["position_tolerance_m"] / (4 * np.sqrt(3))
        angle = np.deg2rad(self.settings["orientation_tolerance_deg"]) / (4 * np.sqrt(3))
        upper = [position] * 3 + ([angle] * 3 if match_orientation else [np.pi] * 3)
        lower = (-np.array(upper)).tolist()
        identity = [1., 0., 0., 0., 0., 0., 0.]
        return [self.module.TaskSpaceConstraint([identity, identity], references,
                                                [lower, lower], [upper, upper])]

    def errors(self, q, targets):
        return [(float(np.linalg.norm(pose[:3, 3] - target[:3, 3])),
                 float(Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).magnitude()))
                for pose, target in zip(self.kinematics.poses(q), targets)]

    def acceptable(self, errors, match_orientation):
        return all(p <= self.settings["position_tolerance_m"] and (not match_orientation
                   or r <= np.deg2rad(self.settings["orientation_tolerance_deg"])) for p, r in errors)

    def seeds(self, start, attempts):
        rng = np.random.default_rng(self.settings["seed"])
        yield np.clip(start, self.lower, self.upper).astype(np.float32)
        for attempt in range(1, attempts):
            if attempt == 1 and not np.allclose(start, self.home):
                seed = self.home
            elif attempt < attempts * 0.75:
                # Nearby starts explore alternative redundant postures before
                # spending the remaining attempts on the complete joint range.
                scale = self.settings.get("seed_perturbation", 0.2)
                if attempt >= attempts * 0.5:
                    scale *= 3
                seed = start + rng.normal(0, scale, len(start))
            else:
                seed = rng.uniform(self.lower, self.upper)
            yield np.clip(seed, self.lower, self.upper).astype(np.float32)

    def solve(self, start, targets, match_orientation, attempts=None):
        attempts = self.settings["attempts"] if attempts is None else attempts
        if attempts < 1:
            raise ValueError("IK attempts must be positive")
        constraints = self.constraints(targets, match_orientation)
        start = np.asarray(start, dtype=np.float32)
        if (self.acceptable(self.errors(start, targets), match_orientation)
                and self.module.validate(start, self.environment, check_bounds=True)):
            return start.copy()
        candidates = []
        failed, inaccurate, colliding = 0, 0, 0
        for seed in self.seeds(start, attempts):
            try:
                q = np.asarray(self.module.project(seed, constraints, self.projection), dtype=np.float32)
            except ValueError:
                failed += 1
                continue
            if not np.isfinite(q).all() or not self.acceptable(self.errors(q, targets), match_orientation):
                inaccurate += 1
                continue
            if not self.module.validate(q, self.environment, check_bounds=True):
                colliding += 1
                continue
            candidates.append(q.copy())
        if candidates:
            # Prefer a nearby configuration among all valid projected solutions.
            span = self.upper - self.lower
            return min(candidates, key=lambda q: np.linalg.norm((q - start) / span))
        raise ValueError(f"Native C++ IK found no collision-free solution in {attempts} attempts: "
                         f"{failed} projections did not converge, {inaccurate} missed TCP tolerances, "
                         f"{colliding} failed collision/joint-limit checks. Adjust targets or increase IK attempts.")
