"""Analytic joint envelopes and resolution-documented whole-curve collision audits."""

import itertools
from collections import Counter

import numpy as np

from replanning.limits import ACTIVE_NAMES
from replanning.mesh import check_cancel
from replanning.collision_rules import CollisionRules
from replanning.mesh import SRDF_PATH
from data import URDF_PATH


def collision_times(curve, max_dt=.005, max_joint_step=.01):
    # A global analytic speed bound limits every joint's travel between checks.
    lo, hi = curve.extrema(1)
    speed = float(np.max(np.maximum(abs(lo), abs(hi))))
    dt = min(max_dt, max_joint_step / max(speed, 1e-12))
    knots = curve.poly.x * curve.scale
    return np.unique(np.r_[np.linspace(0, curve.duration, max(2, int(np.ceil(curve.duration / dt)) + 1)),
                           knots, (knots[:-1] + knots[1:]) / 2])


def audit_curve(case, curve, model, mesh, limits, cancel=None, progress=lambda _: None):
    context = mesh.configure(case) if hasattr(mesh, "configure") else None
    fine_check = mesh is not None
    rules = CollisionRules(URDF_PATH, SRDF_PATH, case.active, dict(zip(case.full_names, case.full_start))) if fine_check else None
    lower, upper = curve.extrema()
    violations = limits.position_violations(lower, upper)
    ratios = curve.ratios(limits)
    times = collision_times(curve)
    counts, first, sphere_counts, sphere_first, sphere_only = Counter(), {}, Counter(), {}, Counter()
    sphere_rejected = 0
    first_sphere = None
    endpoint_hits = {}
    endpoint_spheres = {}
    for label, t in (("start", 0.), ("goal", curve.duration)):
        q = curve.evaluate(t)
        endpoint_hits[label] = mesh.check(case.full_names, case.expand(q)[None])[0] if fine_check else None
        endpoint_spheres[label] = model.spheres.collisions(dict(zip(case.full_names, case.expand(q))))
    for offset in range(0, len(times), 64):
        check_cancel(cancel)
        ts = times[offset:offset + 64]
        qs = curve.evaluate(ts)
        hits = mesh.check(case.full_names, case.expand(qs)) if fine_check else [[] for _ in qs]
        for t, q, pairs in zip(ts, qs, hits):
            for pair in pairs:
                pair = tuple(pair)
                counts[pair] += 1
                if pair not in first:
                    poses = model.fk.poses(dict(zip(case.full_names, case.expand(q)))) if hasattr(model, "fk") else {}
                    first[pair] = {"time_s": float(t), "q": q.tolist(),
                                   "link_frame_positions_m": {n: poses[n][:3, 3].tolist() for n in pair if n in poses}}
            if not model.module.validate(q.astype(np.float32), model.environment, check_bounds=True):
                sphere_rejected += 1
                sphere_pairs = model.sphere_pairs(q) if hasattr(model, "sphere_pairs") else [
                    tuple(hit["pair"]) for hit in model.spheres.collisions(dict(zip(case.full_names, case.expand(q))))]
                mesh_pairs = {tuple(p) for p in pairs}
                for pair in sphere_pairs:
                    pair = tuple(pair)
                    sphere_counts[pair] += 1
                    sphere_first.setdefault(pair, float(t))
                    if fine_check and pair not in mesh_pairs:
                        sphere_only[pair] += 1
                if first_sphere is None:
                    first_sphere = {"time_s": float(t), "pairs": model.spheres.collisions(
                        dict(zip(case.full_names, case.expand(q))))}
        progress(f"碰撞审计 {min(offset + 64, len(times))}/{len(times)}")
    # Native swept joint edges supplement the point checks. Mesh is checked at
    # the documented finite resolution, not claimed as an exact CCD certificate.
    edge_failures = 0
    points = curve.evaluate(times)
    for a, b in itertools.pairwise(points):
        check_cancel(cancel)
        if not model.module.validate_motion(a.astype(np.float32), b.astype(np.float32), model.environment):
            edge_failures += 1
    locked = [i for i, n in enumerate(ACTIVE_NAMES) if n not in case.active]
    locked_error = float(np.max(np.maximum(abs(lower[locked] - case.start[locked]),
                                           abs(upper[locked] - case.start[locked])), initial=0))
    return {"configuration_joint_names": list(ACTIVE_NAMES),
            "position_violations": violations, "position_min": lower.tolist(), "position_max": upper.tolist(),
            "dynamic_utilization": ratios, "locked_error_rad": locked_error,
            "mesh_policy_context": context,
            "collision_mode": "full" if fine_check else "sphere-only",
            "mesh_check_status": "performed" if fine_check else "skipped",
            "mesh_calibration_status": "reference_geometry_pending_review" if fine_check else "not_checked",
            "mesh_pairs": [{"pair": list(p), "sample_count": n, "first": first[p], "classification": rules.describe(*p)} for p, n in sorted(counts.items())] if fine_check else None,
            "mesh_endpoints": endpoint_hits, "sphere_endpoints": endpoint_spheres,
            "sphere_rejected_samples": sphere_rejected, "sphere_first_rejection": first_sphere,
            "sphere_pairs": [{"pair": list(p), "sample_count": n, "first_time_s": sphere_first[p],
                              "mesh_clear_samples": sphere_only[p] if fine_check else None} for p, n in sorted(sphere_counts.items())],
            "native_rejected_edges": edge_failures, "checked_samples": len(times),
            "collision_resolution": {"max_dt_s": .005, "max_joint_travel_rad": .01,
                                     "includes_recorded_knots_and_midpoints": True, "exact_mesh_ccd": False},
            "spatial_valid": not violations and not counts and not sphere_rejected and not edge_failures and locked_error <= 1e-7,
            "dynamic_valid": all(r <= 1 + 1e-6 for r in ratios.values())}
