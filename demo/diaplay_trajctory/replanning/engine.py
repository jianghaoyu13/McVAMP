"""Endpoint experiments. No collision rejection is relaxed to obtain a result."""

import time
import numpy as np
from scipy.spatial.transform import Rotation

from replanning.audit import audit_curve
from replanning.curves import smooth_path
from replanning.limits import ACTIVE_NAMES, load_limits
from replanning.mesh import check_cancel
from replanning.model import make_case, sha_from_source
from replanning.objective import Objective, curve_metrics, path_length


def sampler_for(model, case, offset=0):
    sampler = model.module.halton()
    sampler.skip(offset)
    return model.module.pin_sampler(sampler, list(case.active), case.start.astype(np.float32))


def endpoint_status(case, q, model, mesh):
    context = mesh.configure(case) if hasattr(mesh, "configure") else None
    values = case.expand(q)
    all_limits = load_limits()
    named = dict(zip(case.full_names, values))
    full = np.array([named[n] for n in all_limits.names])
    bounds = all_limits.position_violations(full, full)
    mesh_pairs = mesh.check(case.full_names, values[None])[0] if mesh is not None else None
    sphere_valid = bool(model.module.validate(q.astype(np.float32), model.environment, check_bounds=True))
    return {"position_violations": bounds, "mesh_pairs": mesh_pairs, "sphere_valid": sphere_valid,
            "mesh_policy_context": context, "mesh_check_status": "performed" if mesh is not None else "skipped",
            "mesh_calibration_status": "reference_geometry_pending_review" if mesh is not None else "not_checked",
            "rejection_reasons": (["joint_limits"] if bounds else []) + (["sphere_overlap"] if not sphere_valid else []) +
                                 (["mesh_reference_overlap_pending_review"] if mesh_pairs else [])}


def endpoint_valid(status):
    return not status["position_violations"] and not status["mesh_pairs"] and status["sphere_valid"]


def goal_candidates(case, mode, model, mesh, limits, cancel=None, seed=42, objective=None, diagnostics=None):
    objective = objective or Objective()
    diagnostics = diagnostics if diagnostics is not None else {}
    diagnostics.update(attempted=0, projection_failed=0, pose_rejected=0, deviation_rejected=0,
                       collision_rejected=0, duplicate=0, valid_solutions=0, retained=0)
    targets = model.poses(case.goal)
    if mode == "fixed":
        return [case.goal.copy()] if endpoint_valid(endpoint_status(case, case.goal, model, mesh)) else []
    module, vamp = model.module, model.vamp
    references = []
    for target in targets:
        references.append([*np.roll(Rotation.from_matrix(target[:3, :3]).as_quat(), 1), *target[:3, 3]])
    half = [.003 / (4 * np.sqrt(3))] * 3 + [np.deg2rad(2) / (4 * np.sqrt(3))] * 3
    identity = [1., 0., 0., 0., 0., 0., 0.]
    constraints = [module.TaskSpaceConstraint([identity, identity], references, [(-np.array(half)).tolist()] * 2, [half] * 2)]
    settings = vamp.ConstraintSettings()
    settings.method = vamp.ProjMethod.InnerLM
    settings.max_iterations, settings.tolerance, settings.hold_satisfied_rows = 120, 1e-8, False
    rng = np.random.default_rng(seed)
    pinned = sampler_for(model, case)
    active = [ACTIVE_NAMES.index(n) for n in case.active]
    locked = [i for i in range(18) if i not in active]
    lower, upper = limits.lower.copy(), limits.upper.copy()
    if objective.max_goal_deviation_rad is not None:
        lower = np.maximum(lower, case.goal - objective.max_goal_deviation_rad)
        upper = np.minimum(upper, case.goal + objective.max_goal_deviation_rad)
    if np.any(lower[active] > upper[active]):
        diagnostics["reason"] = "终点偏差范围与关节限位没有交集"
        return []
    goals = []
    for attempt in range(160):
        check_cancel(cancel)
        diagnostics["attempted"] += 1
        q = case.goal.copy()
        if attempt:
            if attempt == 1:
                seed_q = case.start
            elif attempt < 128:
                sigma = .04 if attempt < 32 else .12 if attempt < 64 else .3 if attempt < 96 else .6
                seed_q = case.goal + rng.normal(0., sigma, 18)
            else:
                seed_q = rng.uniform(lower, upper)
            q[active] = np.clip(seed_q, lower, upper)[active]
        try:
            if attempt or not all(p <= .003 and a <= np.deg2rad(2) for p, a in model.errors(q, targets)):
                q = np.asarray(module.project(q.astype(np.float32), constraints, pinned, settings), dtype=float)
        except ValueError:
            diagnostics["projection_failed"] += 1
            continue
        q[locked] = case.start[locked]
        if not np.isfinite(q).all() or not all(p <= .003 and a <= np.deg2rad(2) for p, a in model.errors(q, targets)):
            diagnostics["pose_rejected"] += 1
        elif not objective.allows_goal(q, case.goal):
            diagnostics["deviation_rejected"] += 1
        elif not endpoint_valid(endpoint_status(case, q, model, mesh)):
            diagnostics["collision_rejected"] += 1
        elif any(np.max(abs(q - previous)) < 1e-3 for previous in goals):
            diagnostics["duplicate"] += 1
        else:
            goals.append(q.copy())
    # Search all seeds before retaining eight: the earliest valid projection
    # need not have the best posture. This bound orders IK goals, not final paths.
    goals.sort(key=lambda q: path_length([case.start, q]) + objective.goal_weight * objective.goal_cost(q, case.goal))
    diagnostics.update(valid_solutions=len(goals), retained=min(8, len(goals)))
    if not goals:
        diagnostics["reason"] = "未找到满足 Pose、碰撞和终点偏差设置的有效解；未自动放宽偏差上限"
    return goals[:8]


def validate_candidate(case, path, mode, model, mesh, limits, cancel=None, progress=lambda _: None, objective=None):
    objective = objective or Objective()
    path = np.asarray(path, dtype=float).copy()
    if path.ndim != 2 or path.shape[1] != 18 or len(path) < 1:
        raise ValueError("规划结果维度错误")
    if np.max(abs(path[0] - case.start)) > 1e-5:
        raise ValueError("起点改变")
    path[0] = case.start
    locked = [i for i, n in enumerate(ACTIVE_NAMES) if n not in case.active]
    if np.max(abs(path[:, locked] - case.start[locked]), initial=0) > 1e-5:
        raise ValueError("锁定关节改变")
    path[:, locked] = case.start[locked]
    if mode == "fixed":
        if np.max(abs(path[-1] - case.goal)) > 1e-5:
            raise ValueError("固定关节终点误差超过 1e-5 rad")
        path[-1] = case.goal
    if not objective.allows_goal(path[-1], case.goal):
        raise ValueError("终点单关节偏差超过设置的硬上限")
    curve = smooth_path(path).retime(limits)
    errors = model.errors(curve.evaluate(curve.duration), model.poses(case.goal))
    if not all(p <= .003 and a <= np.deg2rad(2) for p, a in errors):
        raise ValueError("终点 TCP 未满足 3 mm / 2° 容差")
    for t in (0., curve.duration):
        if max(np.max(abs(curve.evaluate(t, d))) for d in (1, 2)) > 1e-6:
            raise ValueError("平滑后首末速度或加速度非零")
    audit = audit_curve(case, curve, model, mesh, limits, cancel, progress)
    if not audit["spatial_valid"] or not audit["dynamic_valid"]:
        raise ValueError("平滑后复核失败：" + str({k: audit[k] for k in
                         ("position_violations", "locked_error_rad", "sphere_rejected_samples", "native_rejected_edges", "mesh_pairs")}))
    return curve, {"duration_s": curve.duration, "tcp_errors": [{"position_m": p, "orientation_rad": a} for p, a in errors],
                   "joint_goal_error_rad": float(np.max(abs(curve.evaluate(curve.duration) - case.goal))),
                   "motion": curve_metrics(curve, case.goal, objective), "audit": audit}


def compare(catalog, name, model, mesh, modes=("pose", "fixed"), planners=("rrtc", "aorrtc"),
            repeats=3, budget=5000, reference=None, cancel=None, progress=lambda _: None, audit_only=False, objective=None):
    objective = objective or Objective()
    if repeats < 1 or budget < 1 or not set(modes) <= {"pose", "fixed"} or not set(planners) <= {"rrtc", "aorrtc"}:
        raise ValueError("无效的实验模式、规划器或预算")
    started = time.perf_counter()
    case = make_case(catalog, name, reference)
    collision_mode = "full" if mesh is not None else "sphere-only"
    limits = load_limits().select(ACTIVE_NAMES)
    if hasattr(model, "limits_hash") and limits.source_hash != model.limits_hash:
        raise RuntimeError("实验期间限值文件改变，请重新生成模型并发起新请求")
    report = {"schema_version": 3, "file": name, "context_hash": case.context_hash, "model_hash": model.hash,
              "objective": objective.as_dict(),
              "collision_mode": collision_mode, "mesh_check_status": "performed" if mesh is not None else "skipped",
              "limits_sha256": limits.source_hash, "input_sha256": sha_from_source(case.clip.source),
              "full_joint_names": list(case.full_names), "full_start": case.full_start.tolist(),
              "active_joints": list(case.active), "recorded_duration_s": case.clip.duration,
              "settings": {"modes": list(modes), "planners": list(planners), "repeats": repeats, "budget": budget,
                           "ik_seed": 42, "halton_offsets": [i * 4096 for i in range(repeats)],
                           "collision_mode": collision_mode},
              "scope": ("仅球模型验证，未进行 visual OBJ 精细复核。" if mesh is None else "球模型与 visual OBJ 精细复核。") +
                       "端点约束实验；不证明中间业务效果等价。无在线底盘、抓放、等待或并行时序。", "experiments": []}
    progress("原曲线区间极值与全路径碰撞审计")
    original = audit_curve(case, case.original, model, mesh, limits, cancel, progress)
    # Heads are fixed but still must satisfy the complete twenty-axis limits.
    all_limits = load_limits()
    named = dict(zip(case.full_names, case.full_start))
    heads = [n for n in all_limits.names if n not in ACTIVE_NAMES]
    head_limits = all_limits.select(heads)
    head_q = np.array([named[n] for n in heads])
    original["position_violations"] += head_limits.position_violations(head_q, head_q)
    original["spatial_valid"] &= not original["position_violations"]
    report["original_audit"] = original
    report["original_motion"] = curve_metrics(case.original, case.goal, objective)
    retimed = case.original.retime(limits)
    report["original_retimed"] = {"duration_s": retimed.duration, "scale": retimed.scale,
                                   "dynamic_utilization": retimed.ratios(limits),
                                   "spatial_valid": original["spatial_valid"],
                                   "collision_mode": collision_mode,
                                   "valid_baseline": original["spatial_valid"],
                                   "status": "valid" if original["spatial_valid"] else "invalid_spatial_baseline"}
    report["recorded_valid"] = original["spatial_valid"] and original["dynamic_valid"]
    report["start_status"] = endpoint_status(case, case.start, model, mesh)
    report["goal_status"] = endpoint_status(case, case.goal, model, mesh)
    curves = {}
    if audit_only:
        report["status"] = "audited_valid" if original["spatial_valid"] else "audit_rejected"
    else:
        for mode in modes:
            check_cancel(cancel)
            goals = []
            goal_search = {}
            ik_started = time.perf_counter()
            if endpoint_valid(report["start_status"]):
                progress(f"{mode}：多初值终点候选")
                goals = goal_candidates(case, mode, model, mesh, limits, cancel, 42, objective, goal_search)
            ik_s = time.perf_counter() - ik_started
            for planner_name in planners:
                experiment = {"mode": mode, "planner": planner_name, "ik_time_s": ik_s,
                              "valid_goal_candidates": len(goals), "goal_search": goal_search, "trials": []}
                report["experiments"].append(experiment)
                best = None
                best_rank = None
                for trial in range(repeats):
                    check_cancel(cancel)
                    trial_start = time.perf_counter()
                    item = {"trial": trial, "halton_offset": trial * 4096, "candidates": []}
                    experiment["trials"].append(item)
                    if not endpoint_valid(report["start_status"]):
                        item.update(status="start_rejected", reason=report["start_status"])
                    elif not goals:
                        item.update(status="goal_rejected" if mode == "fixed" else "ik_failed", reason=goal_search.get("reason"))
                    else:
                        for gi, goal in enumerate(goals):
                            check_cancel(cancel)
                            progress(f"{mode}/{planner_name} 第 {trial + 1}/{repeats} 次，候选 {gi + 1}/{len(goals)}")
                            candidate = {"goal_index": gi}
                            item["candidates"].append(candidate)
                            try:
                                module, planner, settings, simplify = model.vamp.configure_robot_and_planner_with_kwargs(
                                    "psi_r1_trajectory18", planner_name)
                                settings.max_iterations = settings.max_samples = budget
                                tree = settings.rrtc if planner_name == "aorrtc" else settings
                                tree.max_iterations = tree.max_samples = budget
                                if hasattr(tree, "dynamic_domain"):
                                    tree.dynamic_domain = False
                                if planner_name == "aorrtc":
                                    settings.max_internal_iterations = budget
                                if hasattr(settings, "optimize"):
                                    settings.optimize = planner_name == "aorrtc"
                                sampler = sampler_for(model, case, trial * 4096)
                                calculation = time.perf_counter()
                                result = planner(case.start.astype(np.float32), goal.astype(np.float32), model.environment, settings, sampler)
                                if not result.solved:
                                    candidate.update(status="planning_failed", planning_time_s=time.perf_counter() - calculation)
                                    continue
                                before = path_length(result.path.numpy())
                                path = module.simplify(result.path, model.environment, simplify, sampler).path
                                after = path_length(path.numpy())
                                if after > before + max(1e-5, before * 1e-5):
                                    raise ValueError("原生简化增加了加权路径长度")
                                candidate.update(geometric_length_before=before, geometric_length_after=after)
                                candidate["planning_time_s"] = time.perf_counter() - calculation
                                try:
                                    curve, details = validate_candidate(case, path.numpy(), mode, model, mesh, limits, cancel, progress, objective)
                                except ValueError as error:
                                    candidate.update(status="smoothing_rejected", reason=str(error))
                                    continue
                                candidate.update(status="success", **details)
                                rank = objective.rank(details)
                                if best_rank is None or rank < best_rank:
                                    best = curve
                                    best_rank = rank
                                    experiment["best_metrics"] = details
                            except ValueError as error:
                                candidate.update(status="planning_failed", reason=str(error))
                        valid = [c for c in item["candidates"] if c["status"] == "success"]
                        item["status"] = "success" if valid else "candidates_failed"
                        if valid:
                            item["duration_s"] = min(c["duration_s"] for c in valid)
                            selected = min(valid, key=objective.rank)
                            item["selected_goal_index"] = selected["goal_index"]
                            item["selected_duration_s"] = selected["duration_s"]
                    item["compute_time_s"] = time.perf_counter() - trial_start
                durations = [t["duration_s"] for t in experiment["trials"] if t["status"] == "success"]
                experiment.update(success_rate=len(durations) / repeats,
                                  best_duration_s=min(durations) if durations else None,
                                  median_duration_s=float(np.median(durations)) if durations else None)
                if best is not None:
                    key = f"{mode}_{planner_name}"
                    curves[key] = best
                    experiment["selected_duration_s"] = best.duration
                    experiment["curve_key"] = key
                    experiment["recorded_speedup"] = case.clip.duration / best.duration if report["recorded_valid"] else None
                    experiment["retimed_speedup"] = retimed.duration / best.duration if original["spatial_valid"] else None
        report["status"] = "success" if curves else ("start_rejected" if not endpoint_valid(report["start_status"]) else "no_feasible_candidate")
    report["total_compute_time_s"] = time.perf_counter() - started
    return report, curves, case
