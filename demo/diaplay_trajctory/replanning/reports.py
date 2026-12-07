"""Portable reports, polynomial archives, and compatible trajectory YAML exports."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np
from scipy.interpolate import PPoly
import yaml

from data import ROOT
from replanning.curves import TimedCurve
from replanning.limits import ACTIVE_NAMES
from replanning.model import make_case


def output_directory(path=None):
    path = Path(path) if path else ROOT / "experiments/debug/replanning" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def save_case(directory, report, curves, case):
    stem = Path(report["file"]).stem
    for key, curve in curves.items():
        name = f"{stem}_{key}"
        np.savez_compressed(directory / (name + ".npz"), c=curve.poly.c, x=curve.poly.x,
                            duration=curve.duration, scale=curve.scale)
        times, q, v, a = curve.samples()
        full = case.expand(q)
        indices = [case.full_names.index(n) for n in case.clip.names]
        vi, ai = np.zeros((len(times), len(indices))), np.zeros((len(times), len(indices)))
        for j, n in enumerate(case.clip.names):
            if n in ACTIVE_NAMES:
                vi[:, j], ai[:, j] = v[:, ACTIVE_NAMES.index(n)], a[:, ACTIVE_NAMES.index(n)]
        source = {"joint_names": list(case.clip.names), "points": [
            {"time_from_start": float(t), "positions": values[indices].tolist(),
             "velocities": speed.tolist(), "accelerations": accel.tolist()}
            for t, values, speed, accel in zip(times, full, vi, ai)],
            "replanning": {"mode": key.split("_")[0], "model_hash": report["model_hash"],
                           "collision_mode": report.get("collision_mode", "full"),
                           "mesh_check_status": report.get("mesh_check_status", "performed"),
                           "limits_sha256": report["limits_sha256"], "input_sha256": report["input_sha256"],
                           "context_hash": report["context_hash"], "full_joint_names": list(case.full_names),
                           "objective": report.get("objective"),
                           "full_start": case.full_start.tolist(), "scope": report["scope"]}}
        (directory / (name + ".yaml")).write_text(yaml.safe_dump(source, allow_unicode=True, sort_keys=False))
    report["artifacts"] = {key: {"curve": f"{stem}_{key}.npz", "yaml": f"{stem}_{key}.yaml"} for key in curves}
    write_json(directory / (stem + ".json"), report)


def load_curve(path):
    with np.load(path, allow_pickle=False) as data:
        return TimedCurve(PPoly(data["c"], data["x"], extrapolate=False), float(data["duration"]), float(data["scale"]))


def write_summary(directory, reports, metadata):
    write_json(directory / "report.json", {**metadata, "results": reports})
    fields = ["file", "status", "collision_mode", "mesh_check_status", "mode", "planner", "recorded_duration_s", "retimed_duration_s", "baseline_valid",
              "success_rate", "best_duration_s", "median_duration_s", "recorded_speedup", "retimed_speedup",
              "compute_time_s", "planning_time_s", "tcp_position_error_m", "tcp_orientation_error_rad", "joint_goal_error_rad",
              "velocity_utilization", "acceleration_utilization", "jerk_utilization",
              "position_violations", "mesh_pair_count", "sphere_rejected_samples"]
    fields += ["priority", "selected_duration_s", "joint_path_length_rad", "weighted_path_length_rad",
               "weighted_goal_deviation_rad", "max_goal_deviation_rad", "max_joint_range_rad", "objective_cost"]
    with (directory / "report.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for report in reports:
            audit = report.get("original_audit", {})
            common = {"file": report["file"], "status": report["status"], "recorded_duration_s": report.get("recorded_duration_s"),
                      "collision_mode": report.get("collision_mode", "full"),
                      "mesh_check_status": report.get("mesh_check_status", "performed"),
                      "retimed_duration_s": report.get("original_retimed", {}).get("duration_s"),
                      "baseline_valid": report.get("original_retimed", {}).get("valid_baseline", False),
                      "compute_time_s": report.get("total_compute_time_s"),
                      "position_violations": ";".join(audit.get("position_violations", [])),
                      "mesh_pair_count": len(audit["mesh_pairs"]) if audit.get("mesh_pairs") is not None else None,
                      "sphere_rejected_samples": audit.get("sphere_rejected_samples")}
            common["priority"] = report.get('objective', {}).get('priority')
            for experiment in report.get("experiments") or [{}]:
                metrics = experiment.get("best_metrics", {})
                dynamic = metrics.get("audit", {}).get("dynamic_utilization", {})
                errors = metrics.get("tcp_errors", [])
                writer.writerow({**common, **{k: experiment.get(k) for k in fields if k in experiment},
                    "planning_time_s": sum(c.get("planning_time_s", 0.) for t in experiment.get("trials", []) for c in t["candidates"]),
                    "tcp_position_error_m": max((e["position_m"] for e in errors), default=None),
                    "tcp_orientation_error_rad": max((e["orientation_rad"] for e in errors), default=None),
                    "joint_goal_error_rad": metrics.get("joint_goal_error_rad"),
                    **{k: metrics.get('motion', {}).get(k) for k in ("joint_path_length_rad", "weighted_path_length_rad",
                        "weighted_goal_deviation_rad", "max_goal_deviation_rad", "max_joint_range_rad", "objective_cost")},
                    **{f"{k}_utilization": dynamic.get(k) for k in ("velocity", "acceleration", "jerk")}})


def estimate_combination(catalog, timeline, reports, model_hash, limits_hash):
    """Reuse exact-endpoint results only when their *complete* context matches."""
    rows = []
    for clip, states in zip(timeline.clips, timeline.configurations):
        case = make_case(catalog, clip.name, states[0])
        durations = []
        for report in reports:
            if (report.get("file") != clip.name or report.get("context_hash") != case.context_hash
                    or report.get("collision_mode", "full") != "full"
                    or report.get("model_hash") != model_hash or report.get("limits_sha256") != limits_hash
                    or tuple(report.get("active_joints", [])) != case.active):
                continue
            durations.extend(e.get("selected_duration_s", e["best_duration_s"]) for e in report.get("experiments", [])
                             if e["mode"] == "fixed" and e.get("best_duration_s") is not None)
        rows.append({"file": clip.name, "recorded_s": clip.duration,
                     "estimated_s": min(durations) if durations else clip.duration, "replaced": bool(durations)})
    return {"label": "已录制上身动作时间估算", "segments": rows,
            "recorded_s": sum(r["recorded_s"] for r in rows), "estimated_s": sum(r["estimated_s"] for r in rows),
            "complete_replacement": all(r["replaced"] for r in rows) and bool(rows),
            "seam_jump_max_rad": max((float(np.max(abs(s))) for s in timeline.seams), default=0.),
            "scope": "未替换片段仍计原录制时间，不代表全组合可行；接缝跳变未补过渡时间；不包含导航、抓放、等待或在线并行时序。"}
