"""Non-overwriting reports with numeric trajectory arrays and explicit evidence."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np

from demo.dual_tcp_planning.config import ROOT
from .engine import Result


def output_directory(path=None):
    path = Path(path) if path else ROOT / "experiments/debug/tcp_curve_tracking" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_result(result, directory, name=None):
    directory = Path(directory)
    stem = name or result.method
    if not stem.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Report name must contain only letters, digits, underscores and hyphens")
    path = directory / f"{stem}.json"
    array_path = directory / f"{stem}.npz"
    if path.exists() or array_path.exists():
        raise FileExistsError(f"Report already exists: {path}")
    with array_path.open("xb") as stream:
        np.savez_compressed(stream, points=result.points, progress=result.progress,
                            segment_ids=result.segment_ids, errors=result.errors,
                            phases=result.phases if result.phases is not None else np.ones(len(result.points), dtype=np.int8))
    document = {"schema_version": 2, "method": result.method, "request": result.request,
                "obstacles": result.obstacles, "metrics": result.metrics, "events": result.events,
                "arrays": array_path.name,
                "limitations": ["Sphere model only; no mesh audit or physical calibration certificate",
                                "Finite-resolution joint-linear playback audit, not exact continuous certification",
                                "Geometric planning; playback speed is not a controller timing result",
                                "Curves are approximated by ordered bounded TSR segments",
                                "Comparisons do not isolate SIMD acceleration"]}
    if result.request["options"].get("ignore_collisions", False):
        document["limitations"][0] = "Simulation only: ALL collision checks skipped; success covers joint limits and TCP constraints only"
    with path.open("x") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
    from .motion import write_joint_report
    playback = result.request.get("playback", {})
    write_joint_report(result, directory, stem, playback.get("duration_s", 10.),
                       playback.get("common_states"), playback.get("movement_threshold_deg", .01))
    return path


def read_result(path):
    path = Path(path)
    doc = json.loads(path.read_text())
    array_path = (path.parent / doc["arrays"]).resolve()
    if array_path.parent != path.parent.resolve():
        raise ValueError("Trajectory arrays must be in the report directory")
    with np.load(array_path, allow_pickle=False) as data:
        return Result(doc["method"], data["points"].copy(), data["progress"].copy(),
                      data["segment_ids"].copy(), data["errors"].copy(), doc["metrics"],
                      doc["request"], doc["obstacles"], doc["events"],
                      data["phases"].copy() if "phases" in data else np.ones(len(data["points"]), dtype=np.int8))


def write_summary(rows, directory):
    """Include failures in success rates; timing distribution covers every attempt."""
    summaries = []
    for scene, method, collision_mode in sorted({(r["scene"], r["method"], r.get("collision_mode", "sphere-only")) for r in rows}):
        group = [r for r in rows if r["scene"] == scene and r["method"] == method
                 and r.get("collision_mode", "sphere-only") == collision_mode]
        timing = [r["total_ms"] for r in group]
        solved_times = [r["total_ms"] for r in group if r["success"]]
        summaries.append({"scene": scene, "method": method, "collision_mode": collision_mode, "attempts": len(group),
                          "successes": sum(r["success"] for r in group),
                          "success_rate": float(np.mean([r["success"] for r in group])),
                          "total_ms_median_all": float(np.median(timing)),
                          "total_ms_p95_all": float(np.percentile(timing, 95)),
                          "total_ms_median_success": float(np.median(solved_times)) if solved_times else None,
                          "total_ms_p95_success": float(np.percentile(solved_times, 95)) if solved_times else None})
    with (Path(directory) / "summary.json").open("x") as stream:
        json.dump(summaries, stream, indent=2, allow_nan=False)
    fields = ("scene", "method", "repeat", "seed", "success", "completed", "collision_mode", "collision_check_status", "success_scope", "approach_completed", "tracking_started",
              "approach_states", "tracking_states", "approach_ms", "completion_fraction",
              "position_rms_mm", "position_max_mm", "orientation_max_deg", "held_position_max_mm",
              "projection_ms", "planning_ms", "validation_ms", "total_ms", "failure_segment", "reason")
    with (Path(directory) / "attempts.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return summaries
