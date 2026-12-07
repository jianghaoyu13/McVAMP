"""Headless batch runner; every input receives an explicit independent status."""

import hashlib
from contextlib import nullcontext
import json
import signal
import threading
import time
from pathlib import Path

import yaml
import numpy as np

from replanning.engine import compare
from replanning.limits import load_limits
from replanning.mesh import Cancelled, MeshClient, check_cancel
from replanning.model import NativeModel, sha_from_source
from replanning.reports import output_directory, save_case, write_json, write_summary
from replanning.objective import Objective


def run_batch(catalog, args):
    cap = getattr(args, "max_goal_deviation_deg", 60.)
    objective = Objective(getattr(args, "objective", "short"), getattr(args, "goal_weight", .5),
                          np.deg2rad(cap) if cap != 0 else None)
    directory = output_directory(args.output)
    print(f"REPORT_DIR={directory}", flush=True)
    cancel = threading.Event()
    old = signal.signal(signal.SIGTERM, lambda *_: cancel.set())
    reports = []
    collision_mode = args.collision_mode
    metadata = {"status": "running", "output": str(directory), "load_errors": catalog.errors,
                "limits": {}, "created_unix_s": time.time(), "collision_mode": collision_mode,
                "mesh_check_status": "skipped" if collision_mode == "sphere-only" else "performed"}
    metadata["objective"] = objective.as_dict()
    names = args.trajectory or list(catalog.trajectories)
    reference = None
    if args.reference:
        reference = json.loads(Path(args.reference).read_text())["full_start"]
    def progress(message):
        write_json(directory / "progress.json", {"message": message, "completed": len(reports), "total": len(names)})
    try:
        model = NativeModel()
        limits = load_limits()
        metadata.update(model_hash=model.hash, model=model.provenance,
                        limits={"sha256": limits.source_hash, "names": list(limits.names), **{
                            k: getattr(limits, k).tolist() for k in ("lower", "upper", "velocity", "acceleration", "jerk")}})
        # Sphere-only runs never launch the fine-check worker or require Coal.
        with (MeshClient(cancel, args.mesh_python) if collision_mode == "full" else nullcontext(None)) as mesh:
            metadata["mesh_checker"] = mesh.info if mesh is not None else {"status": "skipped"}
            for name in names:
                check_cancel(cancel)
                progress(f"{name}：开始")
                print(f"[{len(reports) + 1}/{len(names)}] {name}", flush=True)
                try:
                    source_bytes = (Path(args.trajectory_dir) / name).read_bytes()
                    snapshot = yaml.load(source_bytes, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
                    if sha_from_source(snapshot) != sha_from_source(catalog.trajectories[name].source):
                        raise RuntimeError("输入文件在加载后发生改变，请重新发起实验")
                    report, curves, case = compare(catalog, name, model, mesh,
                        modes=("pose", "fixed") if args.goal_mode == "both" else (args.goal_mode,),
                        planners=tuple(args.planners), repeats=args.repeats, budget=args.budget,
                        reference=reference, cancel=cancel, progress=lambda msg: progress(f"{name}：{msg}"),
                        audit_only=args.audit, objective=objective)  # noqa: B023
                    report["input_file_sha256"] = hashlib.sha256(source_bytes).hexdigest()
                    report["mesh_checker"] = metadata["mesh_checker"]
                    save_case(directory, report, curves, case)
                except Cancelled:
                    raise
                except Exception as error:
                    report = {"file": name, "status": "error", "collision_mode": collision_mode,
                              "mesh_check_status": metadata["mesh_check_status"],
                              "reason": f"{type(error).__name__}: {error}"}
                    write_json(directory / (Path(name).stem + ".json"), report)
                reports.append(report)
                print(f"  {report['status']}", flush=True)
                write_summary(directory, reports, metadata)
        metadata["status"] = "complete"
    except (Cancelled, KeyboardInterrupt):
        metadata["status"] = "cancelled"
    except Exception as error:  # noqa: BLE001
        metadata.update(status="error", reason=f"{type(error).__name__}: {error}")
    finally:
        signal.signal(signal.SIGTERM, old)
        write_summary(directory, reports, metadata)
        progress(metadata["status"])
    print(json.dumps({"status": metadata["status"], "completed": len(reports), "total": len(names), "report": str(directory / "report.json")}, ensure_ascii=False), flush=True)
    return 1 if metadata["status"] == "error" or any(r["status"] == "error" for r in reports) else 0
