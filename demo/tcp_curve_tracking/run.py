"""PSI R1 TCP curve tracking: Viser, headless experiments and reproducible reports."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demo.tcp_curve_tracking.curves import Curve, CurveSpec, KINDS
from demo.tcp_curve_tracking.engine import Engine, METHODS, Options
from demo.tcp_curve_tracking.model import Model
from demo.tcp_curve_tracking.reports import output_directory, write_result, write_summary
from demo.tcp_curve_tracking.scenes import SCENES, obstacles_for, preset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--scene", nargs="+", choices=SCENES, default=["free"])
    parser.add_argument("--method", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--curve", choices=KINDS)
    parser.add_argument("--curve-json", help="JSON object containing CurveSpec fields")
    from demo.tcp_curve_tracking.recordings import available_recordings
    parser.add_argument("--recording", choices=available_recordings(), help="Load this recorded file and its original initial pose")
    parser.add_argument("--recording-mode", choices=("dual", "left", "right"), default="dual")
    parser.add_argument("--original", action="store_true", help="Also export original recorded playback")
    parser.add_argument("--ignore-collisions", action="store_true", help="Simulation only: skip all collision checks; retain bounds and TCP audits")
    parser.add_argument("--side", choices=("left", "right"), default="right")
    parser.add_argument("--planner", choices=("rrtc", "aorrtc"), default="rrtc")
    parser.add_argument("--position-mm", type=float, default=3.)
    parser.add_argument("--orientation-deg", type=float, default=2.)
    parser.add_argument("--position-only", action="store_true")
    parser.add_argument("--budget", type=int, default=1500)
    parser.add_argument("--attempts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", help="New report directory (must not exist)")
    args = parser.parse_args()
    if args.recording and (args.curve or args.curve_json or args.scene != ["free"]):
        parser.error("--recording cannot be combined with manual curves or scene presets")
    if args.curve_json and not (args.headless or args.benchmark):
        parser.error("--curve-json requires --headless or --benchmark; use the Viser handles for interactive editing")
    if args.self_test:
        from demo.tcp_curve_tracking.validation import self_test
        self_test()
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    options = Options(side=int(args.side == "right"), position_tolerance=args.position_mm / 1000,
                      ignore_collisions=args.ignore_collisions,
                      orientation_tolerance_deg=args.orientation_deg, match_orientation=not args.position_only,
                      planner=args.planner, budget=args.budget, attempts=args.attempts, seed=args.seed)
    if not args.headless and not args.benchmark:
        from demo.tcp_curve_tracking.app import App
        App(port=args.port, options=options, scene=args.scene[0], curve_kind=args.curve,
            recording=args.recording, recording_mode=args.recording_mode).run()
        return
    model = Model(recorded=bool(args.recording), ignore_collisions=args.ignore_collisions)
    directory = output_directory(args.output)
    rows = []
    repeats = args.repeats if args.benchmark else 1
    try:
        for scene in args.scene:
            if args.recording:
                from demo.tcp_curve_tracking.recorded_engine import RecordedEngine
                scene = "recorded_" + args.recording[:-5]
                for repeat in range(repeats):
                    for method in (["original"] if args.original else []) + args.method:
                        opts = replace(options, seed=args.seed + repeat)
                        result = RecordedEngine(model, args.recording, opts, mode=args.recording_mode).solve(method)
                        path = write_result(result, directory, f"{scene}_{method}_{repeat:03d}")
                        rows.append({"scene": scene, "method": method, "repeat": repeat, "seed": opts.seed, **result.metrics})
                        print(f"{scene}/{method}/{repeat}: success={result.metrics['success']} progress={result.metrics['completion_fraction']:.1%} -> {path}", flush=True)
                continue
            spec = preset(scene, options.side)
            if args.curve_json:
                import json
                spec = CurveSpec(**json.loads(Path(args.curve_json).read_text()))
            if args.curve:
                spec = replace(spec, kind=args.curve)
            poses = model.kinematics.poses(model.home)
            curve = Curve(spec, poses[options.side][:3, 3], poses[options.side][:3, :3])
            obstacles = obstacles_for(scene, model, curve, options.side)
            for repeat in range(repeats):
                opts = replace(options, seed=args.seed + repeat,
                               reconfigure_at=.5 if scene == "reconfigure" else None)
                for method in args.method:
                    result = Engine(model, spec, opts, obstacles).solve(method)
                    result.request["scene"] = scene
                    path = write_result(result, directory, f"{scene}_{method}_{repeat:03d}")
                    rows.append({"scene": scene, "method": method, "repeat": repeat,
                                 "seed": opts.seed, **result.metrics})
                    error = result.metrics['position_max_mm']
                    error_text = f"{error:.3f} mm" if error is not None else "tracking not started"
                    print(f"{scene}/{method}/{repeat}: success={result.metrics['success']} "
                          f"progress={result.metrics['completion_fraction']:.1%} "
                          f"error={error_text} "
                          f"total={result.metrics['total_ms']:.1f} ms -> {path}", flush=True)
    finally:
        write_summary(rows, directory)
        print(f"Reports: {directory}", flush=True)


if __name__ == "__main__":
    main()
