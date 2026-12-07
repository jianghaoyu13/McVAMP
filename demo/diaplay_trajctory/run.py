"""Inspect, compose, and compare replanned PSI R1 trajectories in Viser or headlessly."""

import argparse

from data import DEFAULT_TRAJECTORY_DIR, load_catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-dir", type=str, default=str(DEFAULT_TRAJECTORY_DIR), help="YAML trajectory directory")
    parser.add_argument("--port", type=int, default=8081, help="Viser port (default: 8081)")
    parser.add_argument("--self-test", action="store_true", help="Run data, timeline, clock, and FK checks without a server")
    parser.add_argument("--audit", action="store_true", help="Audit all selected continuous recorded curves without planning")
    parser.add_argument("--benchmark", action="store_true", help="Run headless endpoint replanning comparisons")
    parser.add_argument("--comparison-self-test", action="store_true", help="Test limits, timing, exports and endpoint constraints")
    parser.add_argument("--trajectory", action="append", help="Selected filename; repeat this flag, default all trajectories")
    parser.add_argument("--goal-mode", choices=("pose", "fixed", "both"), default="both")
    parser.add_argument("--planners", nargs="+", choices=("rrtc", "aorrtc"), default=["rrtc", "aorrtc"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budget", type=int, default=5000)
    parser.add_argument("--objective", choices=("short", "time"), default="short")
    parser.add_argument("--goal-weight", type=float, default=.5, help="Endpoint posture penalty in short-path score")
    parser.add_argument("--max-goal-deviation-deg", type=float, default=60.,
                        help="Hard endpoint deviation per joint in degrees; 0 disables the cap")
    parser.add_argument("--mesh-python", help="Python executable with Coal (default build/cricket-env/bin/python)")
    parser.add_argument("--collision-mode", choices=("full", "sphere-only"), default="full",
                        help="full: spheres + visual OBJ review; sphere-only: skip all fine mesh checks")
    parser.add_argument("--output", help="New report directory (must not already exist)")
    parser.add_argument("--reference", help="JSON containing a full_start array, e.g. a previous case report")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        catalog = load_catalog(args.trajectory_dir)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    if args.repeats < 1 or args.budget < 1:
        parser.error("--repeats and --budget must be positive")
    if args.max_goal_deviation_deg < 0:
        parser.error("--max-goal-deviation-deg must be nonnegative")
    if args.trajectory and any(n not in catalog.trajectories for n in args.trajectory):
        parser.error("--trajectory must name a loaded trajectory file")
    if args.comparison_self_test:
        from replanning.validation import self_test
        self_test(catalog)
    elif args.audit or args.benchmark:
        from replanning.cli import run_batch
        raise SystemExit(run_batch(catalog, args))
    elif args.self_test:
        from validation import self_test
        self_test(catalog)
    else:
        from app import TrajectoryApp
        print(f"Loaded {len(catalog.trajectories)} trajectories; skipped {len(catalog.skipped)} configurations.", flush=True)
        for error in catalog.errors:
            print(f"WARNING: {error}", flush=True)
        TrajectoryApp(catalog, port=args.port, trajectory_dir=args.trajectory_dir, mesh_python=args.mesh_python).run()


if __name__ == "__main__":
    main()
