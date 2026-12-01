"""Play saved PSI R1 joint trajectories in Viser, or validate them headlessly."""

import argparse

from data import DEFAULT_TRAJECTORY_DIR, load_catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory-dir", type=str, default=str(DEFAULT_TRAJECTORY_DIR), help="YAML trajectory directory")
    parser.add_argument("--port", type=int, default=8081, help="Viser port (default: 8081)")
    parser.add_argument("--self-test", action="store_true", help="Run data, timeline, clock, and FK checks without a server")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        catalog = load_catalog(args.trajectory_dir)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    if args.self_test:
        from validation import self_test
        self_test(catalog)
    else:
        from app import TrajectoryApp
        print(f"Loaded {len(catalog.trajectories)} trajectories; skipped {len(catalog.skipped)} configurations.", flush=True)
        for error in catalog.errors:
            print(f"WARNING: {error}", flush=True)
        TrajectoryApp(catalog, port=args.port).run()


if __name__ == "__main__":
    main()
