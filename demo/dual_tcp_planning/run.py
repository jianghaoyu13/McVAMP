"""Start the PSI R1 dual-TCP planning demo, or run its headless checks."""

import argparse

from config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="Override the Viser port in the configuration")
    parser.add_argument("--config", help="Path to a JSON settings file")
    parser.add_argument("--self-test", action="store_true", help="Run without a browser or server")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.self_test:
        from validation import self_test
        self_test(config)
    else:
        from task import DualTCPTask
        DualTCPTask(config, port=args.port).run()


if __name__ == "__main__":
    main()
