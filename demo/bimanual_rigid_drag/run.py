"""PSI R1 双臂刚性夹持：拖动物体中点并保持双 TCP 相对位姿。"""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--self-test", action="store_true", help="无界面运行刚体、原生求解与并发验收")
    parser.add_argument("--config", help="掌心偏移与初始关节姿态 JSON，默认使用本 demo 的 config.json")
    args = parser.parse_args()
    if args.self_test:
        from demo.bimanual_rigid_drag.validation import self_test
        self_test(config_path=args.config)
    else:
        from demo.bimanual_rigid_drag.app import App
        App(port=args.port, config_path=args.config).run()


if __name__ == "__main__":
    main()
