"""录制末帧开口纸箱上沿刚性抓持（忽略碰撞，仅仿真）。"""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8084)
    parser.add_argument("--config", help="纸箱尺寸、掌心偏移和相机配置 JSON")
    parser.add_argument("--self-test", action="store_true", help="无界面运行录制姿态、箱体和运动验收")
    args = parser.parse_args()
    if args.self_test:
        from demo.carton_rigid_drag.validation import self_test
        self_test(config_path=args.config)
    else:
        from demo.carton_rigid_drag.app import App
        App(port=args.port, config_path=args.config).run()


if __name__ == "__main__":
    main()
