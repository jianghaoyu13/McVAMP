"""Interactive Viser inspection of PSI R1 AZ rev3 and the ANTA scenes."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from demo.anta_scene.ui.app import build_viewer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8085)
    build_viewer(parser.parse_args().port).sleep_forever()
