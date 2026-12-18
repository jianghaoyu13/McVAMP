"""Shared paths for the ANTA shelf and right-hand grasp demos."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = HERE / "assets"
CONFIG_DIR = HERE / "config"
BUILD = ROOT / "build/anta_scene"
