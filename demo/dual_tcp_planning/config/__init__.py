"""Load demo settings; robot paths are relative to the repository root."""

from dataclasses import dataclass
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class DemoConfig:
    data: dict

    @property
    def model_dir(self):
        return ROOT / self.data["robot"]["directory"]

    @property
    def urdf_path(self):
        return self.model_dir / self.data["robot"]["urdf"]

    @property
    def defaults_path(self):
        return self.model_dir / self.data["robot"]["defaults"]

    @property
    def planners(self):
        return self.data["planners"]

    @property
    def initial_poses(self):
        # Preserve compatibility with previously saved custom settings files.
        return self.data.get("initial_poses", {
            "default": "Original", "presets": {
                "Original": {"module": self.data["robot"]["module"], "zero_all_joints": False}}})


def load_config(path=None):
    path = Path(path) if path else Path(__file__).with_name("settings.json")
    config = DemoConfig(json.loads(path.read_text()))
    if config.data["planning"]["default_planner"] not in config.planners:
        raise ValueError("The default planner is missing from the planner list")
    if config.initial_poses["default"] not in config.initial_poses["presets"]:
        raise ValueError("The default initial pose is missing from the preset list")
    if len(config.data["robot"]["tcp_frames"]) != 2:
        raise ValueError("This task requires exactly two TCP frames")
    if config.data["ik"]["attempts"] < 1 or config.data["planning"]["playback_frames"] < 2:
        raise ValueError("IK attempts must be positive and playback needs at least two frames")
    return config
