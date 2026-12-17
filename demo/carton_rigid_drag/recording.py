"""Read the local, hash-pinned recording; never fall back to another demo's copy."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import yaml

from demo.diaplay_trajctory.data import RobotSpec, parse_trajectory

DATA = Path(__file__).with_name("data")


@dataclass(frozen=True)
class Recording:
    clip: object
    manifest: dict
    full_initial: dict

    @property
    def frame_index(self):
        return self.manifest["initial_frame"]


def load_recording(directory=DATA):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["name"] != "carton_upper_pick.yaml" or manifest["joint_count"] != 20:
        raise ValueError("纸箱 demo 必须使用 carton_upper_pick.yaml 的完整 20 轴末帧")
    path = directory / manifest["name"]
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["sha256"]:
        raise ValueError("纸箱初始轨迹副本 SHA-256 校验失败，不能恢复不同的录制姿态")
    clip = parse_trajectory(path.name, yaml.load(content, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)),
                            RobotSpec.load())
    if clip is None or len(clip.names) != 20:
        raise ValueError("纸箱初始轨迹必须提供全部 20 个录制关节")
    index = manifest["initial_frame"]
    if not isinstance(index, int) or index != len(clip.positions) - 1:
        raise ValueError("纸箱 demo 的初始帧必须指向该轨迹最后一帧")
    clip.positions.setflags(write=False)
    clip.times.setflags(write=False)
    return Recording(clip, manifest, dict(zip(clip.names, clip.positions[index].tolist())))
