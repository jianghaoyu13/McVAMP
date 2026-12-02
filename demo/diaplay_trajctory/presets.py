"""Named business sequences, with explicit descriptions of unrecorded stages."""

from dataclasses import dataclass
import json
from pathlib import Path

from timeline import Timeline

PRESETS_PATH = Path(__file__).resolve().parent / "config/presets.json"
REPLAY_NOTICE = ("底盘固定；只回放已录制的关节轨迹。在线导航、抓取/释放和未保存的关节衔接不播放；"
                 "显示时长为文件时长之和，不代表完整任务耗时。")


@dataclass(frozen=True)
class PresetStep:
    file: str
    label: str
    omitted: str


@dataclass(frozen=True)
class Preset:
    id: str
    title: str
    category: str
    description: str
    steps: tuple[PresetStep, ...]
    initial_pose: str
    seed_file: str | None = None

    def missing_files(self, catalog):
        needed = [step.file for step in self.steps]
        if self.seed_file:
            needed.append(self.seed_file)
        return sorted(set(needed) - catalog.trajectories.keys())

    def baseline(self, catalog):
        missing = self.missing_files(catalog)
        if missing:
            raise ValueError("组合缺少文件：" + "、".join(missing))
        q = catalog.baseline.copy()
        if self.seed_file:
            seed = catalog.trajectories[self.seed_file]
            indices = {n: i for i, n in enumerate(catalog.spec.names)}
            for name, value in zip(seed.names, seed.positions[-1]):
                q[indices[name]] = value
        return q

    def timeline(self, catalog):
        baseline = self.baseline(catalog)
        return Timeline([catalog.trajectories[s.file] for s in self.steps], catalog.spec.names, baseline)


def load_presets(path=PRESETS_PATH):
    rows = json.loads(Path(path).read_text())
    presets = []
    ids, titles = set(), set()
    for row in rows:
        if row["id"] in ids or row["title"] in titles:
            raise ValueError("组合预设的 id 和 title 必须唯一")
        if not row["steps"]:
            raise ValueError(f"组合没有片段：{row['id']}")
        steps = tuple(PresetStep(**s) for s in row["steps"])
        if any(not s.file or not s.label or not s.omitted for s in steps):
            raise ValueError(f"组合片段缺少文件、阶段名或在线阶段说明：{row['id']}")
        presets.append(Preset(**{**row, "steps": steps}))
        ids.add(row["id"])
        titles.add(row["title"])
    if not presets:
        raise ValueError("组合预设为空")
    return presets
