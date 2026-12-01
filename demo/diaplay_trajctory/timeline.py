"""Deterministic partial-joint composition and a monotonic playback clock."""

from dataclasses import dataclass
import time

import numpy as np


@dataclass
class Frame:
    q: np.ndarray
    time: float
    segment: int
    local_time: float
    point: int
    interpolated: bool = False


class Timeline:
    def __init__(self, clips, names, baseline):
        self.clips = list(clips)
        self.names = tuple(names)
        self.configurations = []
        self.starts = []
        self.seams = []
        indices = {n: i for i, n in enumerate(names)}
        held = np.asarray(baseline, dtype=float).copy()
        start = 0.0
        for clip in self.clips:
            q = np.tile(held, (len(clip.times), 1))
            q[:, [indices[n] for n in clip.names]] = clip.positions
            if self.configurations:
                self.seams.append(q[0] - held)
            self.configurations.append(q)
            self.starts.append(start)
            held = q[-1].copy()
            start += clip.duration
        self.starts = np.asarray(self.starts)
        self.duration = start
        self.offsets = np.cumsum([0] + [len(c.times) for c in self.clips])

    def sample(self, at, mode="线性插值"):
        if not self.clips:
            raise ValueError("播放列表为空")
        at = float(np.clip(at, 0, self.duration))
        segment = min(int(np.searchsorted(self.starts, at, side="right") - 1), len(self.clips) - 1)
        clip = self.clips[segment]
        local = float(np.clip(at - self.starts[segment], 0, clip.duration))
        # Floating-point accumulation must not hide a segment's final sample.
        if at == self.duration:
            local = clip.duration
        point = max(0, int(np.searchsorted(clip.times, local, side="right") - 1))
        q = self.configurations[segment][point].copy()
        interpolated = False
        if mode == "线性插值" and point + 1 < len(clip.times):
            alpha = (local - clip.times[point]) / (clip.times[point + 1] - clip.times[point])
            q += alpha * (self.configurations[segment][point + 1] - q)
            interpolated = alpha > 0
        return Frame(q, at, segment, local, point, interpolated)

    def at_point(self, segment, point):
        clip = self.clips[segment]
        local = float(clip.times[point])
        return Frame(self.configurations[segment][point].copy(),
                     float(self.starts[segment] + local), segment, local, point)

    def step(self, frame, direction):
        # Between samples, "previous" means the sample immediately before the
        # cursor, rather than skipping that sample as if already on it.
        if direction < 0 and frame.local_time > self.clips[frame.segment].times[frame.point] + 1e-12:
            direction = 0
        index = int(np.clip(self.offsets[frame.segment] + frame.point + direction,
                            0, self.offsets[-1] - 1))
        segment = int(np.searchsorted(self.offsets, index, side="right") - 1)
        return self.at_point(segment, index - int(self.offsets[segment]))


class PlaybackClock:
    def __init__(self, duration=0.0, now=time.monotonic):
        self.now = now
        self.duration = duration
        self.position = 0.0
        self.speed = 1.0
        self.loop = False
        self.playing = False
        self.anchor = now()

    def tick(self):
        now = self.now()
        if self.playing:
            self.position += (now - self.anchor) * self.speed
            if self.duration <= 0:
                self.position, self.playing = 0.0, False
            elif self.position >= self.duration:
                if self.loop:
                    self.position %= self.duration
                else:
                    self.position, self.playing = self.duration, False
        self.anchor = now
        return self.position

    def seek(self, position):
        self.position = float(np.clip(position, 0, self.duration))
        self.anchor = self.now()

    def pause(self):
        self.tick()
        self.playing = False

    def play(self):
        if self.position >= self.duration:
            self.seek(0)
        self.anchor = self.now()
        self.playing = self.duration > 0

    def set_speed(self, speed):
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("播放倍率必须是有限正数")
        self.tick()
        self.speed = speed
