"""Thread-safe latest-target mailbox; only audited, current-epoch steps commit."""

from dataclasses import dataclass
import threading
import time

import numpy as np

from .engine import checked_pose


@dataclass
class Snapshot:
    q: np.ndarray
    target: np.ndarray
    actual: np.ndarray
    paused: bool
    status: str
    target_error: np.ndarray
    relative_error: np.ndarray
    relative_max: np.ndarray
    target_max: np.ndarray
    solve_ms: float
    latency_ms: float
    update_hz: float
    accepted_steps: int
    epoch: int


class Session:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.RLock()
        self.epoch = 0
        self.revision = 0
        self.busy = False
        self.paused = False
        self.reset()

    def reset(self):
        with self.lock:
            self.epoch += 1
            self.revision += 1
            self.q = self.engine.model.home.copy()
            self.target = self.engine.grasp.home.copy()
            self.status = "已暂停跟随（已重置）" if self.paused else "已就绪，拖动中点坐标轴或旋转环"
            self.blocked_revision = None
            self.relative_max = np.zeros(2)
            self.target_max = np.zeros(2)
            self.solve_ms = self.latency_ms = self.update_hz = 0.
            self.accepted_steps = 0
            self.target_time = time.monotonic()
            self.response_revision = None
            self.last_commit = None

    def set_target(self, target):
        target = checked_pose(target)
        with self.lock:
            self.target = target
            self.revision += 1
            self.target_time = time.monotonic()
            self.blocked_revision = None
            self.status = "已暂停跟随" if self.paused else "跟随中"

    def set_paused(self, paused):
        with self.lock:
            self.epoch += 1  # Discard a solve that was running when pause changed.
            self.paused = bool(paused)
            self.blocked_revision = None
            self.last_commit = None
            self.update_hz = 0.
            self.target_time = time.monotonic()
            self.response_revision = None
            self.status = "已暂停跟随" if self.paused else "跟随中"

    def align(self):
        with self.lock:
            self.epoch += 1
            self.set_target(self.engine.grasp.actual(self.engine.model.kinematics.poses(self.q)))
            self.status = "已暂停跟随" if self.paused else "目标已对齐当前位置"

    def snapshot(self):
        with self.lock:
            poses = self.engine.model.kinematics.poses(self.q)
            goal, relative = self.engine.errors(self.q, self.target)
            return Snapshot(self.q.copy(), self.target.copy(), self.engine.grasp.actual(poses),
                            self.paused, self.status, goal, relative, self.relative_max.copy(),
                            self.target_max.copy(), self.solve_ms, self.latency_ms,
                            self.update_hz, self.accepted_steps, self.epoch)

    def tick(self):
        """At most one solve in flight, with no UI lock held during native work.

        New drag events overwrite the mailbox. One already-computing bounded step
        may commit toward the previous target; the next tick reads the newest one.
        Reset, pause and align invalidate in-flight results unconditionally.
        """
        with self.lock:
            if self.busy or self.paused or self.blocked_revision == self.revision:
                return False
            self.busy = True
            epoch, revision = self.epoch, self.revision
            start, target = self.q.copy(), self.target.copy()
            target_time = self.target_time
        try:
            result = self.engine.step(start, target)
            with self.lock:
                if epoch != self.epoch or self.paused:
                    return False
                self.solve_ms = result.elapsed_ms
                if result.moved:
                    self.q = result.points[-1].copy()
                    self.relative_max = np.maximum(self.relative_max, result.relative_max)
                    goal, _ = self.engine.errors(self.q, self.target)
                    self.target_max = np.maximum(self.target_max, goal)
                    now = time.monotonic()
                    if self.response_revision != revision:
                        self.latency_ms = (now - target_time) * 1000
                        self.response_revision = revision
                    if self.last_commit is not None:
                        hz = 1 / max(now - self.last_commit, 1e-9)
                        self.update_hz = hz if not self.update_hz else .8 * self.update_hz + .2 * hz
                    self.last_commit = now
                    self.accepted_steps += 1
                    self.status = "跟随中"
                elif revision == self.revision:
                    self.status = result.reason
                    self.blocked_revision = revision
                    self.last_commit = None
                    self.update_hz = 0.
                return result.moved
        except Exception as exc:
            # Keep the worker alive and preserve the last valid robot on errors.
            with self.lock:
                if epoch == self.epoch and revision == self.revision:
                    self.status = f"求解异常，已停在最后有效姿态：{exc}"
                    self.blocked_revision = revision
                    self.last_commit = None
                    self.update_hz = 0.
            return False
        finally:
            with self.lock:
                self.busy = False
