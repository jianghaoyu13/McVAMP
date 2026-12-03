"""Dual-target task state, event handling, solve requests, and playback."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time

import numpy as np
import viser

from planning import PlannerBackend
from ui import ControlPanel
from visualization import RobotViewer


@dataclass
class TaskState:
    current: np.ndarray
    path: np.ndarray | None = None
    revision: int = 0
    busy: bool = False


class DualTCPTask:
    def __init__(self, config, port=None):
        self.config = config
        self.backend = PlannerBackend(config)
        settings = config.data["viewer"]
        self.server = viser.ViserServer(host=settings["host"], port=port if port is not None else settings["port"],
                                       label="PSI R1 | Dual TCP Planning")
        self.viewer = RobotViewer(self.server, self.backend)
        self.ui = ControlPanel(self.server, config)
        self.state = TaskState(self.backend.home.copy())
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self._bind_events()
        self.update_model_info()

    def update_model_info(self):
        left, right = self.config.data["robot"]["tcp_frames"]
        mode = ("Torso and both arms use joint IK. Head and fingers are fixed." if self.backend.shared_joints
                else "Torso, head, and fingers are fixed.")
        self.ui.model_info.content = (f"TCP frames: `{left}` / `{right}`.\n\n"
            f"{self.backend.module.dimension()} active joints, {self.backend.module.n_spheres()} collision spheres. "
            f"{mode}\n\nIK: native C++ projection ({self.config.data['ik'].get('method', 'InnerLM')}). "
            "Empty environment. Only goal TCP poses are constrained; "
            "intermediate motion follows the selected planner.")
        if self.backend.shared_joints:
            self.ui.model_info.content += ("\n\n**Local visual-surface waist refinement; physical calibration pending.** "
                "Seven compact local spheres replace three originals; 32 remain unchanged. A rejected initial pose cannot be planned; "
                "inspect the re-enabled waist collision pairs first.")

    def _bind_events(self):
        for handle in self.viewer.targets:
            handle.on_update(self.invalidate)
            handle.disable_rotations = not self.ui.orientation.value
        self.ui.orientation.on_update(self.on_orientation)
        self.ui.initial_pose.on_update(self.on_initial_pose)
        self.ui.planner.on_update(self.on_planner)
        self.ui.spheres.on_update(lambda _: self.viewer.show_spheres(self.ui.spheres.value))
        self.ui.trajectory.on_update(lambda _: self.viewer.show_trajectory(self.ui.trajectory.value))
        self.ui.example.on_click(self.on_example)
        self.ui.reset.on_click(self.on_reset)
        self.ui.frame.on_update(self.on_frame)
        self.ui.plan.on_click(self.on_plan)
        self.on_planner()

    def invalidate(self, _=None):
        with self.lock:
            self.state.revision += 1
            self.ui.playback.value = False
            self.ui.playback.disabled = True
            self.state.path = None
            self.ui.frame.disabled = True
            self.ui.frame.value = 0
            self.viewer.clear_trajectory()
            self.ui.status.content = "**Targets updated** · Click **Plan and execute**."

    def on_orientation(self, _=None):
        for handle in self.viewer.targets:
            handle.disable_rotations = not self.ui.orientation.value
        self.invalidate()

    def on_planner(self, _=None):
        name = self.config.planners[self.ui.planner.value]
        self.ui.step.disabled = name in ("prm", "fcit")
        self.ui.optimize.disabled = name not in ("aorrtc", "grrtstar", "fcit")

    def on_example(self, _=None):
        with self.lock:
            self.invalidate()
            self.viewer.set_targets(self.backend.kinematics.poses(self.backend.example_configuration()))

    def on_initial_pose(self, _=None):
        with self.lock:
            if self.state.busy:
                self.ui.initial_pose.value = self.backend.preset_name
                return
            if self.ui.initial_pose.value == self.backend.preset_name:
                return
            try:
                backend = PlannerBackend(self.config, preset_name=self.ui.initial_pose.value)
            except Exception as error:
                self.ui.initial_pose.value = self.backend.preset_name
                self.ui.status.content = f"**Initial pose unavailable**\n\n{error}"
                return
            self.invalidate()
            self.backend = backend
            self.viewer.set_backend(backend, self.ui.spheres.value)
            self.state.current = backend.home.copy()
            self.viewer.render(self.state.current)
            self.viewer.set_targets(backend.kinematics.poses(self.state.current))
            self.update_model_info()
            valid = backend.module.validate(backend.home, backend.environment, check_bounds=True)
            validity = "Start pose validated." if valid else "Start is in collision or outside joint limits."
            self.ui.status.content = f"**Initial pose | {backend.preset_name}**\n\n{validity} Robot and TCP targets reset."

    def on_reset(self, _=None):
        with self.lock:
            self.invalidate()
            self.state.current = self.backend.home.copy()
            self.viewer.render(self.state.current)
            self.viewer.set_targets(self.backend.kinematics.poses(self.state.current))
            self.ui.status.content = f"**Reset | {self.backend.preset_name}** · Robot and targets restored to the selected initial pose."

    def on_frame(self, _=None):
        with self.lock:
            if self.state.path is not None:
                index = min(int(self.ui.frame.value), len(self.state.path) - 1)
                self.state.current = self.state.path[index].copy()
                self.viewer.render(self.state.current)

    def worker(self, start, targets, options, revision):
        try:
            result = self.backend.solve(start, targets, **options)
            with self.lock:
                if revision != self.state.revision:
                    self.ui.status.content = "**Targets changed** · Result discarded. Please plan again."
                    return
                self.state.path = result["points"]
                self.viewer.draw_trajectory(self.state.path, self.ui.trajectory.value)
                self.ui.playback.disabled = False
                self.ui.frame.disabled = False
                self.ui.frame.max = len(self.state.path) - 1
                self.ui.frame.value = 0
                self.state.current = self.state.path[0].copy()
                self.viewer.render(self.state.current)
                self.ui.playback.value = True
                errors = " / ".join(f"{p * 1000:.2f} mm, {np.rad2deg(r):.2f} deg" for p, r in result["errors"])
                self.ui.status.content = (f"**Plan ready | {result['planner']}**\n\n"
                    f"IK: {result['ik_ms']:.0f} ms; planning + validation: {result['planning_ms']:.1f} ms\n\n"
                    f"Goal errors (left / right): {errors}\n\nPlaying. Pause or scrub to inspect the trajectory.")
        except Exception as error:
            with self.lock:
                self.state.path = None
                self.viewer.clear_trajectory()
                self.ui.status.content = f"**Solve failed**\n\n{error}"
        finally:
            with self.lock:
                self.state.busy = False
                self.ui.initial_pose.disabled = False
                self.ui.frame.disabled = self.state.path is None
                self.ui.playback.disabled = self.state.path is None
                for button in (self.ui.plan, self.ui.reset, self.ui.example):
                    button.disabled = False

    def on_plan(self, _=None):
        with self.lock:
            if self.state.busy:
                return
            self.ui.playback.value = False
            self.ui.playback.disabled = True
            self.ui.frame.disabled = True
            self.state.path = None
            self.viewer.clear_trajectory()
            self.state.busy = True
            self.ui.initial_pose.disabled = True
            for button in (self.ui.plan, self.ui.reset, self.ui.example):
                button.disabled = True
            targets = self.viewer.get_targets()
            options = dict(planner_name=self.config.planners[self.ui.planner.value], range_=float(self.ui.step.value),
                           budget=int(self.ui.budget.value), match_orientation=self.ui.orientation.value,
                           optimize=self.ui.optimize.value and not self.ui.optimize.disabled)
            self.ui.status.content = f"**Solving | {self.ui.planner.value}**\n\nFinding dual-arm IK and a collision-free path."
            self.pool.submit(self.worker, self.state.current.copy(), targets, options, self.state.revision)

    def run(self):
        host = self.config.data["viewer"]["host"]
        print(f"Open http://{host}:{self.server.get_port()} and click 'Plan and execute' after moving the targets.", flush=True)
        try:
            while True:
                with self.lock:
                    if self.ui.playback.value and self.state.path is not None and not self.state.busy:
                        if int(self.ui.frame.value) < len(self.state.path) - 1:
                            self.ui.frame.value = int(self.ui.frame.value) + 1
                            self.on_frame()
                        else:
                            self.ui.playback.value = False
                            self.ui.status.content = self.ui.status.content.replace(
                                "Playing. Pause or scrub to inspect the trajectory.",
                                "Goal reached. Scrub the trajectory to review the motion.")
                time.sleep(1 / float(self.ui.speed.value))
        except KeyboardInterrupt:
            pass
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.server.stop()
