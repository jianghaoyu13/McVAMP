"""Experimental PSI R1 dual-arm planning with a fixed torso, head and fingers.

python experiments/python/psi_r1_example.py --visualize
No task-space constraint is imposed in this first integration example.
"""

import json
from pathlib import Path
import time

from fire import Fire
import numpy as np
import vamp

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "robot_description/psi_r1"


def configuration_by_name(module, values):
    """The generated Pinocchio joint order need not match the YAML order."""
    return np.array([values[name] for name in module.joint_names()], dtype=np.float32)


def visualize_path(module, path, defaults, show_spheres=False):
    import viser
    from viser.extras import ViserUrdf
    import yourdfpy

    playback = module.Path()
    for i in range(len(path)):
        playback.append(path[i])
    playback.interpolate_to_n_states(max(100, len(path)))
    path = playback.numpy().copy()
    server = viser.ViserServer()
    urdf = yourdfpy.URDF.load(str(MODEL / "urdf/Psi_R1.local.urdf"))
    robot = ViserUrdf(server, urdf, root_node_name="/robot")
    # Mapping by name supplies both the 14 planned joints and the 18 fixed joints.
    visual_names = urdf.actuated_joint_names

    def full_configuration(waypoint):
        values = dict(defaults)
        values.update(zip(module.joint_names(), waypoint))
        return np.array([values[name] for name in visual_names])

    sphere_handles = []
    if show_spheres:
        for i, sphere in enumerate(module.fk(path[0])):
            sphere_handles.append(server.scene.add_icosphere(
                f"/collision/sphere_{i}", radius=sphere.r,
                position=tuple(sphere.position), color=(255, 130, 30), opacity=0.35))

    def update(index):
        robot.update_cfg(full_configuration(path[index]))
        for handle, sphere in zip(sphere_handles, module.fk(path[index])):
            handle.position = tuple(sphere.position)

    update(0)
    server.scene.add_grid("/floor", width=4, height=4, plane="xy")
    slider = server.gui.add_slider("Waypoint", min=0, max=len(path) - 1, step=1, initial_value=0)
    autoplay = server.gui.add_checkbox("Play", initial_value=False)

    @slider.on_update
    def on_update(_):
        update(int(slider.value))

    print("visualization at http://localhost:8080; ctrl-c to exit")
    while True:
        if autoplay.value:
            slider.value = (int(slider.value) + 1) % len(path)
        time.sleep(0.1)


def main(repeat: int = 20, range_: float = 0.5, visualize: bool = False,
         show_spheres: bool = False, output: str = str(ROOT / "experiments/debug/psi_r1.csv"),
         problem: str = ""):
    if "psi_r1" not in vamp.robots:
        raise SystemExit(
            "This VAMP build lacks psi_r1. Generate its header, then install from vamp/:\n"
            'python -m pip install . -C "cmake.define.VAMP_ROBOTS=panda;bimanual_panda;psi_r1"')
    if repeat < 1 or range_ <= 0:
        raise ValueError("repeat and range_ must be positive")
    module, planner, settings, simplify_settings = vamp.configure_robot_and_planner_with_kwargs(
        "psi_r1", "rrtc")
    data = json.loads((MODEL / "planning_defaults.json").read_text())
    defaults = data["default_configuration"]
    start_values = dict(defaults)
    goal_values = dict(defaults)
    goal_values.update(left_arm_joint1=0.6, right_arm_joint1=-0.6,
                       left_arm_joint4=-1.0, right_arm_joint4=1.0)
    if problem:
        query = json.loads(Path(problem).read_text())
        for key, values in (("start", start_values), ("goal", goal_values)):
            for name, value in query[key].items():
                if name not in module.joint_names():
                    raise ValueError(f"{key}: {name} is not an active planning joint")
                values[name] = value
    start = configuration_by_name(module, start_values)
    goal = configuration_by_name(module, goal_values)
    environment = vamp.Environment()
    for name, q in (("start", start), ("goal", goal)):
        if not module.validate(q, environment, check_bounds=True):
            raise ValueError(f"{name} is outside joint limits or in self-collision")
    settings.range = range_
    settings.dynamic_domain = False
    sampler = module.halton()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = planner(start, goal, environment, settings, sampler)
        times.append((time.perf_counter() - t0) * 1000)
        if not result.solved:
            raise RuntimeError("No path found")
    simple = module.simplify(result.path, environment, simplify_settings, sampler)
    path = simple.path
    if not path.validate(environment) or not all(
            module.validate(path[i], environment, check_bounds=True) for i in range(len(path))):
        raise RuntimeError("Returned path failed collision or bounds validation")
    np.testing.assert_allclose(path[0], start, atol=1e-5)
    np.testing.assert_allclose(path[len(path) - 1], goal, atol=1e-5)
    print(f"PSI R1: {module.dimension()} DOF, {module.n_spheres()} spheres")
    print("joint order:", ", ".join(module.joint_names()))
    print(f"planning: {np.mean(times):.2f} ms mean over {repeat} runs")
    print(f"path: {len(result.path)} -> {len(path)} states; collision/bounds validation passed")
    print("collision model: experimental 35 spheres; 36 rigid/adjacent ignore pairs")
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(target, path.numpy(), delimiter=",", header=",".join(module.joint_names()), comments="")
        print(f"trajectory: {target}")
    if visualize:
        visualize_path(module, path, defaults, show_spheres)


if __name__ == "__main__":
    Fire(main)
