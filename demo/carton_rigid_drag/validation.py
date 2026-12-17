"""Recorded-source, open-carton, native motion and stale-result integration checks."""

import hashlib
import json
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import vamp

from demo.bimanual_rigid_drag.session import Session
from demo.dual_tcp_planning.config import ROOT
from .engine import Engine
from .geometry import Carton
from .model import Model
from .recording import DATA, load_recording


def self_test(config_path=None):
    model = Model(config_path=config_path)
    engine = Engine(model)
    grasp, options = engine.grasp, engine.options
    carton = Carton(grasp, model.tool_config["carton"])
    record = model.recording
    assert hashlib.sha256((DATA / record.clip.name).read_bytes()).hexdigest() == record.manifest["sha256"]
    assert (DATA / record.clip.name).read_bytes() == (ROOT / record.manifest["source"]).read_bytes()
    assert (DATA / record.clip.name).read_bytes() == (ROOT / record.manifest["original_source"]).read_bytes()
    np.testing.assert_array_equal(model.home, [record.full_initial[n] for n in model.names])
    assert record.frame_index == len(record.clip.positions) - 1
    np.testing.assert_array_equal([record.full_initial[n] for n in record.clip.names], record.clip.positions[-1])
    displayed = dict(model.defaults)
    displayed.update(zip(model.names, model.home))
    assert all(displayed[n] == value for n, value in record.full_initial.items())
    assert len(record.full_initial) == 20 and model.module.dimension() == 18
    for q in (model.home, model.home + .01):
        expected = [p @ offset for p, offset in zip(model.palm_parent_kinematics.poses(q), model.palm_local_offsets)]
        np.testing.assert_allclose(model.kinematics.poses(q), expected, atol=1e-9)
    assert model.ignore_collisions and model.collision_mode == "disabled_simulation"
    assert not model.source_collision_free
    assert model.module.validate(model.home, model.environment, check_bounds=True)
    assert model.module.satisfied(model.home, engine.constraints(grasp.home), engine.settings)
    print("PASS 本地副本及两处来源哈希、全部 20 轴末帧、头部、独立掌心 FK 与原生约束", flush=True)

    palms = model.kinematics.poses(model.home)
    normal = palms[0][:3, 2] + palms[1][:3, 2]
    normal /= np.linalg.norm(normal)
    assert grasp.home[:3, 0] @ normal > .999
    assert (grasp.home[:3, :3] @ carton.opening_normal) @ normal < -.999
    assert grasp.home[2, 2] > .9
    assert len(carton.walls) == 5 and {w.name for w in carton.walls} == {"left", "right", "top", "bottom", "back"}
    assert carton.edges.shape == (12, 2, 3)

    def inside(point, wall):
        return bool(np.all(np.abs(point - wall.center) <= np.asarray(wall.dimensions)/2 + 1e-12))

    assert not any(inside(carton.opening_center, wall) for wall in carton.walls), "开口中心必须留空"
    assert inside(np.array([carton.depth-carton.thickness/2, 0, carton.center_z]), carton.walls[-1]), "远端必须有箱底"
    assert carton.center_z < 0 and carton.bottom_z < -.2
    for i, point in enumerate(carton.grip_points):
        assert inside(point, carton.walls[2]), "两个抓点必须落在同一条上沿的前缘"
        assert not inside(point, carton.walls[0]) and not inside(point, carton.walls[1]), "掌心不能仍在侧沿"
        assert carton.width/2 - abs(point[1]) >= carton.grip_margin
        actual = grasp.home[:3, :3] @ point + grasp.home[:3, 3]
        np.testing.assert_allclose(actual, palms[i][:3, 3], atol=1e-12)
    np.testing.assert_allclose(grasp.home[:3, 3], np.mean([p[:3, 3] for p in palms], axis=0), atol=1e-12)
    rng = np.random.default_rng(42)
    for _ in range(24):
        target = grasp.home.copy()
        target[:3, 3] += rng.uniform(-.2, .2, 3)
        target[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        targets = grasp.targets(target)
        np.testing.assert_allclose(np.linalg.inv(targets[0]) @ targets[1], grasp.relative, atol=1e-12)
        for point, palm in zip(carton.grip_points, targets):
            np.testing.assert_allclose(target[:3, :3] @ point + target[:3, 3], palm[:3, 3], atol=1e-12)
        for flange, palm, offset in zip(engine.flange_targets(target), targets, model.tool_offsets):
            np.testing.assert_allclose(flange @ offset, palm, atol=1e-12)
    print("PASS 五面开口箱、开口朝后、双掌同一上沿且远离侧沿、旋转后刚体关系", flush=True)

    timings, maximum = [], np.zeros(2)
    steps = states = 0

    def follow(start, target, reached=True, budget=1000):
        nonlocal maximum, steps, states
        q = start.copy()
        for _ in range(budget):
            result = engine.step(q, target)
            timings.append(result.elapsed_ms)
            if not result.moved:
                if reached:
                    assert result.reason == "已到达目标", result.reason
                    error, _ = engine.errors(q, target)
                    assert error[0] <= options.position_tolerance and error[1] <= options.orientation_tolerance
                return q, result.reason
            np.testing.assert_allclose(result.points[0], q, atol=1e-7)
            assert np.max(np.abs(result.points[-1] - q)) <= options.max_joint_step + 1e-7
            assert np.max(np.abs(np.diff(result.points, axis=0))) <= options.audit_joint_step + 1e-7
            for state in result.points:
                assert np.isfinite(state).all() and np.all(state >= model.lower) and np.all(state <= model.upper)
                relative = grasp.error(model.kinematics.poses(state))
                assert relative[0] <= options.relative_position_tolerance
                assert relative[1] <= options.relative_orientation_tolerance
                maximum = np.maximum(maximum, relative)
            q = result.points[-1].copy()
            steps += 1
            states += len(result.points)
        raise AssertionError("运动未在步数预算内到达或明确停止")

    for kind in ("translation", "rotation", "mixed"):
        target = grasp.home.copy()
        if kind != "rotation":
            target[:3, 3] += [.04, .025, .04]
        if kind != "translation":
            target[:3, :3] = grasp.home[:3, :3] @ Rotation.from_euler("xyz", [8, -8, 10], degrees=True).as_matrix()
        q, _ = follow(model.home, target)
        follow(q, grasp.home)
    q = model.home.copy()
    for i in range(320):
        theta = 2*np.pi*(i % 32)/32
        target = grasp.home.copy()
        target[:3, 3] += [.02*np.sin(theta), .015*np.cos(theta), .012*np.sin(2*theta)]
        target[:3, :3] = grasp.home[:3, :3] @ Rotation.from_euler("xyz",
            [3*np.sin(theta), 3*np.cos(theta), 5*np.sin(theta)], degrees=True).as_matrix()
        q, _ = follow(q, target)
    follow(q, grasp.home)
    print("PASS 原生平移、旋转、混合运动、320 次连续目标与往返，逐状态验收", flush=True)

    # The selected mode really skips native environment collision while keeping bounds.
    model.environment.add_sphere(vamp.Sphere(palms[0][:3, 3], .3))
    assert not model.base_module.validate(model.home, model.environment, check_bounds=False)
    assert model.module.validate(model.home, model.environment, check_bounds=True)
    small = grasp.home.copy()
    small[2, 3] += .005
    assert engine.step(model.home, small).moved
    model.environment = vamp.Environment()
    outside = model.home.copy()
    outside[0] = model.upper[0] + .1
    assert not engine.step(outside, grasp.home).moved
    unreachable = grasp.home.copy()
    unreachable[0, 3] += 2
    q, reason = follow(model.home, unreachable, reached=False)
    assert reason != "已到达目标" and engine.errors(q, unreachable)[0][0] > .5
    aligned = grasp.actual(model.kinematics.poses(q))
    assert not engine.step(q, aligned).moved
    print("PASS 仿真模式真实跳过碰撞但保留限位，不可达停留及对齐", flush=True)

    session = Session(engine)
    target = grasp.home.copy()
    target[2, 3] += .02
    original = engine.step
    for action in ("pause", "reset", "align"):
        session.set_paused(False)
        session.reset()
        session.set_target(target)
        entered, release = threading.Event(), threading.Event()

        def blocked(start, goal):
            result = original(start, goal)
            entered.set()
            assert release.wait(3)
            return result

        engine.step = blocked
        thread = threading.Thread(target=session.tick)
        thread.start()
        try:
            assert entered.wait(3)
            if action == "pause":
                session.set_paused(True)
            elif action == "reset":
                session.reset()
            else:
                session.align()
            before = session.snapshot()
        finally:
            release.set()
            thread.join(3)
            engine.step = original
        assert not thread.is_alive()
        after = session.snapshot()
        np.testing.assert_array_equal(after.q, before.q)
        np.testing.assert_array_equal(after.target, before.target)
        assert before.accepted_steps == after.accepted_steps
    session.set_paused(True)
    session.set_target(target)
    assert not session.tick()
    session.set_paused(False)
    assert session.tick()
    session.reset()
    for i in range(1000):
        target = grasp.home.copy()
        target[:3, 3] += [0, .003*np.sin(i), .02]
        session.set_target(target)
    np.testing.assert_array_equal(session.snapshot().target, target)
    assert session.tick() and session.snapshot().accepted_steps == 1
    session.reset()
    np.testing.assert_array_equal(session.snapshot().q, model.home)
    np.testing.assert_array_equal(session.snapshot().target, grasp.home)
    assert session.snapshot().relative_max.max() == 0
    print("PASS 暂停恢复、求解中重置 / 对齐、1000 次目标合并、末帧重置与统计清零", flush=True)

    with tempfile.TemporaryDirectory(prefix="carton_source_check_") as directory:
        directory = Path(directory)
        (directory / "manifest.json").write_bytes((DATA / "manifest.json").read_bytes())
        (directory / record.clip.name).write_bytes((DATA / record.clip.name).read_bytes() + b"\n")
        try:
            load_recording(directory)
        except ValueError as exc:
            assert "SHA-256" in str(exc)
        else:
            raise AssertionError("不能接受修改后的源数据")
    with patch("demo.carton_rigid_drag.model.load_backend", side_effect=RuntimeError("missing test backend")):
        try:
            Model(config_path=config_path)
        except RuntimeError as exc:
            assert "build_no_collision.py" in str(exc) and "不能退回" in str(exc)
        else:
            raise AssertionError("缺失仿真后端时必须明确报错")
    print("PASS 源文件篡改拒绝、仿真后端缺失报错且不切换碰撞策略", flush=True)

    report = {"source_sha256": record.manifest["sha256"], "source_frame": record.frame_index,
        "motion_steps": steps, "checked_states": states,
        "relative_position_max_mm": float(maximum[0]*1000),
        "relative_orientation_max_deg": float(np.rad2deg(maximum[1])),
        "step_ms_median": float(np.median(timings)), "step_ms_p95": float(np.percentile(timings, 95)),
        "collision_mode": model.collision_mode, "collision_check_status": "skipped", "collision_violations": None,
        "controller_timing_verified": False}
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    self_test()
