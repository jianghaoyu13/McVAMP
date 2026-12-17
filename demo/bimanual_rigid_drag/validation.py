"""Deterministic native integration checks; no browser or listening port required."""

import json
from pathlib import Path
import tempfile
import threading

import numpy as np
from scipy.spatial.transform import Rotation
import vamp

from .engine import Engine, pose_error
from .model import Model
from .session import Session


def self_test(config_path=None):
    model = Model(config_path=config_path)
    engine = Engine(model)
    o, grasp = engine.options, engine.grasp
    timings = []
    maximum = np.zeros(2)
    checked_states = 0
    motion_steps = 0

    # Compare the tool FK against the URDF hand-base chain, not the flange alone.
    palms = model.kinematics.poses(model.home)
    flanges = model.flange_kinematics.poses(model.home)
    for palm, parent, local, flange, tool in zip(palms, model.palm_parent_kinematics.poses(model.home),
            model.palm_local_offsets, flanges, model.tool_offsets):
        np.testing.assert_allclose(palm, parent @ local, atol=1e-9)
        np.testing.assert_allclose(palm, flange @ tool, atol=1e-9)
        assert np.linalg.norm(palm[:3, 3] - flange[:3, 3]) > .08
    direction = palms[1][:3, 3] - palms[0][:3, 3]
    direction /= np.linalg.norm(direction)
    assert palms[0][:3, 2] @ direction > .99, "左掌心应朝向右掌心"
    assert palms[1][:3, 2] @ -direction > .99, "右掌心应朝向左掌心"
    assert palms[0][:3, 0] @ palms[1][:3, 0] > .99, "两手手指应同向"
    print("PASS 掌心表面偏移、手掌安装段、相向法向与初始手指方向", flush=True)

    def follow(q, target, require_reached=True, budget=500):
        nonlocal maximum, checked_states, motion_steps
        q = q.copy()
        for _ in range(budget):
            step = engine.step(q, target)
            timings.append(step.elapsed_ms)
            if not step.moved:
                if require_reached:
                    assert step.reason == "已到达目标", step.reason
                    error, _ = engine.errors(q, target)
                    assert error[0] <= o.position_tolerance and error[1] <= o.orientation_tolerance, error
                return q, step.reason
            assert np.max(np.abs(step.points[-1] - q)) <= o.max_joint_step + 1e-7
            assert np.max(np.abs(np.diff(step.points, axis=0))) <= o.audit_joint_step + 1e-7
            np.testing.assert_allclose(step.points[0], q, atol=1e-7)
            for sample in step.points:
                assert model.module.validate(sample, model.environment, check_bounds=True)
                relative = grasp.error(model.kinematics.poses(sample))
                assert relative[0] <= o.relative_position_tolerance, relative
                assert relative[1] <= o.relative_orientation_tolerance, relative
                maximum = np.maximum(maximum, relative)
            checked_states += len(step.points)
            motion_steps += 1
            q = step.points[-1].copy()
        raise AssertionError("目标在步数预算内既未到达，也未明确停止")

    # Arbitrary 6-DOF object changes preserve the full transform, not only distance.
    rng = np.random.default_rng(42)
    for _ in range(24):
        target = grasp.home.copy()
        target[:3, 3] += rng.uniform(-.2, .2, 3)
        target[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        left, right = grasp.targets(target)
        flange_goals = engine.flange_targets(target)
        for palm, flange, tool in zip((left, right), flange_goals, model.tool_offsets):
            np.testing.assert_allclose(flange @ tool, palm, atol=1e-12)
        np.testing.assert_allclose(np.linalg.inv(flange_goals[0]) @ flange_goals[1],
                                   engine.flange_relative, atol=1e-12)
        np.testing.assert_allclose(np.linalg.inv(left) @ right, grasp.relative, atol=1e-12)
        np.testing.assert_allclose((left[:3, 3] + right[:3, 3]) / 2, target[:3, 3], atol=1e-12)
        assert pose_error(grasp.actual([left, right]), target).max() < 1e-12
    assert model.module.satisfied(model.home, engine.constraints(grasp.home), engine.settings)
    print("PASS 刚体映射、TCP 中点、完整相对变换、原生约束起点", flush=True)

    # Distinct 6-DOF offsets catch side swaps and world-frame translations which
    # the symmetric defaults alone cannot expose.
    calibration = json.loads(json.dumps(model.tool_config))
    calibration["palm_tcps"]["left"].update(xyz_m=[.011, -.002, .078], rpy_deg=[175, -88, 2])
    calibration["palm_tcps"]["right"].update(xyz_m=[.009, .003, .071], rpy_deg=[182, -92, -1])
    with tempfile.TemporaryDirectory(prefix="palm_tcp_validation_") as directory:
        path = Path(directory) / "config.json"
        path.write_text(json.dumps(calibration))
        custom = Model(config_path=path)
        custom_engine = Engine(custom)
        goal = custom_engine.grasp.home.copy()
        goal[:3, 3] += [0, 0, .005]
        goal[:3, :3] = Rotation.from_euler("y", 1, degrees=True).as_matrix()
        step = custom_engine.step(custom.home, goal)
        assert step.moved, step.reason
        expected = [p @ x for p, x in zip(custom.palm_parent_kinematics.poses(step.points[-1]),
                                          custom.palm_local_offsets)]
        np.testing.assert_allclose(custom.kinematics.poses(step.points[-1]), expected, atol=1e-9)
        calibration["palm_tcps"]["left"]["parent_frame"] = "hand1_link_2_1"
        path.write_text(json.dumps(calibration))
        try:
            Model(config_path=path)
        except ValueError as exc:
            assert "固定关节" in str(exc)
        else:
            raise AssertionError("不能把手指活动关节误当作固定掌心偏移")
    print("PASS 独立左右六维偏移配置、旋转后工具换算与活动基准拒绝", flush=True)

    for kind in ("translation", "rotation", "mixed"):
        target = grasp.home.copy()
        if kind != "rotation":
            target[:3, 3] += [.04, .03, .05]
        if kind != "translation":
            target[:3, :3] = Rotation.from_euler("xyz", [5, -5, 5], degrees=True).as_matrix()
        q, _ = follow(model.home, target)
        follow(q, grasp.home)
    print("PASS 平移、绕中点旋转、混合运动、返回起点及全部中间状态", flush=True)

    for angles in ([10, 0, 0], [0, 15, 0]):
        target = grasp.home.copy()
        target[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        q, _ = follow(model.home, target)
        follow(q, grasp.home)
    # The new palm-facing posture has a different local workspace. Preserve the
    # existing collision policy when a larger yaw approaches the shoulder/body.
    limited = grasp.home.copy()
    limited[:3, :3] = Rotation.from_euler("z", 20, degrees=True).as_matrix()
    q, reason = follow(model.home, limited, require_reached=False)
    assert reason != "已到达目标" and model.module.validate(q, model.environment, check_bounds=True)
    print("PASS 较大俯仰 / 横滚与受碰撞限制的偏航，不放宽原碰撞规则", flush=True)

    # Hundreds of changing targets keep one immutable grasp reference throughout.
    q = model.home.copy()
    for i in range(320):
        theta = 2 * np.pi * (i % 32) / 32
        target = grasp.home.copy()
        target[:3, 3] += [.015 * np.sin(theta), .015 * np.cos(theta), .01 * np.sin(2 * theta)]
        target[:3, :3] = Rotation.from_euler("xyz", [3*np.sin(theta), 3*np.cos(theta),
                                                    5*np.sin(theta)], degrees=True).as_matrix()
        q, _ = follow(q, target)
    follow(q, grasp.home)
    print("PASS 320 次连续目标与多圈往返，无相对位姿累计漂移", flush=True)

    # An unreachable target must terminate at a valid prefix, then recover locally.
    unreachable = grasp.home.copy()
    unreachable[0, 3] += 2.
    q, reason = follow(model.home, unreachable, require_reached=False)
    assert reason != "已到达目标"
    assert engine.errors(q, unreachable)[0][0] > .5
    actual = grasp.actual(model.kinematics.poses(q))
    np.testing.assert_array_equal(engine.step(q, actual).points[-1], q)
    print("PASS 不可达目标保留有效前缀，不瞬移；可对齐当前位置", flush=True)

    # Real native environment collision, with the original start remaining valid.
    collision_target = grasp.home.copy()
    collision_target[0, 3] += .16
    model.environment = vamp.Environment()
    model.environment.add_sphere(vamp.Sphere(grasp.targets(collision_target)[0][:3, 3], .015))
    assert model.module.validate(model.home, model.environment, check_bounds=True)
    q, reason = follow(model.home, collision_target, require_reached=False)
    assert "碰撞" in reason, reason
    assert model.module.validate(q, model.environment, check_bounds=True)
    model.environment = vamp.Environment()

    bad = model.home.copy()
    bad[model.names.index("left_arm_joint6")] += .1
    points, _, _ = engine.audit(model.home, bad, grasp.home, grasp.home)
    assert points is None, "不能发布打破相对位姿的关节插值"
    outside = model.home.copy()
    outside[0] = model.upper[0] + .1
    assert not engine.step(outside, grasp.home).moved
    for invalid in (np.full((4, 4), np.nan), np.zeros((4, 4)), np.eye(3)):
        try:
            engine.step(model.home, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("无效目标未拒绝")
    print("PASS 原生碰撞拦截、关节限位、相对误差拦截和无效输入", flush=True)

    # Pause/reset/align while a real native solve is in flight, before its commit.
    session = Session(engine)
    goal = grasp.home.copy()
    goal[2, 3] += .025
    original_step = engine.step
    for action in ("pause", "reset", "align"):
        session.set_paused(False)
        session.reset()
        session.set_target(goal)
        entered, release = threading.Event(), threading.Event()

        def blocked_step(start, target):
            result = original_step(start, target)
            entered.set()
            assert release.wait(3), "并发测试未释放"
            return result

        engine.step = blocked_step
        worker = threading.Thread(target=session.tick)
        worker.start()
        try:
            assert entered.wait(3), "原生求解未开始"
            if action == "pause":
                session.set_paused(True)
            elif action == "reset":
                session.reset()
            else:
                session.align()
            before = session.snapshot()
        finally:
            release.set()
            worker.join(3)
            engine.step = original_step
        assert not worker.is_alive()
        after = session.snapshot()
        np.testing.assert_array_equal(after.q, before.q)
        np.testing.assert_array_equal(after.target, before.target)
        assert after.accepted_steps == before.accepted_steps

    session.set_paused(True)
    session.set_target(goal)
    frozen = session.snapshot().q
    assert not session.tick()
    np.testing.assert_array_equal(session.snapshot().q, frozen)
    session.set_paused(False)
    assert session.tick()
    # Latest-target mailbox overwrites 1000 events without producing a work queue.
    session.reset()
    for i in range(1000):
        target = grasp.home.copy()
        target[:3, 3] += [0, .005*np.sin(i), .02]
        session.set_target(target)
    np.testing.assert_array_equal(session.snapshot().target, target)
    assert session.tick()
    assert session.snapshot().accepted_steps == 1
    assert session.snapshot().relative_max[0] > 0
    session.reset()
    np.testing.assert_array_equal(session.snapshot().relative_max, np.zeros(2))
    print("PASS 求解中暂停 / 重置 / 对齐、恢复跟随、1000 次目标合并、统计清零", flush=True)

    report = {"motion_steps": motion_steps, "checked_states": checked_states,
              "relative_position_max_mm": float(maximum[0] * 1000),
              "relative_orientation_max_deg": float(np.rad2deg(maximum[1])),
              "step_ms_median": float(np.median(timings)), "step_ms_p95": float(np.percentile(timings, 95)),
              "collision_model": "39 spheres", "controller_timing_verified": False}
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    self_test()
