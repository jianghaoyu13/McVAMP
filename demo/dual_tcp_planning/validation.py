"""Headless integration checks for FK, selectable planners, and unreachable goals."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import xml.etree.ElementTree as ET
from planning import PlannerBackend
from visualization import tcp_path_segments


def self_test(config):
    for preset_name in config.initial_poses["presets"]:
        check_preset(config, preset_name)


def check_preset(config, preset_name):
    backend = PlannerBackend(config, preset_name=preset_name)
    import yourdfpy

    urdf = yourdfpy.URDF.load(str(config.urdf_path), load_meshes=False)
    collision_links = ET.parse(backend.collision_urdf_path).getroot().findall("link")
    home_valid = backend.module.validate(backend.home, backend.environment, check_bounds=True)
    if not backend.shared_joints:
        assert home_valid
    else:
        assert backend.module.n_spheres() == sum(len(link.findall("collision")) for link in collision_links)
    if config.initial_poses["presets"][preset_name]["zero_all_joints"]:
        assert all(value == 0 for value in backend.defaults.values())
        assert np.count_nonzero(backend.home) == 0
    for q in (backend.home, backend.example_configuration()):
        values = dict(backend.defaults)
        values.update(zip(backend.names, q))
        urdf.update_cfg(values)
        for tcp_frame, pose in zip(config.data["robot"]["tcp_frames"], backend.kinematics.poses(q)):
            np.testing.assert_allclose(pose, urdf.get_transform(tcp_frame), atol=1e-8)
        np.testing.assert_allclose(backend.module.eefk(q), backend.kinematics.poses(q)[0], atol=5e-6)
        expected = []
        for link in collision_links:
            t = urdf.get_transform(link.get("name"))
            for collision in link.findall("collision"):
                point = np.fromstring(collision.find("origin").get("xyz"), sep=" ")
                radius = float(collision.find("geometry/sphere").get("radius"))
                expected.append([*(t[:3, :3] @ point + t[:3, 3]), radius])
        expected = np.asarray(expected)
        actual = np.asarray([[s.x, s.y, s.z, s.r] for s in backend.module.fk(q)])
        rows, cols = linear_sum_assignment(cdist(expected, actual))
        np.testing.assert_allclose(expected[rows], actual[cols], atol=5e-6, rtol=0)
    print(f"PASS {preset_name}: home valid={home_valid}; TCPs and original collision spheres match full URDF")
    if not home_valid:
        assert backend.shared_joints, "A validated 14-DOF initial pose regressed"
        try:
            backend.solve(backend.home, backend.kinematics.poses(backend.home), budget=100)
        except ValueError as error:
            assert "start" in str(error)
        else:
            raise AssertionError("The 18-DOF baseline must not bypass the rejected-start gate")
        print("PASS active-waist baseline: FK checked; colliding start explicitly rejected; no false planning success")
        return
    targets = backend.kinematics.poses(backend.example_configuration())
    unchanged = backend.inverse(backend.home, backend.kinematics.poses(backend.home))
    np.testing.assert_array_equal(unchanged, backend.home)
    for label, name in config.planners.items():
        result = backend.solve(backend.home, targets, planner_name=name, budget=2000)
        assert all(p <= config.data["ik"]["position_tolerance_m"] and (
            not config.data["planning"]["match_orientation"]
            or r <= np.deg2rad(config.data["ik"]["orientation_tolerance_deg"])) for p, r in result["errors"])
        if backend.shared_joints:
            assert np.linalg.norm(result["points"][-1, backend.shared_joints] -
                                  backend.home[backend.shared_joints]) > 1e-3, "Shared torso joints did not participate in IK"
        assert backend.module.satisfied(result["points"][-1], backend.ik.constraints(
            targets, config.data["planning"]["match_orientation"]), backend.ik.projection)
        print(f"PASS {preset_name} / {label}: {len(result['points'])} frames; errors {result['errors']}")
    segments = tcp_path_segments(backend.kinematics, result["points"])
    for side, tcp_frame in enumerate(config.data["robot"]["tcp_frames"]):
        assert segments[side].shape == (len(result["points"]) - 1, 2, 3)
        for i in (0, len(result["points"]) // 2, len(result["points"]) - 2):
            values = dict(backend.defaults)
            values.update(zip(backend.names, result["points"][i]))
            urdf.update_cfg(values)
            np.testing.assert_allclose(segments[side][i, 0], urdf.get_transform(tcp_frame)[:3, 3], atol=1e-7)
    print("PASS both TCP trajectory curves match independent URDF FK")
    # Change only target orientations. Position-only mode must actually release
    # those rows, rather than accidentally holding the requested orientations.
    positions_only = [target.copy() for target in targets]
    for target in positions_only:
        target[:3, :3] = Rotation.from_euler("z", 1.0).as_matrix() @ target[:3, :3]
    position_result = backend.solve(backend.home, positions_only, budget=2000, match_orientation=False)
    assert all(p <= config.data["ik"]["position_tolerance_m"] for p, _ in position_result["errors"])
    assert any(r > np.deg2rad(config.data["ik"]["orientation_tolerance_deg"])
               for _, r in position_result["errors"])
    assert backend.module.satisfied(position_result["points"][-1], backend.ik.constraints(
        positions_only, False), backend.ik.projection)
    print("PASS native task-space constraints; position-only IK releases target orientation; unchanged goals preserve posture")
    far = [t.copy() for t in targets]
    far[0][:3, 3] = [10, 10, 10]
    try:
        backend.inverse(backend.home, far, attempts=1)
    except ValueError:
        print("PASS unreachable target rejected")
    else:
        raise AssertionError("Unreachable target was accepted")
