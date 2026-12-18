"""Regression tests for parked single-arm pose planning and dense path checks."""
import unittest

import numpy as np
import yourdfpy
from scipy.spatial.transform import Rotation

from demo.anta_scene.core.dimensions import Dimensions
from demo.anta_scene.core.parking import PARK_XYZ, SceneSurfaces
from demo.anta_scene.planning.planner import Checker, parabola, plan, swing
from demo.anta_scene.planning.reach import MODES, active_names, evaluate, palm_tools, robot_arrays
from demo.anta_scene.core.robot import URDF, load_poses
from demo.anta_scene.core.scene import load_scene
from demo.anta_scene.ui.shelf import tilted
from demo.anta_scene.ui.targets import top_targets


class PlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        cls.start = np.array(load_poses(cls.model)["准备"])
        cls.items = list(load_scene("yellow"))
        cls.site = SceneSurfaces(cls.items)
        cls.meshes = [np.concatenate(s.triangles) for s in
                      (cls.site, SceneSurfaces(load_scene("grey")))]

    def test_pose_paths(self):
        for side in (0, 1):
            goal = top_targets(self.items, 300)[side]
            result = plan(URDF, self.site, (460, 500), self.start, side, MODES[0], goal)
            self.assertIsNotNone(result.path, result.message)
            self.assertLessEqual(np.max(np.abs(np.diff(result.path, axis=0))), .002001)
            np.testing.assert_array_equal(result.path[0], self.start)
            m = yourdfpy.URDF.load(str(URDF), load_meshes=False)
            Dimensions(m).apply((460,500))
            fixed = [j for j, n in enumerate(m.actuated_joint_names)
                     if n not in active_names(side, MODES[0])]
            self.assertTrue(np.all(result.path[:,fixed] == self.start[fixed]))
            tcp, flags = evaluate(result.path, robot_arrays(m), self.meshes)
            self.assertTrue(np.all(flags & 1))
            np.testing.assert_allclose(tcp[:, side], result.points)
            m.update_cfg(result.path[-1])
            frame, offset = list(palm_tools())[side]
            final = m.get_transform(frame) @ offset
            self.assertLessEqual(np.linalg.norm(final[:3,3]+PARK_XYZ-goal[:3,3]), .001)
            angle = Rotation.from_matrix(goal[:3,:3].T @ final[:3,:3]).magnitude()
            self.assertLessEqual(np.rad2deg(angle), .5)

    def test_seven_axis_and_failure(self):
        m = self.model
        m.update_cfg(self.start)
        frame, offset = list(palm_tools())[1]
        target = m.get_transform(frame) @ offset
        target[:3,3] += PARK_XYZ
        target[0,3] += .02
        out = plan(URDF, self.site, (360,400), self.start, 1, MODES[1], target)
        self.assertIsNotNone(out.path, out.message)
        self.assertTrue(np.all(out.path[:,:13] == self.start[:13]))
        target[0,3] = 10.
        out = plan(URDF, self.site, (360,400), self.start, 1, MODES[1], target)
        self.assertIn("未找到逆解", out.message)
        target = top_targets(self.items, 100)[0]
        out = plan(URDF, self.site, (360,400), self.start, 0, MODES[0], target)
        self.assertIn("碰撞", out.message)

    def test_arc_seven_axis_custom_waist(self):
        start = self.start.copy()
        start[:4] = [-.1, .35, -.25, .05]
        goal = top_targets(self.items, 300)[0]
        out = plan(URDF, self.site, (460,500), start, 0, MODES[1], goal,
                   orient=False, lift_mm=200, fallback=False)
        self.assertIsNotNone(out.path, out.message)
        fixed = np.r_[0:6,13:20]
        self.assertTrue(np.all(out.path[:, fixed] == start[fixed]))
        self.assertLessEqual(np.abs(np.diff(out.path,axis=0)).max(), .002001)
        self.assertLessEqual(np.linalg.norm(out.points[-1]-goal[:3,3]), .001)
        self.assertLess(out.points[-1,2], out.points[-2,2])
        self.assertGreater(out.points[:,2].max(), goal[2,3]+.01)
        m = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        Dimensions(m).apply((460,500))
        tcp, flags = evaluate(out.path, robot_arrays(m), self.meshes)
        self.assertTrue(np.all(flags & 1))
        np.testing.assert_allclose(tcp[:,0], out.points)

    def test_arc_retry_and_fallback(self):
        ref, height = parabola(np.zeros(3), np.ones(3), 10)
        self.assertGreater(height, 250)
        self.assertLess(ref[-1,2], ref[-2,2])
        start = self.start.copy()
        start[:4] = [-.2,.55,-.35,0.]
        goal = top_targets(self.items, 300)[0]
        def attempt(retry, fallback):
            return plan(URDF, self.site, (460,500), start, 0, MODES[1], goal,
                        orient=False, lift_mm=200, retry=retry, fallback=fallback)
        failed = attempt(False, False)
        self.assertIsNone(failed.path)
        self.assertIsNotNone(failed.failed)
        retried = attempt(True, False)
        self.assertIsNotNone(retried.path, retried.message)
        self.assertIsNone(retried.failed)
        backup = attempt(False, True)
        self.assertIn("回退普通规划", backup.message)
        self.assertIsNotNone(backup.path, backup.message)

    def test_swing_antipodes(self):
        a = np.array([[0.,0.,1.], [0.,0.,-1.], [1.,0.,0.]])
        b = np.array([0.,0.,-1.])
        rotated = Rotation.from_rotvec(swing(a, b)).apply(a)
        np.testing.assert_allclose(rotated, np.tile(b, (3,1)), atol=1e-12)

    def test_palm_direction(self):
        items = tilted(self.items, 25, "A")
        site = SceneSurfaces(items)
        m = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        Dimensions(m).apply((460,500))
        for side, mode, lift in ((0, MODES[1], 200), (1, MODES[0], 200), (0, MODES[1], 500)):
            start = self.start.copy()
            if mode == MODES[1]:
                start[:4] = [-.1,.35,-.25,.05]
            goal = top_targets(items, 300)[side]
            normal = goal[:3,2].copy() if side else np.array([0.,0.,-1.])
            # The raw pose may have been rotated in the editor.
            goal[:3,:3] = np.eye(3)
            out = plan(URDF, site, (460,500), start, side, mode, goal, normal=normal,
                       lift_mm=lift, retry=False, fallback=lift==500)
            self.assertIsNotNone(out.path, out.message)
            if lift == 500:
                self.assertIn("回退普通规划", out.message)
            else:
                self.assertIsNone(out.failed)
                self.assertIsNotNone(out.reference)
            if mode == MODES[1]:
                self.assertTrue(np.all(out.path[:,:4] == start[:4]))
            frame, offset = list(palm_tools())[side]
            m.update_cfg(out.path[-1])
            pose = m.get_transform(frame) @ offset
            self.assertGreaterEqual(pose[:3,2] @ normal, np.cos(np.deg2rad(.5)))
            self.assertLessEqual(np.linalg.norm(pose[:3,3]+PARK_XYZ-goal[:3,3]), .001)
            if lift == 200:
                errors = []
                for q in out.path[::20]:
                    m.update_cfg(q)
                    errors.append(1 - (m.get_transform(frame) @ offset)[:3,2] @ normal)
                self.assertLess(np.max(np.diff(errors)), .01)

    def test_collision_and_detour(self):
        model = self.model
        poses = np.array(list(load_poses(model).values()))
        with Checker(robot_arrays(model), self.site) as check:
            self.assertEqual(check(poses)[0].tolist(), [True,False,True])
        goal = top_targets(self.items, 300)[1]
        out = plan(URDF, self.site, (460,500), self.start, 1, MODES[0], goal, orient=False)
        self.assertIsNotNone(out.path, out.message)
        self.assertLessEqual(np.linalg.norm(out.points[-1]-goal[:3,3]), .001)


if __name__ == "__main__":
    unittest.main()
