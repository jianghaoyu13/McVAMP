"""Check the editable geometry, native FK and stored top-row reference frames."""
import unittest
import numpy as np
import yourdfpy

from demo.anta_scene.core.dimensions import Dimensions, DEFAULT
from demo.anta_scene.core.parking import PARK_XYZ, SceneSurfaces
from demo.anta_scene.planning.reach import BUILD, evaluate, palm_tools, robot_arrays
from demo.anta_scene.core.robot import URDF, load_poses
from demo.anta_scene.core.scene import VARIANTS, load_scene
from demo.anta_scene.ui.targets import top_targets


class ExperimentTest(unittest.TestCase):
    def test_resize_and_restore(self):
        BUILD.mkdir(parents=True, exist_ok=True)
        model = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        edit = Dimensions(model)
        original = robot_arrays(model)
        meshes = [np.concatenate(SceneSurfaces(load_scene(v)).triangles)
                  for v in VARIANTS.values()]
        q = np.array(list(load_poses(model).values()))
        for lengths in ((385, 425), (410, 450), (600, 400), (360, 640), (600, 640), DEFAULT):
            edit.apply(lengths)
            arrays = robot_arrays(model)
            self.assertAlmostEqual(model.get_transform("body_link4")[2, 3],
                                   .18 + sum(lengths)*.001)
            if lengths != DEFAULT:
                self.assertGreater(len(arrays[1]), 59)
            tcp, _ = evaluate(q, arrays, meshes)
            for angles, points in zip(q, tcp):
                model.update_cfg(angles)
                ref = [(model.get_transform(n) @ t)[:3, 3] + PARK_XYZ for n, t in palm_tools()]
                np.testing.assert_allclose(points, ref, atol=1e-9)
        for before, after in zip(original, arrays):
            np.testing.assert_array_equal(before, after)

    def test_targets(self):
        for variant in VARIANTS.values():
            geoms = list(load_scene(variant))
            top = top_targets(geoms, 100)
            self.assertEqual(top.shape, (10, 4, 4))
            np.testing.assert_allclose(np.linalg.det(top[:, :3, :3]), 1)
            np.testing.assert_allclose(top[:, :3, 3] - top_targets(geoms, 0)[:, :3, 3],
                                       -.1 * top[:, :3, 2], atol=1e-12)
            np.testing.assert_allclose(top[:, 1, 3], [.3, .09] * 5)
            np.testing.assert_allclose(top[0, :3, 3], [1.175, .3, 1.878], atol=.0005)
            np.testing.assert_allclose(top[-1, :3, 3], [1.651, .09, 1.948], atol=.0005)


if __name__ == "__main__":
    unittest.main()
