"""Single-arm sampling, cache and click-to-pose contract."""
import unittest
import numpy as np
import yourdfpy

from demo.anta_scene.core.dimensions import Dimensions
from demo.anta_scene.core.parking import PARK_XYZ, SceneSurfaces
from demo.anta_scene.planning.reach import (LAYOUTS, MODES, load_samples, palm_tools, restore_sample,
                   single_arm_samples, workspace)
from demo.anta_scene.core.robot import URDF, load_poses
from demo.anta_scene.core.scene import VARIANTS, load_scene


class SingleArmTest(unittest.TestCase):
    def test_modes(self):
        model = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        ready = np.asarray(load_poses(model)["准备"])
        sites = {k: SceneSurfaces(load_scene(v)) for k, v in VARIANTS.items()}
        tools = list(palm_tools())
        edit = Dimensions(model)
        for lengths in ((360, 400), (410, 450)):
            edit.apply(lengths)
            paths = workspace(model, ready, sites, power=9)
            self.assertEqual(len(set(paths.values())), 4)
            for mode, dof in zip(MODES, (11, 7)):
                for side, prefix in enumerate(("left_arm_", "right_arm_")):
                    active, q = single_arm_samples(model, ready, side, mode, 9)
                    expected = [i for i, n in enumerate(model.actuated_joint_names)
                                if n.startswith(prefix) or (dof == 11 and i < 4)]
                    np.testing.assert_array_equal(active, expected)
                    np.testing.assert_array_equal(np.flatnonzero(np.ptp(q, axis=0)), expected)
                    fixed = np.setdiff1d(np.arange(len(ready)), active)
                    np.testing.assert_array_equal(q[:, fixed], np.tile(ready[fixed], (len(q), 1)))
                    frame, offset = tools[side]
                    for layout in LAYOUTS:
                        samples = load_samples(paths[mode, side], layout)
                        points = samples[0]
                        self.assertGreater(len(points), 0)
                        for row in (0, len(points)//2, len(points)-1):
                            restored = restore_sample(samples, row)
                            np.testing.assert_array_equal(restored[fixed], ready[fixed])
                            model.update_cfg(restored)
                            actual = (model.get_transform(frame) @ offset)[:3, 3] + PARK_XYZ
                            np.testing.assert_allclose(actual, points[row], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
