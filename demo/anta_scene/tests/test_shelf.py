"""Geometric invariants for upper shelf inclination and the two mounting axes."""
import unittest

import numpy as np

from demo.anta_scene.core.parking import SceneSurfaces
from demo.anta_scene.core.scene import is_upper, load_scene
from demo.anta_scene.ui.shelf import PIVOTS, axis_line, tilted
from demo.anta_scene.ui.targets import top_targets


class ShelfTest(unittest.TestCase):
    def test_rigid_tier(self):
        for layout in ("yellow", "grey"):
            original = list(load_scene(layout))
            self.assertEqual(sum(is_upper(item[1]) for item in original), 22)
            ref = top_targets(original, 100)
            for pivot in PIVOTS:
                self.assertIs(tilted(original, 12, pivot), original)
                ends = axis_line(original, pivot)
                for angle in (13, 20, 25, 30):
                    items = tilted(original, angle, pivot)
                    np.testing.assert_allclose(axis_line(items, pivot), ends, atol=1e-12)
                    targets = top_targets(items, 100)
                    transform = targets[0] @ np.linalg.inv(ref[0])
                    np.testing.assert_allclose(targets, transform @ ref, atol=1e-12)
                    # Original MJCF quaternion is rounded to six decimal places.
                    slope = np.rad2deg(np.arctan2(targets[0,2,0], targets[0,0,0]))
                    self.assertAlmostEqual(slope, angle, delta=.0001)
                    for before, after in zip(original, items):
                        expected = transform @ before[3] if is_upper(before[1]) else before[3]
                        np.testing.assert_allclose(after[3], expected, atol=1e-12)

    def test_center_vs_front(self):
        original = list(load_scene("yellow"))
        center = tilted(original, 30, "A")
        front = tilted(original, 30, "C")
        self.assertLess(axis_line(original, "C")[0,0], axis_line(original, "A")[0,0])
        self.assertLess(axis_line(center, "C")[0,2], axis_line(front, "C")[0,2])
        self.assertGreater(axis_line(front, "A")[0,2], axis_line(center, "A")[0,2])
        sites = [SceneSurfaces(items) for items in (original, center, front)]
        for i, name in enumerate(sites[0].names):
            same = np.array_equal(sites[1].triangles[i], sites[2].triangles[i])
            self.assertEqual(same, not is_upper(name))
            if not is_upper(name):
                np.testing.assert_array_equal(sites[0].triangles[i], sites[1].triangles[i])
        for angle in (11, 31):
            with self.assertRaises(ValueError):
                tilted(original, angle, "A")


if __name__ == "__main__":
    unittest.main()
