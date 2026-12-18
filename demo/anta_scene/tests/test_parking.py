"""Check the parking pose against both supplied scenes without starting Viser."""

import unittest

import numpy as np
import yourdfpy
from viser.transforms import SO3

from demo.anta_scene.core.parking import PARK_XYZ, PARK_YAW_DEG, SceneSurfaces, world_spheres
from demo.anta_scene.core.robot import URDF, load_poses
from demo.anta_scene.core.scene import VARIANTS, load_scene


class ParkingTest(unittest.TestCase):
    def test_nearest_millimetre(self):
        model = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        model.update_cfg(load_poses(model)["准备"])
        rotation = SO3.from_z_radians(np.deg2rad(PARK_YAW_DEG)).as_matrix()
        np.testing.assert_allclose(rotation, np.eye(3))
        centers, radii, names = world_spheres(model, PARK_XYZ, rotation)
        self.assertEqual(len(names), 59)

        for layout in VARIANTS.values():
            with self.subTest(layout=layout):
                surfaces = SceneSurfaces(load_scene(layout))
                baskets = [i for i, n in enumerate(surfaces.names) if n.endswith("/basket")]
                self.assertEqual(len(baskets), 3)
                mid_y = (surfaces.lo[baskets, 1] + surfaces.hi[baskets, 1]) / 2
                np.testing.assert_allclose(mid_y, PARK_XYZ[1], atol=1e-6)

                gap, pair = surfaces.nearest(centers, radii, names)
                self.assertEqual(pair, ("base_link_sphere_7", "shelving_1/shelving1_2"))
                self.assertAlmostEqual(gap * 1000, 0.477, places=3)
                ahead, _ = surfaces.nearest(centers + [0.001, 0, 0], radii, names)
                self.assertLess(ahead, 0)


if __name__ == "__main__":
    unittest.main()
