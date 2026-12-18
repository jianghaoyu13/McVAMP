"""Compare the native reachability sampler with yourdfpy and trimesh."""
import json
import unittest

import numpy as np
import yourdfpy

from demo.anta_scene.core.parking import PARK_XYZ, SceneSurfaces, world_spheres
from demo.anta_scene.planning.reach import BUILD, PAIRS, evaluate, palm_tools, robot_arrays
from demo.anta_scene.core.robot import URDF, load_poses
from demo.anta_scene.core.scene import VARIANTS, load_scene


class ReachTest(unittest.TestCase):
    def test_ready_palms_face_shelf(self):
        model = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        ready = load_poses(model)["准备"]
        for joint, value in zip(model.actuated_joints, ready):
            self.assertTrue(joint.limit.lower <= value <= joint.limit.upper, joint.name)
        model.update_cfg(ready)
        for name, offset in palm_tools():
            palm = model.get_transform(name) @ offset
            self.assertGreater(palm[0, 2], .95)  # Palm normal toward shelf (+X).
            self.assertGreater(palm[2, 0], .98)  # Fingers up (+Z).

    def test_fk_and_filters(self):
        BUILD.mkdir(parents=True, exist_ok=True)
        model = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        sites = [SceneSurfaces(load_scene(v)) for v in VARIANTS.values()]
        arrays = robot_arrays(model)
        ready, reach, zero = load_poses(model).values()
        limits = np.array([(j.limit.lower, j.limit.upper) for j in model.actuated_joints])
        random = np.random.default_rng(12).uniform(*limits.T, size=(128, 20))
        q = np.vstack([ready, reach, zero, random])
        tcp, flags = evaluate(q, arrays, [np.concatenate(s.triangles) for s in sites])
        self.assertEqual(flags[:3].tolist(), [3, 0, 3])
        allowed = {frozenset((p["first"]["name"], p["second"]["name"]))
                   for p in json.loads(PAIRS.read_text())["allowed_collisions"]}
        links = [l.name for l in model.robot.links for _ in l.collisions]
        a, b = np.array([(i, j) for i, u in enumerate(links) for j, v in enumerate(links[:i])
                         if u != v and frozenset((u, v)) not in allowed]).T
        tools = list(palm_tools())
        for angles, points, flag in zip(q, tcp, flags):
            model.update_cfg(angles)
            ref = [(model.get_transform(n) @ t)[:3, 3] + PARK_XYZ for n, t in tools]
            np.testing.assert_allclose(points, ref, atol=1e-9)
            c, r, names = world_spheres(model, PARK_XYZ, np.eye(3))
            ground = np.any((c[:, 2] <= r) & (np.array(links) != "base_link"))
            blocked = np.any(np.linalg.norm(c[a] - c[b], axis=1) <= r[a] + r[b])
            for bit, site in enumerate(sites):
                ok = not (ground or blocked) and site.nearest(c, r, names)[0] > 0
                self.assertEqual(bool(flag & (1 << bit)), ok)


if __name__ == "__main__":
    unittest.main()
