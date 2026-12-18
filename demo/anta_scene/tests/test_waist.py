"""Named waist preset persistence and whole-robot checks."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yourdfpy

from demo.anta_scene.core.parking import PARK_XYZ, SceneSurfaces
from demo.anta_scene.core.robot import URDF, load_poses
from demo.anta_scene.core.scene import load_scene
from demo.anta_scene.ui.waist import load_presets, save_presets, validate


class WaistTest(unittest.TestCase):
    def test_storage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "waist_presets.json"
            self.assertEqual(load_presets(path), {})
            data = {"上层": dict(angles_rad=[-.1,.35,-.25,.05], lengths_mm=[460,500])}
            save_presets(path, data)
            self.assertEqual(load_presets(path), data)
            data["上层"]["angles_rad"] = [1, 2]
            save_presets(path, data)
            with self.assertRaises(ValueError):
                load_presets(path)

    def test_validate(self):
        model = yourdfpy.URDF.load(str(URDF), load_meshes=False)
        poses = load_poses(model)
        site = SceneSurfaces(load_scene("yellow"))
        pose = np.eye(4)
        pose[:3,3] = PARK_XYZ
        q = np.asarray(poses["准备"])
        validate(URDF, (360,400), site, pose, q)
        with self.assertRaisesRegex(ValueError, "碰撞"):
            validate(URDF, (360,400), site, pose, np.asarray(poses["前伸"]))
        q[0] = 1
        with self.assertRaisesRegex(ValueError, "超限"):
            validate(URDF, (360,400), site, pose, q)
