"""Run using the local shoe_box_grasp.json fit and visual meshes."""
import tempfile
from pathlib import Path
import unittest
import json

import numpy as np
import trimesh

from demo.anta_scene.grasp.grasp_preview import DEFAULT_FILE, box_parts, hand_parts, load_fit
from demo.anta_scene.core.robot import load_robot


class FingerFitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from demo.anta_scene.grasp.finger_fit import Fingers
        cls.data, h, cls.options = load_fit(DEFAULT_FILE)
        model = load_robot()
        cls.hand = Fingers(model,h,list(hand_parts(model,h)))

    def test_contact(self):
        from demo.anta_scene.grasp.finger_fit import PRESETS, preset, shape
        for index,(asset,dims,pose) in enumerate(self.options.values()):
            box = shape(trimesh.util.concatenate(box_parts(asset,dims)).apply_transform(pose))
            q,off = preset(index, PRESETS[2])
            gaps, bad, depth = self.hand.check(self.hand.transforms(q,off),box,pose,dims)
            self.assertGreater(depth, .02*1000)
            self.assertFalse(bad)
            self.assertTrue(all(0 <= d <= .2 for d,_ in gaps))
            q,off = preset(index, PRESETS[1])
            self.assertFalse(off.any())
            gaps, bad, depth = self.hand.check(self.hand.transforms(q,off),box,pose,dims)
            self.assertFalse(bad)
            self.assertEqual(depth,0)
            q[3] = 40
            gaps, _, depth = self.hand.check(self.hand.transforms(q,off),box,pose,dims)
            self.assertLess(gaps[2][0],0)
            self.assertEqual(depth,0)

    def test_save(self):
        from demo.anta_scene.grasp.finger_fit import PRESETS, preset, read_pose
        name = next(iter(self.options))
        _,dims,pose = self.options[name]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"pose.json"
            for kind in PRESETS:
                q,off = preset(0,kind)
                self.hand.save(path,name,dims,pose,q,off,"test")
                label,angles,shift = read_pose(path,self.options,self.hand.maximum)
                self.assertEqual(name,label)
                np.testing.assert_allclose(angles,q)
                np.testing.assert_allclose(off,shift)
                out = json.loads(path.read_text())
                if not off.any():
                    np.testing.assert_allclose(out["T_EE_from_box"],self.data["T_EE_from_box"],atol=1e-10)
                np.testing.assert_allclose(out["T_EE_from_hole"] @ pose,out["T_EE_from_box"],atol=1e-10)
