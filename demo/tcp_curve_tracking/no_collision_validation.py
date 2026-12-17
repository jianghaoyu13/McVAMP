"""Native acceptance checks for the explicitly unchecked simulation backend."""

from dataclasses import replace
import json
import tempfile
import unittest

import numpy as np
import vamp

from .curves import CurveSpec
from .engine import Engine, Options
from .model import Model
from .motion import PlaybackAudit, sample_motion
from .recorded_engine import RecordedEngine
from .recordings import RecordedReference, source_audit
from .reports import read_result, write_result


class SimulationAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Model(recorded=True, ignore_collisions=True)
        cls.options = Options(ignore_collisions=True)
        cls.reference = RecordedReference(cls.model, "carton_upper_pick.yaml")

    def test_native_self_and_environment_collisions_are_skipped_but_bounds_remain(self):
        m, q = self.model, self.reference.start
        self.assertFalse(m.base_module.validate(q, m.environment, check_bounds=True))
        env = vamp.Environment()
        env.add_sphere(vamp.Sphere([0., 0., 1.], 10.))
        self.assertTrue(m.module.validate(q, env, check_bounds=True))
        self.assertTrue(m.module.validate_motion(q, self.reference.configuration(.1).astype(np.float32), env, check_bounds=True))
        invalid = q.copy()
        invalid[0] = m.upper[0] + .1
        self.assertFalse(m.module.validate(invalid, env, check_bounds=True))
        self.assertFalse(m.module.validate_motion(q, invalid, env, check_bounds=True))
        audit = source_audit(self.reference)
        self.assertIsNone(audit["collision_samples"])
        self.assertIsNone(audit["collision_edges"])
        self.assertTrue(audit["start_valid"])

    def test_both_robot_variants_keep_bounds_fk_and_metric(self):
        for m in (self.model, Model(ignore_collisions=True)):
            for q in (m.home, m.home + .01):
                np.testing.assert_array_equal(m.module.lower_bounds(), m.base_module.lower_bounds())
                np.testing.assert_array_equal(m.module.upper_bounds(), m.base_module.upper_bounds())
                np.testing.assert_allclose(m.module.eefk(q), m.base_module.eefk(q), atol=1e-6)
                for a, b in zip(m.module.fk(q), m.base_module.fk(q)):
                    np.testing.assert_allclose([*a.position, a.r], [*b.position, b.r], atol=1e-6)
            costs = []
            for module in (m.module, m.base_module):
                path = module.Path()
                path.append(m.home)
                path.append(m.home + .01)
                costs.append(path.cost())
            self.assertAlmostEqual(*costs, places=6)

    def test_recorded_three_methods_and_continuous_playback(self):
        for method in ("mcvamp", "continuous_ik", "endpoint"):
            result = RecordedEngine(self.model, self.reference.name, self.options).solve(method)
            self.assertTrue(result.metrics["completed"], result.metrics["reason"])
            self.assertEqual(result.metrics["collision_mode"], "disabled_simulation")
            self.assertEqual(result.metrics["collision_check_status"], "skipped")
            self.assertIsNone(result.metrics["collision_violations"])
            self.assertEqual(result.metrics["bounds_violations"], 0)
            self.assertEqual(result.metrics["success"], method != "endpoint")
            if method != "endpoint":
                self.assertLessEqual(result.errors[:, [0, 2]].max(), .003)
                self.assertLessEqual(result.errors[:, [1, 3]].max(), np.deg2rad(2))
            else:
                self.assertGreater(result.errors[:, [0, 2]].max(), .003)
            audit = PlaybackAudit(self.model, result)
            for fraction in np.linspace(0, 1, 301):
                valid, _, reason = audit.check(sample_motion(result, fraction, self.reference.clip.duration))
                self.assertTrue(valid, reason)

    def test_joint_limit_failure_still_rejected_and_mode_mismatch_rejected(self):
        invalid = self.model.home.copy()
        invalid[0] = self.model.upper[0] + .1
        result = Engine(self.model, CurveSpec(kind="line"), self.options, start=invalid).solve()
        self.assertFalse(result.metrics["success"])
        self.assertFalse(result.metrics["tracking_started"])
        self.assertGreater(result.metrics["bounds_violations"], 0)
        with self.assertRaises(ValueError):
            RecordedEngine(self.model, self.reference.name, Options())
        result = RecordedEngine(self.model, self.reference.name, self.options).solve()
        with self.assertRaises(ValueError):
            PlaybackAudit(Model(recorded=True), result)

    def test_aorrtc_manual_path_and_report_scope(self):
        m = Model(ignore_collisions=True)
        opts = replace(self.options, planner="aorrtc")
        obstacle = {"center": [0., 0., 1.], "radius": 10.}
        result = Engine(m, CurveSpec(kind="line", length=.03), opts, [obstacle]).solve()
        self.assertTrue(result.metrics["success"], result.metrics["reason"])
        audit = PlaybackAudit(m, result)
        for s in np.linspace(0, 1, 51):
            self.assertTrue(audit.check(sample_motion(result, s))[0])
        with tempfile.TemporaryDirectory() as folder:
            path = write_result(result, folder)
            document = json.loads(path.read_text())
            restored = read_result(path)
            self.assertIn("ALL collision checks skipped", document["limitations"][0])
            self.assertTrue(restored.request["options"]["ignore_collisions"])
            self.assertIsNone(restored.metrics["collision_violations"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
