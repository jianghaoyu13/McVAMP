"""Recorded-data acceptance checks against copied files and native planning/FK."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .engine import Options
from .model import Model
from .motion import PlaybackAudit, joint_data, sample_motion
from .recorded_engine import RecordedEngine
from .recordings import DIRECTORY, EXCLUDED, RecordedReference, available_recordings, source_audit
from .reports import read_result, write_result


class RecordedAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Model(recorded=True)

    def test_copied_sources_and_excluded_waist_files(self):
        root = Path(__file__).resolve().parents[2] / "demo/diaplay_trajctory/trajectory"
        manifest = json.loads((DIRECTORY / "manifest.json").read_text())
        self.assertEqual(len(available_recordings()), 34)
        self.assertFalse(EXCLUDED.intersection(available_recordings()))
        for entry in manifest["files"]:
            copied = (DIRECTORY / entry["name"]).read_bytes()
            self.assertEqual(copied, (root / entry["name"]).read_bytes())
            self.assertEqual(hashlib.sha256(copied).hexdigest(), entry["sha256"])
        for name in EXCLUDED:
            self.assertTrue((DIRECTORY / name).is_file())
            with self.assertRaises(ValueError):
                RecordedReference(self.model, name)

    def test_every_file_uses_its_own_complete_initial_pose(self):
        starts = []
        for name in available_recordings():
            ref = RecordedReference(self.model, name)
            expected = ref.clip.positions[0, [ref.clip.names.index(n) for n in self.model.names]]
            np.testing.assert_allclose(ref.start, expected, atol=2e-7)
            full = ref.metadata()["full_initial_configuration"]
            for n, value in zip(ref.clip.names, ref.clip.positions[0]):
                self.assertEqual(full[n], value)
            starts.append(ref.start)
        self.assertGreater(np.linalg.norm(starts[0] - starts[-1]), .1)

    def test_nonuniform_source_clock_and_both_tcp_poses(self):
        ref = RecordedReference(self.model, "shoe_home.yaml")
        for index in (0, 13, 120, len(ref.q) - 1):
            np.testing.assert_allclose(ref.configuration(ref.knots[index]), ref.q[index], atol=1e-12)
        for s in (.12345, .5, .9876):
            q = np.array([np.interp(s, ref.knots, ref.q[:, j]) for j in range(18)])
            for actual, expected in zip(ref.poses(s), self.model.kinematics.poses(q)):
                np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertGreater(np.linalg.norm(ref.poses(1)[0][:3, :3] - ref.poses(0)[0][:3, :3]), .05)
        single = RecordedReference(self.model, "shoe_home.yaml", "right")
        np.testing.assert_allclose(single.poses(.8)[0], single.fixed[0])

    def test_native_two_tcp_prefix_and_pose_region_seams(self):
        engine = RecordedEngine(self.model, "shoe_home.yaml", Options(attempts=4))
        engine.segments = engine.segments[:3]
        chunks, solved, reason, _ = engine.follow_route(engine.start, 0, "mcvamp")
        self.assertTrue(solved, reason)
        for checked, index in chunks:
            self.assertTrue(checked[0])
            self.assertLessEqual(checked[3][:, [0, 2]].max(), .003)
            self.assertLessEqual(checked[3][:, [1, 3]].max(), np.deg2rad(2))
            self.assertTrue(self.model.module.satisfied(checked[1][-1], engine.constraints(engine.segments[index]), engine.cs))
        self.assertGreater(np.linalg.norm(chunks[-1][0][1][-1] - engine.start), 1e-5)

    def test_invalid_initial_pose_is_preserved_and_rejected(self):
        engine = RecordedEngine(self.model, "carton_lower_pick.yaml", Options(attempts=2))
        result = engine.solve()
        self.assertFalse(result.metrics["success"])
        self.assertEqual(result.metrics["completion_fraction"], 0.)
        self.assertFalse(result.metrics["source_audit"]["start_valid"])
        np.testing.assert_array_equal(result.points[0], engine.curve.start)

    def test_original_playback_preserves_timestamps_and_invalid_values(self):
        engine = RecordedEngine(self.model, "shoe_home.yaml", Options(attempts=2))
        result = engine.solve("original")
        self.assertFalse(result.metrics["success"])
        self.assertTrue(result.metrics["source_audit"]["start_valid"])
        audit = PlaybackAudit(self.model, result)
        for fraction in np.linspace(0, 1, 51):
            sample = sample_motion(result, fraction, engine.curve.clip.duration)
            np.testing.assert_allclose(sample.q, engine.curve.configuration(fraction), atol=5e-7)
            self.assertTrue(audit.check(sample)[0])
        data = joint_data(result, engine.curve.clip.duration)
        np.testing.assert_allclose(data["times"], result.progress * engine.curve.clip.duration)
        with tempfile.TemporaryDirectory() as folder:
            path = write_result(result, folder)
            restored = read_result(path)
            self.assertEqual(restored.request["recording"]["sha256"], engine.curve.sha256)
            np.testing.assert_array_equal(restored.points, result.points)

    def test_complete_recorded_tracking_and_continuous_playback(self):
        engine = RecordedEngine(self.model, "shoe_home.yaml")
        result = engine.solve()
        self.assertTrue(result.metrics["success"], result.metrics["reason"])
        self.assertEqual(result.metrics["completion_fraction"], 1.)
        self.assertEqual(result.metrics["collision_violations"], 0)
        self.assertEqual(result.metrics["bounds_violations"], 0)
        self.assertTrue(np.all(np.diff(result.progress) >= 0))
        self.assertTrue(np.all(np.diff(result.segment_ids) >= 0))
        np.testing.assert_array_equal(result.points[0], engine.curve.start)
        self.assertLessEqual(result.errors[:, [0, 2]].max(), .003)
        self.assertLessEqual(result.errors[:, [1, 3]].max(), np.deg2rad(2))
        audit = PlaybackAudit(self.model, result)
        for fraction in np.linspace(0, 1, 501):
            self.assertTrue(audit.check(sample_motion(result, fraction, engine.curve.clip.duration))[0])
        data = joint_data(result, engine.curve.clip.duration)
        self.assertIsNotNone(data["original_angles_deg"])
        self.assertEqual(set(result.metrics["tcp_errors"]), {"left", "right"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
