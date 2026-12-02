"""Headless checks of real data, partial-joint composition, time, and TCP curves."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yourdfpy

from data import RobotSpec, URDF_PATH, load_catalog, parse_trajectory
from timeline import PlaybackClock, Timeline
from viewer import TCP_NAMES, tcp_segments
from presets import load_presets


def self_test(catalog):
    class TrajectoryChecks(unittest.TestCase):
        def setUp(self):
            self.spec = RobotSpec(("a", "b", "c"), {"a": (-10, 10)})
            self.baseline = np.array([5.0, 6.0, 7.0])

        def clip(self, names=("a",), times=(0, 0.25, 2), positions=((0,), (1,), (3,))):
            return parse_trajectory("test.yaml", {
                "joint_names": list(names), "points": [
                    {"time_from_start": t, "positions": list(q)} for t, q in zip(times, positions)]}, self.spec)

        def test_all_catalog_samples_and_fields(self):
            self.assertGreater(len(catalog.trajectories), 0)
            self.assertFalse(catalog.errors, "\n".join(catalog.errors))
            for clip in catalog.trajectories.values():
                with self.subTest(clip=clip.name):
                    self.assertEqual(clip.positions.shape, (len(clip.times), len(clip.names)))
                    timeline = Timeline([clip], catalog.spec.names, catalog.baseline)
                    columns = [catalog.spec.names.index(n) for n in clip.names]
                    np.testing.assert_array_equal(timeline.configurations[0][:, columns], clip.positions)
                    np.testing.assert_allclose(timeline.sample(timeline.duration).q, timeline.configurations[0][-1])
                    for key in ("velocities", "accelerations", "jerks"):
                        if key in clip.source["points"][0]:
                            self.assertEqual(len(clip.source["points"][0][key]), len(clip.names))

        def test_named_mapping_and_partial_inheritance(self):
            first = self.clip(("b", "a"), (0, 1), ((20, 10), (40, 30)))
            reordered = self.clip(("a", "b"), (0, 1), ((10, 20), (30, 40)))
            second = self.clip(("c",), (0, 2), ((70,), (90,)))
            timeline = Timeline([first, second], self.spec.names, self.baseline)
            other = Timeline([reordered, second], self.spec.names, self.baseline)
            for t in (0, .5, 1, 1.5, 3):
                np.testing.assert_allclose(timeline.sample(t).q, other.sample(t).q)
            np.testing.assert_allclose(timeline.sample(2).q, [30, 40, 80])
            # Fresh random access has no state dependency.
            np.testing.assert_allclose(timeline.sample(0).q, [10, 20, 7])
            np.testing.assert_allclose(timeline.sample(2).q, [30, 40, 80])
            single = Timeline([second], self.spec.names, self.baseline)
            np.testing.assert_allclose(single.sample(1).q, [5, 6, 80])

        def test_nonuniform_sampling_and_hold(self):
            timeline = Timeline([self.clip()], self.spec.names, self.baseline)
            self.assertAlmostEqual(timeline.sample(.125).q[0], .5)
            self.assertAlmostEqual(timeline.sample(1.125).q[0], 2)
            self.assertEqual(timeline.sample(1.125, "离散点保持").q[0], 1)
            self.assertEqual(timeline.sample(-1).q[0], 0)
            self.assertEqual(timeline.sample(9).q[0], 3)
            self.assertEqual(timeline.step(timeline.sample(.125), -1).point, 0)
            self.assertEqual(timeline.step(timeline.sample(.125), 1).point, 1)

        def test_boundary_jump_and_both_samples(self):
            first = self.clip(("a",), (0, 1), ((0,), (1,)))
            second = self.clip(("a",), (0, 1), ((8,), (9,)))
            timeline = Timeline([first, second, first], self.spec.names, self.baseline)
            self.assertEqual(timeline.sample(.999).segment, 0)
            self.assertEqual(timeline.sample(1).q[0], 8)
            self.assertEqual(timeline.sample(1).segment, 1)
            np.testing.assert_allclose(timeline.seams[0], [7, 0, 0])
            before = timeline.step(timeline.sample(1), -1)
            self.assertEqual((before.segment, before.point, before.time), (0, 1, 1))
            self.assertEqual(before.q[0], 1)
            after = timeline.step(before, 1)
            self.assertEqual((after.segment, after.point, after.time), (1, 0, 1))
            self.assertEqual(after.q[0], 8)
            self.assertEqual(timeline.step(timeline.sample(0), -1).point, 0)
            self.assertEqual(timeline.step(timeline.sample(3), 1).point, 1)

        def test_single_point_and_zero_duration_clips(self):
            point = self.clip(("b",), (5,), ((42,),))
            self.assertEqual(point.duration, 0)
            self.assertEqual(point.source["points"][0]["time_from_start"], 5)
            one = Timeline([point], self.spec.names, self.baseline)
            np.testing.assert_allclose(one.sample(0).q, [5, 42, 7])
            self.assertEqual(one.step(one.sample(0), 1).point, 0)
            mixed = Timeline([point, self.clip(), point], self.spec.names, self.baseline)
            self.assertEqual(mixed.sample(0).segment, 1)
            self.assertEqual(mixed.sample(mixed.duration).segment, 2)
            self.assertEqual(mixed.step(mixed.sample(0), -1).segment, 0)
            with self.assertRaises(ValueError):
                Timeline([], self.spec.names, self.baseline).sample(0)

        def test_invalid_data_and_limits(self):
            original = self.clip().source
            cases = []
            for times in ([0, 0, 1], [0, -1, 2], [0, np.nan, 2], [0, np.inf, 2]):
                bad = deepcopy(original)
                for point, t in zip(bad["points"], times):
                    point["time_from_start"] = t
                cases.append(bad)
            for names in (["unknown"], ["a", "a"], [], "a"):
                bad = deepcopy(original)
                bad["joint_names"] = names
                cases.append(bad)
            for key, value in (("positions", []), ("positions", [np.inf]), ("velocities", [0, 1]),
                               ("accelerations", [np.nan]), ("jerks", [np.inf])):
                bad = deepcopy(original)
                bad["points"][0][key] = value
                cases.append(bad)
            for bad in cases:
                with self.subTest(data=bad), self.assertRaises(ValueError):
                    parse_trajectory("bad", bad, self.spec)
            self.assertIsNone(parse_trajectory("config", {"launch_parameters": {}}, self.spec))
            outside = self.clip(positions=((0,), (11,), (3,)))
            self.assertTrue(outside.warnings)
            self.assertEqual(outside.positions[1, 0], 11)

        def test_bad_file_isolation(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                (path / "good.yaml").write_text("joint_names: [a]\npoints:\n- time_from_start: 0\n  positions: [1]\n")
                (path / "config.yaml").write_text("launch_parameters: {}\n")
                (path / "bad.yaml").write_text("joint_names: [missing]\npoints: []\n")
                (path / "broken.yml").write_text("points: [\n")
                loaded = load_catalog(path, self.spec)
                self.assertEqual(list(loaded.trajectories), ["good.yaml"])
                self.assertEqual(loaded.skipped, ["config.yaml"])
                self.assertEqual(len(loaded.errors), 2)
                self.assertTrue(any("bad.yaml" in error for error in loaded.errors))

        def test_clock_pause_speed_loop_and_completion(self):
            wall = [0.0]
            clock = PlaybackClock(2, now=lambda: wall[0])
            clock.play()
            wall[0] = .5
            clock.set_speed(2)
            self.assertEqual(clock.position, .5)
            wall[0] = .75
            clock.pause()
            self.assertEqual(clock.position, 1)
            wall[0] = 100
            self.assertEqual(clock.tick(), 1)
            clock.play()
            wall[0] = 100.5
            self.assertEqual(clock.tick(), 2)
            self.assertFalse(clock.playing)
            clock.loop = True
            clock.play()
            wall[0] = 105.75
            self.assertAlmostEqual(clock.tick(), .5)
            self.assertTrue(clock.playing)
            clock.seek(.25)
            self.assertEqual(clock.tick(), .25)
            for speed in (0, -1, np.inf, np.nan):
                with self.assertRaises(ValueError):
                    clock.set_speed(speed)
            clock = PlaybackClock(0, now=lambda: wall[0])
            clock.play()
            self.assertFalse(clock.playing)

        def test_real_seams_and_head_motion(self):
            clips = catalog.trajectories
            continuous = ["shoe_home.yaml", "shoe_lift.yaml", "shoe_upper_1.yaml"]
            if all(n in clips for n in continuous):
                timeline = Timeline([clips[n] for n in continuous], catalog.spec.names, catalog.baseline)
                # Only the body is continuous: the four-joint middle clip
                # inherits home arms, and the next whole-body clip changes them.
                self.assertLess(np.max(np.abs(timeline.seams[0])), 1e-5)
                body = [catalog.spec.names.index(n) for n in clips["shoe_lift.yaml"].names]
                self.assertLess(np.max(np.abs(timeline.seams[1][body])), 1e-5)
                self.assertGreater(np.max(np.abs(timeline.seams[1])), .88)
                for clip in timeline.clips:
                    self.assertNotIn("head_yaw_joint", clip.moving_names)
                    self.assertNotIn("head_pitch_joint", clip.moving_names)
            matched = ["carton_lower_pick.yaml", "carton_lower_lift.yaml"]
            if all(n in clips for n in matched):
                timeline = Timeline([clips[n] for n in matched], catalog.spec.names, catalog.baseline)
                self.assertLess(np.max(np.abs(timeline.seams[0])), 1e-5)
            discontinuous = ["carton_lower_lift.yaml", "carton_lower_to_upper.yaml"]
            if all(n in clips for n in discontinuous):
                timeline = Timeline([clips[n] for n in discontinuous], catalog.spec.names, catalog.baseline)
                self.assertGreater(np.max(np.abs(timeline.seams[0])), 1)

        def test_business_presets_and_recorded_durations(self):
            presets = load_presets()
            self.assertEqual(len({p.id for p in presets}), len(presets))
            available = 0
            for preset in presets:
                if preset.missing_files(catalog):
                    continue
                available += 1
                with self.subTest(preset=preset.id):
                    timeline = preset.timeline(catalog)
                    self.assertEqual(len(timeline.clips), len(preset.steps))
                    self.assertAlmostEqual(timeline.duration, sum(c.duration for c in timeline.clips))
                    self.assertTrue(all(step.label and step.omitted for step in preset.steps))
                    if preset.category == "推荐组合":
                        self.assertTrue(all(np.max(np.abs(d)) <= 1e-5 for d in timeline.seams))
                    # A base-navigation stage must not introduce synthetic time or samples.
                    self.assertEqual(timeline.offsets[-1], sum(len(c.times) for c in timeline.clips))
                    np.testing.assert_allclose(timeline.sample(timeline.duration).q,
                                               timeline.configurations[-1][-1])
            print(f"CHECK: {available}/{len(presets)} business presets available in this directory")

        def test_preset_partial_start_uses_grasp_pose(self):
            preset = next(p for p in load_presets() if p.id == "shoe_upper_1_roundtrip")
            if preset.missing_files(catalog):
                self.skipTest("Preset's source files not in custom directory")
            baseline = preset.baseline(catalog)
            home = catalog.trajectories["shoe_home.yaml"]
            for name, value in zip(home.names, home.positions[-1]):
                self.assertEqual(baseline[catalog.spec.names.index(name)], value)
            original = catalog.baseline.copy()
            timeline = preset.timeline(catalog)
            lift = catalog.trajectories["shoe_lift.yaml"]
            for name in ("left_arm_joint3", "right_arm_joint1", "head_pitch_joint"):
                index = catalog.spec.names.index(name)
                self.assertNotIn(name, lift.names)
                self.assertEqual(timeline.sample(0).q[index], baseline[index])
            self.assertAlmostEqual(float(np.max(np.abs(timeline.seams[0]))), .8864835426918072)
            np.testing.assert_array_equal(catalog.baseline, original)

        def test_missing_preset_files_do_not_fall_back(self):
            from dataclasses import replace
            preset = next(p for p in load_presets() if p.id == "shoe_upper_1_roundtrip")
            subset = replace(catalog, trajectories={})
            self.assertIn("shoe_home.yaml", preset.missing_files(subset))
            self.assertIn("shoe_upper_1.yaml", preset.missing_files(subset))
            with self.assertRaisesRegex(ValueError, "组合缺少文件"):
                preset.timeline(subset)

        def test_tcp_curve_endpoints_and_no_cross_clip_segment(self):
            fk = yourdfpy.URDF.load(str(URDF_PATH), load_meshes=False)
            self.assertEqual(tuple(fk.actuated_joint_names), catalog.spec.names)
            clips = list(catalog.trajectories.values())[:2]
            timeline = Timeline(clips, catalog.spec.names, catalog.baseline)
            for clip, configurations in zip(clips, timeline.configurations):
                segments = tcp_segments(fk, configurations, max_points=5)
                if len(clip.times) == 1:
                    self.assertEqual(segments, [])
                    continue
                for side, name in enumerate(TCP_NAMES):
                    self.assertEqual(segments[side].shape, (min(len(clip.times), 5) - 1, 2, 3))
                    for point, drawn in ((0, segments[side][0, 0]), (-1, segments[side][-1, 1])):
                        expected = dict(zip(catalog.spec.names, catalog.baseline))
                        if clip is clips[1]:
                            expected.update(zip(clips[0].names, clips[0].positions[-1]))
                        expected.update(zip(clip.names, clip.positions[point]))
                        fk.update_cfg(expected)
                        np.testing.assert_allclose(drawn, fk.get_transform(name)[:3, 3], atol=1e-7)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TrajectoryChecks))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(f"PASS: {len(catalog.trajectories)} trajectories, "
          f"{sum(len(c.times) for c in catalog.trajectories.values()):,} points; "
          f"{len(catalog.skipped)} configuration files excluded.")
