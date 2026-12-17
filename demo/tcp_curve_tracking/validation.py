"""Headless acceptance checks using the installed native robot, not solver mocks."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from .curves import Curve, CurveSpec, KINDS
from .engine import Cancelled, Engine, Options
from .jobs import Jobs
from .model import Model
from .motion import PlaybackAudit, joint_data, joint_plots_html, sample_motion, sample_times
from .reports import output_directory, read_result, write_result, write_summary
from .scenes import obstacles_for, preset


class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Model()
        cls.options = Options()

    def engine(self, kind="sine", options=None, scene="free", spec=None):
        options = options or self.options
        spec = spec or replace(preset(scene), kind=kind)
        poses = self.model.kinematics.poses(self.model.home)
        curve = Curve(spec, poses[options.side][:3, 3], poses[options.side][:3, :3])
        return Engine(self.model, spec, options, obstacles_for(scene, self.model, curve, options.side))

    def test_01_chord_bounds_and_endpoints(self):
        for kind in KINDS:
            curve = self.engine(kind).curve
            for segment in curve.subdivide():
                t = np.linspace(0, 1, 101)
                chord = segment.start + t[:, None] * (segment.end - segment.start)
                error = np.linalg.norm(curve.position(segment.a + t * (segment.b - segment.a)) - chord, axis=1)
                self.assertLessEqual(error.max(), segment.chord_error_bound + 1e-10)
                self.assertLessEqual(segment.chord_error_bound, .003 / 4)
        curve = self.engine("circle").curve
        np.testing.assert_allclose(curve.position(0), curve.position(1), atol=1e-12)
        curve = self.engine("spline").curve
        np.testing.assert_allclose(curve.local(curve.knots), curve.spec.control_points, atol=1e-14)

    def test_02_all_curves_and_tracking_sides(self):
        for side in (0, 1):
            for kind in KINDS:
                with self.subTest(side=side, kind=kind):
                    result = self.engine(kind, replace(self.options, side=side)).solve()
                    self.assertTrue(result.metrics["success"], result.metrics["reason"])
                    self.assertLessEqual(result.metrics["position_max_mm"], 3.)
                    self.assertLessEqual(result.metrics["held_position_max_mm"], 3.)
                    self.assertLessEqual(result.metrics["orientation_max_deg"], 2.)
                    self.assertLessEqual(result.metrics["held_orientation_max_deg"], 2.)
                    self.assertTrue(np.all(np.diff(result.segment_ids) >= 0))
                    self.assertLessEqual(result.metrics["max_playback_joint_step_rad"], .010001)

    def test_03_tighter_and_position_only_constraints(self):
        for options in (replace(self.options, position_tolerance=.001, orientation_tolerance_deg=.5),
                        replace(self.options, planner="aorrtc"),
                        replace(self.options, match_orientation=False)):
            result = self.engine(options=options).solve()
            self.assertTrue(result.metrics["success"], result.metrics["reason"])
            self.assertLessEqual(result.metrics["position_max_mm"], options.position_tolerance * 1000)
            self.assertLessEqual(result.metrics["held_orientation_max_deg"], options.orientation_tolerance_deg)

    def test_04_endpoint_baseline_and_closed_loop(self):
        result = self.engine().solve("endpoint")
        self.assertTrue(result.metrics["completed"])
        self.assertFalse(result.metrics["success"])
        self.assertGreater(result.metrics["position_max_mm"], 3.)
        first = result.metrics["failure_frame"]
        self.assertGreater(result.errors[first, 0], .003)
        self.assertEqual(result.metrics["failure_progress"], result.progress[first])
        result = self.engine("circle").solve("endpoint")
        self.assertFalse(result.metrics["success"], "Reaching a loop endpoint is not traversing its route")
        result = self.engine().solve("continuous_ik")
        self.assertTrue(result.metrics["success"])

    def test_05_obstacle_forces_change_and_blocked_route_fails(self):
        reference = self.engine().solve()
        engine = self.engine(scene="arm_obstacle")
        self.assertTrue(self.model.module.validate(self.model.home, engine.env, check_bounds=True))
        self.assertTrue(any(not self.model.module.validate(q, engine.env, check_bounds=True) for q in reference.points),
                        "Obstacle must actually obstruct the free-space reference motion")
        result = engine.solve()
        self.assertTrue(result.metrics["success"], result.metrics["reason"])
        self.assertTrue(all(self.model.module.validate(q, engine.env, check_bounds=True) for q in result.points))
        blocked = self.engine(kind="line", scene="blocked").solve()
        self.assertFalse(blocked.metrics["success"])
        self.assertFalse(blocked.metrics["completed"])
        self.assertLess(blocked.metrics["completion_fraction"], 1.)

    def test_06_pause_holds_tcps_and_resumes_from_new_posture(self):
        options = replace(self.options, reconfigure_at=.5)
        result = self.engine(options=options).solve()
        self.assertTrue(result.metrics["success"], result.metrics["reason"])
        self.assertEqual(result.events[0]["type"], "fixed_tcp_reconfiguration")
        self.assertTrue(result.events[0]["resumed_from_new_posture"])
        plateau = np.flatnonzero(np.abs(result.progress - result.events[0]["progress"]) < 1e-10)
        self.assertGreater(len(plateau), 5)
        self.assertGreater(np.linalg.norm(result.points[plateau[-1]] - result.points[plateau[0]]), .15)
        self.assertLessEqual(result.metrics["position_max_mm"], 3.)
        baseline = self.engine(options=options).solve("continuous_ik")
        self.assertFalse(baseline.metrics["success"], "Baseline must not silently omit reconfiguration")
        for progress in (0., 1.):
            endpoint = self.engine(options=replace(options, reconfigure_at=progress)).solve()
            self.assertTrue(endpoint.metrics["success"], endpoint.metrics["reason"])
            self.assertEqual(endpoint.events[0]["progress"], progress)

    def test_07_invalid_start_unreachable_and_cancelled(self):
        engine = self.engine()
        engine.start[0] = 100.
        result = engine.solve()
        self.assertFalse(result.metrics["success"])
        self.assertIn("Start", result.metrics["reason"])
        result = self.engine(spec=CurveSpec(length=10.)).solve()
        self.assertFalse(result.metrics["success"])
        engine = self.engine()
        engine.cancelled = lambda: True
        with self.assertRaises(Cancelled):
            engine.solve()
        result = self.engine(spec=CurveSpec(offset=(.05, 0., 0.))).solve()
        self.assertTrue(result.metrics["success"], result.metrics["reason"])
        self.assertTrue(result.metrics["approach_completed"])
        self.assertGreater(result.metrics["approach_states"], 0)

    def test_08_self_intersection_keeps_segment_identity(self):
        spec = CurveSpec(kind="spline", control_points=((0., 0., 0.), (.03, .03, 0.), (.06, 0., 0.),
                                                      (.03, -.03, 0.), (0., 0., 0.), (.03, .03, 0.)))
        curve = self.engine(spec=spec).curve
        segments = curve.subdivide()
        for segment in segments:
            s, _ = curve.nearest(curve.position(.8), segment.a, segment.b)
            self.assertGreaterEqual(s, segment.a)
            self.assertLessEqual(s, segment.b)

    def test_09_report_round_trip_and_failure_statistics(self):
        result = self.engine().solve()
        with tempfile.TemporaryDirectory() as folder:
            directory = output_directory(Path(folder) / "reports")
            path = write_result(result, directory)
            loaded = read_result(path)
            np.testing.assert_array_equal(loaded.points, result.points)
            np.testing.assert_array_equal(loaded.phases, result.phases)
            self.assertEqual(loaded.request, json.loads(path.read_text())["request"])
            with self.assertRaises(FileExistsError):
                write_result(result, directory)
            rows = [{"scene": "free", "method": "mcvamp", "total_ms": 2., "success": True},
                    {"scene": "free", "method": "mcvamp", "total_ms": 10., "success": False}]
            summary = write_summary(rows, directory)[0]
            self.assertEqual(summary["success_rate"], .5)
            self.assertEqual(summary["total_ms_median_all"], 6.)
            self.assertEqual(summary["total_ms_median_success"], 2.)

    def test_10_process_cancellation_and_stale_publication(self):
        jobs = Jobs()
        engine = self.engine()
        request = {"curve": engine.curve.spec.to_dict(), "options": self.options.__dict__,
                   "start": self.model.home.tolist(), "obstacles": [], "scene": "free", "methods": ["mcvamp"]}
        try:
            old = jobs.submit(request)
            jobs.cancel()
            self.assertEqual(jobs.poll(old), [])
            current = jobs.submit(request)
            self.assertNotEqual(old, current)
            self.assertEqual(jobs.poll(old), [])
            deadline = time.monotonic() + 20
            messages = []
            while time.monotonic() < deadline:
                messages.extend(jobs.poll(current))
                if any(kind in ("done", "error") for kind, _ in messages):
                    break
                time.sleep(.03)
            self.assertFalse(any(kind == "error" for kind, _ in messages), str(messages))
            done = [value for kind, value in messages if kind == "done"]
            self.assertEqual(len(done), 1)
            self.assertTrue(done[0][0].metrics["success"])
        finally:
            jobs.cancel()

    def test_11_world_endpoints_and_deformation_bounds(self):
        start = np.array([.4, -.7, 1.3])
        end = start + [.09, .03, -.02]
        for kind in KINDS:
            spec = CurveSpec(kind=kind, start_position=tuple(start),
                             end_position=tuple(start if kind == "circle" else end), turns=1.25)
            curve = Curve(spec, np.zeros(3), np.eye(3))
            np.testing.assert_allclose(curve.position(0), start, atol=1e-12)
            np.testing.assert_allclose(curve.position(1), start if kind == "circle" else end, atol=1e-12)
            for segment in curve.subdivide():
                t = np.linspace(0, 1, 51)
                chord = segment.start + t[:, None] * (segment.end - segment.start)
                error = np.linalg.norm(curve.position(segment.a + t * (segment.b - segment.a)) - chord, axis=1)
                self.assertLessEqual(error.max(), segment.chord_error_bound + 1e-10)
            if kind == "spline":
                for index in range(1, len(curve.knots) - 1):
                    np.testing.assert_allclose(curve.local_control_point(index, curve.position(curve.knots[index])),
                                               spec.control_points[index], atol=1e-12)

    def test_12_approach_tracking_join_and_unreachable_start(self):
        pose = self.model.kinematics.pose(1, self.model.home)
        start = pose[:3, 3] + [.025, 0., 0.]
        for kind in KINDS:
            end = start if kind == "circle" else start + [.08, 0., 0.]
            result = self.engine(spec=CurveSpec(kind=kind, start_position=tuple(start), end_position=tuple(end))).solve()
            self.assertTrue(result.metrics["success"], result.metrics["reason"])
            index = result.metrics["tracking_start_frame"]
            self.assertGreater(index, 0)
            self.assertTrue(np.all(result.phases[:index] == 0))
            self.assertTrue(np.all(result.phases[index:] == 1))
            np.testing.assert_array_equal(result.points[0], self.model.home)
            reached = self.model.kinematics.pose(1, result.points[index])[:3, 3]
            self.assertLessEqual(np.linalg.norm(reached - start), .003)
            self.assertLessEqual(np.abs(np.diff(result.points, axis=0)).max(), .010001)
            self.assertLessEqual(result.metrics["position_max_mm"], 3.)
            self.assertGreater(result.errors[0, 0] * 1000, result.metrics["position_max_mm"])
        bad = self.engine(spec=CurveSpec(start_position=(10., 0., 0.), end_position=(10.08, 0., 0.))).solve()
        self.assertFalse(bad.metrics["approach_completed"])
        self.assertFalse(bad.metrics["tracking_started"])
        self.assertIsNone(bad.metrics["position_max_mm"])
        np.testing.assert_array_equal(bad.points[0], self.model.home)

    def test_13_continuous_clock_and_comparison_endpoint_hold(self):
        from types import SimpleNamespace
        result = SimpleNamespace(points=np.array([[0.], [1.], [2.]], dtype=np.float32),
                                 progress=np.array([0., .5, 1.]), phases=np.array([0, 1, 1]),
                                 segment_ids=np.array([-2, 0, 1]))
        middle = sample_motion(result, .375, duration_s=8, common_states=5)
        self.assertAlmostEqual(float(middle.q[0]), 1.5)
        self.assertEqual(middle.time_s, 3.)
        self.assertEqual(middle.phase, 1)
        last = sample_motion(result, 1., duration_s=8, common_states=5)
        self.assertEqual(float(last.q[0]), 2.)
        np.testing.assert_array_equal(sample_times(3, 8, 5), [0., 2., 4.])

    def test_14_new_display_samples_pass_native_and_tcp_checks(self):
        for pause in (None, .5):
            result = self.engine(spec=CurveSpec(offset=(.025, 0., 0.)),
                                 options=replace(self.options, reconfigure_at=pause)).solve()
            self.assertTrue(result.metrics["success"])
            auditor = PlaybackAudit(self.model, result)
            for fraction in np.linspace(0, 1, 241):
                sample = sample_motion(result, fraction)
                valid, _, reason = auditor.check(sample)
                self.assertTrue(valid, f"{pause}/{fraction}: {reason}")

    def test_15_motion_joint_filter_and_time_plot_export(self):
        result = self.engine(spec=CurveSpec(offset=(.025, 0., 0.))).solve()
        data = joint_data(result, duration_s=10.)
        self.assertGreater(len(data["indices"]), 0)
        self.assertNotIn(self.model.names.index("ankle_pitch_joint"), data["indices"])
        self.assertTrue(all(np.ptp(np.rad2deg(result.points[:, i])) > .01 for i in data["indices"]))
        self.assertAlmostEqual(data["times"][-1], 10.)
        expected = result.metrics["tracking_start_frame"] * 10 / (len(result.points) - 1)
        self.assertAlmostEqual(data["tracking_time_s"], expected)
        markup = joint_plots_html(result)
        self.assertIn("回放时间（秒）", markup)
        self.assertNotIn("ankle_pitch_joint", markup)
        self.assertIn("left_arm_joint1", markup)
        with tempfile.TemporaryDirectory() as folder:
            path = write_result(result, folder)
            self.assertTrue(path.with_name("mcvamp_joints.csv").exists())
            self.assertTrue(path.with_name("mcvamp_joints.html").exists())
            self.assertTrue(path.with_name("mcvamp_motion.json").exists())

    def test_16_polyline_vertices_straight_edges_and_invalid_points(self):
        vertices = np.array([[.4, -.7, 1.2], [.425, -.68, 1.2], [.46, -.72, 1.21], [.48, -.7, 1.2]])
        curve = Curve(CurveSpec(kind="polyline", waypoints=tuple(map(tuple, vertices))), np.zeros(3), np.eye(3))
        np.testing.assert_allclose(curve.position(curve.knots), vertices, atol=1e-12)
        parameters = curve.display_parameters()
        self.assertTrue(all(np.any(parameters == knot) for knot in curve.knots))
        self.assertTrue(np.isinf(curve.second_derivative_bound(0., 1.)))
        segments = curve.subdivide()
        for knot in curve.knots:
            self.assertTrue(any(abs(s.a - knot) < 1e-12 or abs(s.b - knot) < 1e-12 for s in segments))
        for segment in segments:
            self.assertFalse(np.any((curve.knots > segment.a + 1e-12) & (curve.knots < segment.b - 1e-12)))
            t = np.linspace(0, 1, 11)
            np.testing.assert_allclose(curve.position(segment.a + t * (segment.b - segment.a)),
                                       segment.start + t[:, None] * (segment.end - segment.start), atol=1e-12)
            self.assertEqual(segment.chord_error_bound, 0.)
        moved = vertices.copy()
        moved[1] += [.005, .005, .005]
        other = Curve(CurveSpec(kind="polyline", waypoints=tuple(map(tuple, moved))), np.zeros(3), np.eye(3))
        np.testing.assert_allclose(other.position(other.knots)[[0, 2, 3]], vertices[[0, 2, 3]])
        for points in ((vertices[0],), (vertices[0], vertices[0]), ((0., 0., float("nan")), vertices[1])):
            with self.assertRaises(ValueError):
                CurveSpec(kind="polyline", waypoints=points)

    def test_17_world_polyline_tracking_in_order_and_closed_loop(self):
        origin = self.model.kinematics.pose(1, self.model.home)[:3, 3]
        cases = [np.array([[.025, 0., 0.], [.05, .02, 0.], [.08, -.02, .01], [.105, 0., 0.]]),
                 np.array([[.025, 0., 0.], [.065, .02, 0.], [.105, 0., 0.], [.065, -.02, 0.], [.025, 0., 0.]]),
                 np.array([[.025, 0., 0.], [.105, 0., 0.]])]
        for offsets in cases:
            points = origin + offsets
            spec = CurveSpec(kind="polyline", waypoints=tuple(map(tuple, points)))
            result = self.engine(spec=spec).solve()
            self.assertTrue(result.metrics["success"], result.metrics["reason"])
            self.assertTrue(result.metrics["approach_completed"])
            self.assertLessEqual(result.metrics["position_max_mm"], 3.)
            tcp = np.array([self.model.kinematics.pose(1, q)[:3, 3] for q in result.points])
            cursor = 0
            for point in points:
                visits = np.flatnonzero(np.linalg.norm(tcp[cursor:] - point, axis=1) <= .003)
                self.assertTrue(len(visits), f"Missing ordered waypoint {point}")
                cursor += int(visits[0]) + 1
            audit = PlaybackAudit(self.model, result)
            for fraction in np.linspace(0, 1, 101):
                valid, _, reason = audit.check(sample_motion(result, fraction))
                self.assertTrue(valid, reason)


def self_test():
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Acceptance))
    if not result.wasSuccessful():
        raise SystemExit(1)
