"""Focused regression checks for analytic timing and comparison acceptance rules."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import PPoly

from data import parse_trajectory, ROOT
from timeline import Timeline
from replanning.curves import interval_extrema, recorded_curve, smooth_path
from replanning.engine import validate_candidate, goal_candidates, sampler_for, compare
from replanning.limits import ACTIVE_NAMES, CONTROLLER_ORDER, load_limits
from replanning.mesh import Cancelled, MeshClient, check_cancel
from replanning.model import make_case, NativeModel
from replanning.reports import save_case, load_curve, estimate_combination, write_summary
from replanning.objective import Objective, curve_metrics, path_length


def self_test(catalog):
    class Checks(unittest.TestCase):
        def test_continuous_motion_metrics_detect_turns_between_endpoints(self):
            from replanning.curves import TimedCurve
            c = np.zeros((3, 1, 18))
            c[0, 0, 4], c[1, 0, 4] = -4., 4.
            curve = TimedCurve(PPoly(c, [0., 1.]), 1.)
            m = curve_metrics(curve, np.zeros(18), Objective())
            self.assertAlmostEqual(m['joint_path_length_rad'], 2., places=7)
            self.assertAlmostEqual(m['weighted_path_length_rad'], 2., places=7)
            self.assertAlmostEqual(m['joint_travel_rad'][ACTIVE_NAMES[4]], 2.)
            self.assertAlmostEqual(m['joint_range_rad'][ACTIVE_NAMES[4]], 1.)
            c[:, :, 0], c[:, :, 4] = c[:, :, 4].copy(), 0.
            weighted = curve_metrics(TimedCurve(PPoly(c, [0., 1.]), 1.), np.zeros(18), Objective())
            self.assertAlmostEqual(weighted['weighted_path_length_rad'], 4., places=7)

        def test_objective_ranking_and_hard_cap_are_independent(self):
            short = {'duration_s': 3., 'motion': {'objective_cost': 1.}}
            fast = {'duration_s': 1., 'motion': {'objective_cost': 4.}}
            self.assertIs(min([fast, short], key=Objective().rank), short)
            self.assertIs(min([fast, short], key=Objective('time').rank), fast)
            q = np.zeros(18)
            q[4] = 1.1
            self.assertFalse(Objective().allows_goal(q, np.zeros(18)))
            self.assertTrue(Objective(max_goal_deviation_rad=None).allows_goal(q, np.zeros(18)))
            for weight in (-1., float('nan')):
                with self.assertRaises(ValueError):
                    Objective(goal_weight=weight)

        def test_ik_projection_cannot_escape_endpoint_cap(self):
            case, model, _ = self.fake()
            model.module.halton = lambda: SimpleNamespace(skip=lambda _: None)
            model.module.pin_sampler = lambda *a: None
            model.module.TaskSpaceConstraint = lambda *a: None
            model.vamp = SimpleNamespace(ConstraintSettings=SimpleNamespace, ProjMethod=SimpleNamespace(InnerLM=0))
            far = case.goal.copy()
            far[-1] += .5
            model.module.project = lambda *a: far
            diagnostics = {}
            with patch('replanning.engine.endpoint_status', return_value={'position_violations': [], 'mesh_pairs': [], 'sphere_valid': False}):
                goals = goal_candidates(case, 'pose', model, None, load_limits().select(ACTIVE_NAMES),
                                        objective=Objective(max_goal_deviation_rad=.1), diagnostics=diagnostics)
            self.assertFalse(goals)
            self.assertEqual(diagnostics['deviation_rejected'], 159)
            self.assertIn('未自动放宽', diagnostics['reason'])

        def test_native_weighted_cost_matches_python_for_every_joint(self):
            model = NativeModel()
            for i in range(18):
                points = np.zeros((2, 18), dtype=np.float32)
                points[1, i] = .2
                path = model.module.Path()
                for q in points:
                    path.append(q)
                self.assertAlmostEqual(path.cost(), path_length(points), places=6)
                self.assertAlmostEqual(path.cost(), .4 if i < 4 else .2, places=6)

        def test_comparison_exports_selected_cost_instead_of_fastest_duration(self):
            case, model, mesh = self.fake()
            class PathFixture:
                def __init__(self, values):
                    self.values = np.asarray(values)
                def numpy(self):
                    return self.values
            model.hash = "synthetic-ranking-test"
            model.module.halton = lambda: SimpleNamespace(skip=lambda _: None)
            model.module.pin_sampler = lambda *a: None
            model.module.simplify = lambda path, *a: SimpleNamespace(path=path)
            def configure(*a):
                def plan(start, goal, *a):
                    return SimpleNamespace(solved=True, path=PathFixture([start, goal]))
                return model.module, plan, SimpleNamespace(), None
            model.vamp = SimpleNamespace(configure_robot_and_planner_with_kwargs=configure)
            alternative = case.goal.copy()
            alternative[-1] += .01
            def validate(case, path, *a):
                short = np.max(abs(path[-1] - case.goal)) < 1e-5
                duration, score = (3., 1.) if short else (1., 5.)
                return SimpleNamespace(duration=duration), {'duration_s': duration, 'motion': {'objective_cost': score}}
            for priority, expected in (('short', 3.), ('time', 1.)):
                with patch('replanning.engine.goal_candidates', return_value=[case.goal, alternative]), patch(
                        'replanning.engine.validate_candidate', side_effect=validate):
                    report, curves, _ = compare(catalog, case.clip.name, model, mesh, modes=('pose',),
                        planners=('rrtc',), repeats=1, objective=Objective(priority))
                result = report['experiments'][0]
                self.assertEqual(result['best_duration_s'], 1.)
                self.assertEqual(result['selected_duration_s'], expected)
                self.assertEqual(curves['pose_rrtc'].duration, expected)

        def test_limits_order_and_intersection(self):
            limits = load_limits()
            self.assertEqual(limits.names, CONTROLLER_ORDER)
            for side in ("left", "right"):
                i = limits.names.index(f"{side}_arm_joint7")
                self.assertEqual(limits.lower[i], -.95)
                self.assertEqual(limits.upper[i], .95)
            reversed_limits = limits.select(limits.names[::-1])
            np.testing.assert_equal(reversed_limits.velocity, limits.velocity[::-1])
            self.assertTrue(np.all(limits.acceleration > 0))

        def test_extrema_between_samples(self):
            poly = PPoly(np.array([[[-4.]], [[4.]], [[0.]]]), [0., 1.])
            lo, hi = interval_extrema(poly)
            self.assertAlmostEqual(lo[0], 0.)
            self.assertAlmostEqual(hi[0], 1.)
            # Neither endpoint reveals the violation.
            self.assertEqual(float(poly(0)[0]), float(poly(1)[0]))

        def test_quintic_analytic_derivatives_and_scaling(self):
            curve = smooth_path([[0.], [1.]])
            expected = (1.875, 10 / np.sqrt(3), 60.)
            for d, peak in enumerate(expected, 1):
                lo, hi = curve.extrema(d)
                self.assertAlmostEqual(max(abs(lo[0]), abs(hi[0])), peak, places=7)
            limits = SimpleNamespace(velocity=np.array([.5]), acceleration=np.array([1.]), jerk=np.array([2.]))
            retimed = curve.retime(limits)
            expected_duration = np.ceil(max(1.875 / .5, np.sqrt(expected[1]), np.cbrt(60 / 2)) * 1000) / 1000
            self.assertLessEqual(abs(retimed.duration - expected_duration), .00100001)
            self.assertTrue(all(v <= 1 + 1e-8 for v in retimed.ratios(limits).values()))
            np.testing.assert_allclose(retimed.evaluate([0, retimed.duration]), [[0.], [1.]], atol=1e-12)
            self.assertEqual(retimed.retime(limits).duration, retimed.duration)

        def test_nonuniform_hermite_and_column_mapping(self):
            names = ACTIVE_NAMES[:2]
            points = [{"time_from_start": t, "positions": [q, -q], "velocities": [v, -v], "accelerations": [a, -a]}
                      for t, q, v, a in ((2., .1, 0., 0.), (2.07, .3, .2, -.1), (2.91, .2, 0., 0.))]
            source = {"joint_names": list(names), "points": points}
            clip = parse_trajectory("test.yaml", source, catalog.spec)
            curve = recorded_curve(clip, names[::-1], np.zeros(2))
            for d, key in enumerate(("positions", "velocities", "accelerations")):
                np.testing.assert_allclose(curve.evaluate(clip.times, d), [p[key][::-1] for p in points], atol=1e-8)

        def test_smoothing_pins_boundaries_and_duplicate_removal(self):
            path = [[.1, .2], [.1, .2], [.4, .2], [.6, .2], [.8, .2]]
            curve = smooth_path(path)
            np.testing.assert_allclose(curve.evaluate([0, 1]), [path[0], path[-1]], atol=1e-10)
            np.testing.assert_allclose(curve.evaluate(np.linspace(0, 1, 101))[:, 1], .2, atol=1e-12)
            for d in (1, 2):
                np.testing.assert_allclose(curve.evaluate([0, 1], d), 0., atol=1e-10)

        def test_single_point_and_zero_motion(self):
            curve = smooth_path([[.2], [.2]])
            limits = SimpleNamespace(velocity=np.ones(1), acceleration=np.ones(1), jerk=np.ones(1))
            curve = curve.retime(limits)
            self.assertEqual(curve.duration, .001)
            np.testing.assert_allclose(curve.evaluate([0, curve.duration]), .2)

        def test_body_reference_and_active_joints(self):
            body = next(n for n, c in catalog.trajectories.items() if len(c.names) == 4)
            case = make_case(catalog, body)
            self.assertEqual(len(case.active), 4)
            home = catalog.trajectories["shoe_home.yaml"]
            for n, q in zip(home.names, home.positions[-1]):
                if n not in case.active:
                    self.assertAlmostEqual(case.full_start[case.full_names.index(n)], q)
            q = case.original.evaluate(np.linspace(0., case.original.duration, 15))
            for i, n in enumerate(ACTIVE_NAMES):
                if n not in case.active:
                    np.testing.assert_allclose(q[:, i], case.start[i])

        def test_recorded_wrist_violations(self):
            limits = load_limits()
            rejected = []
            for name, clip in catalog.trajectories.items():
                bounds = limits.select(clip.names)
                if bounds.position_violations(clip.positions.min(axis=0), clip.positions.max(axis=0)):
                    rejected.append(name)
            self.assertEqual(set(rejected), {f"shoe_upper_{i}.yaml" for i in range(1, 5)})

        def fake(self):
            case = make_case(catalog, "shoe_home.yaml")
            # An explicit test double verifies the positive acceptance path;
            # it is never used by the production CLI, UI or native model.
            module = SimpleNamespace(validate=lambda *a, **k: True, validate_motion=lambda *a, **k: True)
            model = SimpleNamespace(module=module, environment=None, spheres=SimpleNamespace(collisions=lambda _: []),
                                    errors=lambda *a: [(0., 0.), (0., 0.)], poses=lambda _: [np.eye(4)] * 2)
            mesh = SimpleNamespace(check=lambda names, q: [[] for _ in q])
            return case, model, mesh

        def test_candidate_acceptance_and_exact_start(self):
            case, model, mesh = self.fake()
            limits = load_limits().select(ACTIVE_NAMES)
            curve, details = validate_candidate(case, [case.start, case.goal], "fixed", model, mesh, limits)
            np.testing.assert_allclose(curve.evaluate(0.), case.start, atol=1e-12)
            np.testing.assert_allclose(curve.evaluate(curve.duration), case.goal, atol=1e-12)
            self.assertTrue(details["audit"]["spatial_valid"])
            bad = case.start.copy()
            bad[0] += .01
            with self.assertRaisesRegex(ValueError, "起点改变"):
                validate_candidate(case, [bad, case.goal], "fixed", model, mesh, limits)

        def test_endpoint_modes_and_collision_rejection(self):
            case, model, mesh = self.fake()
            limits = load_limits().select(ACTIVE_NAMES)
            changed = case.goal.copy()
            changed[-1] += .01
            with self.assertRaisesRegex(ValueError, "终点误差"):
                validate_candidate(case, [case.start, changed], "fixed", model, mesh, limits)
            # Pose mode permits another joint solution if the TCP checker accepts it.
            validate_candidate(case, [case.start, changed], "pose", model, mesh, limits)
            mesh.check = lambda names, q: [[["body_link2", "body_link4"]] for _ in q]
            with self.assertRaisesRegex(ValueError, "平滑后复核失败"):
                validate_candidate(case, [case.start, case.goal], "fixed", model, mesh, limits)

        def test_sphere_only_retains_candidate_constraints(self):
            case, model, _ = self.fake()
            limits = load_limits().select(ACTIVE_NAMES)
            curve, details = validate_candidate(case, [case.start, case.goal], "fixed", model, None, limits)
            audit = details["audit"]
            self.assertEqual(audit["mesh_check_status"], "skipped")
            self.assertIsNone(audit["mesh_pairs"])
            self.assertIsNone(audit["mesh_endpoints"]["start"])
            self.assertTrue(audit["spatial_valid"])
            self.assertTrue(audit["dynamic_valid"])
            model.module.validate_motion = lambda *a: False
            with self.assertRaisesRegex(ValueError, "native_rejected_edges"):
                validate_candidate(case, [case.start, case.goal], "fixed", model, None, limits)
            model.module.validate_motion = lambda *a: True
            model.module.validate = lambda *a, **k: False
            with self.assertRaisesRegex(ValueError, "sphere_rejected_samples"):
                validate_candidate(case, [case.start, case.goal], "fixed", model, None, limits)

        def test_sphere_only_batch_never_launches_mesh_and_exports_scope(self):
            from replanning.cli import run_batch
            from data import DEFAULT_TRAJECTORY_DIR
            import json
            import yaml
            case, model, _ = self.fake()
            model.hash, model.provenance = "synthetic-test", {"test": True}
            with tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / "result"
                args = SimpleNamespace(output=output, collision_mode="sphere-only", trajectory=[case.clip.name],
                    reference=None, mesh_python="/missing/coal/python", trajectory_dir=DEFAULT_TRAJECTORY_DIR,
                    goal_mode="fixed", planners=["rrtc"], repeats=1, budget=1, audit=True)
                with patch("replanning.cli.NativeModel", return_value=model), patch(
                        "replanning.cli.MeshClient", side_effect=AssertionError("Fine checker must not start")):
                    self.assertEqual(run_batch(catalog, args), 0)
                summary = json.loads((output / "report.json").read_text())
                report = summary["results"][0]
                self.assertEqual(summary["status"], "complete")
                self.assertEqual(summary["mesh_checker"], {"status": "skipped"})
                self.assertEqual(report["collision_mode"], "sphere-only")
                self.assertIsNone(report["start_status"]["mesh_pairs"])
                curve, _ = validate_candidate(case, [case.start, case.goal], "fixed", model, None,
                                              load_limits().select(ACTIVE_NAMES))
                save_case(output, report, {"fixed_rrtc": curve}, case)
                exported = yaml.safe_load((output / "shoe_home_fixed_rrtc.yaml").read_text())
                self.assertEqual(exported["replanning"]["mesh_check_status"], "skipped")
                self.assertEqual(exported["replanning"]["collision_mode"], "sphere-only")
                import csv
                row = next(csv.DictReader((output / "report.csv").open()))
                self.assertEqual(row["mesh_pair_count"], "")
                self.assertEqual(row["collision_mode"], "sphere-only")

        def test_export_roundtrip(self):
            case, model, mesh = self.fake()
            curve, _ = validate_candidate(case, [case.start, case.goal], "fixed", model, mesh, load_limits().select(ACTIVE_NAMES))
            report = {"file": case.clip.name, "model_hash": "synthetic-test", "limits_sha256": "test", "input_sha256": "test",
                      "context_hash": case.context_hash, "scope": "Synthetic unit test only", "status": "success",
                      "objective": Objective(max_goal_deviation_rad=np.deg2rad(180.)).as_dict()}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                save_case(path, report, {"fixed_rrtc": curve}, case)
                restored = load_curve(path / "shoe_home_fixed_rrtc.npz")
                np.testing.assert_allclose(restored.evaluate([0., curve.duration]), curve.evaluate([0., curve.duration]))
                import yaml
                exported = parse_trajectory("test.yaml", yaml.safe_load((path / "shoe_home_fixed_rrtc.yaml").read_text()), catalog.spec)
                self.assertEqual(exported.duration, curve.duration)
                np.testing.assert_allclose(exported.positions[0], case.clip.positions[0], atol=1e-12)
                write_summary(path, [report], {"status": "complete"})
                self.assertTrue((path / "report.csv").is_file())

        def test_combination_does_not_reuse_pose_or_wrong_context(self):
            clip = catalog.trajectories["shoe_home.yaml"]
            timeline = Timeline([clip, clip], catalog.spec.names, catalog.baseline)
            case = make_case(catalog, clip.name, timeline.configurations[0][0])
            report = {"file": clip.name, "context_hash": case.context_hash, "model_hash": "m", "limits_sha256": "l",
                      "active_joints": list(case.active), "experiments": [{"mode": "pose", "best_duration_s": .001}]}
            estimate = estimate_combination(catalog, timeline, [report], "m", "l")
            self.assertFalse(any(r["replaced"] for r in estimate["segments"]))
            report["experiments"][0]["mode"] = "fixed"
            self.assertTrue(estimate_combination(catalog, timeline, [report], "m", "l")["complete_replacement"])
            report["experiments"][0]["selected_duration_s"] = .5
            self.assertEqual(estimate_combination(catalog, timeline, [report], "m", "l")["estimated_s"], 1.)
            self.assertFalse(estimate_combination(catalog, timeline, [report], "other", "l")["complete_replacement"])
            report["collision_mode"] = "sphere-only"
            self.assertFalse(any(r["replaced"] for r in estimate_combination(catalog, timeline, [report], "m", "l")["segments"]))

        def test_cancel(self):
            import threading
            event = threading.Event()
            event.set()
            with self.assertRaises(Cancelled):
                check_cancel(event)

        def test_native_model_mapping_pins_and_real_mesh(self):
            model = NativeModel()
            self.assertEqual(model.module.n_spheres(), 39)
            case = make_case(catalog, next(n for n, c in catalog.trajectories.items() if len(c.names) == 4))
            sampler = sampler_for(model, case, 4096)
            for _ in range(3):
                q = np.asarray(sampler.next())
                locked = [i for i, n in enumerate(ACTIVE_NAMES) if n not in case.active]
                np.testing.assert_allclose(q[locked], case.start[locked], atol=1e-7)
            with MeshClient() as mesh:
                self.assertEqual(mesh.info["solid_box_meshes"], 0)
                self.assertEqual(mesh.info["triangle_meshes"], 56)
                self.assertEqual(mesh.info['geometry_reference'], 'visual_obj')
                hits = mesh.check(case.full_names, case.expand(case.start)[None])[0]
                self.assertTrue(hits, "Actual visual mesh assembly intersections must remain detected")
                self.assertIn(["base_link", "body_link1"], hits)

        def test_local_sphere_refinement_and_unchanged_active_waist_policy(self):
            import sys
            sys.path.insert(0, str(ROOT))
            from robot_description.psi_r1.prepare_18dof import SOURCE, PLANNING_SOURCE, SRDF, spheres, policy
            from robot_description.psi_r1.refine_waist_spheres import verify, REPLACED, changed_indices
            import xml.etree.ElementTree as ET
            model = NativeModel()
            report = verify()
            self.assertEqual(spheres(PLANNING_SOURCE), spheres(model.urdf))
            self.assertEqual(sum(map(len, spheres(SOURCE).values())), 35)
            self.assertEqual(report["sphere_count"], 39)
            self.assertLessEqual(report["sphere_count"], 40, 'Compact profile must not regress to dense sphere counts')
            self.assertEqual(sum(len(i['replacement_spheres']) for i in report['links'].values()), 7)
            self.assertFalse(any(i['lost_reference_certified_surface_faces'] for i in report['links'].values()))
            self.assertEqual(report["unchanged_original_spheres"], 32)
            old_spheres, refined = spheres(SOURCE), spheres(PLANNING_SOURCE)
            for name, old in old_spheres.items():
                if name in REPLACED:
                    retained = [s for i, s in enumerate(old) if i not in changed_indices(name)]
                    self.assertEqual(retained, refined[name][:len(retained)])
                else:
                    self.assertEqual(old, refined[name])
            old, new = policy(ACTIVE_NAMES[4:]), policy(ACTIVE_NAMES)
            self.assertEqual((len(old), len(new), len(set(old) - set(new))), (36, 25, 11))
            self.assertFalse(set(new) - set(old))
            self.assertNotIn(("body_link2", "body_link4"), new)
            actual = {tuple(sorted((p.get("link1"), p.get("link2")))) for p in ET.parse(SRDF).getroot().findall("disable_collisions")}
            self.assertEqual(actual, set(new))

        def test_refinement_surface_coverage_and_triangle_certificate(self):
            import sys
            sys.path.insert(0, str(ROOT))
            from robot_description.psi_r1.refine_waist_spheres import definitions, ORIGINAL, OUTPUT, visual_mesh, REPLACED, triangle_bounds
            # Covering only the vertices with different balls does not certify
            # the triangle interior. This deliberately invalid cover must fail.
            triangle = np.array([[[-1., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
            tiny_balls = np.c_[triangle[0], np.full(3, .1)]
            self.assertGreater(triangle_bounds(triangle, tiny_balls)[0], 0)
            old, new = definitions(ORIGINAL), definitions(OUTPUT)
            for name in REPLACED:
                mesh, _ = visual_mesh(name)
                # Independent surface checks on all original vertices, face
                # centers and edge centers, rather than the fitting clusters.
                points = np.r_[mesh.vertices, mesh.triangles_center,
                               ((mesh.triangles + np.roll(mesh.triangles, 1, axis=1)) / 2).reshape(-1, 3)]
                for start in range(0, len(points), 1024):
                    p = points[start:start + 1024]
                    before, after = np.asarray(old[name]), np.asarray(new[name])
                    old_gap = (np.linalg.norm(p[:, None] - before[None, :, :3], axis=2) - before[None, :, 3]).min(axis=1)
                    new_gap = (np.linalg.norm(p[:, None] - after[None, :, :3], axis=2) - after[None, :, 3]).min(axis=1)
                    self.assertFalse(np.any((old_gap <= 0) & (new_gap > 1e-9)), name)

        def test_collision_rule_inheritance_is_path_limited(self):
            from data import URDF_PATH
            from replanning.mesh import SRDF_PATH
            from replanning.collision_rules import CollisionRules
            case = make_case(catalog, "shoe_home.yaml")
            values = dict(zip(case.full_names, case.full_start))
            rules = CollisionRules(URDF_PATH, SRDF_PATH, case.active, values)
            head = rules.describe("body_link4", "head_link1")
            self.assertEqual(head["status"], "excluded_locked_assembly")
            self.assertEqual(head["evidence"]["source_srdf_pair"], ["body_link4", "head_link2"])
            waist = rules.describe("body_link2", "body_link4")
            self.assertFalse(waist["excluded"])
            self.assertEqual(waist["active_joints_on_path"], ["torso_pitch_joint", "torso_yaw_joint"])
            active_head = CollisionRules(URDF_PATH, SRDF_PATH, (*case.active, "head_yaw_joint", "head_pitch_joint"), values)
            self.assertFalse(active_head.describe("body_link4", "head_link1")["excluded"])
            body_only = CollisionRules(URDF_PATH, SRDF_PATH, ACTIVE_NAMES[:4], values)
            self.assertEqual(body_only.describe("body_link4", "left_arm_link5")["status"], "pending_locked_contact")

        def test_mesh_context_keeps_raw_evidence_and_rejects_changed_locks(self):
            case = make_case(catalog, "shoe_home.yaml")
            full = case.expand(case.start)
            with MeshClient() as mesh:
                raw = mesh.check(case.full_names, full[None])[0]
                context = mesh.configure(case)
                effective = mesh.check(case.full_names, full[None])[0]
                self.assertNotIn(["body_link4", "head_link1"], raw)
                self.assertNotIn(["body_link4", "head_link1"], effective)
                self.assertIn(["base_link", "body_link1"], effective)
                self.assertTrue(context["derived_exclusions"])
                inspect = mesh.inspect(case.full_names, full, ("body_link4", "head_link1"))
                self.assertFalse(inspect["geometry"]["raw_overlap"])
                self.assertEqual(inspect['geometry']['distance_kind'], 'triangle_surface')
                self.assertFalse(inspect["blocks_mesh_gate"])
                self.assertIn(["base_link", "body_link1"], inspect['state_mesh_pairs'])
                changed = full.copy()
                changed[case.full_names.index("head_pitch_joint")] += .01
                with self.assertRaisesRegex(RuntimeError, "锁定关节"):
                    mesh.check(case.full_names, changed[None])

        def test_sphere_and_mesh_witnesses_use_same_frame_and_scale(self):
            from replanning.diagnostic_viewer import sphere_witness, Geometry, SPHERE_URDF
            from replanning.model import SphereScene
            from replanning.mesh import SRDF_PATH
            model = NativeModel()
            case = make_case(catalog, "shoe_home.yaml")
            full = case.expand(case.start)
            values = dict(zip(case.full_names, full))
            witness = sphere_witness(model.spheres, values, ("body_link2", "body_link4"))
            self.assertGreater(witness["gap_m"], .004)
            original = sphere_witness(SphereScene(SPHERE_URDF, SRDF_PATH), values, ("body_link2", "body_link4"))
            self.assertAlmostEqual(original["gap_m"], -.0418456731, places=7)
            shoulder = sphere_witness(model.spheres, values, ("body_link4", "right_arm_link2"))
            self.assertGreater(shoulder['gap_m'], .004)
            self.assertAlmostEqual(np.linalg.norm(np.asarray(witness["points"])[1] - witness["points"][0]), abs(witness["gap_m"]), places=8)
            geometry = Geometry()
            self.assertLess(np.max(geometry.meshes("left_arm_link1", "collision")[0].extents), 1.)
            with MeshClient() as mesh:
                mesh.configure(case)
                result = mesh.inspect(case.full_names, full, ("body_link2", "body_link4"))
            self.assertFalse(result["geometry"]["raw_overlap"])
            self.assertGreater(result["geometry"]["signed_distance_m"], 0)
            poses = model.fk.poses(values)
            for name, point in zip(("body_link2", "body_link4"), result["geometry"]["nearest_points"]):
                local = np.linalg.inv(poses[name]) @ np.r_[point, 1.]
                bounds = geometry.meshes(name, "collision")[0].bounds
                self.assertTrue(np.all(local[:3] >= bounds[0] - 1e-5) and np.all(local[:3] <= bounds[1] + 1e-5))
                import trimesh
                mesh = geometry.meshes(name, 'collision')[0]
                _, distances, _ = trimesh.proximity.closest_point_naive(mesh, local[None, :3])
                self.assertLess(distances[0], 1e-5, 'Witness must lie on actual visual triangles')

        def test_visual_collision_reference_preserves_full_model_and_transforms(self):
            import sys
            sys.path.insert(0, str(ROOT))
            from robot_description.psi_r1.prepare_visual_collision import verify, generate, validate, OUTPUT
            import xml.etree.ElementTree as ET
            reference = verify()
            self.assertEqual(reference['collision_geometries'], 56)
            self.assertEqual(reference['joints'], 66)
            self.assertFalse(any('_collisions.' in p for p in reference['visual_meshes']))
            source = ET.parse(OUTPUT).getroot()
            for link in source.findall('link'):
                self.assertEqual(len(link.findall('visual')), len(link.findall('collision')))
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                (folder / 'part.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
                original = folder / 'source.urdf'
                original.write_text('''<robot name="fixture"><link name="a">
                  <visual><origin xyz=".1 .2 .3" rpy=".2 .3 .4"/><geometry><mesh filename="part.obj" scale=".001 .002 .003"/></geometry><material name="white"/></visual>
                  <visual><geometry><mesh filename="part.obj" scale="2 3 4"/></geometry></visual>
                  <collision><geometry><box size="9 9 9"/></geometry></collision></link>
                  <link name="b"><collision><geometry><sphere radius="9"/></geometry></collision></link>
                  <joint name="fixed" type="fixed"><parent link="a"/><child link="b"/><origin xyz="1 2 3" rpy=".1 .2 .3"/></joint></robot>''')
                target = folder / 'moved' / 'reference.urdf'
                generate(original, target, folder / 'report.json')
                self.assertEqual(validate(original, target)['collision_geometries'], 2)
                result = ET.parse(target).getroot()
                self.assertEqual(result.find('link/collision/geometry/mesh').get('scale'), '.001 .002 .003')
                self.assertEqual(len(result.findall("link[@name='b']/collision")), 0)

        def test_visual_mesh_cache_matches_uncached_relative_poses(self):
            case = make_case(catalog, 'shoe_home.yaml')
            q = np.tile(case.full_start, (3, 1))
            q[1, case.full_names.index('torso_yaw_joint')] += .2
            q[2, case.full_names.index('right_arm_joint2')] -= .15
            with MeshClient() as mesh:
                mesh.configure(case)
                uncached = mesh.call({'action': 'check', 'names': list(case.full_names),
                    'configurations': q.tolist(), 'use_cache': False})
                self.assertEqual(mesh.check(case.full_names, q), uncached)
                self.assertEqual(mesh.check(case.full_names, q), uncached)
                self.assertGreater(mesh.call({'action': 'stats'})['cache_hits'], 0)

        def test_manual_diagnosis_does_not_mutate_recording_or_case(self):
            from replanning.diagnostic_panel import DiagnosticPanel, contact_index
            from replanning.model import sha_from_source
            case = make_case(catalog, "shoe_home.yaml")
            before = sha_from_source(case.clip.source)
            start = case.full_start.copy()
            panel = SimpleNamespace(case=case, curve=case.original, reference_pose=None,
                time=SimpleNamespace(value=0.), overrides={"torso_pitch_joint": .2})
            q = DiagnosticPanel.pose(panel)
            self.assertAlmostEqual(q[case.full_names.index("torso_pitch_joint")], .2)
            np.testing.assert_array_equal(case.full_start, start)
            self.assertEqual(sha_from_source(case.clip.source), before)
            index = contact_index({"sphere_pairs": [{"pair": ["body_link2", "body_link4"], "first_time_s": 0.}],
                "mesh_pairs": [{"pair": ["body_link2", "body_link4"], "first": {"time_s": .5}}]})
            self.assertEqual(index["body_link2 ↔ body_link4"], {"sphere": 0., "mesh": .5})
            self.assertEqual(contact_index({"sphere_pairs": [], "mesh_pairs": None}), {})

        def test_native_pose_projection_preserves_pinned_slice(self):
            model = NativeModel()
            case = make_case(catalog, next(n for n, c in catalog.trajectories.items() if len(c.names) == 4))
            # Isolate projection math from the known failing mesh model. The
            # production collision gate is independently tested above.
            projected = []
            original_project = model.module.project
            def project(*args):
                q = original_project(*args)
                projected.append(np.asarray(q))
                return q
            with patch("replanning.engine.endpoint_status", return_value={"position_violations": [], "mesh_pairs": [], "sphere_valid": True}), patch.object(model.module, "project", project):
                goals = goal_candidates(case, "pose", model, None, load_limits().select(ACTIVE_NAMES))
            self.assertTrue(projected, "At least one perturbed seed must actually project successfully")
            self.assertTrue(any(all(p <= .003 and a <= np.deg2rad(2) for p, a in model.errors(q, model.poses(case.goal))) for q in projected))
            self.assertGreaterEqual(len(goals), 1)
            self.assertLessEqual(len(goals), 8)
            locked = [i for i, n in enumerate(ACTIVE_NAMES) if n not in case.active]
            for q in goals:
                np.testing.assert_equal(q[locked], case.start[locked])
                self.assertTrue(all(p <= .003 and a <= np.deg2rad(2) for p, a in model.errors(q, model.poses(case.goal))))

        def test_comparison_ranking_statistics_and_failure_isolation(self):
            case, model, mesh = self.fake()
            class PathFixture:
                def __init__(self, values):
                    self.values = np.asarray(values)
                def numpy(self):
                    return self.values
            model.hash = "synthetic-test"
            model.module.halton = lambda: SimpleNamespace(skip=lambda _: None)
            model.module.pin_sampler = lambda *args: None
            model.module.simplify = lambda path, *args: SimpleNamespace(path=path)
            def configure(robot, planner):
                settings = SimpleNamespace(rrtc=SimpleNamespace(), optimize=False)
                def plan(start, goal, *args):
                    return SimpleNamespace(solved=True, path=PathFixture([start, goal]))
                return model.module, plan, settings, None
            model.vamp = SimpleNamespace(configure_robot_and_planner_with_kwargs=configure)
            alternate = case.goal.copy()
            alternate[-1] += .05
            with patch("replanning.engine.endpoint_status", return_value={"position_violations": [], "mesh_pairs": [], "sphere_valid": True}), patch(
                    "replanning.engine.goal_candidates", side_effect=lambda case, mode, *a: [alternate, case.goal] if mode == "pose" else [case.goal]):
                report, curves, _ = compare(catalog, "shoe_home.yaml", model, mesh)
            self.assertEqual(len(curves), 4)
            for experiment in report["experiments"]:
                self.assertEqual(experiment["success_rate"], 1.)
                self.assertEqual(len(experiment["trials"]), 3)
                durations = [c["duration_s"] for t in experiment["trials"] for c in t["candidates"] if c["status"] == "success"]
                self.assertEqual(experiment["best_duration_s"], min(durations))
                selected = min((c for t in experiment['trials'] for c in t['candidates'] if c['status'] == 'success'), key=Objective().rank)
                self.assertEqual(curves[experiment["curve_key"]].duration, selected['duration_s'])
                self.assertEqual(experiment['selected_duration_s'], selected['duration_s'])
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    if not result.wasSuccessful():
        raise SystemExit(1)
