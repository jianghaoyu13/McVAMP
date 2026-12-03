"""Audit local waist sphere refinement against native FK, baseline, and meshes."""

from collections import Counter, deque
from types import SimpleNamespace
import copy
import json
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo/diaplay_trajctory"))
from data import load_catalog, URDF_PATH
from robot_description.psi_r1.prepare_18dof import SOURCE, PLANNING_SOURCE, SRDF, ACTIVE, sha, spheres, policy
from robot_description.psi_r1.refine_waist_spheres import verify, REPLACED, DENSE_REFERENCE, changed_indices
from replanning.mesh import MeshClient, MESH_URDF_PATH
from replanning.model import NativeModel, SphereScene, make_case


def native_cloud(module, q):
    return np.array([[s.x, s.y, s.z, s.r] for s in module.fk(np.asarray(q, dtype=np.float32))])


def compare_cloud(expected, actual):
    distance, index = cKDTree(expected).query(actual)
    if len(set(index)) != len(expected) or np.max(distance) > 5e-6:
        raise AssertionError("Native sphere FK differs from the selected source sphere geometry")
    return float(np.max(distance))


def active_path(a, b):
    edges = {}
    for joint in ET.parse(SOURCE).getroot().findall("joint"):
        p, c, n = joint.find("parent").get("link"), joint.find("child").get("link"), joint.get("name")
        edges.setdefault(p, []).append((c, n))
        edges.setdefault(c, []).append((p, n))
    queue, seen = deque([(a, [])]), {a}
    while queue:
        node, path = queue.popleft()
        if node == b:
            return [n for n in path if n in ACTIVE]
        for other, name in edges.get(node, []):
            if other not in seen:
                seen.add(other)
                queue.append((other, path + [name]))
    raise ValueError("Disconnected URDF")


def audit():
    model = NativeModel()
    module = model.vamp.psi_r1_waist18
    recipe = json.loads((ROOT / "robot_artifacts/psi_r1/waist_18dof/recipe.json").read_text())
    refinement = verify()
    assert (ROOT / "robot_artifacts/psi_r1/waist_18dof" / recipe["urdf"]).resolve() == PLANNING_SOURCE
    assert module.dimension() == 18 and module.n_spheres() == refinement["sphere_count"]
    assert spheres(model.urdf) == spheres(PLANNING_SOURCE)
    names = tuple(module.joint_names())
    assert names == ACTIVE
    baseline = json.loads((ROOT / "robot_artifacts/psi_r1/waist_18dof/geometry_baseline.json").read_text())
    assert set(map(tuple, baseline["reenabled_pairs"])) == set(policy(ACTIVE[4:])) - set(policy(ACTIVE))
    current = {tuple(sorted((p.get("link1"), p.get("link2")))) for p in ET.parse(SRDF).getroot().findall("disable_collisions")}
    assert current == set(policy(ACTIVE))
    catalog = load_catalog()
    scene = SphereScene(PLANNING_SOURCE, SRDF)
    original_scene = SphereScene(SOURCE, SRDF)
    dense_scene = SphereScene(SOURCE, SRDF)
    dense_reference = json.loads(DENSE_REFERENCE.read_text())
    for link, info in dense_reference['links'].items():
        dense_scene.local[link] = np.array(info['retained_spheres'] + info['replacement_spheres'])
    rng = np.random.default_rng(42)
    waist = np.zeros((257, 18))
    waist[1:, :4] = rng.uniform(np.asarray(module.lower_bounds())[:4], np.asarray(module.upper_bounds())[:4], (256, 4))
    full_waist = []
    for q in waist:
        values = {**recipe["default_configuration"], **dict(zip(names, q))}
        full_waist.append([values.get(n, 0.) for n in catalog.spec.names])
    cases = [make_case(catalog, n) for n in catalog.trajectories]
    endpoints = np.array([case.expand(q) for case in cases for q in (case.start, case.goal)])
    full_waist = np.asarray(full_waist)
    report = {"method": "Local visual-surface waist sphere refinement; native FK and unchanged collision policy audit",
              "model_hash": model.hash, "source_urdf_sha256": sha(SOURCE), "srdf_sha256": sha(SRDF),
              'mesh_reference_urdf_sha256': sha(MESH_URDF_PATH), 'mesh_reference_basis': 'visual_obj',
              "planning_sphere_urdf_sha256": sha(PLANNING_SOURCE),
              "geometry_identical_by_link": False, "unchanged_original_spheres": refinement['unchanged_original_spheres'],
              "sphere_count": refinement["sphere_count"], "original_sphere_count": 35, "active_joint_count": 18,
              "source_14dof_ignores": 36, "active_18dof_ignores": len(current), "seed": 42,
              "waist_samples": len(waist), "recorded_endpoint_samples": len(endpoints),
              "reenabled_pairs": [], "recorded_cases": [], "max_native_fk_error": 0.,
              "limitations": ["Original sphere coverage has not been certified.",
                 "Reference geometry is the original visual triangle surface; open meshes do not certify solid containment.",
                 "A sphere/mesh disagreement does not establish the physical safety of a pose.",
                 "No collision pair is disabled to make an example pass."]}
    with MeshClient() as mesh:
        report["mesh_checker"] = mesh.info
        hits = []
        states = np.r_[full_waist, endpoints]
        mesh.configure(SimpleNamespace(full_names=catalog.spec.names, active=ACTIVE, full_start=full_waist[0]))
        for start in range(0, len(full_waist), 64):
            hits.extend(mesh.check(catalog.spec.names, full_waist[start:start + 64]))
        for case in cases:
            mesh.configure(case)
            hits.extend(mesh.check(case.full_names, case.expand(np.array([case.start, case.goal]))))
        sphere_hits, original_hits, dense_hits = [], [], []
        for i, full in enumerate(states):
            values = dict(zip(catalog.spec.names, full))
            q = np.array([values[n] for n in names], dtype=np.float32)
            native = module if i < len(waist) else model.module
            expected = np.concatenate(list(scene.world(values).values()))
            report["max_native_fk_error"] = max(report["max_native_fk_error"], compare_cloud(expected, native_cloud(native, q)))
            pairs = {tuple(p["pair"]) for p in scene.collisions(values)}
            assert bool(native.validate(q, model.environment, check_bounds=False)) == (not pairs)
            sphere_hits.append(pairs)
            original_hits.append({tuple(p["pair"]) for p in original_scene.collisions(values)})
            dense_hits.append({tuple(p["pair"]) for p in dense_scene.collisions(values)})
        report["waist_sphere_rejections"] = sum(bool(p) for p in sphere_hits[:len(waist)])
        report["waist_mesh_reference_rejections"] = sum(bool(p) for p in hits[:len(waist)])
        report["home_sphere_pairs"] = [list(p) for p in sorted(sphere_hits[0])]
        report["original_home_sphere_pairs"] = [list(p) for p in sorted(original_hits[0])]
        report["home_mesh_reference_pairs"] = hits[0]
        report["reference_samples"] = []
        for i, (full, pairs) in enumerate(zip(states, hits)):
            if ["body_link2", "body_link4"] not in pairs:
                continue
            label = f"腰部范围样本 {i:03d}" if i < len(waist) else (
                cases[(i - len(waist)) // 2].clip.name + (" · 首帧" if (i - len(waist)) % 2 == 0 else " · 末帧"))
            report["reference_samples"].append({"label": label, "sample_index": i,
                "full_start": full.tolist(), "active_joints": list(ACTIVE),
                "pair": ["body_link2", "body_link4"], "mesh_reference_overlap": True,
                "physical_overlap_verified": False})
        for pair in map(tuple, baseline["reenabled_pairs"]):
            counts = Counter()
            first = {}
            for i, (sp, mp) in enumerate(zip(sphere_hits, hits)):
                s, m = pair in sp, pair in {tuple(p) for p in mp}
                key = "both_overlap" if s and m else "sphere_only_overlap" if s else "mesh_only_overlap" if m else "both_clear"
                counts[key] += 1
                if (s or m) and not first:
                    first = {"sample_index": i, "full_joint_values": states[i].tolist()}
            report["reenabled_pairs"].append({"pair": list(pair), "active_joints_on_path": active_path(*pair),
                                             "counts": dict(counts), "first_overlap": first, "decision": "keep_checked; calibration_required"})
        for i, case in enumerate(cases):
            k = len(waist) + i * 2
            report["recorded_cases"].append({"file": case.clip.name,
                "start_sphere_pairs": [list(p) for p in sorted(sphere_hits[k])],
                "goal_sphere_pairs": [list(p) for p in sorted(sphere_hits[k + 1])],
                "start_mesh_reference_pairs": hits[k], "goal_mesh_reference_pairs": hits[k + 1]})
    # 14 DOF remains the original 35 balls. Verify each cloud independently;
    # only unchanged balls must remain identical across the variants.
    zero14 = model.vamp.psi_r1_zero
    report["max_native_14_18_same_pose_error"] = 0.
    for arms in rng.uniform(np.asarray(zero14.lower_bounds()), np.asarray(zero14.upper_bounds()), (32, 14)):
        values = {**recipe["default_configuration"], **dict(zip(names, np.r_[np.zeros(4), arms]))}
        old_native, new_native = native_cloud(zero14, arms), native_cloud(module, np.r_[np.zeros(4), arms])
        compare_cloud(np.concatenate(list(original_scene.world(values).values())), old_native)
        compare_cloud(np.concatenate(list(scene.world(values).values())), new_native)
        common = []
        for name, balls in original_scene.world(values).items():
            common.extend(np.delete(balls, changed_indices(name), axis=0) if name in REPLACED else balls)
        error = max(float(cKDTree(old_native).query(common)[0].max()), float(cKDTree(new_native).query(common)[0].max()))
        report["max_native_14_18_same_pose_error"] = max(report["max_native_14_18_same_pose_error"], error)
    report["same_pose_native_14_18_samples"] = 32
    report["same_pose_native_14_18_scope"] = f"{refinement['unchanged_original_spheres']} unchanged spheres; both complete native clouds independently verified"
    added = [{"sample_index": i, "pairs": [list(p) for p in sorted(now - before)]}
             for i, (now, before) in enumerate(zip(sphere_hits, dense_hits)) if now - before]
    missed = [i for i, (now, ref) in enumerate(zip(sphere_hits, hits))
              if ["body_link2", "body_link4"] in ref and ("body_link2", "body_link4") not in now]
    report['compaction'] = {'previous_sphere_count': dense_reference['sphere_count'],
        'current_sphere_count': refinement['sphere_count'], 'previous_replacement_spheres': 36,
        'current_replacement_spheres': sum(len(info['replacement_spheres']) for info in refinement['links'].values()),
        'new_overlap_pair_states': added, 'missed_reference_waist_overlap_states': missed,
        'dense69_reference_sha256': sha(DENSE_REFERENCE)}
    if added or missed:
        raise AssertionError(f'Compaction regressed recorded/waist checks: added={added}, missed={missed}')
    report["waist_pair_before_after"] = {}
    for pair in (("body_link2", "body_link4"), ("body_link4", "right_arm_link2")):
        report["waist_pair_before_after"][" / ".join(pair)] = {
            "original_overlap_states": sum(pair in p for p in original_hits),
            "refined_overlap_states": sum(pair in p for p in sphere_hits),
            "reference_mesh_overlap_states": sum(list(pair) in p for p in hits)}
    # Independent triangle-mesh overlap check of the two supplied visual
    # shapes. No enclosing boxes are used for this additional regression.
    visual_tree = ET.parse(URDF_PATH)
    for link in visual_tree.getroot().findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
        if link.get("name") in REPLACED:
            for visual in link.findall("visual"):
                collision = copy.deepcopy(visual)
                collision.tag = "collision"
                for material in collision.findall("material"):
                    collision.remove(material)
                for mesh in collision.findall("geometry/mesh"):
                    mesh.set("filename", str((URDF_PATH.parent / mesh.get("filename")).resolve()))
                link.append(collision)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "visual_pair.urdf"
        visual_tree.write(path)
        with MeshClient(urdf=path) as visual:
            visual_hits = []
            visual.configure(SimpleNamespace(full_names=catalog.spec.names, active=ACTIVE, full_start=full_waist[0]))
            for start in range(0, len(full_waist), 64):
                visual_hits.extend(visual.check(catalog.spec.names, full_waist[start:start + 64]))
            for case in cases:
                visual.configure(case)
                visual_hits.extend(visual.check(case.full_names, case.expand(np.array([case.start, case.goal]))))
    pair = ("body_link2", "body_link4")
    regressions = [i for i, (v, before, after) in enumerate(zip(visual_hits, original_hits, sphere_hits))
                   if list(pair) in v and pair in before and pair not in after]
    report["local_visual_pair_check"] = {"states": len(states), "triangle_overlap_states": sum(bool(h) for h in visual_hits),
        "visual_overlap_without_refined_sphere_states": [i for i, h in enumerate(visual_hits) if h and pair not in sphere_hits[i]],
        "new_missed_visual_overlap_states": regressions, "exact_solid_or_continuous_certificate": False}
    if regressions:
        raise AssertionError(f"Refinement lost a previously detected visual mesh overlap: {regressions}")
    report["full_joint_names"] = list(catalog.spec.names)
    mesh_links = {l.get("name") for l in ET.parse(URDF_PATH).getroot().findall("link") if l.findall("collision")}
    report["collision_links_without_own_source_spheres"] = sorted(mesh_links - scene.local.keys())
    path = ROOT / "robot_description/psi_r1/waist18_baseline_audit.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Audited {len(waist)} waist poses, {len(endpoints)} recorded endpoints and 32 native 14/18 same-pose comparisons.")
    print(f"Native FK max error: {report['max_native_fk_error']:.3g}; home overlaps: {report['home_sphere_pairs']}")
    print(path)


if __name__ == "__main__":
    audit()
