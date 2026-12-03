"""Prepare the locally refined waist model and preserve the existing SRDF policy."""

import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
SOURCE = BASE / "urdf/Psi_R1.spherized.urdf"
PLANNING_SOURCE = BASE / "urdf/Psi_R1.waist18.spherized.urdf"
CONFIG = BASE / "psi_r1_v1.yml"
SRDF = BASE / "urdf/Psi_R1.waist18.srdf"
ACTIVE = tuple(["ankle_pitch_joint", "knee_pitch_joint", "torso_pitch_joint", "torso_yaw_joint"] +
               [f"{side}_arm_joint{i}" for side in ("left", "right") for i in range(1, 8)])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spheres(path):
    result = {}
    for link in ET.parse(path).getroot().findall("link"):
        values = []
        for c in link.findall("collision"):
            shape = c.find("geometry/sphere")
            if shape is None:
                raise ValueError(f"Baseline contains non-sphere geometry: {link.get('name')}")
            values.append([*map(float, c.find("origin").get("xyz").split()), float(shape.get("radius"))])
        if values:
            result[link.get("name")] = values
    return result


def policy(active):
    """Retain imported ignores only within locked components or across one active joint."""
    tree = ET.parse(SOURCE).getroot()
    links = {l.get("name") for l in tree.findall("link")}
    joints = {j.get("name"): j for j in tree.findall("joint")}
    if set(active) - joints.keys():
        raise ValueError("Unknown active joint")
    parents = {n: n for n in links}
    def component(n):
        while parents[n] != n:
            n = parents[n]
        return n
    for name, j in joints.items():
        if j.get("type") == "fixed" or name not in active:
            parents[component(j.find("child").get("link"))] = component(j.find("parent").get("link"))
    adjacent = {tuple(sorted((component(joints[n].find("parent").get("link")),
                              component(joints[n].find("child").get("link"))))) for n in active}
    k = yaml.safe_load(CONFIG.read_text())["kinematics"]
    imported = {tuple(sorted((a, b))) for a, others in k["self_collision_ignore"].items() for b in others if a != b}
    result = {}
    for a, b in sorted(imported):
        if a not in links or b not in links:
            raise ValueError(f"Unknown ignored link pair: {a}, {b}")
        if component(a) == component(b):
            result[a, b] = "LockedComponent"
        elif tuple(sorted((component(a), component(b)))) in adjacent:
            result[a, b] = "AdjacentComponent"
    return result


def prepare_policy():
    original = policy(ACTIVE[4:])
    existing = {tuple(sorted((p.get("link1"), p.get("link2")))) for p in
                ET.parse(BASE / "urdf/Psi_R1.srdf").getroot().findall("disable_collisions")}
    if set(original) != existing:
        raise ValueError("14-DOF SRDF differs from its source policy; review before adapting")
    adapted = policy(ACTIVE)
    root = ET.Element("robot", name="psi_r1")
    root.append(ET.Comment(" Original 35 spheres. Ignores derived for 18 active joints; no fitting. "))
    group = ET.SubElement(root, "group", name="waist_and_arms")
    state = ET.SubElement(root, "group_state", name="zero", group="waist_and_arms")
    for name in ACTIVE:
        ET.SubElement(group, "joint", name=name)
        ET.SubElement(state, "joint", name=name, value="0")
    for (a, b), reason in adapted.items():
        ET.SubElement(root, "disable_collisions", link1=a, link2=b, reason=reason)
    definitions = spheres(SOURCE)
    configured = yaml.safe_load(CONFIG.read_text())["kinematics"]["collision_spheres"]
    expected = {n: [[*s["center"], s["radius"]] for s in values] for n, values in configured.items()}
    if definitions != expected:
        raise ValueError("Source URDF differs from original cuRobo link-local spheres")
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(SRDF, encoding="utf-8", xml_declaration=True)
    return {"method": "Original link-local 35-sphere geometry; no fitting", "source_urdf": str(SOURCE.relative_to(ROOT)),
            "source_urdf_sha256": sha(SOURCE), "source_config_sha256": sha(CONFIG),
            "srdf": str(SRDF.relative_to(ROOT)), "srdf_sha256": sha(SRDF), "sphere_count": sum(map(len, definitions.values())),
            "sphere_counts_by_link": {n: len(s) for n, s in definitions.items()}, "active_joints": list(ACTIVE),
            "original_14dof_ignores": len(original), "active_18dof_ignores": len(adapted),
            "reenabled_pairs": [list(p) for p in sorted(set(original) - set(adapted))],
            "new_ignored_pairs": [list(p) for p in sorted(set(adapted) - set(original))],
            "coverage_verified": False, "collision_calibration_complete": False}


def planning_baseline():
    from robot_description.psi_r1.refine_waist_spheres import verify, REPORT
    refinement = verify()
    report = prepare_policy()
    report.update(method=refinement["method"], original_urdf=report["source_urdf"],
                  original_urdf_sha256=report["source_urdf_sha256"],
                  source_urdf=str(PLANNING_SOURCE.relative_to(ROOT)), source_urdf_sha256=sha(PLANNING_SOURCE),
                  sphere_count=refinement["sphere_count"],
                  sphere_counts_by_link={n: len(v) for n, v in spheres(PLANNING_SOURCE).items()},
                  refinement_report=str(REPORT.relative_to(ROOT)), refinement_report_sha256=sha(REPORT),
                  unchanged_original_spheres=refinement["unchanged_original_spheres"],
                  local_visual_surface_coverage_verified=True)
    return report


def prepare_waist():
    report = planning_baseline()
    folder = ROOT / "robot_artifacts/psi_r1/waist_18dof"
    path = folder / "recipe.json"
    recipe = json.loads(path.read_text())
    recipe.update(urdf=os.path.relpath(PLANNING_SOURCE, folder), srdf=os.path.relpath(SRDF, folder), active_joints=list(ACTIVE))
    path.write_text(json.dumps(recipe, indent=2) + "\n")
    (folder / "geometry_baseline.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Waist: {report['sphere_count']} locally refined spheres, {report['active_18dof_ignores']} unchanged ignores; physical calibration pending")
    return report


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    prepare_waist()
