"""Prepare recorded-head 18 DOF from the shared local sphere refinement."""

import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ROOT
sys.path.insert(0, str(ROOT))
from robot_description.psi_r1.prepare_18dof import PLANNING_SOURCE as SOURCE, SRDF, planning_baseline, spheres
from replanning.limits import ACTIVE_NAMES, HEAD_VALUES, load_limits, sha
from replanning.model import ARTIFACT


def prepare():
    report = planning_baseline()
    tree = ET.parse(SOURCE)
    limits = load_limits().select(ACTIVE_NAMES)
    for joint in tree.getroot().findall("joint"):
        if joint.get("name") in ACTIVE_NAMES:
            i = ACTIVE_NAMES.index(joint.get("name"))
            for field in ("lower", "upper", "velocity"):
                joint.find("limit").set(field, str(getattr(limits, field)[i]))
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    target = ARTIFACT / "Psi_R1.trajectory18.spherized.urdf"
    for mesh in tree.getroot().findall(".//mesh"):
        mesh.set("filename", os.path.relpath((SOURCE.parent / mesh.get("filename")).resolve(), ARTIFACT))
    ET.indent(tree, space="  ")
    tree.write(target, encoding="utf-8", xml_declaration=True)
    if spheres(target) != spheres(SOURCE):
        raise ValueError("Recorded variant must preserve the shared refined sphere geometry")
    recipe = json.loads((ROOT / "robot_artifacts/psi_r1/waist_18dof/recipe.json").read_text())
    recipe.update(name="PsiR1Trajectory18", module_name="psi_r1_trajectory18", urdf=target.name,
                  srdf=os.path.relpath(SRDF, ARTIFACT), active_joints=list(ACTIVE_NAMES),
                  output="include/vamp/robots/psi_r1_trajectory18.hh", template="templates/weighted_fk.hh")
    recipe["subtemplates"].append({"name": "kinematics", "template": "../../../cricket/resources/templates/fk_template.hh"})
    recipe["default_configuration"].update(HEAD_VALUES)
    (ARTIFACT / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    report.update(limits_sha256=limits.source_hash, output_sha256=sha(target), fixed_head=HEAD_VALUES)
    (ARTIFACT / "geometry_baseline.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Recorded variant: {report['sphere_count']} locally refined spheres; head and limits adapted; physical calibration pending")


if __name__ == "__main__":
    prepare()
