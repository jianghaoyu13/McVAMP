"""Prepare the experimental 14-DOF PSI R1 recipe and SRDF from the supplied cuRobo YAML."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml


def main():
    base = Path(__file__).resolve().parent
    repo = base.parents[1]
    k = yaml.safe_load((base / "psi_r1_v1.yml").read_text())["kinematics"]
    urdf = ET.parse(base / "urdf/Psi_R1.spherized.urdf").getroot()
    links = {link.get("name") for link in urdf.findall("link")}
    joints = {joint.get("name"): joint for joint in urdf.findall("joint")}
    active = [f"{side}_arm_joint{i}" for side in ("left", "right") for i in range(1, 8)]
    defaults = dict(zip(k["cspace"]["joint_names"], k["cspace"]["default_joint_position"], strict=True))
    # Finger independent joints default to zero; mimic followers use their URDF relation.
    for name, joint in joints.items():
        if joint.get("type") != "fixed" and joint.find("mimic") is None:
            defaults.setdefault(name, 0.0)
    for name, value in defaults.items():
        limit = joints[name].find("limit")
        if limit is not None and not float(limit.get("lower")) <= value <= float(limit.get("upper")):
            raise ValueError(f"Default outside joint limits: {name}={value}")

    imported = {tuple(sorted((a, b))) for a, others in k["self_collision_ignore"].items()
                for b in others if a != b}
    if any(a not in links or b not in links for a, b in imported):
        raise ValueError("Self-collision ignores refer to unknown links")
    # Contract fixed/locked joints. Only rigid assembly and directly adjacent
    # moving components inherit ignores; distant 'Never' assumptions are dropped.
    parents = {name: name for name in links}

    def component(name):
        while parents[name] != name:
            name = parents[name]
        return name

    for name, joint in joints.items():
        if name not in active:
            a, b = joint.find("parent").get("link"), joint.find("child").get("link")
            parents[component(b)] = component(a)
    adjacent = set()
    for name in active:
        joint = joints[name]
        adjacent.add(tuple(sorted((component(joint.find("parent").get("link")),
                                   component(joint.find("child").get("link"))))))
    pairs = sorted((a, b) for a, b in imported
                   if component(a) == component(b)
                   or tuple(sorted((component(a), component(b)))) in adjacent)
    srdf = ET.Element("robot", name=urdf.get("name"))
    srdf.append(ET.Comment(" Experimental 14-DOF model: only rigid/adjacent cuRobo ignores retained. "))
    group = ET.SubElement(srdf, "group", name="both_arms")
    for name in active:
        ET.SubElement(group, "joint", name=name)
    state = ET.SubElement(srdf, "group_state", name="ready", group="both_arms")
    for name in active:
        ET.SubElement(state, "joint", name=name, value=str(defaults[name]))
    for a, b in pairs:
        reason = "RigidAssembly" if component(a) == component(b) else "AdjacentComponent"
        ET.SubElement(srdf, "disable_collisions", link1=a, link2=b, reason=reason)
    tree = ET.ElementTree(srdf)
    ET.indent(tree, space="  ")
    tree.write(base / "urdf/Psi_R1.srdf", encoding="utf-8", xml_declaration=True)
    recipe = {
        "name": "PsiR1", "module_name": "psi_r1",
        "urdf": "../../../robot_description/psi_r1/urdf/Psi_R1.spherized.urdf",
        "srdf": "../../../robot_description/psi_r1/urdf/Psi_R1.srdf",
        "end_effector": k["tool_frames"], "active_joints": active,
        "default_configuration": {name: value for name, value in defaults.items() if name not in active},
        "constraints": True, "resolution": 64,
        "template": "../../../cricket/resources/templates/fk_template.hh",
        "subtemplates": [{"name": "ccfk", "template": "../../../cricket/resources/templates/ccfk_template.hh"}],
        "output": "include/vamp/robots/psi_r1.hh",
    }
    artifacts = repo / "robot_artifacts/psi_r1"
    original_dir, zero_dir = artifacts / "original_14dof", artifacts / "zero_14dof"
    original_dir.mkdir(parents=True, exist_ok=True)
    zero_dir.mkdir(parents=True, exist_ok=True)
    (original_dir / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    zero_recipe = dict(recipe)
    zero_recipe.update(name="PsiR1Zero", module_name="psi_r1_zero", output="include/vamp/robots/psi_r1_zero.hh",
                       default_configuration={name: 0.0 for name in recipe["default_configuration"]})
    (zero_dir / "recipe.json").write_text(json.dumps(zero_recipe, indent=2) + "\n")
    (base / "planning_defaults.json").write_text(json.dumps({
        "active_joints": active, "default_configuration": defaults,
        "end_effectors": k["tool_frames"],
    }, indent=2) + "\n")
    (base / "self_collision_filter.json").write_text(json.dumps({
        "policy": "Retain imported pairs only within rigid components or across one active joint",
        "active_joints": active, "imported_pair_count": len(imported),
        "retained_pairs": pairs, "reenabled_pairs": sorted(imported - set(pairs)),
    }, indent=2) + "\n")
    print(f"Prepared 14-DOF recipe, defaults and SRDF: {len(pairs)}/{len(imported)} ignores retained")


if __name__ == "__main__":
    main()
