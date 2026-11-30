"""Export existing cuRobo link-local spheres into a URDF (no fitting).

Requires PyYAML. Defaults resolve relative to this script, not the working directory.
Only collision geometry is replaced; joints, visuals and inertials are preserved.
Links absent from the YAML have no collision geometry in the output.
"""

import argparse
import itertools
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def convert(source, config, output):
    import yaml

    data = yaml.safe_load(config.read_text())
    kinematics = data.get("robot_cfg", data)["kinematics"]
    spheres = kinematics["collision_spheres"]
    tree = ET.parse(source)
    root = tree.getroot()
    links = {link.attrib["name"]: link for link in root.findall("link")}
    if not isinstance(spheres, dict) or not spheres:
        raise ValueError("Expected nonempty inline collision_spheres mapping")
    if set(spheres) - links.keys():
        raise ValueError(f"Unknown sphere links: {sorted(set(spheres) - links.keys())}")
    if set(kinematics["collision_link_names"]) != set(spheres):
        raise ValueError("collision_link_names and collision_spheres disagree")
    if kinematics.get("collision_sphere_buffer", 0) != 0:
        raise ValueError("Nonzero collision_sphere_buffer needs an explicit padding policy")
    original_collision_links = [name for name, link in links.items() if link.findall("collision")]

    # Validate the complete input before replacing geometry or writing output.
    for name, entries in spheres.items():
        if not entries:
            raise ValueError(f"Empty sphere list: {name}")
        for sphere in entries:
            center, radius = sphere["center"], sphere["radius"]
            if (len(center) != 3 or not all(math.isfinite(v) for v in center)
                    or not math.isfinite(radius) or radius <= 0):
                raise ValueError(f"Invalid sphere in {name}: {sphere}")

    for name, link in links.items():
        for collision in link.findall("collision"):
            link.remove(collision)
        for i, sphere in enumerate(spheres.get(name, [])):
            collision = ET.SubElement(link, "collision", name=f"{name}_sphere_{i}")
            # Centers are already in the owning link frame: do not apply the old
            # mesh's collision origin or scale a second time.
            ET.SubElement(collision, "origin", xyz=" ".join(str(v) for v in sphere["center"]),
                          rpy="0 0 0")
            geometry = ET.SubElement(collision, "geometry")
            ET.SubElement(geometry, "sphere", radius=str(sphere["radius"]))

    pairs = {tuple(sorted((a, b))) for a, others in kinematics.get("self_collision_ignore", {}).items()
             for b in others if a != b}
    count = sum(len(entries) for entries in spheres.values())
    root.insert(0, ET.Comment(
        f" Converted from {config.name}; {count} spheres on {len(spheres)} links. "
        "Unlisted links have no collisions. Coverage and source URDF version are unverified. "
        "Self-collision ignores, joint locks and cspace settings are NOT imported. "
    ))
    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return {
        "source_urdf": source.name,
        "source_config": config.name,
        "output_urdf": output.name,
        "sphere_count": count,
        "sphere_counts_by_link": {name: len(entries) for name, entries in spheres.items()},
        "original_collision_links_without_own_spheres": [
            name for name in original_collision_links if name not in spheres],
        "all_links_without_own_spheres": [name for name in links if name not in spheres],
        "configured_self_collision_ignore_pairs": len(pairs),
        "possible_sphere_link_pairs": len(list(itertools.combinations(spheres, 2))),
        "self_collision_ignores_imported": False,
        "joint_locks_and_cspace_imported": False,
        "coverage_verified": False,
        "source_model_version_verified": False,
    }


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=base / "urdf/Psi_R1.local.urdf")
    parser.add_argument("--config", type=Path, default=base / "psi_r1_v1.yml")
    parser.add_argument("--output", type=Path, default=base / "urdf/Psi_R1.spherized.urdf")
    args = parser.parse_args()
    # Relative visual mesh paths remain valid when the output is beside the source.
    if args.output.resolve().parent != args.source.resolve().parent:
        parser.error("Output must be beside the source URDF to preserve relative mesh paths")
    if args.output.resolve() in {args.source.resolve(), args.config.resolve()}:
        parser.error("Output must not overwrite either input")
    report = convert(args.source, args.config, args.output)
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Exported {report['sphere_count']} spheres: {args.output}")
    print(f"Coverage is unverified; inspect omitted links in {report_path}")


if __name__ == "__main__":
    main()
