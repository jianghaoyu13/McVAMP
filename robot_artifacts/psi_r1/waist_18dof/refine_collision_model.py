"""Conservatively cover two collision mesh AABBs with cell-circumscribed spheres.

Only this variant's collision URDF changes. Each cell is completely contained in
its sphere, so the mesh volume is covered, including between sampled surface points.
"""

import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = Path(__file__).resolve().parent
    config_path = folder / "collision_refinement.json"
    config = json.loads(config_path.read_text())
    source = (folder / config["source_sphere_urdf"]).resolve()
    meshes_source = (folder / config["source_mesh_urdf"]).resolve()
    target = folder / config["output_urdf"]
    tree = ET.parse(source)
    links = {link.get("name"): link for link in tree.getroot().findall("link")}
    mesh_links = {link.get("name"): link for link in ET.parse(meshes_source).getroot().findall("link")}
    report = {"method": "AABB cell-circumscribed spheres", "config_sha256": sha(config_path),
              "source_urdf_sha256": sha(source), "source_mesh_urdf_sha256": sha(meshes_source), "links": {}}
    for name, settings in config["links"].items():
        collision_meshes = mesh_links[name].findall("collision")
        if len(collision_meshes) != 1:
            raise ValueError(f"Expected exactly one collision mesh for {name}")
        collision = collision_meshes[0]
        mesh_element = collision.find("geometry/mesh")
        mesh_path = (meshes_source.parent / mesh_element.get("filename")).resolve()
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        mesh.apply_scale(np.fromstring(mesh_element.get("scale", "1 1 1"), sep=" "))
        lower, upper = mesh.bounds
        divisions = np.array(settings["divisions"], dtype=int)
        if np.any(divisions < 1):
            raise ValueError("Cell divisions must be positive")
        size = (upper - lower) / divisions
        centers = np.stack(np.meshgrid(*[
            lower[i] + size[i] * (np.arange(divisions[i]) + 0.5) for i in range(3)
        ], indexing="ij"), axis=-1).reshape(-1, 3)
        radius = float(np.linalg.norm(size) / 2 + config["radius_padding_m"])
        origin = collision.find("origin")
        if origin is not None:
            rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
            centers = centers @ rotation.T + np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        for old in links[name].findall("collision"):
            links[name].remove(old)
        for i, center in enumerate(centers):
            sphere = ET.SubElement(links[name], "collision", name=f"{name}_cell_{i}")
            ET.SubElement(sphere, "origin", xyz=" ".join(map(str, center)), rpy="0 0 0")
            ET.SubElement(ET.SubElement(sphere, "geometry"), "sphere", radius=str(radius))
        report["links"][name] = {
            "mesh": os.path.relpath(mesh_path, folder), "mesh_sha256": sha(mesh_path),
            "bounds": mesh.bounds.tolist(), "divisions": divisions.tolist(),
            "sphere_count": len(centers), "radius_m": radius,
            "mesh_volume_m3": float(mesh.volume), "aabb_volume_m3": float(np.prod(upper - lower)),
            "coverage": "Each complete AABB cell is contained in its circumscribed sphere",
        }
    # Preserve visual assets after moving the URDF into the variant directory.
    for mesh in tree.getroot().findall(".//mesh"):
        filename = (source.parent / mesh.get("filename")).resolve()
        mesh.set("filename", os.path.relpath(filename, target.parent))
    tree.getroot().insert(0, ET.Comment(
        " Waist-18-only conservative collision refinement; body_link2/body_link4 remain collision-checked. "))
    ET.indent(tree, space="  ")
    tree.write(target, encoding="utf-8", xml_declaration=True)
    report["total_spheres"] = len(tree.getroot().findall(".//collision/geometry/sphere"))
    report["output_sha256"] = sha(target)
    (folder / "collision_refinement.report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Generated {target}: {report['total_spheres']} spheres")


if __name__ == "__main__":
    main()
