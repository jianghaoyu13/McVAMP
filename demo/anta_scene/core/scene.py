"""Read the static visual subset of the two ANTA MJCF scenes."""

import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from viser.transforms import SO3

from demo.anta_scene import ASSETS

VARIANTS = {"黄筐": "yellow", "灰筐": "grey"}


def transform(node):
    # MJCF quaternions are wxyz. Normalize the rounded values in the exports.
    quat = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
    pose = np.eye(4)
    pose[:3, :3] = SO3(quat / np.linalg.norm(quat)).as_matrix()
    pose[:3, 3] = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
    return pose


def visual_geoms(node, parent):
    for child in node:
        if child.tag in ("frame", "body"):
            yield from visual_geoms(child, parent @ transform(child))
        elif child.tag == "geom" and child.get("class", "").endswith("/visual_mesh"):
            yield child, parent @ transform(child)


def load_scene(variant):
    path = ASSETS / "scene" / f"scene_anta_{variant}.xml"
    root = ET.parse(path)
    meshes = {
        item.attrib["name"]: trimesh.load_mesh(
            path.parent / item.attrib["file"], skip_materials=True
        )
        for item in root.findall("asset/mesh")
    }
    materials = {m.get("name"): m.get("rgba") for m in root.findall("asset/material")}

    for geom, pose in visual_geoms(root.find("worldbody"), np.eye(4)):
        name = geom.attrib["name"]
        mesh = meshes[geom.attrib["mesh"]]
        rgba = geom.get("rgba") or materials[geom.attrib["material"]]
        rgb = np.fromstring(rgba, sep=" ")[:3]
        # MJCF materials use linear RGB. Viser takes sRGB bytes.
        color = tuple(np.rint(255 * rgb ** (1 / 2.2)).astype(int).tolist())
        # The export gives the yellow bins and shelves the same brown material.
        # Use contrasting display colors so their edges remain distinguishable.
        if name.startswith("shelving_"):
            group = "shelves"
            color = (127, 144, 160)
        elif name.endswith("/basket"):
            group = "baskets"
            if variant == "yellow":
                color = (247, 182, 42)
        else:
            group = "boxes"
        yield group, name, mesh, pose, color


def is_upper(name):
    return name.startswith(("shelving_3/", "basket_3/"))


def add_scene(scene, variant, geoms, upper):
    groups = {
        group: scene.add_frame(f"/site/{variant}/{group}", show_axes=False)
        for group in ("shelves", "baskets", "boxes")
    }
    for group, name, mesh, pose, color in geoms:
        handle = scene.add_mesh_simple(
            f"/site/{variant}/{group}/{name}", mesh.vertices, mesh.faces,
            position=pose[:3, 3], wxyz=SO3.from_matrix(pose[:3, :3]).wxyz,
            color=color, flat_shading=True, side="double",
        )
        if is_upper(name):
            upper[name] = handle
    return groups
