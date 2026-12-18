"""Load the AZ rev3 visuals and named joint presets."""
import numpy as np
import trimesh
import yaml
import yourdfpy

from demo.anta_scene import ROOT

URDF = ROOT / "robot_description/psi_r1/urdf/psi_r1_az_rev3.spheres.local.urdf"
HOME = ROOT / "demo/tcp_curve_tracking/recorded_trajectories/shoe_home.yaml"


def load_robot():
    model = yourdfpy.URDF.load(
        str(URDF)
    )
    # Some OBJ files carry textures that override the URDF's named materials.
    colors = {m.name: m.color.rgba for m in model.robot.materials}
    for name, mesh in model.scene.geometry.items():
        link = model.scene.graph.transforms.parents[name]
        visuals = model.link_map[link].visuals
        if len(visuals) != 1:
            continue
        visual = visuals[0]
        if visual.material and visual.material.name in colors:
            rgba = np.rint(np.array(colors[visual.material.name]) * 255).astype(np.uint8)
            mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, face_colors=rgba)
    return model


def load_poses(model):
    with HOME.open() as stream:
        clip = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    poses = {}
    for label, index in (("准备", 0), ("前伸", -1)):
        angles = dict(zip(clip["joint_names"], clip["points"][index]["positions"]))
        if label == "准备":
            # Flip each palm about the finger axis while preserving finger direction.
            for side, roll in (("left", -np.pi), ("right", np.pi)):
                angles[f"{side}_arm_joint5"] += roll
                for joint in (6, 7):
                    angles[f"{side}_arm_joint{joint}"] *= -1
        poses[label] = [angles[name] for name in model.actuated_joint_names]
    poses["零位"] = [0.0] * len(model.actuated_joint_names)
    return poses
