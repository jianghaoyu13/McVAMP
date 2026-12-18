"""Right-hand FK and static visual-mesh checks for grasp_preview."""
from itertools import combinations
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from demo.anta_scene import BUILD, ROOT

sys.path.insert(0, str(BUILD / "grasp_deps"))
import fcl

REFERENCE = ROOT / "robot_description/psi_r1/urdf/Psi_R1.local.urdf"
SAVE = Path(__file__).with_name("right_grasp_pose.json")
DIGITS = ("拇指", "食指", "中指", "无名指", "小指")
LABELS = ("拇指对掌", "拇指弯曲", "食指", "中指", "无名指", "小指")
PRESETS = ("伸直", "原位弯指", "入孔对照")
# Sampled near the first free angle on the curled side of the rim.
# Row order matches load_fit: pooled, example, site big, site small.
CURLS = ((54.8,64.5,42.2), (54.8,64.1,43.5), (56.4,64.7,47.3), (56.4,64.7,47.3))
OFFSET_MM = (0., 19., -2.5)


def preset(index, kind):
    straight, index_angle, middle_angle = CURLS[index]
    if kind == PRESETS[0]:
        return np.zeros(6), np.zeros(3)
    if kind == PRESETS[1]:
        return np.array([105.,15.,straight,18.4,66.9,59.7]), np.zeros(3)
    return np.array([95.,15.,index_angle,middle_angle,72.,63.9]), np.array(OFFSET_MM)


def shape(mesh):
    bvh = fcl.BVHModel()
    bvh.beginModel(len(mesh.faces), len(mesh.vertices))
    bvh.addSubModel(np.asarray(mesh.vertices), np.asarray(mesh.faces, np.int32))
    bvh.endModel()
    return fcl.CollisionObject(bvh)


class Fingers:
    def __init__(self, model, hole_ee, parts):
        self.hole_ee = hole_ee
        self.meshes = {n:m for n,m in parts if n.startswith("hand2_link_")}
        self.objects = {n:shape(m) for n,m in self.meshes.items()}
        self.chains = []
        joints = ET.parse(REFERENCE).getroot()
        self.controls, limits = [], []
        for i in range(1,6):
            chain = []
            for j in range(1, 4 if i == 1 else 3):
                link = f"hand2_link_{i}_{j}"
                key = "joint_" + link
                joint = joints.find(f"joint[@name='{key}']")
                origin = joint.find('origin')
                mount = model.joint_map[key].origin
                xyz = np.fromstring(origin.get("xyz"), sep=" ")
                rpy = np.fromstring(origin.get("rpy"), sep=" ")
                if (not np.allclose(mount[:3,3], xyz) or
                        not np.allclose(mount[:3,:3], Rotation.from_euler("xyz",rpy).as_matrix())):
                    raise ValueError("指节安装不匹配 " + link)
                frame = hole_ee @ model.get_transform(link, "right_arm_ee_link")
                axis = frame[:3,:3] @ np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                mimic = joint.find("mimic")
                factor = 1.
                if mimic is None:
                    self.controls.append(key)
                    limits.append(np.inf)
                    index = len(limits)-1
                else:
                    index = self.controls.index(mimic.get("joint"))
                    factor = float(mimic.get("multiplier"))
                limits[index] = min(limits[index], float(joint.find("limit").get("upper"))/factor)
                chain.append((link, frame[:3,3], axis, index, factor))
            self.chains.append(chain)
        self.maximum = np.floor(np.rad2deg(limits)*10)/10

    def transforms(self, angles, offset):
        if not np.all((0 <= angles) & (angles <= self.maximum)):
            raise ValueError("手指角度超限")
        base = np.eye(4)
        base[:3,3] = offset / 1000
        out = {"hand2_link_base": base}
        for chain in self.chains:
            t = base
            for link, pivot, axis, index, factor in chain:
                rot = Rotation.from_rotvec(axis*np.deg2rad(angles[index]*factor)).as_matrix()
                delta = np.eye(4)
                delta[:3,:3] = rot
                delta[:3,3] = pivot - rot @ pivot
                t = t @ delta
                out[link] = t
        return out

    def check(self, transforms, box, pose, dims):
        for link, t in transforms.items():
            self.objects[link].setTransform(fcl.Transform(t[:3,:3],t[:3,3]))
        def gap(link):
            obj = self.objects[link]
            if fcl.collide(obj, box):
                return -1., None
            result = fcl.DistanceResult()
            d = fcl.distance(obj, box, fcl.DistanceRequest(enable_nearest_points=True), result)
            return d*1000, result.nearest_points[1]
        gaps = [min((gap(link) for link,*_ in chain), key=lambda x:x[0]) for chain in self.chains]
        collisions = []
        if fcl.collide(self.objects["hand2_link_base"], box):
            collisions.append("手掌与盒")
        for i,j in combinations(range(5), 2):
            if any(fcl.collide(self.objects[a], self.objects[b])
                   for a,*_ in self.chains[i] for b,*_ in self.chains[j]):
                collisions.append(DIGITS[i]+"与"+DIGITS[j])
        for i, chain in enumerate(self.chains):
            if any(fcl.collide(self.objects[link],self.objects["hand2_link_base"])
                   for link,*_ in chain[1:]):
                collisions.append(DIGITS[i]+"与掌")
        # Only count distal mesh well inside the cavity, not a fingertip outside the lid.
        link = "hand2_link_3_2"
        v = trimesh.transform_points(self.meshes[link].vertices, np.linalg.inv(pose) @ transforms[link])
        length, width, thickness = dims
        depth = length/2 - v[:,2]
        inside = ((np.abs(v[:,0]) < thickness/2-.006) & (np.abs(v[:,1]) < width/2-.006)
                  & (depth > .006) & (depth < length-.006))
        insertion = float(depth[inside].max()*1000) if inside.any() and gaps[2][0]>=0 else 0.
        return gaps, collisions, insertion

    def save(self, path, label, dims, pose, angles, offset, report):
        hand = self.transforms(angles, offset)["hand2_link_base"] @ self.hole_ee
        ee = np.linalg.inv(hand)
        data = dict(box=label, size_m_LWH=list(dims), angles_deg=angles.tolist(),
                    active_joints_rad=dict(zip(self.controls,np.deg2rad(angles).tolist())),
                    hand_shift_hole_mm=offset.tolist(), T_EE_from_box=(ee@pose).tolist(),
                    T_EE_from_hole=ee.tolist(), static_check=report)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
        tmp.replace(path)


def read_pose(path, options, maximum):
    data = json.loads(path.read_text())
    label = data["box"]
    q = np.asarray(data["angles_deg"],float)
    offset = np.asarray(data["hand_shift_hole_mm"],float)
    if (label not in options or q.shape != (6,) or offset.shape != (3,)
            or not np.all((q>=0)&(q<=maximum)) or not np.all(np.abs(offset)<=30)):
        raise ValueError("保存的手型参数无效")
    return label,q,offset
