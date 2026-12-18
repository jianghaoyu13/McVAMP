"""Deterministic palm workspace sampling for the parked AZ rev3."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from demo.anta_scene import ROOT, BUILD
from demo.anta_scene.core.parking import PARK_XYZ, PARK_YAW_DEG, world_spheres

HERE = Path(__file__).resolve().parent
CONFIG = ROOT / "demo/bimanual_rigid_drag/config.json"
PAIRS = ROOT / "robot_description/psi_r1/urdf/psi_r1_az_rev3.spheres.scene.json"
MODES = ("腰臂协同 · 11 轴", "固定腰部 · 7 轴")
ARMS = ("left", "right")
WAIST = ("ankle_pitch_joint", "knee_pitch_joint", "torso_pitch_joint", "torso_yaw_joint")


def active_names(side, mode):
    arm = tuple(f"{ARMS[side]}_arm_joint{i}" for i in range(1, 8))
    return WAIST + arm if mode == MODES[0] else arm


def single_arm_samples(model, ready, side, mode, power):
    """Only populate active joints. Full FK still includes the parked arm and head."""
    names = active_names(side, mode)
    active = np.array([model.actuated_joint_names.index(n) for n in names])
    limits = [model.joint_map[n].limit for n in names]
    unit = qmc.Sobol(len(active), seed=42).random_base2(power)
    q = np.tile(np.asarray(ready, dtype=float), (len(unit), 1))
    q[:, active] = qmc.scale(unit, [j.lower for j in limits], [j.upper for j in limits])
    return active, q


def load_samples(path, layout):
    with np.load(path) as data:
        valid = (data["flags"] & (1 << LAYOUTS.index(layout))) != 0
        return data["tcp"][valid], data["angles"][valid], data["active"], data["ready"]


def restore_sample(samples, row):
    _, angles, active, ready = samples
    q = ready.copy()
    q[active] = angles[row]
    return q


LAYOUTS = ("黄筐", "灰筐")
POWER = 20


def palm_tools():
    data = json.loads(CONFIG.read_text())["palm_tcps"]
    for side in ("left", "right"):
        entry = data[side]
        offset = np.eye(4)
        offset[:3, 3] = entry["xyz_m"]
        offset[:3, :3] = Rotation.from_euler("xyz", entry["rpy_deg"], degrees=True).as_matrix()
        yield entry["parent_frame"], offset


def robot_arrays(model):
    # Fold all fixed joints into the nearest actuated ancestor at zero angles.
    model.update_cfg(np.zeros(20))
    children = {j.child: j for j in model.robot.joints}
    frames = [model.base_link] + [j.child for j in model.actuated_joints]

    def ancestor(frame):
        while frame not in frames:
            joint = children[frame]
            if joint.type != "fixed":
                raise ValueError(joint.name)
            frame = joint.parent
        return frames.index(frame)

    base = np.eye(4)
    base[:3, 3] = PARK_XYZ
    base[:3, :3] = Rotation.from_euler("z", PARK_YAW_DEG, degrees=True).as_matrix()
    joints = [[0, 0, 0, 0, *base.ravel()]]
    for joint in model.actuated_joints:
        parent = ancestor(joint.parent)
        if parent >= len(joints) or joint.type != "revolute":
            raise ValueError(joint.name)
        pose = model.get_transform(joint.child, frames[parent])
        joints.append([parent, *joint.axis, *pose.ravel()])

    spheres, links, palms = [], [], []
    for link in model.robot.links:
        for ball in link.collisions:
            i = ancestor(link.name)
            xyz = (model.get_transform(link.name, frames[i]) @ ball.origin)[:3, 3]
            spheres.append([i, *xyz, ball.geometry.sphere.radius])
            links.append(link.name)
    for frame, offset in palm_tools():
        i = ancestor(frame)
        palms.append([i, *(model.get_transform(frame, frames[i]) @ offset)[:3, 3]])

    allowed = {frozenset((p["first"]["name"], p["second"]["name"]))
               for p in json.loads(PAIRS.read_text())["allowed_collisions"]}
    pairs = [(i, j) for i, a in enumerate(links) for j, b in enumerate(links[:i])
             if a != b and frozenset((a, b)) not in allowed]
    return (np.array(joints, float), np.array(spheres, float), np.array(palms, float),
            np.array(pairs, np.int32))


def native():
    src = HERE / "sample.cc"
    binary = BUILD / ("sample-" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so")
    if not binary.exists():
        includes = [Path(os.getenv("EIGEN3_INCLUDE_DIR", "/opt/homebrew/include/eigen3")),
                    Path("/usr/include/eigen3"), Path("/usr/local/include/eigen3")]
        eigen = next((p for p in includes if (p / "Eigen/Core").exists()), None)
        if not eigen:
            raise RuntimeError("请安装 Eigen3 或设置 EIGEN3_INCLUDE_DIR")
        tmp = binary.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", "-shared", "-pthread",
                        "-I", str(eigen), str(src), "-o", str(tmp)], check=True)
        tmp.replace(binary)
    lib = ct.CDLL(str(binary))
    fn = lib.sample
    fn.library = lib
    array = np.ctypeslib.ndpointer
    d = array(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_int, d, d, d, ct.c_int, d, array(np.int32, flags="C_CONTIGUOUS"),
                   ct.c_int, d, ct.c_int, d, ct.c_int, d, array(np.uint8, flags="C_CONTIGUOUS")]
    fn.restype = None
    return fn


def evaluate(q, arrays, meshes):
    joints, balls, palms, pairs = arrays
    a, b = meshes
    if (q.shape != (len(q), 20) or joints.shape != (21, 20) or balls.shape[1:] != (5,)
            or palms.shape != (2, 4) or any(t.shape[1:] != (3, 3) for t in meshes)):
        raise ValueError("AZ rev3 模型维度不匹配")
    tcp = np.empty((len(q), 2, 3))
    flags = np.empty(len(q), np.uint8)
    native()(len(q), q, joints, balls, len(balls), palms, pairs, len(pairs),
             a, len(a), b, len(b), tcp, flags)
    return tcp, flags


def workspace(model, ready, surfaces, power=POWER, modes=MODES):
    BUILD.mkdir(parents=True, exist_ok=True)
    arrays = robot_arrays(model)
    limits = np.array([(j.limit.lower, j.limit.upper) for j in model.actuated_joints])
    meshes = [np.concatenate(surfaces[key].triangles) for key in LAYOUTS]
    centers, radii, names = world_spheres(model, PARK_XYZ, arrays[0][0, 4:].reshape(4, 4)[:3, :3])
    mask = arrays[1][:, 0] == 0
    for site in surfaces.values():
        if site.nearest(centers[mask], radii[mask], np.array(names)[mask])[0] <= 0:
            raise ValueError("底盘与场景碰撞，请先调整停车位")

    digest = hashlib.sha256(Path(__file__).read_bytes() + (HERE / "sample.cc").read_bytes())
    for data in (*arrays, limits, np.array(ready), *meshes):
        digest.update(data)
    folder = BUILD / f"{digest.hexdigest()[:16]}-{power}"
    folder.mkdir(exist_ok=True)
    paths = {}
    for mode in modes:
        for side, arm in enumerate(ARMS):
            path = folder / f"{arm}-{len(active_names(side, mode))}.npz"
            paths[mode, side] = path
            if path.exists():
                continue
            active, q = single_arm_samples(model, ready, side, mode, power)
            tcp, flags = evaluate(q, arrays, meshes)
            print(arm, mode, len(q), [int(np.count_nonzero(flags & bit)) for bit in (1, 2)])
            keep = flags != 0
            tmp = path.with_suffix(f".{os.getpid()}.npz")
            np.savez(tmp, tcp=tcp[keep, side], flags=flags[keep], active=active,
                     angles=q[keep][:, active], ready=np.asarray(ready, dtype=float))
            tmp.replace(path)
            del tcp, q
    return paths
