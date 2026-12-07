"""Recorded full-state cases and the dedicated native robot model."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from data import ROOT, URDF_PATH
from replanning.curves import recorded_curve
from replanning.kinematics import FullKinematics
from replanning.limits import ACTIVE_NAMES, CONTROLLER_ORDER, HEAD_VALUES, sha, load_limits
from replanning.mesh import MESH_URDF_PATH, verify_mesh_reference

ARTIFACT = ROOT / "robot_artifacts/psi_r1/trajectory_18dof"
TCP_NAMES = ("left_arm_ee_link", "right_arm_ee_link")


@dataclass
class Case:
    clip: object
    full_names: tuple
    full_start: np.ndarray
    active: tuple
    original: object
    context_hash: str

    @property
    def start(self):
        return np.array([self.full_start[self.full_names.index(n)] for n in ACTIVE_NAMES])

    @property
    def goal(self):
        return self.original.evaluate(self.original.duration)

    def expand(self, points):
        points = np.asarray(points)
        scalar = points.ndim == 1
        q = np.tile(self.full_start, (1 if scalar else len(points), 1))
        q[:, [self.full_names.index(n) for n in ACTIVE_NAMES]] = points
        return q[0] if scalar else q


def make_case(catalog, name, reference=None):
    clip = catalog.trajectories[name]
    if set(clip.names) not in (set(ACTIVE_NAMES[:4]), set(CONTROLLER_ORDER)):
        raise ValueError("当前实验支持腰部 4 轴或腰头双臂 20 轴录制；其他关节范围仍可普通回放")
    initial = catalog.baseline.copy() if reference is None else np.asarray(reference, dtype=float).copy()
    if reference is None and len(clip.names) == 4:
        home = catalog.trajectories.get("shoe_home.yaml")
        if home is None:
            raise ValueError("腰部轨迹需要 shoe_home 末帧或显式提供的完整起始参考")
        for n, v in zip(home.names, home.positions[-1]):
            initial[catalog.spec.names.index(n)] = v
    if initial.shape != catalog.baseline.shape or not np.isfinite(initial).all():
        raise ValueError("完整起始参考的维度或数值无效")
    for n, v in zip(clip.names, clip.positions[0]):
        initial[catalog.spec.names.index(n)] = v
    for n, expected in HEAD_VALUES.items():
        values = clip.positions[:, clip.names.index(n)] if n in clip.names else [initial[catalog.spec.names.index(n)]]
        if not np.allclose(values, expected, atol=1e-10, rtol=0):
            raise ValueError(f"录制头部与专用模型不一致：{n}")
        if n in clip.names and any(abs(point.get(field, [0.] * len(clip.names))[clip.names.index(n)]) > 1e-8
                                  for point in clip.source["points"] for field in ("velocities", "accelerations")):
            raise ValueError(f"固定头部的录制导数非零：{n}")
    if any(abs(initial[i]) > 1e-10 for i, n in enumerate(catalog.spec.names) if n.startswith("joint_hand")):
        raise ValueError("当前规划模型要求手指保持零位")
    for point in (clip.source["points"][0], clip.source["points"][-1]):
        if any(np.max(np.abs(point.get(k, [0]))) > 1e-6 for k in ("velocities", "accelerations")):
            raise ValueError("当前比较要求首末速度、加速度为零")
    if any(any(k not in point for k in ("velocities", "accelerations")) for point in clip.source["points"]):
        raise ValueError("重规划比较需要每个采样点的速度与加速度；此文件仍可用于普通回放")
    baseline = np.array([initial[catalog.spec.names.index(n)] for n in ACTIVE_NAMES])
    curve = recorded_curve(clip, ACTIVE_NAMES, baseline)
    context = {"source": sha_from_source(clip.source), "full_names": catalog.spec.names,
               "full_start": initial.tolist(), "active": [n for n in clip.names if n in ACTIVE_NAMES]}
    digest = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    return Case(clip, catalog.spec.names, initial, tuple(context["active"]), curve, digest)


def sha_from_source(source):
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


class SphereScene:
    def __init__(self, path, srdf):
        self.fk = FullKinematics(path)
        self.local = {}
        for link in self.fk.root.findall("link"):
            spheres = []
            for collision in link.findall("collision"):
                shape = collision.find("geometry/sphere")
                if shape is not None:
                    spheres.append([*map(float, collision.find("origin").get("xyz").split()), float(shape.get("radius"))])
            if spheres:
                self.local[link.get("name")] = np.asarray(spheres)
        ignored = {tuple(sorted((p.get("link1"), p.get("link2"))))
                   for p in ET.parse(srdf).getroot().findall("disable_collisions")}
        ns = list(self.local)
        self.pairs = [(a, b) for i, a in enumerate(ns) for b in ns[:i] if tuple(sorted((a, b))) not in ignored]

    def world(self, values):
        poses = self.fk.poses(values)
        return {name: np.column_stack((s[:, :3] @ poses[name][:3, :3].T + poses[name][:3, 3], s[:, 3]))
                for name, s in self.local.items()}

    def collisions(self, values):
        world, collisions = self.world(values), []
        for a, b in self.pairs:
            x, y = world[a], world[b]
            delta = x[:, None, :3] - y[None, :, :3]
            clearance = np.sqrt(np.sum(delta * delta, axis=2)) - x[:, 3, None] - y[None, :, 3]
            if np.min(clearance) < 0:
                collisions.append({"pair": sorted((a, b)), "overlap_m": float(-np.min(clearance))})
        return collisions


class NativeModel:
    def __init__(self):
        import vamp
        if "psi_r1_trajectory18" not in vamp.robots:
            raise RuntimeError("缺少录制轨迹专用模块；请执行 replanning/prepare.py、manage.py generate/build 并安装新 wheel")
        self.vamp = vamp
        self.module = vamp.psi_r1_trajectory18
        from replanning.objective import path_length
        probe = np.zeros((2, 18), dtype=np.float32)
        probe[1, [0, 4]] = [.1, .2]
        native_path = self.module.Path()
        for q in probe:
            native_path.append(q)
        if not np.isclose(native_path.cost(), path_length(probe), rtol=1e-6):
            raise RuntimeError("原生路径代价不是当前腰部 2 倍加权距离；请重新生成、编译并安装轨迹模块")
        self.recipe = json.loads((ARTIFACT / "recipe.json").read_text())
        baseline = json.loads((ARTIFACT / "geometry_baseline.json").read_text())
        if baseline["limits_sha256"] != load_limits().source_hash:
            raise RuntimeError("限值已改变，请重新 prepare、generate 和 build 专用模块")
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from robot_description.psi_r1.refine_waist_spheres import verify, REPORT, METHOD
        refinement = verify()
        source = ROOT / baseline["source_urdf"]
        if (baseline["method"] != METHOD or sha(source) != baseline["source_urdf_sha256"] or
                baseline["refinement_report_sha256"] != sha(REPORT)):
            raise RuntimeError("局部球模型基线已改变，请重新准备并编译模型")
        metadata = json.loads((ARTIFACT / "metadata.json").read_text())
        if (sha(ARTIFACT / "recipe.json") != metadata["recipe_sha256"] or
                sha(ARTIFACT / metadata["header"]["path"]) != metadata["header"]["sha256"]):
            raise RuntimeError("规划模型 recipe/header 与元数据不一致，请重新生成")
        self.urdf = ARTIFACT / "Psi_R1.trajectory18.spherized.urdf"
        self.srdf = (ARTIFACT / self.recipe["srdf"]).resolve()
        for item in metadata["inputs"]:
            if sha(ROOT / item["path"]) != item["sha256"]:
                raise RuntimeError("规划模型输入已改变，请重新生成并编译专用模块")
        if tuple(self.module.joint_names()) != ACTIVE_NAMES or self.module.n_spheres() != metadata["sphere_count"]:
            raise RuntimeError("已安装的规划模块与专用模型元数据不一致")
        self.spheres = SphereScene(self.urdf, self.srdf)
        expected_spheres = SphereScene(source, self.srdf).local
        if (set(expected_spheres) != set(self.spheres.local) or metadata["sphere_count"] != refinement["sphere_count"] or
                sha(self.urdf) != baseline["output_sha256"] or
                any(not np.array_equal(s, self.spheres.local[n]) for n, s in expected_spheres.items())):
            raise RuntimeError("18 自由度模型与已验证的局部球调整不一致，请重新生成并编译")
        self.fk = FullKinematics(URDF_PATH)
        self.defaults = dict(self.recipe["default_configuration"])
        self.environment = vamp.Environment()
        bounds = load_limits().select(ACTIVE_NAMES)
        self.limits_hash = bounds.source_hash
        if not (np.allclose(self.module.lower_bounds(), bounds.lower, atol=5e-7, rtol=0) and
                np.allclose(self.module.upper_bounds(), bounds.upper, atol=5e-7, rtol=0)):
            raise RuntimeError("已安装模块的位置限值与当前配置不一致，请重新编译并安装")
        # Dimensions alone do not detect a stale wheel or wrong fixed-head pose.
        for scale in (0.0, .05):
            q = np.full(18, scale)
            expected = np.concatenate(list(self.spheres.world({**self.defaults, **dict(zip(ACTIVE_NAMES, q))}).values()))
            actual = np.array([[s.x, s.y, s.z, s.r] for s in self.module.fk(q.astype(np.float32))])
            error, indices = cKDTree(expected).query(actual)
            if len(set(indices)) != len(expected) or np.max(error) > 5e-6:
                raise RuntimeError("已安装模块的球运动学与专用 URDF 不一致，请重新编译并安装")
            labels = [name for name, spheres in self.spheres.local.items() for _ in spheres]
            self.sphere_labels = [labels[i] for i in indices]
        mesh_reference = verify_mesh_reference()
        collision_meshes = sorted({str((MESH_URDF_PATH.parent / m.get("filename")).resolve())
                                  for m in ET.parse(MESH_URDF_PATH).getroot().findall(".//collision/geometry/mesh")})
        self.provenance = {"planning_urdf": sha(self.urdf), "full_urdf": sha(URDF_PATH), "srdf": sha(self.srdf),
                           "mesh_reference_urdf": sha(MESH_URDF_PATH), "mesh_reference_basis": "visual_obj",
                           "mesh_reference_generator": mesh_reference['generator_sha256'],
                           "sphere_source_urdf": sha(source), "original_sphere_urdf": baseline["original_urdf_sha256"],
                           "sphere_refinement": sha(REPORT), "geometry_baseline": sha(ARTIFACT / "geometry_baseline.json"),
                           "header": metadata["header"]["sha256"], "recipe": sha(ARTIFACT / "recipe.json"),
                           "mesh_checker": sha(Path(__file__).with_name("mesh_worker.py")),
                           "collision_rules": sha(Path(__file__).with_name("collision_rules.py")),
                           "full_fk": sha(Path(__file__).with_name("kinematics.py")),
                           "collision_meshes": {str(Path(p).relative_to(ROOT)): sha(p) for p in collision_meshes}}
        self.hash = hashlib.sha256(json.dumps(self.provenance, sort_keys=True).encode()).hexdigest()

    def poses(self, q):
        poses = self.fk.poses({**self.defaults, **dict(zip(ACTIVE_NAMES, q))})
        return [poses[n] for n in TCP_NAMES]

    def sphere_pairs(self, q):
        _, pairs = self.module.debug(np.asarray(q, dtype=np.float32), self.environment)
        return sorted({tuple(sorted((self.sphere_labels[a], self.sphere_labels[b]))) for a, b in pairs})

    def errors(self, q, targets):
        return [(float(np.linalg.norm(p[:3, 3] - t[:3, 3])),
                 float(Rotation.from_matrix(t[:3, :3] @ p[:3, :3].T).magnitude()))
                for p, t in zip(self.poses(q), targets)]
