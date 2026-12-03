"""JSONL collision worker, run with build/cricket-env/bin/python (Coal 3).

No main-process native libraries are imported into this environment. All requests
are local stdin/stdout; there is no network service or remote mesh processing.
"""

import json
from collections import OrderedDict
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import coal
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replanning.kinematics import FullKinematics, transform
from replanning.collision_rules import CollisionRules


class MeshScene:
    def __init__(self, urdf_path, srdf_path):
        self.urdf_path, self.srdf_path = urdf_path, srdf_path
        self.fk = FullKinematics(urdf_path)
        self.loader = coal.MeshLoader()
        self.geometries = []
        self.solid_boxes = 0
        self.triangle_meshes = 0
        self.surface_shapes = set()
        self.triangle_count = 0
        self.ignored = {tuple(sorted((p.get("link1"), p.get("link2"))))
                        for p in ET.parse(srdf_path).getroot().findall("disable_collisions")}
        # Fixed assemblies are a single rigid body; exclude their internal
        # intersections without changing any moving-link SRDF collision pair.
        parent = {l.get("name"): l.get("name") for l in self.fk.root.findall("link")}
        def component(n):
            while parent[n] != n:
                n = parent[n]
            return n
        for j in self.fk.root.findall("joint"):
            if j.get("type") == "fixed":
                parent[component(j.find("child").get("link"))] = component(j.find("parent").get("link"))
        for link in self.fk.root.findall("link"):
            for collision in link.findall("collision"):
                geometry = collision.find("geometry")
                local = transform(collision.find("origin"))
                mesh, box, sphere, cylinder = (geometry.find(k) for k in ("mesh", "box", "sphere", "cylinder"))
                if mesh is not None:
                    path = (Path(urdf_path).parent / mesh.get("filename")).resolve()
                    scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
                    shape = self.loader.load(str(path), scale)
                    # Load the original triangles exactly. AABBs below are
                    # broad-phase culling only, never collision replacements.
                    self.triangle_meshes += 1
                    self.triangle_count += shape.num_tris
                    self.surface_shapes.add(id(shape))
                elif box is not None:
                    shape = coal.Box(*map(float, box.get("size").split()))
                elif sphere is not None:
                    shape = coal.Sphere(float(sphere.get("radius")))
                elif cylinder is not None:
                    shape = coal.Cylinder(float(cylinder.get("radius")), float(cylinder.get("length")))
                else:
                    raise ValueError(f"不支持的 collision geometry：{link.get('name')}")
                shape.computeLocalAABB()
                aabb = shape.aabb_local
                bounds = np.array([aabb.min_, aabb.max_])
                corners = np.array(np.meshgrid(*zip(*bounds), indexing="ij")).reshape(3, -1).T
                self.geometries.append((link.get("name"), shape, local, corners))
        self.pairs = [(i, j) for i, a in enumerate(self.geometries) for j, b in enumerate(self.geometries[:i])
                      if a[0] != b[0] and component(a[0]) != component(b[0])
                      and tuple(sorted((a[0], b[0]))) not in self.ignored]
        self.pair_array = np.asarray(self.pairs, dtype=int).reshape(-1, 2)
        self.base_pairs = list(self.pairs)
        self.rules = CollisionRules(urdf_path, srdf_path)
        self.locked_values = {}
        self.path_drivers = {}
        self.relative_paths = {}
        self.joint_rows = {row[0]: row for row in self.fk.joints}
        self.identity = coal.Transform3s(np.eye(3), np.zeros(3))
        for i, j in self.base_pairs:
            drivers = set()
            for name in self.rules.path(self.geometries[i][0], self.geometries[j][0])[1]:
                joint = self.rules.joints[name]
                if joint.get('type') == 'fixed':
                    continue
                while joint.find('mimic') is not None:
                    name = joint.find('mimic').get('joint')
                    joint = self.rules.joints[name]
                drivers.add(name)
            self.path_drivers[i, j] = tuple(sorted(drivers))
        self.query_cache = OrderedDict()
        self.cache_hits, self.cache_misses = 0, 0

    def relative_transform(self, a, b, values):
        key = (a[0], b[0])
        if key not in self.relative_paths:
            self.relative_paths[key] = self.rules.path(*key)
        nodes, names = self.relative_paths[key]
        relative = np.eye(4)
        for node, name in zip(nodes, names):
            _, parent, _, kind, origin, skew, skew2, mimic = self.joint_rows[name]
            angle = values.get(name, 0.)
            if mimic:
                angle = values.get(mimic[0], 0.) * mimic[1] + mimic[2]
            local = origin
            if kind in ('revolute', 'continuous') and angle != 0:
                local = origin.copy()
                local[:3, :3] = origin[:3, :3] @ (np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew2)
            relative = relative @ (local if parent == node else np.linalg.inv(local))
        return np.linalg.inv(a[2]) @ relative @ b[2]

    def configure(self, names, active, reference):
        if len(names) != len(reference) or len(set(names)) != len(names) or set(names) != self.rules.independent:
            raise ValueError("mesh 上下文必须包含全部独立关节")
        if not np.isfinite(reference).all():
            raise ValueError("mesh 上下文含非有限值")
        self.rules = CollisionRules(self.urdf_path, self.srdf_path, active, dict(zip(names, reference)))
        self.locked_values = {n: self.rules.reference[n] for n in self.rules.locked}
        self.pairs = [(i, j) for i, j in self.base_pairs if not self.rules.describe(self.geometries[i][0], self.geometries[j][0])["excluded"]]
        self.pair_array = np.asarray(self.pairs, dtype=int).reshape(-1, 2)
        exclusions = {tuple(sorted((self.geometries[i][0], self.geometries[j][0])))
                      for i, j in self.base_pairs if (i, j) not in self.pairs}
        return {"context_hash": self.rules.context_hash, "active_joints": sorted(self.rules.active),
                "locked_values": self.locked_values, "checked_pairs": len(self.pairs),
                "derived_exclusions": [self.rules.describe(*p) for p in sorted(exclusions)]}

    def validate_state(self, names, q):
        if len(names) != len(q) or not np.isfinite(q).all():
            raise ValueError("mesh 状态维度或数值无效")
        values = dict(zip(names, q))
        if any(n not in values or abs(values[n] - v) > 1e-7 for n, v in self.locked_values.items()):
            raise ValueError("mesh 检查状态改变了锁定关节；需重新建立活动关节上下文")
        return values

    def check(self, names, configurations, use_cache=True):
        output = []
        for q in configurations:
            values = self.validate_state(names, q)
            poses = self.fk.poses(values)
            lows, highs = [], []
            for name, _, origin, corners in self.geometries:
                t = poses[name] @ origin
                vertices = corners @ t[:3, :3].T + t[:3, 3]
                lows.append(vertices.min(axis=0))
                highs.append(vertices.max(axis=0))
            lows, highs = np.asarray(lows), np.asarray(highs)
            collisions = []
            a, b = self.pair_array.T
            overlap = np.all(lows[a] <= highs[b] + 1e-10, axis=1) & np.all(lows[b] <= highs[a] + 1e-10, axis=1)
            for i, j in self.pair_array[overlap]:
                a, b = self.geometries[i], self.geometries[j]
                # Relative geometry depends only on joints along this pair's
                # connecting path, including mimic drivers. Exact values are
                # used: no angle rounding, collision tolerance or sampling is
                # introduced. Parent/global rigid motion leaves this invariant.
                key = (int(i), int(j), tuple(values.get(n, 0.) for n in self.path_drivers[i, j]))
                if use_cache and key in self.query_cache:
                    hit = self.query_cache[key]
                    self.query_cache.move_to_end(key)
                    self.cache_hits += 1
                else:
                    result = coal.CollisionResult()
                    relative = self.relative_transform(a, b, values)
                    tb = coal.Transform3s(relative[:3, :3], relative[:3, 3])
                    hit = bool(coal.collide(a[1], self.identity, b[1], tb, coal.CollisionRequest(), result))
                    self.cache_misses += 1
                    if use_cache:
                        self.query_cache[key] = hit
                        if len(self.query_cache) > 16384:
                            self.query_cache.popitem(last=False)
                if hit:
                    collisions.append(sorted((a[0], b[0])))
            output.append(collisions)
        return output

    def inspect(self, names, q, pair):
        values = self.validate_state(names, q)
        poses = self.fk.poses(values)
        policy = self.rules.describe(*pair)
        closest = None
        for a in (g for g in self.geometries if g[0] == pair[0]):
            for b in (g for g in self.geometries if g[0] == pair[1]):
                world_a = poses[a[0]] @ a[2]
                relative = self.relative_transform(a, b, values)
                ta, tb = self.identity, coal.Transform3s(relative[:3, :3], relative[:3, 3])
                request = coal.CollisionRequest()
                request.enable_contact, request.num_max_contacts = True, 1
                collision = coal.CollisionResult()
                hit = bool(coal.collide(a[1], ta, b[1], tb, request, collision))
                surface = id(a[1]) in self.surface_shapes or id(b[1]) in self.surface_shapes
                if hit and surface:
                    # Surface intersection is known, but BVH penetration depth
                    # is not a solid-body signed distance certificate.
                    contact = collision.getContact(0)
                    distance, points = 0., [contact.pos.tolist()] * 2
                else:
                    distance_request = coal.DistanceRequest()
                    distance_request.enable_signed_distance = not surface
                    distance_result = coal.DistanceResult()
                    distance = float(coal.distance(a[1], ta, b[1], tb, distance_request, distance_result))
                    points = [distance_result.getNearestPoint1().tolist(), distance_result.getNearestPoint2().tolist()]
                points = (np.asarray(points) @ world_a[:3, :3].T + world_a[:3, 3]).tolist()
                item = {"raw_overlap": hit, "signed_distance_m": distance, "nearest_points": points,
                        "distance_kind": 'triangle_surface' if surface else 'solid_signed'}
                if hit:
                    contact = collision.getContact(0)
                    item.update(contact_position=(world_a[:3, :3] @ contact.pos + world_a[:3, 3]).tolist(),
                                contact_normal=(world_a[:3, :3] @ contact.normal).tolist())
                if closest is None or distance < closest["signed_distance_m"]:
                    closest = item
        return {"policy": policy, "geometry": closest,
                "blocks_mesh_gate": bool(closest and closest["raw_overlap"] and not policy["excluded"]),
                "state_mesh_pairs": self.check(names, [q])[0],
                "calibration_status": "reference_geometry_not_physically_verified"}


def main():
    scene = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request["action"] == "init":
                scene = MeshScene(request["urdf"], request["srdf"])
                result = {"version": coal.__version__, "collision_geometries": len(scene.geometries), "checked_pairs": len(scene.pairs),
                          "solid_box_meshes": scene.solid_boxes, "triangle_meshes": scene.triangle_meshes,
                          "triangle_count": scene.triangle_count, "mesh_algorithm": "original_triangle_bvh",
                          "context_aware": True, "policy": "existing_srdf_paths_with_verified_runtime_locks"}
            elif request["action"] == "check":
                if scene is None:
                    raise ValueError("Mesh scene not initialized")
                result = scene.check(request["names"], request["configurations"], request.get('use_cache', True))
            elif request['action'] == 'stats':
                result = {'cache_hits': scene.cache_hits, 'cache_misses': scene.cache_misses, 'cache_entries': len(scene.query_cache)}
            elif request["action"] == "configure":
                result = scene.configure(request["names"], request["active"], request["reference"])
            elif request["action"] == "inspect":
                result = scene.inspect(request["names"], request["configuration"], request["pair"])
            else:
                raise ValueError("Unknown action")
            print(json.dumps({"result": result}), flush=True)
        except Exception as error:
            print(json.dumps({"error": f"{type(error).__name__}: {error}"}), flush=True)


if __name__ == "__main__":
    main()
