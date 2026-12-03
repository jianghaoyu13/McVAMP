"""Explain collision policy using full topology and the exact experiment locks.

No geometry or source SRDF is edited. A locked assembly is expanded only along
one existing SRDF-approved path; unrelated locked branches are never merged.
"""

from collections import deque
import hashlib
import json
import xml.etree.ElementTree as ET

STATUS_LABELS = {
    "excluded_fixed_assembly": "URDF 固定组件内接触：按既有规则排除",
    "excluded_srdf": "原 SRDF 已明确排除",
    "excluded_locked_assembly": "沿原 SRDF 装配路径和本次锁定关节派生排除",
    "pending_locked_contact": "锁定部件之间的参考接触：装配关系待确认，仍保留检测",
    "pending_joint_contact": "活动关节连接区域：装配关系待确认，仍保留检测",
    "pending_nonadjacent_contact": "跨多个活动关节的部件：仍保留检测与几何校准",
}


class CollisionRules:
    def __init__(self, urdf, srdf, active=None, reference=None):
        self.root = ET.parse(urdf).getroot()
        self.links = {l.get("name") for l in self.root.findall("link")}
        self.joints = {j.get("name"): j for j in self.root.findall("joint")}
        self.independent = {n for n, j in self.joints.items() if j.get("type") != "fixed" and j.find("mimic") is None}
        self.active = set(self.independent if active is None else active)
        if self.active - self.independent:
            raise ValueError("活动关节包含未知、固定或从动关节")
        self.reference = reference or {}
        self.locked = self.independent - self.active
        if active is not None and self.locked - self.reference.keys():
            raise ValueError("缺少锁定关节的完整参考值")
        self.ignored = {tuple(sorted((p.get("link1"), p.get("link2")))) for p in
                        ET.parse(srdf).getroot().findall("disable_collisions")}
        self.graph = {n: [] for n in self.links}
        parents = {n: n for n in self.links}
        def component(n):
            while parents[n] != n:
                n = parents[n]
            return n
        for name, joint in self.joints.items():
            a, b = joint.find("parent").get("link"), joint.find("child").get("link")
            self.graph[a].append((b, name))
            self.graph[b].append((a, name))
            if joint.get("type") == "fixed":
                parents[component(b)] = component(a)
        self.fixed_component = {n: component(n) for n in self.links}
        self.fixed_members = {}
        for n, c in self.fixed_component.items():
            self.fixed_members.setdefault(c, set()).add(n)
        self.inherited = {}
        if active is not None:
            for pair in sorted(self.ignored):
                nodes, joints = self.path(*pair)
                if any(self.is_active(n) for n in joints):
                    continue
                # Only nodes covered by this specific approved path, together
                # with their truly fixed geometry, inherit the assembly rule.
                covered = sorted(set().union(*(self.fixed_members[self.fixed_component[n]] for n in nodes)))
                for i, a in enumerate(covered):
                    for b in covered[:i]:
                        self.inherited.setdefault(tuple(sorted((a, b))), {
                            "source_srdf_pair": list(pair),
                            "locked_joints_on_approved_path": [n for n in joints if self.joints[n].get("type") != "fixed"]})
        self.context_hash = hashlib.sha256(json.dumps({"active": sorted(self.active),
            "locked": {n: self.reference.get(n) for n in sorted(self.locked)}}, sort_keys=True).encode()).hexdigest()

    def is_active(self, name):
        j = self.joints[name]
        mimic = j.find("mimic")
        return name in self.active or (mimic is not None and mimic.get("joint") in self.active)

    def path(self, a, b):
        if a not in self.links or b not in self.links or a == b:
            raise ValueError("碰撞对必须是两个不同的已知 link")
        queue, seen = deque([(a, [a], [])]), {a}
        while queue:
            node, nodes, joints = queue.popleft()
            if node == b:
                return nodes, joints
            for other, name in self.graph[node]:
                if other not in seen:
                    seen.add(other)
                    queue.append((other, nodes + [other], joints + [name]))
        raise ValueError("link 不在同一运动学树")

    def describe(self, a, b):
        pair = tuple(sorted((a, b)))
        _, path = self.path(a, b)
        active = [n for n in path if self.is_active(n)]
        if self.fixed_component[a] == self.fixed_component[b]:
            status, evidence = "excluded_fixed_assembly", {"source": "URDF fixed joints"}
        elif pair in self.ignored:
            status, evidence = "excluded_srdf", {"source_srdf_pair": list(pair)}
        elif pair in self.inherited:
            status, evidence = "excluded_locked_assembly", self.inherited[pair]
        else:
            status = "pending_locked_contact" if not active else "pending_joint_contact" if len(active) == 1 else "pending_nonadjacent_contact"
            evidence = {}
        return {"pair": list(pair), "status": status, "excluded": status.startswith("excluded_"),
                "joint_path": path, "active_joints_on_path": active, "evidence": evidence,
                "physical_contact_verified": False}
