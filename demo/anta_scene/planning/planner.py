"""Single-palm simulation planning with the same geometry as the workspace sampler."""
import ctypes as ct
from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
import yourdfpy

from demo.anta_scene.core.dimensions import Dimensions
from demo.anta_scene.core.parking import PARK_XYZ, world_spheres
from demo.anta_scene.planning.reach import BUILD, active_names, native, palm_tools, robot_arrays


@dataclass
class Result:
    message: str
    path: np.ndarray | None = None
    points: np.ndarray | None = None
    reference: np.ndarray | None = None
    failed: np.ndarray | None = None


class Checker:
    """Hold one native BVH for the duration of a solve."""
    def __init__(self, arrays, site):
        self.arrays = arrays
        BUILD.mkdir(exist_ok=True, parents=True)
        sample = native()
        lib = sample.library
        d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        lib.build_site.argtypes = [d, ct.c_int]
        lib.build_site.restype = ct.c_void_p
        lib.free_site.argtypes = [ct.c_void_p]
        lib.free_site.restype = None
        lib.check_path.argtypes = sample.argtypes[:8] + [ct.c_void_p] + sample.argtypes[-2:]
        lib.check_path.restype = None
        self.lib = lib
        mesh = np.concatenate(site.triangles)
        self.ptr = lib.build_site(mesh, len(mesh))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.free_site(self.ptr)
        self.ptr = None

    def __call__(self, q):
        q = np.ascontiguousarray(q, dtype=np.float64)
        if not self.ptr or q.shape != (len(q), 20) or not np.isfinite(q).all():
            raise ValueError("无效的规划状态")
        joints, balls, palms, pairs = self.arrays
        points = np.empty((len(q), 2, 3))
        valid = np.empty(len(q), np.uint8)
        self.lib.check_path(len(q), q, joints, balls, len(balls), palms, pairs,
                            len(pairs), self.ptr, points, valid)
        return valid.astype(bool), points


def swing(current, desired):
    """Shortest rotation between unit vectors, with no twist around the palm normal."""
    current = np.atleast_2d(current)
    axis = np.cross(current, desired)
    sine = np.linalg.norm(axis, axis=1)
    cosine = np.sum(current * desired, axis=1)
    # Opposite vectors need a deterministic perpendicular axis for the half turn.
    parallel = sine < 1e-10
    if parallel.any():
        v = current[parallel]
        axis[parallel] = np.cross(v, np.eye(3)[np.argmin(np.abs(v), axis=1)])
    angle = np.arctan2(sine, cosine)
    return axis * (angle / np.linalg.norm(axis, axis=1))[:, None]


def ik(joints, tool, indices, seeds, target, bounds, orient, iterations=120, tolerance=.001,
       normal=None):
    """Parallel damped least squares. Each row is one independent IK attempt."""
    q = seeds.copy()
    origins = joints[:, 4:].reshape(-1, 4, 4)
    path = np.r_[1:5, indices[-7:] + 1]
    axes = joints[path, 1:4]
    free = len(indices)
    weight = .26
    angular = orient or normal is not None
    eye = np.eye(6 if angular else 3)
    for it in range(iterations+1):
        rotations = Rotation.from_rotvec((q[:, path, None] * axes).reshape(-1, 3))
        rotations = rotations.as_matrix().reshape(len(q), -1, 3, 3)
        R, pos = origins[0, :3, :3], origins[0, :3, 3]
        pivots, directions = [], []
        for j, index in enumerate(path):
            pose = origins[index]
            pos = pos + R @ pose[:3, 3]
            R = R @ pose[:3, :3]
            pivots.append(np.broadcast_to(pos, (len(q), 3)))
            directions.append(np.broadcast_to(R @ axes[j], (len(q), 3)))
            R = R @ rotations[:, j]
        p = pos + R @ tool[:3, 3]
        dp = target[:3, 3] - p
        if normal is not None:
            palm = R @ tool[:3, 2]
            dr = swing(palm, normal)
        elif orient:
            dr = Rotation.from_matrix(target[:3, :3] @ (R @ tool[:3, :3]).transpose(0,2,1)).as_rotvec()
        else:
            dr = np.zeros_like(dp)
        dist, angle = np.linalg.norm(dp, axis=1), np.linalg.norm(dr, axis=1)
        ok = (dist <= tolerance) & ((angle <= np.deg2rad(.5)) | (not angular))
        if it == iterations or ok.all():
            return q[:, 1:], ok, dist, angle
        w = np.stack(directions[-free:], axis=1)
        jac = np.cross(w, p[:, None] - np.stack(pivots[-free:], axis=1))
        error = dp
        if angular:
            if normal is not None:
                # Remove the unobservable spin component, leaving two angular constraints.
                axis = palm[:, None, :]
                w = w - axis * np.sum(w * axis, axis=2, keepdims=True)
            jac = np.concatenate((jac, weight*w), axis=2)
            error = np.column_stack((dp, weight*dr))
        step = jac @ np.linalg.solve(jac.transpose(0,2,1) @ jac + .001*eye, error[...,None])
        delta = step[...,0]
        delta /= np.maximum(1, np.abs(delta).max(axis=1, keepdims=True)/.28)
        delta[ok] = 0
        q[:, indices+1] = np.clip(q[:, indices+1]+delta, *bounds)


def edge(a, b, resolution=.008):
    n = max(1, int(np.ceil(np.abs(b-a).max()/resolution)))
    return np.linspace(a, b, n+1)


def connect(start, goals, valid, sample, deadline):
    """Bidirectional RRT-Connect with multiple goal roots."""
    def extend(tree, target, repeat):
        nodes, parents = tree
        index = np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1))
        while monotonic() < deadline:
            a = nodes[index]
            distance = np.linalg.norm(target-a)
            b = target if distance <= .32 else a + (target-a)*(.32/distance)
            if not valid(edge(a, b)):
                return None
            nodes.append(b)
            parents.append(index)
            index = len(nodes)-1
            if distance <= .32 or not repeat:
                return index
        return None

    def trace(tree, index):
        path = []
        while index >= 0:
            path.append(tree[0][index])
            index = tree[1][index]
        return path

    trees = [([start], [-1]), (list(goals), [-1]*len(goals))]
    for i in range(2500):
        if monotonic() >= deadline:
            break
        a, b = trees[i%2], trees[1-i%2]
        j = extend(a, sample(), False)
        if j is not None:
            k = extend(b, a[0][j], True)
            if k is not None:
                path = trace(a,j)[::-1] + trace(b,k)[1:]
                return path if i%2 == 0 else path[::-1]
    return None


def parabola(start, end, lift_mm):
    """Lift relative to the chord. Ensure both an ascent and a final descent."""
    lift = max(lift_mm / 1000, abs(end[2] - start[2]) / 4 + .04)
    count = max(40, int(np.ceil((np.linalg.norm(end-start) + 4*lift) / .018)))
    t = np.linspace(0, 1, count+1)
    points = np.linspace(start, end, count+1)
    points[:, 2] += 4 * lift * t * (1-t)
    return points, round(lift*1000, 1)


def track_arc(check, side, start, goals, tool, active, bounds, target, lift_mm, retry, normal, initial_normal):
    """Track several continuous IK branches, checking every interpolated edge."""
    origin = check(start[None])[1][0, side]
    end = target[:3, 3]
    heights = [lift_mm]
    if retry:
        heights += [lift_mm*.75, lift_mm+50, lift_mm*.5, lift_mm+100, 40]
    tried = set()
    best = None
    # One pure continuation branch plus gradual biases toward distinct final IKs.
    anchors = [start]
    for goal in goals:
        if min(np.linalg.norm(goal-a) for a in anchors) > .45:
            anchors.append(goal)
        if len(anchors) == 13:
            break
    anchors = np.asarray(anchors)
    if normal is not None:
        turn = swing(initial_normal, normal)[0]
    for h in heights:
        ref, actual = parabola(origin, end, h)
        if actual in tried:
            continue
        tried.add(actual)
        branches = np.arange(len(anchors))
        history = np.empty((len(ref), len(anchors), len(start)))
        history[0] = start
        pose = target.copy()
        for i, xyz in enumerate(ref[1:], 1):
            prev = history[i-1, branches]
            seeds = prev.copy()
            bias = (anchors[branches]-prev) / (len(ref)-i)
            bias[branches == 0] = 0
            seeds += np.clip(bias, -.045, .045)
            pose[:3, 3] = xyz
            desired = None
            if normal is not None:
                # Try early, even and late wrist rotation on different IK branches.
                t = i / (len(ref)-1)
                phase = t + ((branches+1) % 3 - 1) * .8*t*(1-t)
                desired = Rotation.from_rotvec(phase[:, None]*turn).apply(initial_normal)
            q, ok, _, _ = ik(check.arrays[0], tool, active, np.pad(seeds, ((0,0),(1,0))),
                             pose, bounds, False, iterations=10, tolerance=.00025, normal=desired)
            reason = "逆解未收敛"
            if ok.any():
                ok &= np.abs(q-prev).max(axis=1) < .14
                reason = "关节变化过大"
            if ok.any():
                edges = [edge(a, b, .002)[1:] for a,b in zip(prev[ok], q[ok])]
                valid, _ = check(np.vstack(edges))
                ok[ok] = np.logical_and.reduceat(valid, np.cumsum([0]+list(map(len,edges[:-1]))))
                reason = "路径碰撞"
            if not ok.any():
                progress = i/(len(ref)-1)
                if best is None or progress > best[0]:
                    best = (progress, reason, ref, xyz, actual)
                break
            branches = branches[ok]
            history[i, branches] = q[ok]
        else:
            paths = history[:, branches]
            cost = np.linalg.norm(np.diff(paths, axis=0), axis=2).sum(axis=0)
            for j in np.argsort(cost):
                path = paths[:, j]
                dense = np.vstack([start]+[edge(a,b,.002)[1:] for a,b in zip(path,path[1:])])
                valid, tcp = check(dense)
                points = tcp[:,side]
                if valid.all() and points[-1,2] < points[-2,2] and np.linalg.norm(points[-1]-end) <= .001:
                    return Result(f"通过 · 抛物线 · 实际抬升 {actual:g} mm · 尝试 {len(tried)} 种高度  \n"
                                  f"{len(dense)} 个检查点",
                                  dense, points, ref)
            best = (1., "末段下降或精度复核失败", ref, end, actual)
    progress, reason, ref, point, height = best
    return Result(f"抛物线未通过 · {len(tried)} 种高度 · 最远 {progress:.0%}（{height:g} mm）· {reason}",
                  reference=ref, failed=point)


def plan(urdf, site, lengths, start, side, mode, target, orient=True, seeds=None,
         lift_mm=None, retry=True, fallback=True, normal=None):
    start = np.asarray(start, dtype=float)
    target = np.asarray(target, dtype=float)
    if (start.shape != (20,) or target.shape != (4, 4) or not np.isfinite(start).all()
            or not np.isfinite(target).all()):
        raise ValueError("起点或目标无效")
    if normal is not None:
        normal = np.asarray(normal, dtype=float)
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-10:
            raise ValueError("掌心方向无效")
        normal = normal / np.linalg.norm(normal)
        orient = False
    model = yourdfpy.URDF.load(str(urdf), load_meshes=False)
    Dimensions(model).apply(lengths)
    arrays = robot_arrays(model)
    names = model.actuated_joint_names
    active = np.array([names.index(n) for n in active_names(side, mode)])
    limits = np.array([(j.limit.lower, j.limit.upper) for j in model.actuated_joints]).T
    bounds = limits[:, active]
    if not np.all((start >= limits[0]) & (start <= limits[1])):
        return Result("起点超出关节限位")
    c, r, labels = world_spheres(model, PARK_XYZ, np.eye(3))
    fixed = arrays[1][:, 0] == 0
    if site.nearest(c[fixed], r[fixed], np.asarray(labels)[fixed])[0] <= 0:
        return Result("底盘与场景相交")
    frame, offset = list(palm_tools())[side]
    last = model.actuated_joints[active[-1]].child
    tool = model.get_transform(frame, last) @ offset
    rng = np.random.default_rng(42)

    def verify(result):
        if result.path is None:
            return result
        model.update_cfg(result.path[-1])
        final = model.get_transform(frame) @ offset
        d = np.linalg.norm(final[:3,3]+PARK_XYZ-target[:3,3])
        a = 0.
        detail = ""
        if normal is not None:
            a = np.linalg.norm(swing(final[:3,2], normal))
            detail = f" · 掌心方向误差 {np.rad2deg(a):.2f}°"
        elif orient:
            a = Rotation.from_matrix(final[:3,:3].T @ target[:3,:3]).magnitude()
            detail = f" · 朝向误差 {np.rad2deg(a):.2f}°"
        if d > .001 or a > np.deg2rad(.5):
            return Result("末端误差复核未通过")
        result.message += f" · 位置误差 {1000*d:.2f} mm" + detail
        return result

    def random_pose():
        q = start.copy()
        q[active] = rng.uniform(*bounds)
        return q

    def obstruction(angles):
        model.update_cfg(angles)
        centers, radii, names = world_spheres(model, PARK_XYZ, np.eye(3))
        gap, (sphere, obj) = site.nearest(centers, radii, names)
        if gap <= 0:
            return f"{sphere} 与 {obj}"
        ground = np.flatnonzero(~fixed & (centers[:, 2] <= radii))
        if len(ground):
            return f"{names[ground[0]]} 与地面"
        a, b = arrays[3].T
        gaps = np.linalg.norm(centers[a]-centers[b],axis=1)-radii[a]-radii[b]
        i = gaps.argmin()
        return f"{names[a[i]]} 与 {names[b[i]]}"

    with Checker(arrays, site) as check:
        if not check(start[None])[0][0]:
            return Result("起点碰撞 · " + obstruction(start))
        guesses = np.tile(start, (256, 1))
        guesses[1:, active] = rng.uniform(*bounds, size=(255, len(active)))
        if seeds is not None and len(seeds):
            guesses[1:1+len(seeds), active] = seeds
        # Index zero is the fixed base in the packed chain.
        q, ok, dist, angle = ik(arrays[0], tool, active, np.pad(guesses, ((0,0),(1,0))),
                               target, bounds, orient, normal=normal)
        goals = q[ok]
        if len(goals):
            goals = goals[check(goals)[0]]
            goals = goals[np.argsort(np.linalg.norm(goals-start, axis=1))]
        arc = None
        if lift_mm is not None and not orient:
            model.update_cfg(start)
            initial_normal = (model.get_transform(frame) @ offset)[:3, 2]
            arc = verify(track_arc(check, side, start, goals, tool, active, bounds, target,
                                   lift_mm, retry, normal, initial_normal))
            if arc.path is not None or not fallback:
                return arc

        def ordinary():
            if not ok.any():
                i = np.argmin(dist + .26*angle)
                detail = f" / {np.rad2deg(angle[i]):.1f}°" if orient or normal is not None else ""
                return Result(f"未找到逆解 · 最佳尝试 {dist[i]*1000:.1f} mm" + detail)
            if not len(goals):
                return Result(f"找到 {ok.sum()} 个逆解，均发生碰撞  \n示例 · " + obstruction(q[ok][0]))

            def valid(path):
                return check(path)[0].all()

            path = next(([start, goal] for goal in goals[:24] if valid(edge(start, goal, .002))), None)
            method = "关节直连"
            if path is None:
                method = "RRT-Connect"
                path = connect(start, goals, valid, random_pose, monotonic()+4)
            if path is None:
                return Result(f"有 {len(goals)} 个无碰撞逆解，预算内未找到路径")
            # Shortcut only across checked edges, then recheck the whole result densely.
            short = [path[0]]
            i = 0
            while i < len(path)-1:
                i = next((k for k in range(len(path)-1, i+1, -1)
                          if valid(edge(path[i], path[k], .002))), i+1)
                short.append(path[i])
            dense = np.vstack([start]+[edge(a,b,.002)[1:] for a,b in zip(short,short[1:])])
            clear, tcp = check(dense)
            if not clear.all():
                return Result("路径加密复核发现碰撞，未通过")
            return Result(f"通过 · {method} · {len(dense)} 个检查点", dense, tcp[:,side])

        result = verify(ordinary())
        if arc is not None:
            result.message = arc.message + "  \n回退普通规划 · " + result.message
            result.reference, result.failed = arc.reference, arc.failed
        return result
