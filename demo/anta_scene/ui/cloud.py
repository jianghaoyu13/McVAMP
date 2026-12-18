"""Display one actual reachable palm position per occupied world voxel and hand."""
import numpy as np
import trimesh

from demo.anta_scene.planning.reach import MODES, POWER, load_samples, restore_sample

REGIONS = ("上层", "货架附近", "全部空间", "中层", "下层")
HANDS = ("左手", "右手", "左右对比", "仅重叠体素")
COLORS = ((25, 130, 245), (245, 72, 49))
VOXEL = 0.030


def representatives(points, region, bounds):
    if region == "全部空间":
        rows = np.arange(len(points))
    else:
        lo, hi = bounds
        mask = (points[:, 0] >= lo[0] - .20) & (points[:, 0] <= hi[0] + .10)
        mask &= (points[:, 1] >= lo[1] - .15) & (points[:, 1] <= hi[1] + .15)
        mask &= (points[:, 2] >= lo[2] - .05) & (points[:, 2] <= hi[2] + .20)
        rows = np.flatnonzero(mask)
    # Signed grid coordinates within +/- 15 m, encoded without rounding the TCP.
    ijk = np.floor(points[rows] / VOXEL).astype(np.int64)
    keys, first = np.unique(ijk @ np.array([1024**2, 1024, 1]), return_index=True)
    return keys, rows[first]


class PalmCloud:
    def __init__(self, server, paths, variant, surfaces):
        self.scene, self.paths = server.scene, paths
        self.variant, self.surfaces = variant, surfaces
        self.current = None
        self.handle = None
        self.marker = self.scene.add_icosphere("/selected", radius=.022,
                                              color=(255, 198, 12), visible=False)
        gui = server.gui
        with gui.add_folder("单手 TCP 可达空间"):
            self.hand = gui.add_dropdown("工作手", HANDS)
            self.mode = gui.add_dropdown("腰部", MODES)
            self.region = gui.add_dropdown("范围", REGIONS)
            self.enabled = gui.add_checkbox("点云与底盘锁定", True)
            self.opacity = gui.add_slider("不透明度", 0.05, 1.0, 0.05, 0.65)
            self.stats = gui.add_markdown("")
            self.selection = gui.add_markdown("")
            self.restore = gui.add_button("恢复准备姿态")

    def connect(self, controls, set_pose, ready, lock_arm, reset_arms):
        self.lock_arm = lock_arm
        self.controls, self.set_pose = controls, set_pose

        async def change(event):
            if any(event.target is w for w in (self.mode, self.variant, self.enabled, self.hand)):
                self.sync_arm()
                if self.enabled.value:
                    reset_arms()
            self.draw()

        @self.opacity.on_update
        async def adjust(_):
            if self.handle is not None:
                self.handle.opacity = self.opacity.value

        for widget in (self.mode, self.region, self.hand, self.enabled, self.variant):
            widget.on_update(change)

        @self.restore.on_click
        async def reset(_):
            self.sync_arm()
            self.set_pose(ready)

        self.sync_arm()
        self.draw()

    def sync_arm(self):
        side = HANDS.index(self.hand.value)
        self.lock_arm(side if side < 2 else None, self.mode.value, self.enabled.value)

    def clear_selection(self):
        if self.handle is not None:
            self.handle.opacity = self.opacity.value
        self.marker.visible = False
        self.selection.content = "点击彩色点恢复姿态" if self.enabled.value and self.paths else ""

    def draw(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        self.clear_selection()
        self.controls(self.enabled.value)
        if not self.enabled.value:
            self.stats.content = ""
            return

        if not self.paths:
            self.stats.content = "当前货架、腿长或腰姿无匹配点云，可直接规划或重新计算"
            return
        mode, layout, hand = self.mode.value, self.variant.value, self.hand.value
        side = HANDS.index(hand)
        sides = (side,) if side < 2 else (0, 1)
        key = mode, layout, sides
        if key != self.current:
            self.samples = {i: load_samples(self.paths[mode, i], layout) for i in sides}
            self.current = key

        site = self.surfaces[layout]
        region = self.region.value
        levels = {"下层": 1, "中层": 2, "上层": 3}
        indices = [site.names.index(f"basket_{i}/basket")
                   for i in ([levels[region]] if region in levels else [1, 2, 3])]
        bounds = site.lo[indices].min(axis=0), site.hi[indices].max(axis=0)
        reps = {i: representatives(self.samples[i][0], region, bounds) for i in sides}
        lines = []
        for i in sides:
            label = ("🔵 左", "🔴 右")[i]
            lines.append(f"{label} {len(self.samples[i][0]):,} / {1 << POWER:,} · {len(reps[i][0]):,} 格")
        if side < 2:
            rows = reps[side][1]
            hands = np.full(len(rows), side)
            points = self.samples[side][0][rows]
            colors = COLORS[side]
            lines.append(("右臂" if side == 0 else "左臂") + "保持准备关节角")
        else:
            (left, li), (right, ri) = reps[0], reps[1]
            overlap, il, ir = np.intersect1d(left, right, assume_unique=True, return_indices=True)
            lines.append(f"🟣 分别可达 {len(overlap):,} 格 · 独立采样")
            if hand == "仅重叠体素":
                li, ri = li[il], ri[ir]
            rows = np.concatenate([li, ri])
            hands = (np.arange(len(rows)) >= len(li)).astype(int)
            points = np.vstack([self.samples[0][0][li], self.samples[1][0][ri]])
            colors = np.array(COLORS, np.uint8)[hands]
            if hand == "仅重叠体素":
                colors[:] = (159, 80, 235)
            else:
                colors[np.r_[il, len(li) + ir]] = (159, 80, 235)
        self.stats.content = "  \n".join(lines)
        if not len(rows):
            self.selection.content = "当前范围未采到有效点"
            return
        # Instancing preserves the exact sample index on click, even for overlapping arms.
        ball = trimesh.creation.icosphere(subdivisions=0, radius=.0065)
        handle = self.scene.add_batched_meshes_simple(
            "/workspace", ball.vertices, ball.faces, np.tile([1., 0, 0, 0], (len(rows), 1)),
            points, batched_colors=colors, opacity=self.opacity.value, lod="off",
            cast_shadow=False, receive_shadow=False,
        )
        self.handle = handle

        @handle.on_click
        async def pick(event):
            i = event.instance_index
            if self.handle is not handle or i is None or not 0 <= i < len(rows):
                return
            self.lock_arm(hands[i], mode, True)
            self.set_pose(restore_sample(self.samples[hands[i]], rows[i]))
            handle.opacity = min(.06, self.opacity.value)
            self.marker.position = points[i]
            self.marker.visible = True
            xyz = ", ".join(f"{x:.3f}" for x in points[i])
            label = ("左掌", "右掌")[hands[i]]
            self.selection.content = f"**{label}** ({xyz}) m"
