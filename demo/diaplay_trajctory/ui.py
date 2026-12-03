"""Chinese playback, playlist, and inspection controls."""

from presets import REPLAY_NOTICE
from data import DEMO_TITLE


class ControlPanel:
    def __init__(self, server, catalog, presets):
        gui = server.gui
        gui.configure_theme(control_width="large")
        gui.add_markdown(f"## {DEMO_TITLE}\n"
                         "支持单条轨迹、业务组合与重规划节拍对比。蓝色：左手 TCP · 橙色：右手 TCP。")
        tabs = gui.add_tab_group()
        self.tabs = tabs
        with tabs.add_tab("业务组合"):
            gui.add_markdown("根据 `trajectory_names.md` 编排，按原始录制顺序播放。\n\n" + REPLAY_NOTICE)
            categories = list(dict.fromkeys(p.category for p in presets))
            self.preset_category = gui.add_dropdown("组合分类", options=categories)
            titles = [p.title for p in presets if p.category == categories[0]]
            self.preset = gui.add_dropdown("待选组合", options=titles)
            self.load_preset = gui.add_button("仅载入组合")
            self.play_preset = gui.add_button("载入并播放", color="blue")
            self.preset_pause = gui.add_button("暂停/继续回放")
            self.preset_status = gui.add_markdown("")
            self.preset_info = gui.add_markdown("")
            gui.add_markdown("切换到“播放”页可拖动时间、调速、单步及编辑组合；编辑后作为自定义组合播放。")
        with tabs.add_tab("播放"):
            self.mode = gui.add_dropdown("播放来源", options=("单条轨迹", "顺序组合"))
            names = list(catalog.trajectories)
            self.clip = gui.add_dropdown("选择轨迹", options=names,
                                         initial_value="shoe_home.yaml" if "shoe_home.yaml" in names else names[0])
            self.add = gui.add_button("添加到组合", hint="可重复添加同一条轨迹")
            self.queue_folder = gui.add_folder("组合列表", expand_by_default=True, visible=False)
            with self.queue_folder:
                self.items = gui.add_dropdown("选中片段", options=("（空）",), disabled=True)
                self.up = gui.add_button("上移", disabled=True)
                self.down = gui.add_button("下移", disabled=True)
                self.remove = gui.add_button("删除选中片段", disabled=True)
                self.clear = gui.add_button("清空组合", disabled=True)
                self.playlist_info = gui.add_markdown("组合列表为空。")
            self.play = gui.add_button("播放", color="blue")
            self.reset = gui.add_button("回到起点")
            self.previous = gui.add_button("上一采样点")
            self.next = gui.add_button("下一采样点")
            self.time = gui.add_slider("时间 (s)", min=0.0, max=1.0, step=0.000001, initial_value=0.0)
            self.speed = gui.add_slider("播放倍率", min=0.1, max=3.0, step=0.1, initial_value=1.0)
            self.loop = gui.add_checkbox("循环播放", initial_value=False)
            self.interpolation = gui.add_dropdown("采样方式", options=("线性插值", "离散点保持"))
            self.paths = gui.add_checkbox("显示 TCP 路径", initial_value=True)
            self.status = gui.add_markdown("")
        with tabs.add_tab("轨迹信息"):
            self.clip_info = gui.add_markdown("")
            self.seam_overview = gui.add_markdown("")
            self.seam = gui.add_dropdown("查看接缝", options=("（无接缝）",), disabled=True)
            self.seam_details = gui.add_markdown("")
            report = (f"已加载 **{len(catalog.trajectories)}** 条轨迹，共 "
                      f"**{sum(len(c.times) for c in catalog.trajectories.values()):,}** 点。\n\n"
                      f"模型有 **{len(catalog.spec.names)}** 个独立关节：腰、头、双臂共 20 个，手指 12 个；"
                      "另有 10 个手指从动关节。轨迹记录数由各文件决定，与规划 demo 的 14/18 自由度选项无关。\n\n"
                      f"基准姿态：{catalog.baseline_label}。底盘固定。\n\n"
                      "被跳过的配置文件：" + ("、".join(catalog.skipped) or "无"))
            if catalog.errors:
                report += "\n\n**加载失败（其他轨迹仍可播放）：**\n\n" + "\n\n".join(catalog.errors)
            gui.add_markdown(report)
        with tabs.add_tab("关节状态"):
            self.units = gui.add_dropdown("角度单位", options=("rad", "°"))
            gui.add_markdown("**记录**：当前片段包含该关节；**运动**：整段位置变化范围 > 1e-5 rad。\n\n"
                             "未记录关节在组合中继承上一段末值，单条播放使用基准值。手指固定零位；从动关节由 URDF 自动联动。")
            self.joints = gui.add_markdown("")
