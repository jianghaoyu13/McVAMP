"""English Viser controls; task behavior lives in task.py."""


class ControlPanel:
    def __init__(self, server, config):
        settings, viewer = config.data["planning"], config.data["viewer"]
        gui = server.gui
        gui.add_markdown("## PSI R1 Dual TCP\nDrag **arrows or planes** to move targets; "
                         "drag **rings** to rotate them. Start with **Reachable example**.")
        self.initial_pose = gui.add_dropdown("Initial pose", options=list(config.initial_poses["presets"]),
                                             initial_value=config.initial_poses["default"])
        self.planner = gui.add_dropdown("Planner", options=list(config.planners),
                                        initial_value=settings["default_planner"])
        self.step = gui.add_number("Extension range (rad)", initial_value=settings["range"],
                                   min=0.05, max=2.0, step=0.05)
        self.budget = gui.add_number("Iteration / sample budget", initial_value=settings["budget"],
                                     min=100, max=50000, step=100)
        self.optimize = gui.add_checkbox("Optimize path", initial_value=settings["optimize"])
        self.orientation = gui.add_checkbox("Match target orientation", initial_value=settings["match_orientation"])
        self.spheres = gui.add_checkbox("Show collision spheres", initial_value=viewer["show_collision_spheres"])
        self.trajectory = gui.add_checkbox("Show planned trajectory", initial_value=viewer["show_planned_trajectory"])
        gui.add_markdown("Trajectory colors: **blue = left TCP**, **orange = right TCP**.")
        self.example = gui.add_button("Reachable example")
        self.plan = gui.add_button("Plan and execute", color="blue")
        self.reset = gui.add_button("Reset robot and targets")
        self.playback = gui.add_checkbox("Play trajectory", initial_value=False, disabled=True)
        self.frame = gui.add_slider("Trajectory frame", min=0, max=1, step=1, initial_value=0, disabled=True)
        self.speed = gui.add_slider("Playback speed (fps)", min=5, max=60, step=5, initial_value=viewer["playback_fps"])
        self.status = gui.add_markdown("**Ready** · Targets are at the current TCP poses.")
        left, right = config.data["robot"]["tcp_frames"]
        gui.add_markdown(f"TCP frames: `{left}` / `{right}`.\n\n"
            "Torso, head, and fingers are fixed. Empty environment; existing 35-sphere collision model.\n\n"
            "Only goal TCP poses are constrained; intermediate motion follows the selected planner.")
