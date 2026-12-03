# PSI R1 Dual TCP Planning

Run from the repository root:

```bash
conda activate mcvamp
python demo/dual_tcp_planning/run.py
```

Open the address printed in the terminal, normally <http://127.0.0.1:8080>.
Use `--port=8081` to choose another port. All Viser labels, scene annotations,
status messages, and solver errors are in English.

## Layout

```text
dual_tcp_planning/
├── run.py                 # CLI entry point
├── task.py                # Goal handling, planning requests, state and playback
├── planning.py            # VAMP planner dispatch, path validation
├── ik.py                  # Native C++ task-space projection, retries, solution selection
├── kinematics.py          # Stateless URDF forward kinematics
├── visualization.py       # Robot colors, targets, collision spheres and TCP curves
├── ui.py                  # English Viser control panel
├── validation.py          # Headless integration checks
└── config/
    ├── __init__.py        # Configuration loader
    └── settings.json      # Robot paths, planners, IK tolerances and viewer defaults
```

The previous `demo/psi_r1_tcp.py` entry point has been replaced by `run.py`.
Model assets and fixed joint poses remain in `robot_description/psi_r1/`.
The existing `mcvamp` environment needs `vamp.psi_r1`, NumPy, SciPy, Viser,
yourdfpy and trimesh; no additional dependencies are introduced by the split.

## Controls

Choose **Initial pose** to select **Original** (the existing bent-torso
pose), **All zeros** (all movable joint coordinates, including torso, head and
fingers, set to zero), or **Waist + arms (18 DOF)**. Switching resets the robot and both targets, clears the
previous trajectory, and selects the matching compiled collision/kinematics model.
**Reset robot and targets** restores the currently selected preset.
Pose selection is disabled during a solve. The original preset remains the default.

**Waist + arms (18 DOF)** additionally enables the four torso joints. It uses
39 spheres after local visual-surface refinement and the unchanged 25-pair
active-waist SRDF, with coupled torso-and-arms IK. Three original spheres are locally
calibrated; the remaining 32 are unchanged. The zero start and reachable example
pass native checks; physical collision calibration remains pending.
See `robot_artifacts/psi_r1/waist_18dof/README.md`.

1. Drag each target's arrows or planes to translate it, or its rings to rotate it.
   Drag empty space to orbit the camera; scroll to zoom.
2. Try **Reachable example** to load a pair of known reachable targets.
3. Select a planner and adjust its budget and applicable parameters, then click
   **Plan and execute**. Available planners: RRT-Connect, AORRTC, GRRT*, PRM*, FCIT*.
4. The robot automatically plays the validated path. Pause **Play trajectory** or
   scrub **Trajectory frame** to inspect it. Future requests start from the pose
   currently displayed by the robot.
5. **Show planned trajectory** independently shows or hides the complete TCP curves:
   blue for the left hand and orange for the right. It does not change playback,
   the current robot pose, the targets, or the planning result.
6. **Show collision spheres** toggles the existing sphere model. Disable
   **Match target orientation** to solve for positions only.
7. Moving targets, changing orientation mode, resetting, or starting another solve
   removes the old path and its curves. Results from requests with outdated targets
   are discarded. Failure leaves the robot at its current pose.

TCP curves show the actual TCP positions along the planned joint path, rather than
straight lines from the start to the target. Each arm is drawn as one line object;
the visibility switch does not rerun IK or planning.

## Configuration

Edit `config/settings.json`, or use a separate file:

```bash
python demo/dual_tcp_planning/run.py --config /absolute/path/settings.json
```

- `robot`: model directory, URDF, fixed-pose source, TCP frames, example joint values.
  Relative model directories resolve from the repository root, regardless of the
  working directory or location of the settings file.
- `planners`: display names and corresponding VAMP interfaces.
- `initial_poses`: default preset and the matching module for each preset. The
  all-zero preset uses `psi_r1_zero`, which fixes non-arm joints at zero; `psi_r1`
  retains its original fixed joint values. Both plan over 14 arm joints. Arm angles
  and TCP goals are runtime inputs and do not require rebuilding. Changing the
  compiled fixed torso values requires regeneration. The 18-DOF preset instead
  uses `psi_r1_waist18`; its torso coordinates are runtime inputs. Its
  `artifact_variant` selects the matching collision URDF and fixed values, and
  optional per-preset `example_joints` override the shared example.
- `planning`: default planner, extension range, budget, optimization mode, orientation
  matching and minimum playback frame count.
- `ik`: retry count, random seed, native projection `method` (`InnerLM` by default),
  `max_iterations`, squared `projection_tolerance`, `descend_rate`, local
  `seed_perturbation` (joint units), and final position/orientation tolerances.
  The old SciPy residual weights and evaluation-limit settings are no longer used.
- `viewer`: server address/port, camera, target scale, initial visibility, playback
  speed and left/right trajectory colors and line width.

The default setup has 14 active arm joints, fixed torso/head/fingers, an empty
environment, the existing 35 collision spheres, and 36 SRDF ignore pairs. The
18-DOF mode uses the shared 39-sphere local refinement with 25 ignore pairs; head and fingers stay fixed.
No alternate start or new ignore pair is substituted.
TCPs are `left_arm_ee_link` and `right_arm_ee_link`, not fingertips or palm centers.
IK uses the generated robot's C++ `TaskSpaceConstraint` and `project()` for both
TCPs together, including shared torso joints when present. There is no SciPy
optimization or fallback. Projection uses a small target region, with per-axis
half-widths of one quarter of each final tolerance divided by sqrt(3), to avoid
driving the generated float rotation log to exactly zero. Position-only mode
releases orientation bounds and drops satisfied Jacobian rows.

Up to 64 deterministic seeds include the current posture, the home posture when
different, nearby perturbations, and full-range samples. Every projected candidate
must independently meet the final TCP tolerances and pass VAMP collision and
joint-limit checks. The closest valid candidate in joint-range-normalized distance
is selected. Projection does not optimize collision avoidance or a posture penalty;
failed or colliding projections are retried from other seeds. A target already
reached within tolerance preserves the current valid posture.

The selected VAMP planner connects the current configuration to that IK result.
The goal's absolute TCP constraints are used only for IK, not passed to the path
planner. This preserves free motion toward the goal and all five planner choices.
Default goal tolerances are 3 mm and 2 degrees per hand. The interface reports
actual errors and separate IK and planning/validation times.

Only final TCP poses are constrained. Intermediate motion need not be Cartesian
straight lines or preserve a fixed hand-to-hand pose. Existing collision coverage
limitations remain unchanged. Path optimization may run until the configured
budget is exhausted; parameters unsupported by the selected planner are disabled.

## Validation

```bash
python demo/dual_tcp_planning/run.py --self-test
```

For all three presets, checks both TCPs and every collision sphere against
the complete URDF, all five planners, path collision and joint-limit validation,
TCP curve geometry, and rejection of an unreachable target. The 18-DOF example
also checks that the torso joints move in the computed solution.
Additional checks cover native constraint satisfaction, position-only IK with
different target orientations, and preserving an already-reached posture.

## Generated robot artifacts

The three compiled robot variants are managed in
`robot_artifacts/psi_r1/original_14dof/`, `robot_artifacts/psi_r1/zero_14dof/`,
and `robot_artifacts/psi_r1/waist_18dof/`.
Each directory contains its recipe, generated header, codegen data, and metadata.
See `robot_artifacts/README.md` for generation, verification, packaging, and adding
variants with different fixed postures or active joints. Wheel archives are kept
under `robot_artifacts/packages/`; intermediate compiler caches remain in `build/`.
