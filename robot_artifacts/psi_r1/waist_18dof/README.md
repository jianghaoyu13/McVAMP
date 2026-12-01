# PSI R1 waist + arms, 18 DOF

This variant keeps the four torso joints and both seven-joint arms active. The
head and fingers are fixed at zero. `PsiR1waist18` is a valid C++ struct name;
the Python module remains `vamp.psi_r1_waist18`.

## Review and corrections

- The original recipe correctly selected 18 joints and removed them from fixed
  values, and its generated module was installed. However, it referenced the old
  shared 36-pair SRDF. The adjacent `Psi_R1.waist18.srdf` with 25 pairs was not used.
- The recipe now references that local SRDF and a variant-specific collision URDF.
- With the 25-pair policy, the supplied 35-sphere model always overlapped between
  `body_link2` and `body_link4` in the 257 audited torso samples. At home, their
  actual collision meshes had about 50.1 mm clearance, while their old spheres
  overlapped by about 41.8 mm.
- Independent Coal mesh checking also found 19 actual mesh collisions across the
  samples. Therefore, disabling the entire pair would hide real collisions.
- Only this variant replaces these two links' collision spheres. The other two
  14-DOF variants and the original 35-sphere source URDF remain unchanged.

## Collision model

`collision_refinement.json` specifies a 4 x 2 x 3 grid for `body_link2` (24 spheres)
and a 3 x 3 x 3 grid for `body_link4` (27 spheres). The other links keep their 26
existing spheres, for a total of **77 spheres**. These two supplied collision
meshes are boxes; their AABB volumes match their mesh volumes. Every complete
cell is enclosed by its circumscribed sphere, with 10 micrometers of padding.
This is an analytic conservative box cover, not a rerun of cuRobo or FOAM.

The all-zero start is valid. The body-link pair remains checked and has about
3.0 mm sphere clearance at home. `collision_audit.json` records the 257-pose
comparison: zero missed mesh collisions for this pair, with **244 sphere collision
reports versus 19 mesh collision reports**. This cover remains conservative and
can reject mesh-clear poses, especially at large torso angles. Finer fitting can
improve usable workspace later. Other links retain their existing approximation
and coverage limitations.

## Reproduce

From the repository root:

```bash
conda activate mcvamp
python robot_artifacts/psi_r1/waist_18dof/refine_collision_model.py
python robot_artifacts/manage.py generate psi_r1/waist_18dof
python robot_artifacts/manage.py verify
python robot_artifacts/manage.py build
```

Install the wheel from the new build directory and restart the demo. Refinement
uses NumPy, SciPy and trimesh already present in the demo environment. Source
mesh/configuration hashes and dimensions are recorded in
`collision_refinement.report.json`; generated code hashes are in `metadata.json`.
Rerun refinement when its source meshes or settings change, then regenerate.

## Viser integration

`Waist + arms (18 DOF)` is available in **Initial pose**. It starts at zero and
uses native C++ task-space projection over all 18 joints for both TCPs together.
The 14-DOF modes use the same native interface. Multi-start retries reject colliding
solutions; VAMP validates the final solution and path. The viewer rebuilds the collision sphere handles
when switching between 35- and 77-sphere variants. **Reachable example** includes
small torso motions, and headless validation checks that torso joints actually
participate in the resulting IK solution.
