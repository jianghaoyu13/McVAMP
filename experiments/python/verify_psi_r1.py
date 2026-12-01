"""Compare the generated robot with the full URDF's independent FK and sphere checks."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from fire import Fire
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import vamp
import yourdfpy

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "robot_description/psi_r1"


def main(samples: int = 256):
    module = vamp.psi_r1
    data = json.loads((MODEL / "planning_defaults.json").read_text())
    names = list(module.joint_names())
    assert module.dimension() == 14 and module.n_spheres() == 35
    assert set(names) == set(data["active_joints"])
    urdf_path = MODEL / "urdf/Psi_R1.spherized.urdf"
    urdf = yourdfpy.URDF.load(str(urdf_path), load_meshes=False)
    root = ET.parse(urdf_path).getroot()
    local = {}
    for link in root.findall("link"):
        spheres = []
        for collision in link.findall("collision"):
            xyz = [float(x) for x in collision.find("origin").get("xyz").split()]
            spheres.append(xyz + [float(collision.find("geometry/sphere").get("radius"))])
        if spheres:
            local[link.get("name")] = np.asarray(spheres)
    ignored = {tuple(sorted((p.get("link1"), p.get("link2"))))
               for p in ET.parse(MODEL / "urdf/Psi_R1.srdf").getroot().findall("disable_collisions")}
    rng = np.random.default_rng(42)
    checked_valid = checked_invalid = 0
    worst_fk_error = 0.0
    for i in range(samples + 1):
        q = (np.array([data["default_configuration"][n] for n in names]) if i == 0
             else rng.uniform(module.lower_bounds(), module.upper_bounds()))
        q = q.astype(np.float32)
        values = dict(data["default_configuration"])
        values.update(zip(names, q))
        urdf.update_cfg(values)
        world = {}
        for name, spheres in local.items():
            t = urdf.get_transform(name)
            world[name] = np.column_stack((spheres[:, :3] @ t[:3, :3].T + t[:3, 3], spheres[:, 3]))
        expected = np.concatenate(list(world.values()))
        actual = np.array([[s.x, s.y, s.z, s.r] for s in module.fk(q)])
        rows, cols = linear_sum_assignment(cdist(expected, actual))
        error = float(np.max(np.abs(expected[rows] - actual[cols])))
        worst_fk_error = max(worst_fk_error, error)
        np.testing.assert_allclose(expected[rows], actual[cols], atol=5e-6, rtol=0)
        np.testing.assert_allclose(module.eefk(q), urdf.get_transform("left_arm_ee_link"), atol=5e-6, rtol=0)
        valid = True
        link_names = list(world)
        for j, a in enumerate(link_names):
            for b in link_names[j + 1:]:
                if tuple(sorted((a, b))) in ignored:
                    continue
                sa, sb = world[a], world[b]
                if np.any(cdist(sa[:, :3], sb[:, :3]) < sa[:, 3, None] + sb[None, :, 3]):
                    valid = False
        assert module.validate(q, vamp.Environment(), check_bounds=True) == valid, f"Collision mismatch at sample {i}"
        checked_valid += int(valid)
        checked_invalid += int(not valid)
        # A world obstacle centered on an existing sphere must invalidate the robot.
        environment = vamp.Environment()
        environment.add_sphere(vamp.Sphere(actual[0, :3].tolist(), 0.01))
        assert not module.validate(q, environment, check_bounds=True)
    assert checked_valid and checked_invalid, "Need both valid and self-colliding samples"
    print(f"PASS: {samples + 1} poses, max FK error {worst_fk_error:.3g} m")
    print(f"PASS: self-collision agreement: {checked_valid} valid / {checked_invalid} invalid")
    print("PASS: environment collision detection and 14-DOF joint mapping")


if __name__ == "__main__":
    Fire(main)
