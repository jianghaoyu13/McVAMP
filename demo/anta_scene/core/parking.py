"""World-frame parking pose and sphere-to-scene surface distances (metres)."""

import numpy as np
import trimesh

# Closest whole millimetre before the lower shelf, facing +X in both layouts.
PARK_XYZ = (0.291, 0.200, 0.0)
PARK_YAW_DEG = 0


def world_spheres(model, position, rotation):
    """Return the current URDF collision spheres in the world frame."""
    centers, radii, names = [], [], []
    for link in model.robot.links:
        if not link.collisions:
            continue
        pose = model.get_transform(link.name)
        for shape in link.collisions:
            local = (pose @ shape.origin)[:3, 3]
            centers.append(rotation @ local + position)
            radii.append(shape.geometry.sphere.radius)
            names.append(shape.name)
    return np.array(centers), np.array(radii), names


class SceneSurfaces:
    def __init__(self, geoms):
        self.names = []
        self.triangles = []
        bounds = []
        for _, name, mesh, pose, _ in geoms:
            vertices = trimesh.transform_points(mesh.vertices, pose)
            self.names.append(name)
            self.triangles.append(vertices[mesh.faces])
            bounds.append([vertices.min(axis=0), vertices.max(axis=0)])
        self.lo, self.hi = np.array(bounds).transpose(1, 0, 2)

    def nearest(self, centers, radii, names):
        """Minimum centre-to-triangle distance minus radius, including hidden layers."""
        points = centers[:, None, :]
        offsets = points - np.clip(points, self.lo, self.hi)
        lower = np.linalg.norm(offsets, axis=2) - radii[:, None]
        best = np.inf
        # A sphere cannot be closer to a mesh than to its bounding box.
        for index in np.argsort(lower, axis=None):
            i, j = divmod(index, len(self.names))
            if lower[i, j] >= best:
                break
            triangles = self.triangles[j]
            center = centers[i]
            closest = trimesh.triangles.closest_point(
                triangles, np.broadcast_to(center, (len(triangles), 3))
            )
            gap = np.linalg.norm(closest - center, axis=1).min() - radii[i]
            if gap < best:
                best, pair = gap, (names[i], self.names[j])
        return best, pair
