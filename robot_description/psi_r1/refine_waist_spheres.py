"""Calibrate local spheres from visual triangles, without trajectory-dependent fitting.

The 14-DOF source and SRDF are never modified. All unaffected spheres are kept.
Every triangle that could lose coverage from a removed sphere is either entirely
inside a retained sphere or enclosed by one replacement sphere. Convexity of a
ball makes the three-vertex enclosure a whole-triangle certificate, not sampling.
This is a visual-surface certificate; open meshes do not certify solid interiors.
"""

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import trimesh

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
ORIGINAL = BASE / 'urdf/Psi_R1.spherized.urdf'
OUTPUT = BASE / 'urdf/Psi_R1.waist18.spherized.urdf'
REPORT = BASE / 'waist_sphere_refinement.json'
DENSE_REFERENCE = BASE / 'calibration/waist_dense69.json'
PREVIOUS_REFERENCE = BASE / 'calibration/compact39_before_shoulder.json'
METHOD = 'Local visual-triangle sphere calibration'
REPLACED = {'body_link2': 2, 'body_link4': 0}
ADJUSTED = {'body_link4': 4}
PARAMETERS = {'max_edge_m': .015, 'margin_m': .002, 'max_cluster_iterations': 60,
              'replacement_budgets': {'body_link2': 4, 'body_link4': 2},
              'outward_support_weights': {'body_link2': 0., 'body_link4': .25},
              'shoulder': {'max_edge_m': .004, 'support_weight': .25}}


def changed_indices(name):
    return [mapping[name] for mapping in (REPLACED, ADJUSTED) if name in mapping]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def definitions(path):
    result = {}
    for link in ET.parse(path).getroot().findall('link'):
        balls = []
        for c in link.findall('collision'):
            sphere = c.find('geometry/sphere')
            if sphere is None:
                raise ValueError('Expected a sphere-only model')
            balls.append([*map(float, c.find('origin').get('xyz').split()), float(sphere.get('radius'))])
        if balls:
            result[link.get('name')] = balls
    return result


def visual_mesh(name):
    link = ET.parse(ORIGINAL).getroot().find(f"link[@name='{name}']")
    meshes, inputs = [], []
    for el in link.findall('visual'):
        spec = el.find('geometry/mesh')
        if spec is None:
            raise ValueError('Refinement requires the supplied visual mesh')
        path = (ORIGINAL.parent / spec.get('filename')).resolve()
        mesh = trimesh.load(path, force='mesh', process=False)
        mesh.apply_scale(np.fromstring(spec.get('scale', '1 1 1'), sep=' '))
        origin = el.find('origin')
        if origin is not None:
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            pose[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            mesh.apply_transform(pose)
        meshes.append(mesh)
        inputs.append({'path': str(path.relative_to(ROOT)), 'sha256': sha(path)})
    return trimesh.util.concatenate(meshes), inputs


def triangle_bounds(triangles, balls):
    """min_sphere(max_vertex(distance-radius)) <= 0 certifies the entire face."""
    balls = np.asarray(balls)
    result = []
    for offset in range(0, len(triangles), 2048):
        tri = triangles[offset:offset + 2048]
        gap = np.linalg.norm(tri[:, None] - balls[None, :, None, :3], axis=3).max(axis=2) - balls[None, :, 3]
        result.append(gap.min(axis=1))
    return np.concatenate(result)


def enclosing_ball(triangles, initial, outward, support_weight, margin):
    """Convex norm constraints enclose a patch; optimize radius and outward support.

    Convex-hull vertices reduce the optimization constraints. The final radius
    is recomputed over every patch vertex, so hull numerics or solver tolerance
    cannot remove the promised surface margin.
    """
    points = np.unique(triangles.reshape(-1, 3), axis=0)
    hull = points[ConvexHull(points, qhull_options='QJ').vertices]
    start = np.r_[initial, np.linalg.norm(hull - initial, axis=1).max() + margin]
    def constraint(x):
        return x[3] - margin - np.linalg.norm(hull - x[:3], axis=1)
    def jacobian(x):
        delta = hull - x[:3]
        return np.c_[delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-15), np.ones(len(hull))]
    result = minimize(lambda x: x[3] + support_weight * np.dot(x[:3], outward), start,
        jac=lambda x: np.r_[support_weight * outward, 1.],
        constraints={'type': 'ineq', 'fun': constraint, 'jac': jacobian},
        bounds=[(None, None)] * 3 + [(margin, None)], method='SLSQP',
        options={'ftol': 1e-11, 'maxiter': 200})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f'Enclosing sphere optimization failed: {result.message}')
    center = result.x[:3]
    radius = float(np.linalg.norm(points - center, axis=1).max()) + margin
    return [*center.tolist(), radius]


def fit_local(mesh, original, removed_index, parameters=PARAMETERS, link_name=None, reference_balls=None):
    vertices, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=parameters['max_edge_m'])
    split_mesh = trimesh.Trimesh(vertices, faces, process=False)
    triangles = split_mesh.triangles
    removed = np.asarray(original[removed_index])
    retained = np.delete(np.asarray(original), removed_index, axis=0)
    keep_bound = triangle_bounds(triangles, retained)
    edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2).max(axis=1)
    # Conservative: any face intersecting the old ball has a vertex within
    # radius + longest edge. No point in that former surface region is omitted.
    touching = np.linalg.norm(triangles - removed[:3], axis=2).min(axis=1) <= removed[3] + edges
    selected = touching & (keep_bound > -parameters['margin_m'])
    patches = triangles[selected]
    centers = patches.mean(axis=1)
    weights = trimesh.triangles.area(patches)
    budget = parameters['replacement_budgets'][link_name]
    seeds = [centers[np.argmax(weights)]]
    for _ in range(budget - 1):
        seeds.append(centers[np.argmax(cdist(centers, seeds).min(axis=1))])
    seeds = np.asarray(seeds)
    for _ in range(parameters['max_cluster_iterations']):
        labels = cdist(centers, seeds).argmin(axis=1)
        if len(set(labels)) != budget:
            raise ValueError('Empty surface cluster; no profile written')
        updated = np.array([np.average(centers[labels == i], axis=0,
                            weights=np.maximum(weights[labels == i], 1e-18)) for i in range(budget)])
        if np.max(abs(updated - seeds)) < 1e-8:
            break
        seeds = updated
    replacements = []
    for i in range(budget):
        outward = seeds[i] - removed[:3]
        outward /= max(float(np.linalg.norm(outward)), 1e-12)
        replacements.append(enclosing_ball(patches[labels == i], seeds[i], outward,
            parameters['outward_support_weights'][link_name], parameters['margin_m']))
    current = np.r_[retained, np.asarray(replacements)]
    old_bound = triangle_bounds(triangles, original)
    new_bound = triangle_bounds(triangles, current)
    if reference_balls is None:
        dense_info = json.loads(DENSE_REFERENCE.read_text())['links'][link_name]
        reference_balls = np.r_[retained, dense_info['replacement_spheres']]
    dense_bound = triangle_bounds(triangles, reference_balls)
    lost_dense = (dense_bound <= 0) & (new_bound > 1e-10)
    # A triangle intersecting the removed sphere is certified by a retained
    # or replacement sphere. This also protects previously covered surface
    # portions on triangles not wholly contained in one original sphere.
    lost_region = touching & (new_bound > 1e-10)
    if np.any(lost_region) or np.any((old_bound <= 0) & (new_bound > 1e-10)) or np.any(lost_dense):
        raise ValueError('Refinement loses previously covered visual surface')
    areas = split_mesh.area_faces
    return current.tolist(), {
        'removed_index': removed_index, 'removed_sphere': original[removed_index],
        'retained_spheres': retained.tolist(), 'replacement_spheres': replacements,
        'visual_faces': len(mesh.faces), 'subdivided_faces': len(triangles),
        'selected_faces': int(selected.sum()), 'faces_intersecting_removed_ball_bound': int(touching.sum()),
        'lost_previously_covered_surface_faces': int(lost_region.sum()),
        'lost_reference_certified_surface_faces': int(lost_dense.sum()),
        'original_certified_area_fraction': float(areas[old_bound <= 0].sum() / areas.sum()),
        'refined_certified_area_fraction': float(areas[new_bound <= 0].sum() / areas.sum()),
        'replacement_region_worst_bound_m': float(new_bound[touching].max()),
        'replacement_budget': budget,
        'objective': 'minimize radius plus weighted outward support; final full-vertex enclosure',
        'visual_watertight': bool(mesh.is_watertight),
        'solid_interior_coverage_certified': False,
    }


def prepare():
    original = definitions(ORIGINAL)
    tree = ET.parse(ORIGINAL)
    report = {'method': METHOD, 'original_urdf': str(ORIGINAL.relative_to(ROOT)), 'original_urdf_sha256': sha(ORIGINAL),
              'script_sha256': sha(__file__), 'parameters': PARAMETERS,
              'trajectory_data_used_for_fitting': False, 'srdf_modified': False,
              'coverage_scope': 'Whole visual triangles intersecting either removed sphere; unchanged coverage elsewhere',
              'physical_calibration_complete': False, 'links': {}}
    dense = json.loads(DENSE_REFERENCE.read_text())
    report['compaction_reference'] = {'path': str(DENSE_REFERENCE.relative_to(ROOT)),
        'sha256': sha(DENSE_REFERENCE), 'sphere_count': dense['sphere_count'],
        'replacement_spheres': sum(len(v['replacement_spheres']) for v in dense['links'].values())}
    report['regression_reference'] = {'path': str(PREVIOUS_REFERENCE.relative_to(ROOT)),
                                     'sha256': sha(PREVIOUS_REFERENCE), 'sphere_count': 39}
    for name, index in REPLACED.items():
        mesh, inputs = visual_mesh(name)
        balls, info = fit_local(mesh, original[name], index, link_name=name)
        if name in ADJUSTED:
            source_ball = original[name][ADJUSTED[name]]
            current_index = balls.index(source_ball)
            shoulder = PARAMETERS['shoulder']
            parameters = {**PARAMETERS, 'max_edge_m': shoulder['max_edge_m'],
                'replacement_budgets': {name: 1}, 'outward_support_weights': {name: shoulder['support_weight']}}
            balls, shoulder_audit = fit_local(mesh, balls, current_index, parameters=parameters,
                                             link_name=name, reference_balls=balls)
            info['shoulder_adjustment'] = shoulder_audit
            retained = [ball for i, ball in enumerate(original[name]) if i not in changed_indices(name)]
            info['retained_spheres'], info['replacement_spheres'] = retained, balls[len(retained):]
        info['removed_indices'] = changed_indices(name)
        info['visual_inputs'] = inputs
        report['links'][name] = info
        link = tree.getroot().find(f"link[@name='{name}']")
        for c in link.findall('collision'):
            link.remove(c)
        for i, (x, y, z, radius) in enumerate(balls):
            c = ET.SubElement(link, 'collision', name=f'{name}_sphere_{i}')
            ET.SubElement(c, 'origin', xyz=f'{x:.17g} {y:.17g} {z:.17g}', rpy='0 0 0')
            ET.SubElement(ET.SubElement(c, 'geometry'), 'sphere', radius=f'{radius:.17g}')
        print(f'{name}: {len(original[name])} -> {len(balls)} spheres; no previously covered visual surface lost', flush=True)
    ET.indent(tree, space='  ')
    tree.write(OUTPUT, encoding='utf-8', xml_declaration=True)
    report.update(output_urdf=str(OUTPUT.relative_to(ROOT)), output_sha256=sha(OUTPUT),
                  original_sphere_count=sum(map(len, original.values())),
                  sphere_count=sum(map(len, definitions(OUTPUT).values())),
                  unchanged_original_spheres=sum(map(len, original.values())) - sum(len(changed_indices(n)) for n in REPLACED))
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    verify()
    return report


def verify():
    report = json.loads(REPORT.read_text())
    if report['method'] != METHOD or report['original_urdf_sha256'] != sha(ORIGINAL) or report['script_sha256'] != sha(__file__) or report['output_sha256'] != sha(OUTPUT):
        raise ValueError('Local sphere profile is stale; run refine_waist_spheres.py then prepare/generate/build')
    before, after = definitions(ORIGINAL), definitions(OUTPUT)
    if before.keys() != after.keys() or report['parameters'] != PARAMETERS:
        raise ValueError('Unexpected refinement scope')
    if sha(DENSE_REFERENCE) != report['compaction_reference']['sha256']:
        raise ValueError('Compaction reference changed; revalidate the reduced profile')
    if sha(PREVIOUS_REFERENCE) != report['regression_reference']['sha256']:
        raise ValueError('Previous calibrated profile changed; rerun the regression audit')
    for name, old in before.items():
        expected = old if name not in REPLACED else [s for i, s in enumerate(old) if i not in changed_indices(name)] + report['links'][name]['replacement_spheres']
        if after[name] != expected:
            raise ValueError(f'Unexpected sphere modification: {name}')
    for info in report['links'].values():
        audits = [info] + ([info['shoulder_adjustment']] if 'shoulder_adjustment' in info else [])
        if any(a['lost_previously_covered_surface_faces'] or a['lost_reference_certified_surface_faces'] for a in audits):
            raise ValueError('Visual surface coverage was lost')
        for item in info['visual_inputs']:
            if sha(ROOT / item['path']) != item['sha256']:
                raise ValueError('Visual mesh changed; regenerate the local refinement')
    return report


if __name__ == '__main__':
    result = prepare()
    print(f"Total: {result['sphere_count']} spheres; {result['unchanged_original_spheres']} originals unchanged. {REPORT}")
