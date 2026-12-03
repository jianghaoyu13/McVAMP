"""Compare dense and compact spheres at every recorded-curve collision checkpoint.

This audit uses vectorized full-tree FK, cross-checked against the existing scalar
FK. It does not change trajectories, bounds or SRDF exclusions. The independent
mesh regression is taken from a matching full benchmark report, never recomputed
or re-labelled as physical ground truth here.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'demo/diaplay_trajctory'))
from data import load_catalog
from replanning.audit import collision_times
from replanning.model import SphereScene, make_case, NativeModel
from replanning.mesh import SRDF_PATH
from robot_description.psi_r1.refine_waist_spheres import ORIGINAL, OUTPUT, PREVIOUS_REFERENCE, REPORT, sha, verify


def batch_poses(fk, names, configurations):
    count = len(configurations)
    values = dict(zip(names, configurations.T))
    poses = {n: np.broadcast_to(p, (count, 4, 4)) for n, p in fk.roots.items()}
    for name, parent, child, kind, origin, skew, skew2, mimic in fk.joints:
        angle = values.get(name, np.zeros(count))
        if mimic:
            angle = values.get(mimic[0], np.zeros(count)) * mimic[1] + mimic[2]
        local = np.broadcast_to(origin, (count, 4, 4)).copy()
        if kind in ('revolute', 'continuous'):
            rotation = np.eye(3) + np.sin(angle)[:, None, None] * skew + (1 - np.cos(angle))[:, None, None] * skew2
            local[:, :3, :3] = origin[:3, :3] @ rotation
        elif kind != 'fixed':
            raise ValueError(f'Unsupported joint: {name}')
        poses[child] = poses[parent] @ local
    return poses


def pair_gaps(local, poses, pairs):
    clouds = {n: np.einsum('nij,kj->nki', poses[n][:, :3, :3], s[:, :3]) + poses[n][:, None, :3, 3]
              for n, s in local.items()}
    result = {}
    for a, b in pairs:
        gap = np.linalg.norm(clouds[a][:, :, None] - clouds[b][:, None], axis=3)
        gap -= local[a][None, :, None, 3] + local[b][None, None, :, 3]
        result[tuple(sorted((a, b)))] = gap.min(axis=(1, 2))
    return result


def audit(report_path):
    profile = verify()
    model = NativeModel()
    benchmark = json.loads(Path(report_path).read_text())
    if benchmark['status'] != 'complete' or benchmark['model_hash'] != model.hash:
        raise ValueError('Requires a complete benchmark report matching the installed compact model')
    compact = SphereScene(OUTPUT, SRDF_PATH)
    dense = SphereScene(ORIGINAL, SRDF_PATH)
    archived = json.loads(PREVIOUS_REFERENCE.read_text())
    for n, link in archived['links'].items():
        dense.local[n] = np.asarray(link['retained_spheres'] + link['replacement_spheres'])
    pairs = [(a, b) for a, b in compact.pairs if a in profile['links'] or b in profile['links']]
    pair = ('body_link2', 'body_link4')
    result = {'method': 'Full recorded-curve compact/dense sphere regression; identical checkpoints and SRDF',
              'model_hash': model.hash, 'profile_sha256': sha(REPORT),
              'comparison_reference_sha256': sha(PREVIOUS_REFERENCE),
              'comparison_reference': str(PREVIOUS_REFERENCE.relative_to(ROOT)),
              'benchmark': str(Path(report_path).resolve().relative_to(ROOT)),
              'previous_sphere_count': archived['sphere_count'], 'current_sphere_count': profile['sphere_count'],
              'checked_states': 0, 'new_overlap_pair_states': 0, 'new_overlap_examples': [],
              'reference_waist_mesh_overlap_states': 0, 'missed_reference_waist_mesh_overlap_states': 0,
              'max_batch_fk_error': 0., 'cases': []}
    catalog = load_catalog()
    for saved in benchmark['results']:
        case = make_case(catalog, saved['file'], np.asarray(saved['full_start']))
        if case.context_hash != saved['context_hash']:
            raise ValueError('Benchmark inputs changed')
        times = collision_times(case.original)
        checked, introduced = 0, 0
        for offset in range(0, len(times), 512):
            ts = times[offset:offset + 512]
            full = case.expand(case.original.evaluate(ts))
            poses = batch_poses(compact.fk, case.full_names, full)
            for i in (0, len(full) - 1):
                scalar = compact.fk.poses(dict(zip(case.full_names, full[i])))
                error = max(float(abs(poses[n][i] - p).max()) for n, p in scalar.items())
                result['max_batch_fk_error'] = max(result['max_batch_fk_error'], error)
                if error > 1e-10:
                    raise AssertionError('Batch FK differs from the independent scalar implementation')
            before, after = pair_gaps(dense.local, poses, pairs), pair_gaps(compact.local, poses, pairs)
            for links in after:
                mask = (after[links] < -1e-7) & (before[links] >= 0)
                introduced += int(mask.sum())
                if mask.any() and len(result['new_overlap_examples']) < 10:
                    i = np.flatnonzero(mask)[0]
                    result['new_overlap_examples'].append({'file': case.clip.name, 'time_s': float(ts[i]),
                        'pair': list(links), 'dense_gap_m': float(before[links][i]), 'compact_gap_m': float(after[links][i])})
            checked += len(ts)
        original = saved['original_audit']
        mesh_hit = next((p for p in original['mesh_pairs'] if tuple(p['pair']) == pair), None)
        sphere_hit = next((p for p in original['sphere_pairs'] if tuple(p['pair']) == pair), None)
        mesh_count = mesh_hit['sample_count'] if mesh_hit else 0
        coincidence = sphere_hit['sample_count'] - sphere_hit['mesh_clear_samples'] if sphere_hit else 0
        missed = mesh_count - coincidence
        result['reference_waist_mesh_overlap_states'] += mesh_count
        result['missed_reference_waist_mesh_overlap_states'] += missed
        result['checked_states'] += checked
        result['new_overlap_pair_states'] += introduced
        result['cases'].append({'file': case.clip.name, 'checked_states': checked,
            'new_overlap_pair_states': introduced, 'missed_reference_waist_mesh_overlap_states': missed})
        print(f'{case.clip.name}: {checked} states, {introduced} new overlaps, {missed} missed reference overlaps', flush=True)
    result['passed'] = not (result['new_overlap_pair_states'] or result['missed_reference_waist_mesh_overlap_states'])
    path = ROOT / 'robot_description/psi_r1/waist_sphere_compaction_audit.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(path)
    if not result['passed']:
        raise AssertionError('Reduced sphere profile failed the dense-model regression')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True)
    audit(parser.parse_args().report)
