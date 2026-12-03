"""Generate an independent full-tree collision reference from the visual geometry.

No source model, sphere definition, joint or SRDF is changed. Every visual
geometry (including its origin and mesh scale) gets one collision element.
Relative mesh paths are rebased when generating into a different directory.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
SOURCE = BASE / 'urdf/Psi_R1.local.urdf'
OUTPUT = BASE / 'urdf/Psi_R1.visual_collision.urdf'
REPORT = BASE / 'visual_collision_reference.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def location(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def signature(element, directory, omit_collisions=False):
    attributes = dict(element.attrib)
    if element.tag == 'mesh':
        attributes['filename'] = str((directory / attributes['filename']).resolve())
    return (element.tag, tuple(sorted(attributes.items())), (element.text or '').strip(),
            tuple(signature(c, directory, omit_collisions) for c in element
                  if not (omit_collisions and c.tag == 'collision')))


def validate(source=SOURCE, output=OUTPUT):
    source, output = Path(source).resolve(), Path(output).resolve()
    original, generated = ET.parse(source).getroot(), ET.parse(output).getroot()
    if signature(original, source.parent, True) != signature(generated, output.parent, True):
        raise ValueError('Non-collision robot structure changed during reference generation')
    geometries, meshes = 0, set()
    for link in generated.findall('link'):
        visuals, collisions = link.findall('visual'), link.findall('collision')
        if len(visuals) != len(collisions):
            raise ValueError(f"Visual/collision count mismatch: {link.get('name')}")
        for visual, collision in zip(visuals, collisions):
            for tag in ('origin', 'geometry'):
                a, b = visual.find(tag), collision.find(tag)
                if (a is None) != (b is None) or (a is not None and signature(a, output.parent) != signature(b, output.parent)):
                    raise ValueError(f"Visual/collision {tag} mismatch: {link.get('name')}")
            if collision.find('material') is not None:
                raise ValueError('Collision elements must not contain visual material')
            for mesh in collision.findall('geometry/mesh'):
                path = (output.parent / mesh.get('filename')).resolve()
                if not path.is_file():
                    raise ValueError(f'Missing visual mesh: {path}')
                meshes.add(path)
            geometries += 1
    return {'links': len(generated.findall('link')), 'joints': len(generated.findall('joint')),
            'collision_geometries': geometries, 'mesh_files': sorted(meshes)}


def generate(source=SOURCE, output=OUTPUT, report_path=REPORT):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError('Output must be separate from the source URDF')
    tree = ET.parse(source)
    for link in tree.getroot().findall('link'):
        for old in link.findall('collision'):
            link.remove(old)
        for i, visual in enumerate(link.findall('visual')):
            collision = ET.Element('collision', name=f"{link.get('name')}_visual_collision_{i}")
            for tag in ('origin', 'geometry'):
                element = visual.find(tag)
                if element is not None:
                    collision.append(copy.deepcopy(element))
            if collision.find('geometry') is None:
                raise ValueError(f"Visual has no geometry: {link.get('name')}")
            link.append(collision)
    for mesh in tree.getroot().findall('.//mesh'):
        mesh.set('filename', os.path.relpath((source.parent / mesh.get('filename')).resolve(), output.parent))
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space='  ')
    tree.write(output, encoding='utf-8', xml_declaration=True)
    checked = validate(source, output)
    report = {'method': 'Exact visual geometry copied to collision; no primitive or convex approximation',
              'source_urdf': location(source), 'source_sha256': sha(source),
              'output_urdf': location(output), 'output_sha256': sha(output),
              'generator_sha256': sha(__file__),
              **{k: v for k, v in checked.items() if k != 'mesh_files'},
              'visual_meshes': {location(p): sha(p) for p in checked['mesh_files']},
              'collision_semantics': 'Triangle-surface intersections and separation distances; no solid-containment or continuous certificate'}
    Path(report_path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    return report


def verify():
    report = json.loads(REPORT.read_text())
    if report['source_sha256'] != sha(SOURCE) or report['output_sha256'] != sha(OUTPUT) or report['generator_sha256'] != sha(__file__):
        raise ValueError('Visual collision reference changed; rerun prepare_visual_collision.py')
    checked = validate()
    if checked['collision_geometries'] != report['collision_geometries']:
        raise ValueError('Visual collision reference count changed')
    for p, expected in report['visual_meshes'].items():
        if sha(ROOT / p) != expected:
            raise ValueError(f'Visual mesh changed: {p}; regenerate the collision reference')
    return report


if __name__ == '__main__':
    report = generate()
    verify()
    print(f"Generated {OUTPUT}: {report['links']} links, {report['joints']} joints, "
          f"{report['collision_geometries']} visual collision geometries, {len(report['visual_meshes'])} mesh files")
