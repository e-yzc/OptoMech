"""Run from the repository root with uv run python scripts/benchmark_viewer.py.

Measure warm backend work through JSON encoding. Use --write-reference DIR on a
baseline and --compare DIR on a candidate to check the same optical outputs.
"""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from optomech.engine import kernels
from optomech.engine.trace import ghost_orders, trace
from optomech.view import payload, server
from optomech.view.documents import _SceneDoc
from optomech.view.throughput import throughput

clock = perf_counter


def timed(fn, repeats):
    fn(0)
    times = []
    for i in range(1, repeats + 1):
        start = clock()
        result = fn(i)
        times.append(1000 * (clock() - start))
    return round(median(times), 3), result


def snapshot(path, arrays, compare):
    if not compare:
        np.savez(path, **arrays)
        return
    with np.load(path) as ref:
        assert set(ref) == set(arrays), path
        for key, actual in arrays.items():
            expected = ref[key]
            if key == 'full_schematic.seg_status' and 'full_schematic.notes' not in arrays:
                # The primary ray continues in both cases. A deferred reflection
                # has no child to mark on this segment (see payload.SEGMENT_STATUS).
                expected = np.where((expected == kernels.GHOST) & (actual == kernels.CONTINUES),
                                    kernels.CONTINUES, expected)
            if actual.dtype.kind in 'fc':
                np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-10, err_msg=key)
            else:
                np.testing.assert_array_equal(actual, expected, err_msg=key)


def field_checks(saved, detector, repeats, timings, arrays):
    from optomech import wave
    from optomech.view.profiles import profile
    from optomech.view.render import beam_hits
    from optomech.wave.field import _grid, field

    scene = saved.scene
    source = scene.sources[0].name

    def fresh(_):
        # Share the read-only hit arrays, but start without any fitted fields.
        return profile(scene, replace(saved.res), detector, source, 'both', 'field')

    timings['fresh_profile'], result = timed(fresh, repeats)
    for key in ('image', 'center_mm', 'size_mm', 'power'):
        arrays['profile.' + key] = np.asarray(result[key])
    beam = wave.groups(beam_hits(scene, saved.res, detector, source))[0]
    mo = wave.moments(beam)
    for key, value in vars(mo).items():
        if value is not None:
            arrays['moments.' + key] = np.asarray(value)
    points, _ = _grid(*mo.window, 128)
    timings['field_gradient'], (e, de) = timed(lambda _: field(beam, points, grad=True), repeats)
    arrays['field'], arrays['gradient'] = e, de


def benchmark(name, args):
    path = Path('examples', name + '.yaml')
    doc = _SceneDoc(path, None, 'cpu')
    version = doc.current()['version']
    saved = doc.traced_at(version=version)
    timings = {}
    arrays = {}

    if name in ('fiber_to_fiber', 'michelson'):
        def measure(_):
            return throughput(saved.scene, saved.res, saved.scene.sources[0].name, model='field')
        timings['field_throughput'], result = timed(measure, args.repeats)
        for row in result['rows']:
            arrays[row['name']] = np.array([row['power'], row['throughput'], row['loss_db']])
        if args.fields:
            detector = 'fiber_out' if name == 'fiber_to_fiber' else 'cam'
            field_checks(saved, detector, args.repeats, timings, arrays)
    else:
        element = saved.scene.elements[0]
        modern = hasattr(doc, 'opening_drawing')

        def opening(_):
            fresh = _SceneDoc(path, None, 'cpu')
            data = fresh.opening_drawing() if modern else fresh.current()
            assert data and 'elements' in data
            return json.dumps(data).encode()

        timings['first_frame'], _ = timed(opening, args.repeats)

        def draw(budget, schematic, ghosts, i):
            # Use a distinct pose on every iteration to avoid timing cache hits.
            x, y, z = element.position
            change = dict(group='elements', name=element.name, changes=dict(position=[float(x)+0.01*i, y, z]))
            request = dict(op='save', entries=[change])
            draft = doc.preview(request, version, ray_budget=budget, draw_rays=True,
                                **({'include_ghosts': ghosts} if modern else {}))
            scene, res = draft.scene, draft.res
            kwargs = {'schematic': schematic} if modern else {}
            if hasattr(server, 'drawing_bytes'):
                kwargs['packed'] = True
            data = payload.ray_payload(scene, res, **kwargs)
            data.update(readouts=payload.detector_readouts(scene, res), rays_launched=res.rays_launched)
            hardware = payload.mount_geometry(scene)
            if any(e.mount for e in scene.elements):
                data['hardware'] = {**hardware, 'updates': draft.mount_updates}
            else:
                data['collisions'] = hardware['collisions']
            if hasattr(server, 'drawing_bytes'):
                server.drawing_bytes(data)
            else:
                clean = getattr(payload, 'clean_drawing', payload._clean)
                json.dumps(clean(data), allow_nan=False).encode()
            return scene, res, data

        for label, budget, schematic, ghosts in [
            ('quick_physical', 9, False, False), ('quick_schematic', 9, True, False),
            ('full_schematic', None, True, False), ('full_with_ghosts', None, True, True),
        ]:
            timings[label], (scene, res, data) = timed(partial(draw, budget, schematic, ghosts), args.repeats)
            for k in ('seg_ray', 'seg_surface', 'seg_start', 'seg_end', 'seg_status'):
                arrays[f'{label}.{k}'] = getattr(res, k)
            for detector, hits in res.detector_hits.items():
                for k, a in hits.items():
                    if isinstance(a, np.ndarray) and a.dtype.kind in 'biufc':
                        arrays[f'{label}.{detector}.{k}'] = a
            if label == 'full_with_ghosts' and res.ghost_segments:
                for k, a in res.ghost_segments.items():
                    if isinstance(a, np.ndarray):
                        arrays[f'ghost.{k}'] = a
            if args.extended:
                arrays[f'{label}.notes'] = np.asarray(res.notes, dtype=str)
                for k in ('seg_power', 'seg_opl', 'seg_index', 'seg_clipped', 'seg_blocker', 'seg_field'):
                    arrays[f'{label}.{k}'] = getattr(res, k)
                arrays[f'{label}.schematic'] = np.asarray(data['schematic_rays'])
                for k in ('schematic_fates', 'schematic_stops', 'schematic_blocks', 'ghosts_drawn'):
                    arrays[f'{label}.{k}'] = np.array(json.dumps(payload._clean(data[k]), sort_keys=True))
                for detector, hits in res.ghost_hits.items():
                    for k, a in hits.items():
                        if isinstance(a, np.ndarray) and a.dtype.kind in 'biufc':
                            arrays[f'{label}.ghost.{detector}.{k}'] = a
                if label == 'quick_schematic':
                    timings['diagram_only'], _ = timed(
                        lambda _: payload.schematic_rays(scene, res, {}, [], {}), args.repeats)
                if label == 'full_with_ghosts':
                    timings['trace_with_ghosts'], _ = timed(
                        lambda _: trace(scene, device='cpu', ghost_order=ghost_orders(scene)), args.repeats)

    directory = args.compare or args.write_reference
    if directory:
        snapshot(directory / (name + '.npz'), arrays, bool(args.compare))
    print(name, timings, 'ms,', len(arrays), 'arrays', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write-reference', type=Path)
    mode.add_argument('--compare', type=Path)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--extended', action='store_true', help='Check schematic layers, ghost hits and trace notes')
    parser.add_argument('--fields', action='store_true', help='Check fresh profiles, moments and complex gradients')
    parser.add_argument('--cpu-time', action='store_true', help='Measure process CPU time across all threads')
    options = parser.parse_args()
    if options.cpu_time:
        clock = process_time
        print('Measuring process CPU time (ms)')
    if options.write_reference:
        options.write_reference.mkdir(parents=True, exist_ok=True)
    for case in ('beam_expander', 'example_confocal', 'fiber_to_fiber', 'michelson'):
        benchmark(case, options)
