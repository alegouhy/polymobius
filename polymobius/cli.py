"""Command line: polymobius spherify | register | transform | logeuclidean | exponentiate | gui."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__, config as cfgmod, engines, io
from .masks import check
from .logeuclidean import Velocity, combine, exponentiate, load_transform
from .metrics import METRICS
from .mobius import unit
from .register import register
from .sampling import Locator, sample, transfer
from .surface import Surface


def _ext(path):
    name = Path(path).name
    for e in ('.surf.gii', '.gii', '.vtk', '.vtp', '.ply', '.obj'):
        if name.endswith(e):
            return e
    return ''


def _load_sphere(path, maps, features):
    S = io.load(path)
    for name, p in maps.items():
        S.data[name] = io.load_data(p)
    for n in features:
        if n not in S.data:
            raise SystemExit(f'{path}: no feature map {n!r} in the file (maps in it: {sorted(S.data) or "none"}); give the maps '
                             'with -rf and -mf')
        if S.data[n].shape[0] != S.n:
            raise SystemExit(f'{path}: map {n!r} has {S.data[n].shape[0]} values for {S.n} vertices')
    return S


def _split_map(path):
    """File name of a map, without and with only its extension."""
    n = Path(path).name
    for e in ('.surf.gii', '.func.gii', '.shape.gii', '.gii', '.txt.gz', '.txt', '.csv'):
        if n.endswith(e):
            return n[:-len(e)], e
    return n, ''


def _map_names(paths):
    """Labels of the maps: their file names without extension, made unique."""
    names = []
    for p in paths:
        n = _split_map(p)[0]
        names.append(n if n not in names else f'{n}_{len(names)}')
    return names


def _features(a, cfg):
    """Names, weights and files (reference, moving) of the features."""
    if len(a.reference_feature or []) != len(a.moving_feature or []):
        raise SystemExit(f'-rf and -mf: {len(a.reference_feature or [])} reference maps but {len(a.moving_feature or [])} '
                         'moving maps; give them in pairs, in the same order')
    if a.reference_feature:
        names, weights = _map_names(a.reference_feature), [1.0] * len(a.reference_feature)
        files = list(zip(a.reference_feature, a.moving_feature))
    else:
        (names, weights), files = cfgmod.features(cfg), []
    if a.weight is not None:
        if len(a.weight) != len(names):
            raise SystemExit(f'-w: {len(a.weight)} weights for {len(names)} features')
        weights = list(a.weight)
    return names, weights, files


def cmd_register(a):
    try:
        cfg, engine = cfgmod.load(a.config), engines.get(a.engine)
    except (ValueError, ImportError) as e:
        raise SystemExit(f'polymobius register: {e}')
    names, weights, files = _features(a, cfg)
    engine.threads(a.threads)
    try:
        engines.device(engine, a.device)
    except ValueError as e:
        raise SystemExit(f'polymobius register: --device {a.device}: {e}')
    ref = _load_sphere(a.reference, {n: r for n, (r, _) in zip(names, files)}, names)
    mov = _load_sphere(a.moving, {n: m for n, (_, m) in zip(names, files)}, names)
    try:
        masks = [p and check(io.load_mask(p, S.n), S.n, p) for p, S in ((a.reference_mask, ref), (a.moving_mask, mov))]
    except ValueError as e:
        raise SystemExit(f'polymobius register: {e}')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = (lambda s: print(s, flush=True)) if not a.quiet else None
    t0 = time.time()
    levels = 0 if a.rigid else 1 if a.mobius else a.levels
    try:
        r = register(ref, mov, variant=a.variant, metric=a.metric, engine=engines.name(engine), symmetric=a.symmetric, config=cfg, features=names, weights=weights, levels=levels,
                     dtype='float32' if a.float32 else None, device=a.device, log=log, masks=masks)
    except ValueError as e:
        raise SystemExit(f'polymobius register: {e}')
    ext = _ext(a.moving) if a.format is None else a.format
    labels = _map_names([m for _, m in files]) or names
    exts = [_split_map(m)[1] for _, m in files] or ['.txt'] * len(names)
    info = dict(reference=str(a.reference), moving=str(a.moving), weights=weights, only_levels=levels, config=str(a.config or cfgmod.DEFAULT),
                engine=r.engine, device=r.device, dtype=r.dtype, threads=engine.threads(), **({'masks': dict(reference=a.reference_mask, moving=a.moving_mask)} if any(m is not None for m in masks) else {}))
    written = save_result(out, r, ref, mov, names, [f'mov_{n}_on_ref{e}' for n, e in zip(labels, exts)], ext, a.output, info, t0,
                          matrices=('rotation',) if a.rigid else ('rotation', 'mobius'))
    if log:
        log(f'{time.time() - t0:.1f} s; wrote {out}/' + ', '.join(written))


def save_result(out, r, ref, mov, names, files, ext='.vtk', output='transform', info=None, start=None, matrices=('rotation', 'mobius'), radii=(100, 100), moved=None):
    """Write the outputs of a registration in the directory out (files: those of the moving maps `names` resampled on the
    reference; ext: extension of the meshes; radii: those of the reference and moving spheres; moved: their unit spheres already moved onto the other); returns the names of the files."""
    T = r.transform.to('cpu', 'float64')
    written = [f'mov_on_ref{ext}', f'ref_on_mov{ext}']
    Y, X = moved or (T(unit(ref.V)), T.inverse(unit(mov.V)))
    io.save(out / written[0], Surface(radii[0] * X, mov.F))
    io.save(out / written[1], Surface(radii[1] * Y, ref.F))
    D = sample(Locator(unit(mov.V), mov.F), np.stack([mov.data[n] for n in names], 1), Y) if names else None
    for k, f in enumerate(files):
        io.save_data(out / f, D[:, k]); written.append(f)
    if output in ('transform', 'both'):
        T.save(out / 'transform.npz'); written.append('transform.npz')
    if output in ('velocity', 'both'):
        Velocity.from_transform(T).save(out / 'velocity.npz'); written.append('velocity.npz')
    parts = {n: getattr(r, n) for n in matrices}
    parts = {n: t.to('cpu', 'float64') for n, t in parts.items() if t is not None and t.G is not None}
    for n, t in parts.items():
        t.save(out / f'{n}.npz'); written.append(f'{n}.npz')
    info = {**dict(variant=r.variant, metric=r.metric, symmetric=r.symmetric, features=names, seconds=r.seconds if start is None else time.time() - start,
                cc=r.cc, init=r.init, levels=r.levels, **{n: (t.G[:3, :3] if n == 'rotation' else t.G).tolist() for n, t in parts.items()}), **(info or {})}
    (out / 'registration.json').write_text(json.dumps(info, indent=1, default=float), encoding='utf-8')
    return written + ['registration.json']


def cmd_transform(a):
    T = load_transform(a.transform)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.input:
        if a.reference or a.moving or a.labels:
            raise SystemExit('polymobius transform: -i moves a sphere and goes without -r, -m and --labels')
        S = io.load(a.input)
        X = unit(S.V)
        Y = T.inverse(X) if a.inverse else T(X)
        io.save(a.out, Surface(100 * Y, S.F))
        return
    if not (a.reference and a.moving):
        raise SystemExit('polymobius transform: resampling a map needs both spheres (-r and -m)')
    if a.inverse:
        raise SystemExit('polymobius transform: --inverse goes with -i; for maps, -mf resamples on the reference and -rf on the moving sphere')
    path = a.moving_feature or a.reference_feature
    labels = a.labels or io.is_labels(path)
    values, table = io.load_labels(path) if labels else (io.load_data(path), None)
    R, M = io.load(a.reference), io.load(a.moving)
    try:
        x = transfer(T, values, R, M, inverse=bool(a.reference_feature), labels=labels)
        io.save_labels(a.out, x, table) if labels else io.save_data(a.out, x)
    except ValueError as e:
        raise SystemExit(f'polymobius transform: {path}: {e}')


def cmd_logeuclidean(a):
    def read():
        for p in a.input:
            T = load_transform(p)
            if not isinstance(T, Velocity):
                print(f'{p}: transform, converted to its velocity', flush=True)
            yield Velocity.from_transform(T)
    if a.weight and not (a.mean or a.sum):
        raise SystemExit('polymobius logeuclidean: -w goes with --mean or --sum')
    if not (a.mean or a.sum) and len(a.input) != 1:
        raise SystemExit('polymobius logeuclidean: --scale and --inverse take a single input')
    if a.weight and len(a.weight) != len(a.input):
        raise SystemExit(f'polymobius logeuclidean: {len(a.weight)} weights for {len(a.input)} inputs')
    try:
        if a.mean or a.sum:
            v = combine(read(), a.weight, mean=a.mean)
        else:
            v = next(read())
            v = v.inverted() if a.inverse else a.scale * v
    except ValueError as e:
        raise SystemExit(f'polymobius logeuclidean: {e}')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    v.save(a.out)


def cmd_exponentiate(a):
    v = load_transform(a.input)
    if not isinstance(v, Velocity):
        raise SystemExit(f'polymobius exponentiate: {a.input}: already a transformation, not a velocity')
    T = exponentiate(v)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    T.save(a.out)
    if any(T.flipped()):
        print(f'polymobius exponentiate: WARNING: {sum(T.flipped())} triangles flipped, so the transformation is not one-to-one '
              'there', file=sys.stderr, flush=True)


def cmd_spherify(a):
    from . import features
    from .spherify import check_surface, conformal, min_distortion, orient
    log = (lambda s: print(s, flush=True)) if not a.quiet else (lambda s: None)
    t0 = time.time()
    S = io.load(a.input)
    log(f'{a.input}: {S.n} vertices, {S.F.shape[0]} triangles')
    S.F, turned = orient(S.F)
    if turned:
        log(f'{turned} triangles were oriented against the others: reversed')
    try:
        check_surface(S.F, S.n)
    except ValueError as e:
        raise SystemExit(f'polymobius spherify: {a.input}: {e}')
    if a.method == 'conformal':
        X = conformal(S.V, S.F, balance=not a.no_balance, align=not a.no_align)
    else:
        X = min_distortion(S.V, S.F, align=not a.no_align)
    io.save(a.out, Surface(a.radius * X, S.F))
    flips = int((np.linalg.det(X[S.F]) <= 0).sum())
    d = features.area_distortion(S.V, S.F, X)
    lo, hi = np.percentile(d, [5, 95])
    log(f'sphere: {flips} flipped triangles; area distortion log2(sphere/surface area): median |d| {np.median(np.abs(d)):.2f}, '
        f'5-95% [{lo:.2f}, {hi:.2f}]; shape distortion log2(largest/smallest stretch): median '
        f'{np.median(features.shape_distortion(S.V, S.F, X)):.2f}')
    for name, path in (('sulc', a.sulc), ('curv', a.curv), ('hull_depth', a.hull)):
        if path:
            io.save_data(path, getattr(features, name)(S.V, S.F))
    log(f'{time.time() - t0:.1f} s; wrote ' + ', '.join(str(x) for x in (a.out, a.sulc, a.curv, a.hull) if x))
    if flips:
        print(f'polymobius spherify: WARNING: {flips} triangles of the sphere are flipped, so the map is not one-to-one there; '
              f'{a.out} should not be used for registration as is (exit status 2)', file=sys.stderr, flush=True)
        sys.exit(2)



def cmd_remesh(a):
    from .remesh import carry, quality, remesh
    from .spherify import orient
    t0, S = time.time(), io.load(a.input)
    log = (lambda s: print(s, flush=True)) if not a.quiet else (lambda s: None)
    thin = lambda V, F: f'{len(V)} vertices, {100 * (quality(V, F) < 20).mean():.1f}% of the triangles with an angle below 20 degrees'
    S.F, _ = orient(S.F)
    log(f'{a.input}: {thin(S.V, S.F)}')
    try:
        maps = [(io.load_labels(p) if io.is_labels(p) or labels else (io.load_data(p), None), io.is_labels(p) or labels, p, out)
                for x, labels in ((a.map, False), (a.labels, True)) for p, out in x or []]
        for (v, _), _, p, _ in maps:
            if v.ndim != 1 or len(v) != S.n:
                raise ValueError(f'{p}: {"x".join(map(str, v.shape))} values for {S.n} vertices')
        V, F, place, distance = remesh(S.V, S.F, a.vertices)
    except ValueError as e:
        raise SystemExit(f'polymobius remesh: {e}')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    io.save(a.out, Surface(V, F))
    for (v, table), labels, _, out in maps:
        x = carry(v, S.F, place, labels)
        io.save_labels(out, x, table) if labels else io.save_data(out, x)
    log(f'{a.out}: {thin(V, F)}; distance to the original surface: 99% below {distance[0]:.3g}, at most {distance[1]:.3g}\n{time.time() - t0:.1f} s')


def cmd_gui(a):
    from .gui import serve
    try:
        engine = engines.get(a.engine) if a.engine or engines.available() else None   # without any, all but the registration
    except ImportError as e:
        raise SystemExit(f'polymobius gui: {e}')
    if engine:
        engine.threads(a.threads)
    serve(a.host, a.port, engine=engine and engines.name(engine), browser=not a.no_browser)


def parser():
    p = argparse.ArgumentParser(prog='polymobius', description='Spherical registration of cortical and other closed surfaces using polymöbius transformations.')
    p.add_argument('--version', action='version', version=f'polymobius {__version__}')
    sub = p.add_subparsers(dest='cmd', required=True)

    r = sub.add_parser('register', help='register a moving sphere to a reference sphere',
                       usage='polymobius register -r SPHERE -m SPHERE -rf MAP -mf MAP -o DIR [options]',
                       description='Register the moving sphere to the reference sphere, driven by feature maps (sulcal depth, '
                                   'curvature, ...).',
                       epilog='Outputs in DIR: mov_on_ref.* (the moving mesh, each vertex moved to its corresponding point on '
                              'the reference sphere, radius 100), ref_on_mov.* (the converse), mov_MAP_on_ref.* (each '
                              'moving map resampled on the reference vertices), transform.npz or velocity.npz (see --output), '
                              'mobius.npz and rotation.npz (the global Möbius transformation and the rotation alone) and '
                              'registration.json (settings, times, correlations, convergence).')
    q = r.add_argument_group('inputs and output')
    q.add_argument('-r', '--reference', required=True, metavar='SPHERE',
                   help='reference sphere (FreeSurfer surface, GIFTI, VTK/VTP, PLY or OBJ)')
    q.add_argument('-m', '--moving', required=True, metavar='SPHERE', help='moving sphere')
    q.add_argument('-o', '--out', required=True, metavar='DIR', help='output directory')
    q.add_argument('-rf', '--reference-feature', action='append', metavar='MAP',
                   help='a feature map of the reference sphere (FreeSurfer curv format, GIFTI, or text with one value per vertex), '
                        'e.g. its sulc; repeat for several features')
    q.add_argument('-mf', '--moving-feature', action='append', metavar='MAP',
                   help='the same feature map of the moving sphere; the -rf and -mf maps are paired in the order given. Without '
                        '-rf/-mf, the features of the configuration (sulc) are read from the point data of the sphere files')
    q.add_argument('-w', '--weight', nargs='+', type=float, metavar='W', help='one weight per feature, in the order of -rf/-mf '
                                                                              '(default: 1 each)')
    q.add_argument('-rmask', '--reference-mask', metavar='MASK', help='part of the reference sphere to use, such as the cortex without the medial wall: a FreeSurfer '
                                                                       'label (cortex.label), or a map that is 0 at the vertices to leave out. The rest follows its border smoothly')
    q.add_argument('-mmask', '--moving-mask', metavar='MASK', help='the same for the moving sphere; the maps are compared only where both masks are')
    q.add_argument('--output', choices=('transform', 'velocity', 'both'), default='transform',
                   help='write the transformation (transform.npz, default), its velocity (velocity.npz, for polymobius logeuclidean), '
                        'or both; polymobius transform takes either')
    q.add_argument('--format', metavar='EXT', help='extension of the output meshes, e.g. .vtk or .surf.gii (default: that of the moving '
                                                  'sphere; FreeSurfer format for a file without extension)')
    q = r.add_argument_group('method')
    q.add_argument('--variant', choices=cfgmod.VARIANTS, help='A: the generators of the blocks are blended with a wide kernel; B: a Möbius transformation is fitted to each neighbourhood of blocks (default: B)')
    q.add_argument('--engine', choices=engines.NAMES, help='library that runs the registration: jax (default if JAX is installed) or torch')
    q.add_argument('--metric', choices=tuple(METRICS), help='similarity of the maps: cc, correlation (default); cc2, squared correlation, '
                                                            'if the contrast may be inverted; mse, squared differences, for maps in the same units')
    g = q.add_mutually_exclusive_group()
    g.add_argument('--symmetric', dest='symmetric', action='store_true', default=None,
                   help='move both spheres halfway, so that swapping them gives the inverse transformation (default)')
    g.add_argument('--forward', dest='symmetric', action='store_false', help='deform the moving sphere only')
    g = q.add_mutually_exclusive_group()
    g.add_argument('--mobius', action='store_true', help='global Möbius transformation only (rotation search and the global level)')
    g.add_argument('--rigid', action='store_true', help='rotation only (rotation search)')
    g.add_argument('--levels', type=int, metavar='N', help='run only the first N levels of the configuration')
    q.add_argument('-c', '--config', metavar='TOML', help='configuration file; keys it lacks are taken from the default configuration')
    q = r.add_argument_group('computation')
    q.add_argument('--device', default='cpu', choices=('cpu', 'gpu', 'cuda'), help='default: cpu')
    q.add_argument('--float32', action='store_true', help='single precision, faster, above all on a GPU (default: double)')
    q.add_argument('--threads', type=int, metavar='N', help='CPU threads (default: the choice of the engine)')
    q.add_argument('-q', '--quiet', action='store_true', help='print nothing')
    r.set_defaults(func=cmd_register)

    ap = sub.add_parser('transform', help='resample maps or labels, or move a sphere, with a saved transform',
                        usage='polymobius transform -t TRANSFORM -r SPHERE -m SPHERE (-mf MAP | -rf MAP) -o MAP [--labels]\n'
                              '       polymobius transform -t TRANSFORM -i SPHERE -o SPHERE [--inverse]',
                        description='Resample a map of one sphere on the vertices of the other (first form), or move the vertices of a '
                                    'sphere (second form), with the transform of polymobius register. Formats follow the extensions.')
    ap.add_argument('-t', '--transform', required=True, metavar='TRANSFORM', help='transform.npz, velocity.npz, mobius.npz or rotation.npz written by polymobius '
                                                                                        'register, or the output of polymobius logeuclidean or exponentiate')
    ap.add_argument('-o', '--out', required=True, metavar='FILE', help='output map or sphere')
    ap.add_argument('-r', '--reference', metavar='SPHERE', help='reference sphere given to polymobius register')
    ap.add_argument('-m', '--moving', metavar='SPHERE', help='moving sphere given to polymobius register')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('-mf', '--moving-feature', metavar='MAP', help='map of the moving sphere, to resample on the reference')
    g.add_argument('-rf', '--reference-feature', metavar='MAP', help='map of the reference sphere, to resample on the moving sphere')
    g.add_argument('-i', '--input', metavar='SPHERE', help='sphere to move: in the reference space, its vertices go to their corresponding '
                                                           'points on the moving sphere')
    ap.add_argument('--labels', action='store_true', help='the map holds integer labels, not to be interpolated (automatic for .annot '
                                                          'and .label.gii, whose output keeps the same format)')
    ap.add_argument('--inverse', action='store_true', help='with -i: a sphere in the moving space, moved to the reference')
    ap.set_defaults(func=cmd_transform)

    le = sub.add_parser('logeuclidean', help='mean, sum, scaling and inverse of transformations through their velocities',
                        usage='polymobius logeuclidean -i VELOCITY [VELOCITY ...] (--mean | --sum | --scale S | --inverse) [-w W ...] -o VELOCITY',
                        description='Log-Euclidean operations on transformations, done on their velocities (polymobius register '
                                    '--output velocity). The result is a velocity, which polymobius transform takes as a transform. For --mean '
                                    'and --sum, all the registrations must have the same reference sphere.')
    le.add_argument('-i', '--input', required=True, nargs='+', metavar='VELOCITY', help='velocities (a transform.npz is converted first)')
    g = le.add_mutually_exclusive_group(required=True)
    g.add_argument('--mean', action='store_true', help='mean transformation')
    g.add_argument('--sum', action='store_true', help='sum of the velocities')
    g.add_argument('--scale', type=float, metavar='S', help='fraction or multiple of a transformation, e.g. 0.5 for halfway')
    g.add_argument('--inverse', action='store_true', help='inverse transformation, from the moving to the reference sphere')
    le.add_argument('-w', '--weight', nargs='+', type=float, metavar='W', help='one weight per input, for --mean (normalised by their sum) '
                                                                             'and --sum (default: 1 each)')
    le.add_argument('-o', '--out', required=True, metavar='VELOCITY', help='output velocity')
    le.set_defaults(func=cmd_logeuclidean)

    ex = sub.add_parser('exponentiate', help='transformation of a velocity',
                        usage='polymobius exponentiate -i VELOCITY -o TRANSFORM',
                        description='Integrate a velocity (from polymobius register --output velocity or polymobius logeuclidean) into its '
                                    'transformation, in both directions, for polymobius transform.')
    ex.add_argument('-i', '--input', required=True, metavar='VELOCITY', help='velocity')
    ex.add_argument('-o', '--out', required=True, metavar='TRANSFORM', help='output transformation')
    ex.set_defaults(func=cmd_exponentiate)

    sp = sub.add_parser('spherify', help='map of a closed genus-0 surface to the sphere, and its feature maps',
                        usage='polymobius spherify -i SURFACE -o SPHERE [-sulc FILE] [-curv FILE] [-hull FILE] [options]',
                        description='Map a closed genus-0 surface (e.g. a white surface) to the sphere, and compute its '
                                    'feature maps for polymobius register. The sphere has the vertices and triangles of the surface, in the '
                                    'same order; each map has one value per vertex, in that order. Formats follow the extensions: '
                                    'FreeSurfer (no extension), GIFTI (.gii), VTK/VTP, PLY or OBJ for meshes; FreeSurfer curv format '
                                    '(no extension), GIFTI (.gii) or text (.txt, .csv) for maps. The surface must be closed, connected '
                                    'and of genus 0; triangles oriented against the others are reversed. Exit status 2 if triangles of the sphere are flipped (the '
                                    'outputs are still written, for inspection).')
    sp.add_argument('-i', '--input', required=True, metavar='SURFACE', help='surface to map (FreeSurfer, GIFTI, VTK/VTP, PLY or OBJ)')
    sp.add_argument('-o', '--out', required=True, metavar='SPHERE', help='output sphere')
    sp.add_argument('-sulc', '--sulc', metavar='FILE', help='write the sulcal depth of the surface (positive in sulci)')
    sp.add_argument('-curv', '--curv', metavar='FILE', help='write the mean curvature of the surface (positive in sulci)')
    sp.add_argument('-hull', '--hull', metavar='FILE', help='write the convex-hull depth of the surface (relative to the radius of the hull)')
    sp.add_argument('--method', choices=('conformal', 'min_distortion'), default='conformal',
                    help='conformal (default): keeps the shapes, not the areas; min_distortion: least distortion of both together, slower')
    sp.add_argument('--radius', type=float, default=100, help='radius of the sphere (default 100, as FreeSurfer and MSM)')
    sp.add_argument('--no-balance', action='store_true', help='conformal: do not apply the Möbius transformation that centres the area of the sphere')
    sp.add_argument('--no-align', action='store_true', help='do not rotate the sphere to the orientation of the surface')
    sp.add_argument('-q', '--quiet', action='store_true', help='print nothing')
    sp.set_defaults(func=cmd_spherify)

    rm = sub.add_parser('remesh', help='even triangulation of a surface, for meshes with thin triangles',
                        usage='polymobius remesh -i SURFACE -o SURFACE [--vertices N] [-map IN OUT] [-labels IN OUT] [options]',
                        description='Replace the triangles of a closed genus-0 surface by even ones, with the vertices on the same surface, and carry '
                                    'its maps over. Holes, handles and separate pieces are not repaired. Formats follow the extensions.')
    rm.add_argument('-i', '--input', required=True, metavar='SURFACE', help='surface to remesh (FreeSurfer, GIFTI, VTK/VTP, PLY or OBJ)')
    rm.add_argument('-o', '--out', required=True, metavar='SURFACE', help='output surface')
    rm.add_argument('--vertices', type=int, metavar='N', help='approximate number of vertices (default: as many as the input)')
    rm.add_argument('-map', '--map', nargs=2, action='append', metavar=('IN', 'OUT'), help='map of the input, written for the output; repeat for several')
    rm.add_argument('-labels', '--labels', nargs=2, action='append', metavar=('IN', 'OUT'), help='the same for integer labels, which are not interpolated')
    rm.add_argument('-q', '--quiet', action='store_true', help='print nothing')
    rm.set_defaults(func=cmd_remesh)

    gu = sub.add_parser('gui', help='graphical interface in the web browser', usage='polymobius gui [options]',
                        description='Load, spherify and register surfaces and inspect the result in the web browser. The server runs on this '
                                    'machine until Ctrl-C; only the link it prints gives access to it.')
    gu.add_argument('--port', type=int, default=8050, help='default: 8050, or the next free one')
    gu.add_argument('--host', default='127.0.0.1', help='address to listen on (default: 127.0.0.1, this machine only)')
    gu.add_argument('--engine', choices=engines.NAMES, help='jax (default if JAX is installed) or torch')
    gu.add_argument('--threads', type=int, metavar='N', help='CPU threads (default: the choice of the engine)')
    gu.add_argument('--no-browser', action='store_true', help='print the link without opening the browser')
    gu.set_defaults(func=cmd_gui)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        a.func(a)
    except FileNotFoundError as e:
        raise SystemExit(f'polymobius {a.cmd}: {e.filename or e}: no such file')
    except io.ReadError as e:
        raise SystemExit(f'polymobius {a.cmd}: {e}')


if __name__ == '__main__':
    main()
