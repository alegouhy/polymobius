"""Python script that repeats what was done in the graphical interface."""
import pprint

from .. import __version__, config as cfgmod

ROLES = {'reference': 'ref', 'moving': 'mov'}
FORMATS = dict(mesh={'': 'FreeSurfer', '.surf.gii': 'GIFTI', '.vtk': 'VTK', '.vtp': 'VTP', '.ply': 'PLY', '.obj': 'OBJ'},
               map={'': 'FreeSurfer', '.shape.gii': 'GIFTI', '.func.gii': 'GIFTI', '.txt': 'Text', '.csv': 'CSV'})   # extensions the files can be saved with


def map_ext(ext):
    """Extension of the maps written with meshes of the given extension."""
    return {'': '', '.gii': '.shape.gii', '.surf.gii': '.shape.gii'}.get(ext, '.txt')


def formats(ext, chosen=None):
    """Extensions of the meshes and of the maps to save: the chosen ones, by default those that go with a surface loaded with the extension ext."""
    out = dict(mesh='.surf.gii' if ext == '.gii' else ext, map=map_ext(ext)) | (chosen or {})
    for k, e in out.items():
        if e not in FORMATS.get(k, {}):
            raise ValueError(f'unknown format: {k} {e}')
    return out


def safe(name):
    return ''.join(c if c.isalnum() or c in '._-' else '_' for c in name).lstrip('.') or 'map'


def carried(src):
    """Whether a map comes from the triangles before a remeshing."""
    return len(src) > dict(file=3, surface=2, computed=3)[src[0]]


def _file(src):
    _, path, uploaded, *_ = src
    return f'folder / {path!r}' if uploaded else repr(path)


def _call(f, x, options):
    return f'{"features" if f == "wese" else "pm"}.{f}({x}.V, {x}.F' + ''.join(f', {k}={v!r}' for k, v in options.items()) + ')'


def _scale(s):
    return '' if s.radius == 1 else f'{s.radius:.12g} * '


def _subject(role, s, src, mesh, map, regions=False, masked=False):
    """Lines that build the sphere of a surface with its maps, and those that write what is computed."""
    v, x = ROLES[role], f'{ROLES[role]}_surface'
    n, old = src['remesh'], f'{v}_original'
    first = old if n else x
    maps = {k: f'pm.load_data({_file(m)})' if m[0] == 'file' else f'{first}.data[{m[1]!r}]' if m[0] == 'surface' else _call(m[1], x, m[2])
            for k, m in src['maps'].items()}
    before = {k: m for k, m in maps.items() if n and carried(src['maps'][k])}   # on the original triangles
    maps = {k: f'pm.carry({old}.data[{k!r}], {old}.F, place)' if k in before else m for k, m in maps.items()}
    data = '{' + ''.join(f'\n    {n!r}: {m},' for n, m in maps.items()) + ('\n}' if maps else '}')
    origin = src['surface']
    lines = [f'# {role}', f'{first} = ' + (f'pm.Surface(example()[0][{origin[1]}], example()[1])' if origin[0] == 'example' else f'pm.load({_file(origin)})'), f'{first}.F, _ = orient({first}.F)']
    if n:
        lines += [f'{old}.data[{k!r}] = {m}' for k, m in before.items() if m != f'{old}.data[{k!r}]']
        lines += [f'V, F, place, _ = pm.remesh({old}.V, {old}.F, vertices={n})', f'{x} = pm.Surface(V, F)']
    mask = src.get('mask') if masked else None
    if src['labels'] and (regions or (mask and mask[0] == 'regions')):
        there = n is not None and carried(src['labels'])
        lines.append(f'{old if there else v}_regions, {v}_table = pm.io.load_labels({_file(src["labels"])})')
        lines += [f'{v}_regions = pm.carry({old}_regions, {old}.F, place, labels=True)'] * there
    back = f'pm.carry({v}_mask, {x}.F, pm.places({old}.V, {old}.F, {x}.V, {x}.F), labels=True)'
    if mask and mask[0] == 'regions':
        left = [int(k) for k, (name, _) in s.legend.items() if name in mask[1]]
        lines.append(f'{v}_mask = ~np.isin({v}_regions, {left})   # without {", ".join(name or "what has no label" for name in mask[1])}')
        lines += [f'{old}_mask = ' + (f'~np.isin({old}_regions, {left})' if carried(src['labels']) else back)] * bool(n)
    elif mask:
        lines.append(f'{old if len(mask) > 4 else v}_mask = {"~" * mask[3]}pm.load_mask({_file(mask[:3])}, {old if len(mask) > 4 else x}.n)')
        lines += [f'{v}_mask = pm.carry({old}_mask, {old}.F, place, labels=True)' if len(mask) > 4 else f'{old}_mask = {back}'] * bool(n)
    sphere, save = src['sphere'], []
    if sphere is None:
        lines.append(f'{v} = pm.Surface({x}.V, {x}.F, {data})   # no sphere yet')
    else:
        V = f'{x}.V' if sphere[0] == 'surface' else f'pm.load({_file(sphere)}).V' if sphere[0] == 'file' else _call(sphere[1], x, {})
        lines.append(f'{v} = pm.Surface({V}, {x}.F, {data}).unit()')
        if sphere[0] == 'computed':
            save.append(f"pm.save(out / '{role}_sphere{mesh}', pm.Surface({_scale(s)}{v}.V, {v}.F))")
        if n:
            lines.append(f'{old}_sphere = pm.Surface(pm.carry({v}.V, {v}.F, pm.places({old}.V, {old}.F, {x}.V, {x}.F)), {old}.F).unit()   # its original vertices')
            save += [f"pm.save(out / '{role}_surface{mesh}', {x})", f"pm.save(out / '{role}_original_vertices_sphere{mesh}', pm.Surface({_scale(s)}{old}_sphere.V, {old}.F))"]
    save += [f"pm.save_data(out / {f'{role}_{safe(n)}{map}'!r}, {v}.data[{n!r}])" for n, m in src['maps'].items() if m[0] == 'computed']
    return lines, save


def _settings(config, info):
    """Lines that build the configuration of the registration."""
    if config == cfgmod.load():
        lines = ['cfg = config.load()   # the default settings']
    else:
        lines = ['cfg = ' + pprint.pformat(config, sort_dicts=False, width=120)]
    changed, chosen = info['changed_settings'], info['transformations']
    ini = "cfg['init']" if 'init' in config else "cfg.setdefault('init', {})"
    if ('rotation' in chosen) != config.get('init', {}).get('search', True):
        lines.append(f"{ini}['search'] = {'rotation' in chosen}")
    if 'max_angle' in changed:
        lines.append(f"{ini}['max_angle'] = {changed['max_angle']!r}")
    lines += [f"cfg['levels'][{k.split()[1]}].update({', '.join(f'{a}={b!r}' for a, b in lv.items())})" for k, lv in changed.items() if k.startswith('level ')]
    if not changed.get('fold_guard', True):
        lines += ["for level in cfg['levels']:", "    level['fold_guard'] = False"]
    run = [i for i, lv in enumerate(config['levels']) if i in info['polymobius_levels'] or (lv.get('global') and 'mobius' in chosen)]
    if len(run) < len(config['levels']):
        lines.append(f"cfg['levels'] = [cfg['levels'][i] for i in {run}]   # the levels to run")
    return lines


def script(subjects, config, result, chosen=None, k=3):
    """The script, from the surfaces loaded (with the sources of their spheres and maps) and the registration, if any;
    chosen: formats of the files it writes, for each surface and for the result; k: size of the patches of the patch correlations."""
    chosen = chosen or {}
    src = {r: s.source for r, s in subjects.items() if s}
    if not src:
        raise ValueError('load a surface first')
    q = result or {}
    for r, then in q.get('source', {}).items():   # as they were for the registration, with the maps added since
        new = {n: m for n, m in src[r]['maps'].items() if n not in then['maps'] and m not in then['maps'].values()}
        src[r] = {**src[r], 'maps': {**then['maps'], **new}, **({'mask': then['mask']} if q['info'].get('masks') else {})}
    parts = {r: _subject(r, subjects[r], x, **formats(subjects[r].ext, chosen.get(r)), regions=bool(q), masked=bool(q)) for r, x in src.items()}
    has = {r: bool(q) and bool(src.get(r, {}).get('mask')) for r in ROLES}
    masks = '(' + ', '.join(f'{ROLES[r]}_mask' if has[r] else 'None' for r in ROLES) + ')'
    files = [m for x in src.values() for m in (x['surface'], x['sphere'], *x['maps'].values(), x['labels'] if q else None, x.get('mask') if q else None) if m] + ([q['file']] if 'file' in q else [])
    body, save = [], [line for _, s in parts.values() for line in s]
    if any(m[0] == 'file' and m[2] for m in files):
        body += ["folder = Path('.')   # to set: the folder of the files that were chosen in the browser", '']
    for lines, _ in parts.values():
        body += lines + ['']
    if q:
        info = q['info']
        if q['saved']:
            body += ['# registration', *_settings(config, info),
                     f"r = pm.register(ref, mov, variant={q['registration'].variant!r}, metric={q['registration'].metric!r}, symmetric={q['registration'].symmetric}, config=cfg, features={q['features']!r}, weights={q['weights']!r},",
                     f"                engine={info['engine']!r}, dtype={info['dtype']!r}, device={info['device']!r},{f' masks={masks},' if info.get('masks') else ''} log=print)", "T = r.transform.to('cpu', 'float64')", '']
            save += ["T.save(out / 'transform.npz')", "pm.Velocity.from_transform(T).save(out / 'velocity.npz')"]
            save += [f"r.{n}.to('cpu', 'float64').save(out / '{n}.npz')" for n in ('rotation', 'mobius') if n in q['stages']]
        else:
            body += ['# saved registration', f"T = pm.load_transform({_file(q['file'])}).to('cpu', 'float64')", '']
        mesh, map = formats(subjects['moving'].ext, chosen.get('result')).values()
        save += [f"pm.save(out / 'mov_on_ref{mesh}', pm.Surface({_scale(subjects['reference'])}T.inverse(mov.V), mov.F))",
                 f"pm.save(out / 'ref_on_mov{mesh}', pm.Surface({_scale(subjects['moving'])}T(ref.V), ref.F))"]
        save += [f"pm.save(out / '{a}_original_vertices{mesh}', pm.Surface({_scale(subjects[r])}{f}({v}_original_sphere.V), {v}_original.F))"
                 for s, v, r, f, a in (('moving', 'mov', 'reference', 'T.inverse', 'mov_on_ref'), ('reference', 'ref', 'moving', 'T', 'ref_on_mov')) if src[s]['remesh']]
        for a, b, move in (('reference', 'moving', 'T'), ('moving', 'reference', 'T.inverse')):   # each surface on the other
            v, w = ROLES[a], ROLES[b]
            for end, S, X in [('', f'{v}_surface', v)] + [('_original_vertices', f'{v}_original', f'{v}_original_sphere')] * bool(src[a]['remesh']):
                carry = lambda x, more='': f"pm.transfer(T, {x}, {f'{X}, mov' if v == 'ref' else f'ref, {X}, inverse=True'}{more})"
                save += [f"pm.save_data(out / {f'{w}_{safe(n)}_on_{v}{end}{map}'!r}, {carry(f'{w}.data[{n!r}]')})" for n in src[b]['maps']]
                save += [f"pm.io.save_labels(out / f'{w}_regions_on_{v}{end}{{{w}_table[0]}}', {carry(f'{w}_regions', ', labels=True')}, {w}_table)"] * bool(src[b]['labels'])
                own = [n for n, m in src[a]['maps'].items() if n in src[b]['maps'] and (S == f'{v}_surface' or carried(m))]
                if own and any(has.values()):
                    mask = [f'{y}_mask' if has[r] else 'None' for y, r in ((S if S.endswith('original') else v, a), (w, b))]
                    save.append(f"used = masks.used({', '.join(mask)}, Locator({w}.V, {w}.F), {move}({X}.V))")
                save += [f"pm.save_data(out / {f'{v}_{safe(n)}_patch_corr_k{k}{end}{map}'!r}, pm.patch_correlation({X}.F, {S if end else X}.data[{n!r}], {carry(f'{w}.data[{n!r}]')}, k={k}{', used=used' if any(has.values()) else ''}))" for n in own]
                save += [f"match = {carry(f'{w}_surface.V')}", f"pm.save(out / '{w}_surf_on_{v}_vertices{end}{mesh}', pm.Surface(match, {S}.F))",
                         f"pm.save_data(out / '{v}_logdetJ{end}{map}', math.log(2) * features.area_distortion({X}.V, {X}.F, {move}({X}.V)))",
                         f"pm.save_data(out / '{v}_grad_logdetJ{end}{map}', features.area_change_gradient(100 * {X}.V, {X}.F, {move}({X}.V))[0])",
                         f"pm.save_data(out / '{v}_surf_area_change{end}{map}', features.area_change({S}.V, {S}.F, match))"]
    if save:
        body += ['# outputs', "out = Path('registration')" if q else "out = Path('spheres')", 'out.mkdir(exist_ok=True)', *save]
    text = '\n'.join(body).rstrip() + '\n'
    head = ['import math\n'] * ('math.' in text) + ['from pathlib import Path\n'] * ('Path(' in text) + ['import numpy as np'] * ('np.' in text) + ['import polymobius as pm'] \
        + ['from polymobius import ' + ', '.join(m for m, there in (('config', 'config.load()'), ('features', 'features.'), ('masks', 'masks.used(')) if there in text)] * any(x in text for x in ('config.load()', 'features.', 'masks.used(')) \
        + ['from polymobius.gui.example import example'] * ('example()' in text) + ['from polymobius.sampling import Locator'] * ('Locator(' in text) + ['from polymobius.spherify import orient']
    return f'"""Steps done with the graphical interface of polymöbius {__version__}."""\n' + '\n'.join(head) + '\n\n' + text
