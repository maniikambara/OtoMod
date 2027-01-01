"""OtoMod workflow: inspect -> build. Used by the GUI, or directly: python -m core.engine project.json [inspect or build]"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile, time, unicodedata
import warnings; warnings.filterwarnings('ignore')
from .base import *
from .source import Source
from .example import Example
from .skeleton import Skeleton, BODY_TYPES
from .assemble import Assembly, guess_kinds, KINDS, DEFAULTS
from . import texture as tk, writer, preview, originals, face_shape, finish, quality
from .face_shape import find_opening
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEXTURE_DEFAULTS = dict(folds=.8, shadow=.55, saturation=1.05, bloom=.55, skin=1.0, hair_shine=.28, makeup=.9, metal=True, tone=1.0, soft=0.0)


def find_blender():
    import glob
    k = [shutil.which('blender'), *sorted(glob.glob(r'C:\Program Files\Blender Foundation\Blender*\blender.exe'), key=lambda f: [int(x) for x in re.findall(r'\d+', f)], reverse=True)]; return next((x for x in k if x), None)


def skin_tone(at): return 1 - (1 - at['tone']) * .5   # skin darkens half as much as cloth, or it turns grey


def latin(x):
    """name in plain letters for files and the .ini: accents go, other scripts get a short code"""
    y = re.sub(r'[^A-Za-z0-9 ]+', ' ', unicodedata.normalize('NFKD', x).encode('ascii', 'ignore').decode()).strip(); return y or 'Mod ' + hashlib.md5(x.encode()).hexdigest()[:6]


def safe_name(p): return p.get('name') or '-'.join(latin(p[k]).replace(' ', '').lower() for k in ('mod', 'genshin'))


def _check_project(p):
    for k, n in (('model', 'Source model (.glb, .fbx or .zip)'), ('example', 'Example mod folder'), ('genshin', 'Genshin character name'), ('mod', 'Mod character name')):
        if not p.get(k): raise ModError(f'{n} is empty.')
    if not os.path.isfile(p['model']): raise ModError('Model file not found: ' + p['model'])
    if not os.path.isdir(p['example']): raise ModError('Example mod folder not found: ' + p['example'])
    for k in ('model', 'example', 'work', 'output'):
        if p.get(k): p[k] = os.path.abspath(p[k])
    p.setdefault('origin', 'Honor of Kings'); p['name'] = safe_name(p); p['blender'] = p.get('blender') or find_blender()
    if not p['blender'] or not os.path.isfile(p['blender']): raise ModError('Blender was not found. Enter the location of blender.exe on the Inputs page.')
    return p


from .assemble import EYE_CENTERS
MAIN = ('hand', 'forearm', 'calf', 'foot', 'thigh', 'head', 'neck', 'chest', 'pelvis')


def _fill_missing(b, g, T, log):
    """copy of the example's mesh plus original triangles, only for body, finger and eye bones that no vertex of the example uses"""
    n = b['D'].shape[1]; use = lambda x: x['D'][np.unique(np.concatenate([i['F'] for i in x['image']]))].sum(0); eye = A(EYE_CENTERS[T.body_type])
    wanted = {int(v) for a, v in T.v.items() if a[0] not in ('joint', 'helper')} | set(T.spine) | {q for d in T.fingers.values() for t in d.values() for q in t} | {i for i in range(T.nm) if T.m[i] > .5 and np.linalg.norm(T.c[i] * [np.sign(T.c[i][0]), 1, 1] - eye) < .03}
    mb, mg = use(b), use(g); missing = [i for i in sorted(wanted) if i < n and mb[i] < .5 <= mg[i]]
    if not missing: return b
    share = g['D'][:, missing].sum(1); of = len(b['P']); o = {**b, 'own': of, **{k: np.concatenate([b[k], g[k].astype(b[k].dtype)]) for k in ('P', 'N', 'UV', 'C')}, 'D': np.concatenate([b['D'], np.pad(g['D'], ((0, 0), (0, n - g['D'].shape[1])))]), 'image': [dict(x) for x in b['image']]}
    for x in g['image']:
        F = x['F'][share[x['F']].mean(1) > .3]
        if len(F): y = next((y for y in o['image'] if y['first'] == x['first']), o['image'][0]); y['F'] = np.concatenate([y['F'], F + of])
    log(f'{len(missing)} bones missing in the example mod were filled in from the original {T.name}: {missing[:12]}'); return o


def _whole_neck(b, g, T, log):
    """the game's face ends at the jaw, so neck, jaw and ears must fit it exactly. An example mod whose neck has holes, or that shows none, gets the original's"""
    from .texture import read_image, sample, looks_like_skin
    k = T.H / 1.318; lo, hi = T.T['neck'][1] - .06 * k, T.T['head'][1] + .11 * k; bones = [T.v['neck', ''], T.v['head', '']]; found = []
    for m in (b, g):
        best = None
        for x in m['image']:
            F = x['F']
            if not len(F) or 'Diffuse' not in x['tex']: continue
            c = m['P'][F].mean(1); near = np.where((np.hypot(c[:, 0], c[:, 2] - T.T['neck'][2]) < .125 * k) & (c[:, 1] > lo) & (c[:, 1] < hi) & (m['D'][F][:, :, bones].sum(2).mean(1) > .3))[0]
            if len(near): near = near[looks_like_skin(sample(read_image(x['tex']['Diffuse']), m['UV'][F[near]].mean(1))[:, :3].astype(int))]
            if len(near) < 12: continue
            cp = islands(m['P'], F[near])
            for q in range(min(cp.max() + 1, 6)):
                f = F[near[cp == q]]; v = np.unique(f); share = m['D'][v][:, bones[0]].mean()
                if len(f) < 12 or share < .04 or abs(m['P'][v][:, 0].mean()) > .02 * k: continue   # hair and hat linings have no neck weight
                P = m['P'][f]; area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum() / 2
                if best is None or area > best[2]: best = (x, f, area)
        found.append(best)
    mine, whole = found
    if whole is None: return b
    good = mine is not None and mine[2] > .75 * whole[2]
    of = len(b['P']); n = b['D'].shape[1]; o = {**b, 'own': b.get('own', of), **{q: np.concatenate([b[q], g[q].astype(b[q].dtype)]) for q in ('P', 'N', 'UV', 'C')}, 'D': np.concatenate([b['D'], np.pad(g['D'], ((0, 0), (0, n - g['D'].shape[1])))])}
    if good: o['spare_neck'] = (whole[1] + of, whole[0]['tex']['Diffuse'], T.name); return o   # used only when the example's own cannot be told apart from its outfit
    o['neck_faces'] = whole[1] + of; o['neck_picture'] = whole[0]['tex']['Diffuse']; o['whole_neck'] = True; log(f"The example mod's neck {'has holes (' + format(mine[2] / whole[2], '.0%') + ' of the original surface)' if mine else 'is not visible'}: the original neck, jaw and ears of {T.name} are used"); return o


def _untouched_parts(C, G, log):
    """separate parts of the character that the example leaves alone (veil, mask, eyes): the irises are used for the new model, the rest is hidden, because it would float over it"""
    have = {b['hash']['ib'] for b in C.base}; o = [g for g in G.base if g['hash']['ib'] and g['hash']['ib'] not in have and not re.search('FX', g['name'])]
    for g in o: g['original'] = g; C.base.append(g); C.known_hashes |= {v for v in g['hash'].values() if v}
    if o: log('Separate parts of the original character: ' + ', '.join(g['name'] for g in o))


def read_character(p, log):
    """example mod and skeleton. The example's mesh, weights and face texture are used; original files fill in what it does not have and settle the skin's shadow material and the iris position"""
    kind = p.get('body_type') or None; failed = None
    try: C = Example(p['example'], log)
    except ModError as e: C, failed = None, e
    G, sure = originals.find(C, p['genshin'], log=log)
    if C is None:
        if G is None: raise failed
        log(f'The example mod has no usable mesh ({failed}) Using the original files of {G.name} instead.'); C = G
    if G is None or C is G: R = Skeleton(C, kind, None, log); R.meshes = [R.b, *([R.b] if C is G else [])]; R.skin_material = tk.original_skin_material(G, R) if C is G else None; return C, R
    try: T = Skeleton(G, kind, None, lambda *a: None); T.name = G.name
    except ModError: T = None
    if sure:   # another outfit of the same character has other bones, so only a proven match may fill gaps
        for k, b in enumerate(C.base):
            g = next((g for g in G.base if g['hash']['blend'] == b['hash']['blend'] or g['hash']['ib'] == b['hash']['ib']), None)
            if g is None: continue
            if g['D'].shape[1] > b['D'].shape[1]: b['D'] = np.pad(b['D'], ((0, 0), (0, g['D'].shape[1] - b['D'].shape[1])))
            if not b['hash']['vlr'] and g['hash']['position'] == b['hash']['position']: b['hash']['vlr'] = g['hash']['vlr']; log('Vertex limit hash missing in the example mod: filled in from the original files')
            if T is not None and g is T.b: C.base[k] = _fill_missing(b, g, T, log)
            if T is not None and g is T.b: C.base[k] = _whole_neck(C.base[k], g, T, log)
            old = {q: (b['hash'][q], g['hash'][q]) for q in ('position', 'blend', 'texcoord', 'vlr', 'ib') if b['hash'].get(q) and g['hash'].get(q) and b['hash'][q].lower() != g['hash'][q].lower()}
            if old: log("Warning: the example mod and the original files have different hashes, so one of them belongs to another game version: " + ', '.join(f'{q} {x} / {y}' for q, (x, y) in old.items()) + '. The example is kept. If the mod does not show in the game, use a newer example mod.')
            for x in C.base[k]['image']:
                y = next((y for y in g['image'] if y['first'] == x['first']), None)
                if y and 'NormalMap' in y['tex'] and 'NormalMap' not in x['tex']: x['needs_normal'] = y['tex']['NormalMap']; log(f"{x['name']}: the game uses a NormalMap there and the example does not replace it, so a flat one is added")
            C.base[k]['original'] = g   # the game keeps its own face, so the irises follow the original
        if C.face is None and G.face: C.face = G.face; C.known_hashes |= {G.face['hash']}; log('Face texture missing in the example mod: filled in from the original files')
        C.known_hashes |= {b['hash']['vlr'] for b in C.base if b['hash']['vlr']}
    try: R = Skeleton(C, kind, None, log)
    except ModError as e:
        if not sure or T is None: raise
        R = T; R.b = next((b for b in C.base if b['hash']['blend'] == T.b['hash']['blend'] or b['hash']['ib'] == T.b['hash']['ib']), T.b); log(f'Bones not recognised from the example mesh ({e}) Their names were filled in from the original {G.name}; the mesh is still the example mod.')
    if sure and T is not None:
        for a in (('clavicle', 'L'), ('clavicle', 'R')):   # a clavicle the example does not show clearly is named by the original
            if a in T.v and a not in R.v and T.v[a] not in [v for v in R.v.values() if isinstance(v, (int, np.integer))]: R.v[a] = T.v[a]; R.v['helper', a[1]] = [x for x in R.v['helper', a[1]] if x != T.v[a]]
    if sure: _untouched_parts(C, G, log)
    C.opening = find_opening(C.folder, log)
    R.meshes = [R.b]
    if not sure: log(f'The original {G.name} does not share a hash with the example mod and is not used.'); return C, R
    R.skin_material = tk.original_skin_material(G, T) if T is not None else None
    R.meshes += [g for g in G.base if g['hash']['blend'] == R.b['hash']['blend'] or g['hash']['ib'] == R.b['hash']['ib']]
    other = [' '.join(a).strip() for a in T.v if a[0] in MAIN and R.v.get(a) != T.v[a]] if T is not None else []
    log(f'Mesh and weights: example mod; checked with the original {G.name}' + (f'. Recognised differently there: {", ".join(other)}; the example is kept.' if other else '.')); return C, R


def inspect(p, log=print, progress=lambda f, t: None):
    """read both inputs, recognise bones, guess part kinds and render a preview"""
    p = _check_project(p); progress(.05, 'Reading the source model'); S = Source(p['model'], log, p['blender']); progress(.35, 'Reading the character'); C, R = read_character(p, log); jn = guess_kinds(S, log)
    bg = [dict(no=i, name=b['name'], triangles=len(b['F']), kind=j, image=b['image']) for i, (b, j) in enumerate(zip(S.parts, jn))]; tmp = p['work']; os.makedirs(tmp, exist_ok=True); progress(.6, 'Rendering the preview')
    G = []
    for i, im in enumerate(S.image):
        if im is None: G.append(None); continue
        f = os.path.join(tmp, f'src_{i}.png'); q = im.copy(); q.thumbnail((1024, 1024)); q.save(f); G.append(f)
    it = [dict(P=b['P'], F=b['F'], UV=b['UV'], N=b['N'] if (b['N'] ** 2).sum(1).min() > .5 else normal(b['P'], b['F']), two_sided=True, **({'png': G[b['image']]} if b['image'] is not None and G[b['image']] else {})) for b, j in zip(S.parts, jn) if j != 'skip']; tg = max(np.quantile(i['P'][:, 1], .999) for i in it); preview.render(it, [('a', [0, tg / 2, 0], 0, 0, tg * 1.08), ('b', [0, tg / 2, 0], 90, 0, tg * 1.08), ('c', [0, tg / 2, 0], 180, 0, tg * 1.08)], os.path.join(tmp, 'source.png'), tmp, p['blender'], (460, 760), 3); progress(1, 'Done')
    return dict(body_type=R.body_type, components=[b['name'] for b in C.base], main=R.b['name'], bones=R.summary(), parts=bg, face=C.face['files'] if C.face else [], preview=os.path.join(tmp, 'source.png'))


def build(p, log=print, progress=lambda f, t: None):
    """build the whole mod: folder, zip and preview images"""
    p = _check_project(p); t0 = time.time(); out = p.get('output') or os.path.join(ROOT, 'output'); name = p['name']; X = ''.join(w[:1].upper() + w[1:] for w in latin(p['mod']).split() + latin(p['genshin']).split()); work = p['work']; os.makedirs(work, exist_ok=True); at = {**TEXTURE_DEFAULTS, **{k: v for k, v in p.get('settings', {}).items()}}
    progress(.02, 'Reading the source model'); S = Source(p['model'], log, p['blender']); progress(.08, 'Reading the character'); C, R = read_character(p, log); log(f'Body type: {R.body_type}'); tb = guess_kinds(S, log); jn = p.get('kind') or tb
    old = p['info'].get('parts', []) if p.get('kind') and p.get('info') else []   # a few triangles more or less come from OtoMod's own clean-up
    if len(jn) != len(S.parts) or old and ([x['name'] for x in old] != [b['name'] for b in S.parts] or any(abs(x['triangles'] - len(b['F'])) > max(50, .05 * x['triangles']) for x, b in zip(old, S.parts))): raise ModError('The model has changed since its parts were listed. Press Inspect model again.')
    tk.find_dark_skin(S, jn, log)
    if not any(j == 'body' for j in jn): raise ModError('No part has the kind "Body and outfit".')
    progress(.16, "Fitting the model to the character's body"); assembly = Assembly(S, C, R, jn, {k: v for k, v in p.get('settings', {}).items() if k in DEFAULTS}, log); O = assembly.O; finish.finish(O, R, assembly.k, log); materials = tk.material_table(R, assembly, log); progress(.28, 'Computing shading'); writer.prepare(O, materials); writer.back_faces(O, p['blender'], work, log)
    base = [('Mesh', R.b, [g['name'] for g in R.b['image']])]
    if assembly.iris and not assembly.iris['main']: base.append(('Eyes', assembly.iris['base'], [g['name'] for g in assembly.iris['base']['image']]))
    for o in O: o['draw'] = ('Mesh', assembly.hair_slot['name']) if o['slot'] == 'hair' else ('Mesh', assembly.body_slot['name']) if o['slot'] == 'body' else ('Mesh' if assembly.iris['main'] else 'Eyes', o['slot'].split(':', 1)[1])
    order = lambda o: (o['draw'], o['tex'] in ('Eyes', 'Cap', 'Neck'), o['tex']); O.sort(key=order); writer.ambient_occlusion(O, p['blender'], work); staging = os.path.join(work, name); shutil.rmtree(staging, ignore_errors=True); os.makedirs(staging); progress(.40, 'Writing mesh and weights'); st = writer.export(O, staging, X, base, materials, assembly.a['outline'])
    mat = {}; F = lambda n: os.path.join(staging, f'{X}{n}.dds'); ks, kt = tk.source_skin_color(S, jn), tk.example_skin_color(C, p.get('settings', {}).get('base_face')); kt = A(p['settings']['skin_color'], float) if p.get('settings', {}).get('skin_color') else kt if ks is None else ks;   # the model keeps its own skin tone
    log(f'Model skin color {None if ks is None else ks.astype(int).tolist()} -> used {kt.astype(int).tolist()}'); assembly.skin = (ks, kt); kf = assembly.kf; at['shine_height'] = assembly.eye[1] + .075 * kf; at['head_center'] = [0, assembly.eye[1] + .055 * kf, assembly.eye[2] - .092 * kf]; at['head_scale'] = kf; at['scale'] = assembly.k; at['skeleton'] = R; tex = [t for t in dict.fromkeys(o['tex'] for o in O) if t[0] in 'HO' and t[1:].isdigit()]; hair = A([60., 56, 60])
    for i, t in enumerate(tex):
        progress(.45 + .28 * i / len(tex), f'Texture {i + 1} of {len(tex)}'); c, al, lm, M = tk.part_textures(S, O, t, materials, (ks, kt), at, log); nm = ('Hair' if t[0] == 'H' else 'Outfit') + t[1:]; tk.save_dds(F(nm + 'Diffuse'), c, al); tk.save_dds(F(nm + 'LightMap'), lm[..., :3], lm[..., 3], False); mat[t] = (nm + 'Diffuse', nm + 'LightMap')
        if t[0] == 'H': hair = np.median(c[M] if M.any() else c.reshape(-1, 3), 0)
    progress(.75, 'Skin, iris and face'); ps = lambda n, c, k, al: (tk.save_dds(F(n + 'Diffuse'), tk.flat_color(c), al), tk.save_dds(F(n + 'LightMap'), tk.flat_color(materials[k]['lm'][:3]), materials[k]['lm'][3], False), mat.__setitem__(n, (n + 'Diffuse', n + 'LightMap')))
    if any(o['tex'] == 'Neck' for o in O): ps('Neck', kt * skin_tone(at), 'skin', materials['skin']['alpha'])
    if getattr(assembly, 'neck_picture', None): tk.save_dds(F('NeckDiffuse'), tk.neck_texture(*assembly.neck_picture, kt * skin_tone(at)), materials['skin']['alpha'])
    for t, (c, al, lm) in getattr(assembly, 'extra_textures', {}).items(): tk.save_dds(F(t + 'Diffuse'), c, al); tk.save_dds(F(t + 'LightMap'), lm[..., :3], lm[..., 3], False); mat[t] = (t + 'Diffuse', t + 'LightMap')   # pieces added by hand
    if any(o['tex'] == 'Cap' for o in O): ps('Cap', hair * .72, 'hair', materials['hair']['alpha'])
    if any(o['tex'] == 'Eyes' for o in O):
        g, f = assembly.iris['parts'][0]; uv = assembly.iris['b']['UV'][f].mean(1); l = np.median(tk.sample(tk.read_image(g['tex']['LightMap']), uv), 0) if 'LightMap' in g['tex'] else [0, 255, 0, 0]; al = float(np.median(tk.sample(tk.read_image(g['tex']['Diffuse']), uv)[:, 3])) if 'Diffuse' in g['tex'] else materials['hair']['alpha']; tk.save_dds(F('EyesDiffuse'), tk.iris_texture(assembly, log), al); tk.save_dds(F('EyesLightMap'), tk.flat_color(l[:3]), l[3], False); mat['Eyes'] = ('EyesDiffuse', 'EyesLightMap')
    n = next((f for _, b, _ in base for g in b['image'] if (f := g['tex'].get('NormalMap') or g.get('needs_normal'))), None)
    if n: tk.save_dds(F('NormalMap'), tk.flat_color([128, 128, 128] if np.median(tk.read_image(n)[..., 2]) > 60 else [128, 128, 0]), 255, False)
    at['hair_color'] = hair; at['skin_color'] = (A(at.get('skin_color') or kt, float) * skin_tone(at)).tolist(); w = tk.face_texture(S, C, assembly, at, log)
    if w: tk.save_dds(F('FaceDiffuse'), *w)
    progress(.84, 'Writing .ini and README'); writer.write_ini(staging, X, f'{name}: {p["genshin"]} as {p["mod"]} ({p["origin"]}). XXMI/GIMI, Global client.', C, base, st, mat, bool(w)); C.original_iris = bool(assembly.iris) and assembly.iris['b'] is not assembly.iris['base']; writer.write_readme(staging, p, S, C); face_shape.write(staging, X, C.opening) if getattr(C, 'opening', None) else None; os.makedirs(out, exist_ok=True); zf = os.path.join(out, name + '.zip'); quality.report(O, R, assembly.k, log)
    progress(.87, 'Rendering the result'); pr = []   # before the zip is replaced, so a cancelled build leaves the old one alone
    try: pr = render_result(O, R, mat, F, work, p['blender'], p.get('angles'), assembly)
    except (ModError, OSError, subprocess.SubprocessError) as e: log(f'The preview pictures could not be rendered ({e}) The mod itself is not affected.')
    progress(.95, 'Packing and verifying the zip')
    if os.path.isfile(zf): backup = os.path.join(work, 'backups'); os.makedirs(backup, exist_ok=True); shutil.copy2(zf, os.path.join(backup, time.strftime(f'{name}_%Y%m%d_%H%M%S.zip')))
    facts = writer.pack_and_verify(staging, zf, name, X, C, base); log('Zip verified: ' + ', '.join(f'{k} {v}' for k, v in facts.items())); shutil.rmtree(staging, ignore_errors=True); progress(1, f'Finished in {time.time() - t0:.0f} seconds')
    return dict(zip=zf, info=facts, preview=pr, O=O, R=R, assembly=assembly)


def render_result(O, R, mat, F, work, blender, angles=None, assembly=None):
    """render the result; the face shown is a stand-in from the source model because the real face mesh lives in the game"""
    png = {}
    for t, (d, _) in mat.items():
        f = os.path.join(work, f'result_{d}.png'); im = Image.open(F(d)).convert('RGB'); im = im if t == 'Eyes' or t[0] in 'HO' else im.resize((64, 64)); im.save(f, compress_level=1); png[t] = f
    kl = lambda o: (.92, .74, .70) if o['material_class'] == 'skin' else (.74, .72, .86); al = lambda o: np.full(len(o['P']), .35 * min(o['alpha'], 1)) * o.get('edge', 1.); it = [dict(P=o['P'] - ([0, 0, .003] if o['tex'] == 'Eyes' and any(j == 'face' for j in assembly.kind) else [0, 0, 0]), F=o['F'], UV=o['UV'], N=o['n'], png=png[o['tex']], width=al(o), ao=.5 + .5 * o['ao'], shade=kl(o)) for o in O]; facial = _stand_in_face(assembly, work); it += facial; h = max(np.quantile(o['P'][:, 1], .999) for o in O); c = (h - .04) / 2; b = (h + .04) * 1.06; m = R.T['head'][1] + .05
    V = [('a', [0, c, 0], 0, 0, b), ('b', [0, c, -.1], 90, 0, b), ('c', [0, c, 0], 180, 0, b), ('d', [0, c, 0], 40, 5, b)]; r = [os.path.join(work, x + '.png') for x in ('result', 'result_head', 'result_run')]; preview.render(it, angles or V, r[0], work, blender)
    if angles: return r[:1]
    preview.render(it, [('a', [0, m, 0], 0, 0, .62), ('b', [0, m, 0], 90, 0, .62), ('c', [0, m, 0], 180, 0, .62), ('d', [0, m, 0], -45, 5, .62)], r[1], work, blender, (560, 560)); q = []
    M, B = preview.run_pose(R); q += facial
    for o, i in zip(O, it):
        if o['draw'][0] != 'Mesh': q.append(i); continue   # parts with their own bones, such as separate eyes, sit still in this pose
        k = o['i'], o['w']; P = np.einsum('nk,nkab,nb->na', k[1], M[k[0]], o['P']) + np.einsum('nk,nka->na', k[1], B[k[0]]); q.append(dict(i, P=P, N=normal(P, o['F'])))
    preview.render(q, V, r[2], work, blender); return r


def _whites_back(assembly, P, F, color):
    """preview only: the model's own eye whites lie where the character's irises are, so they are set behind them"""
    c = P[F].mean(1); near = np.minimum(np.linalg.norm(c - assembly.eye, axis=1), np.linalg.norm(c - assembly.eye * [-1, 1, 1], axis=1)) < .045; white = near & (color[:, :3].min(1) > 215) & (np.ptp(color[:, :3], axis=1) < 16); cp = islands(P, F); n = np.bincount(cp); k = np.where(np.bincount(cp, white, len(n)) > .5 * n)[0]; P = P.copy(); P[np.unique(F[np.isin(cp, k)])] -= [0, 0, .009]; return P


def _stand_in_face(assembly, work):
    o = []
    for b, j in zip(assembly.S.parts, assembly.kind) if assembly else ():
        if j == 'face' and b['image'] is not None and len(b['F']) > 400:
            f = os.path.join(work, f'face_{b["image"]}.png'); im = np.asarray(assembly.S.image[b['image']]).astype(float); q = np.concatenate([tk.point_colors(im, x['UV'][x['F']].mean(1)) for x, y in zip(assembly.S.parts, assembly.kind) if y == 'face' and x['image'] == b['image'] and len(x['F'])]); q = q[tk.looks_like_skin(q, True)]; r = assembly.skin[1] / np.median(q, 0) if len(q) > 40 else np.ones(3); w = (np.clip((im[..., 0] - 70) / 110, 0, 1) * np.clip((im[..., 0] - im[..., 2]) / 24, 0, 1))[..., None]; c = im * (1 + (r - 1) * w); im = c * np.minimum(1, 246 / np.maximum(c.max(-1, keepdims=True), 1)); Image.fromarray(np.clip(im, 0, 255).astype('u1')).save(f, compress_level=1); P = assembly.head(b['P']); F = b['F']; mt = A([a == 'eye' for a, _ in assembly.S.meaning]); F = F[b['B'][:, mt].sum(1)[F].mean(1) < .3] if mt.any() else F; P = _whites_back(assembly, P, F, tk.point_colors(np.asarray(assembly.S.image[b['image']]).astype(float), b['UV'][F].mean(1))); o.append(dict(P=P - [0, 0, .001], F=F, UV=b['UV'], N=normal(P, F), png=f, width=np.zeros(len(P)), shade=(.92, .74, .70)))
    return o


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); p = json.load(open(sys.argv[1], encoding='utf-8')); p.setdefault('work', os.path.join(ROOT, 'otomod', 'work', safe_name(p))); ap = sys.argv[2] if len(sys.argv) > 2 else 'build'
    send = lambda j, **k: print(json.dumps(dict(j=j, **k), ensure_ascii=False), flush=True); log = lambda *a: send('log', t=' '.join(map(str, a))); progress = lambda f, t: send('progress', f=round(f, 3), t=t)
    try: r = (inspect if ap == 'inspect' else build)(p, log, progress); send('result', **{k: v for k, v in r.items() if k not in ('O', 'R', 'assembly')})
    except ModError as e: send('error', t=str(e)); sys.exit(2)
    except Exception as e:
        import traceback; send('error', t=f'Unexpected error: {type(e).__name__}: {e}', details=traceback.format_exc()); sys.exit(3)
