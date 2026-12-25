"""OtoMod workflow: inspect -> build. Used by the GUI, or directly: python -m core.engine project.json [inspect or build]"""
import json, os, re, shutil, sys, tempfile, time
import warnings; warnings.filterwarnings('ignore')
from .base import *
from .source import Source
from .example import Example
from .skeleton import Skeleton, BODY_TYPES
from .assemble import Assembly, guess_kinds, KINDS, DEFAULTS
from . import texture as tk, writer, preview
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEXTURE_DEFAULTS = dict(folds=.8, shadow=.55, saturation=1.05, bloom=.55, skin=1.0, hair_shine=.28, makeup=.9, metal=True)


def find_blender():
    import glob
    k = [shutil.which('blender'), *sorted(glob.glob(r'C:\Program Files\Blender Foundation\Blender*\blender.exe'), key=lambda f: [int(x) for x in re.findall(r'\d+', f)], reverse=True)]; return next((x for x in k if x), None)


def safe_name(p): return p.get('name') or re.sub(r'[^a-z0-9]+', '', p['mod'].lower()) + '-' + re.sub(r'[^a-z0-9]+', '', p['genshin'].lower())


def _check_project(p):
    for k, n in (('model', 'Source model (.glb)'), ('example', 'Example mod folder'), ('genshin', 'Genshin character name'), ('mod', 'Mod character name')):
        if not p.get(k): raise ModError(f'{n} is empty.')
    if not os.path.isfile(p['model']): raise ModError('Model file not found: ' + p['model'])
    if not os.path.isdir(p['example']): raise ModError('Example mod folder not found: ' + p['example'])
    for k in ('model', 'example', 'work', 'output'):
        if p.get(k): p[k] = os.path.abspath(p[k])
    p.setdefault('origin', 'Honor of Kings'); p['name'] = safe_name(p); p['blender'] = p.get('blender') or find_blender()
    if not p['blender'] or not os.path.isfile(p['blender']): raise ModError('Blender was not found. Enter the location of blender.exe on the Inputs page.')
    return p


def inspect(p, log=print, progress=lambda f, t: None):
    """read both inputs, recognise bones, guess part kinds and render a preview"""
    p = _check_project(p); progress(.05, 'Reading the source model'); S = Source(p['model'], log); progress(.35, 'Reading the example mod'); C = Example(p['example'], log); progress(.5, "Recognising the character's bones"); R = Skeleton(C, p.get('body_type') or None, None, log); jn = guess_kinds(S, log)
    bg = [dict(no=i, name=b['name'], triangles=len(b['F']), kind=j, image=b['image']) for i, (b, j) in enumerate(zip(S.parts, jn))]; tmp = p['work']; os.makedirs(tmp, exist_ok=True); progress(.6, 'Rendering the preview')
    G = []
    for i, im in enumerate(S.image):
        if im is None: G.append(None); continue
        f = os.path.join(tmp, f'src_{i}.png'); q = im.copy(); q.thumbnail((1024, 1024)); q.save(f); G.append(f)
    it = [dict(P=b['P'], F=b['F'], UV=b['UV'], N=b['N'] if (b['N'] ** 2).sum(1).min() > .5 else normal(b['P'], b['F']), two_sided=True, **({'png': G[b['image']]} if b['image'] is not None and G[b['image']] else {})) for b, j in zip(S.parts, jn) if j != 'skip']; tg = max(np.quantile(i['P'][:, 1], .999) for i in it); preview.render(it, [('a', [0, tg / 2, 0], 0, 0, tg * 1.08), ('b', [0, tg / 2, 0], 90, 0, tg * 1.08), ('c', [0, tg / 2, 0], 180, 0, tg * 1.08)], os.path.join(tmp, 'source.png'), tmp, p['blender'], (460, 760), 3); progress(1, 'Done')
    return dict(body_type=R.body_type, components=[b['name'] for b in C.base], main=R.b['name'], bones=R.summary(), parts=bg, face=C.face['files'] if C.face else [], preview=os.path.join(tmp, 'source.png'))


def build(p, log=print, progress=lambda f, t: None):
    """build the whole mod: folder, zip and preview images"""
    p = _check_project(p); t0 = time.time(); out = p.get('output') or os.path.join(ROOT, 'output'); name = p['name']; X = ''.join(w[:1].upper() + w[1:] for w in re.findall(r'[A-Za-z0-9]+', p['mod'] + ' ' + p['genshin'])); work = p['work']; os.makedirs(work, exist_ok=True); at = {**TEXTURE_DEFAULTS, **{k: v for k, v in p.get('settings', {}).items()}}
    progress(.02, 'Reading the source model'); S = Source(p['model'], log); progress(.08, 'Reading the example mod'); C = Example(p['example'], log); progress(.12, "Recognising the character's bones"); R = Skeleton(C, p.get('body_type') or None, None, log); log(f'Body type: {R.body_type}'); tb = guess_kinds(S, log); jn = p.get('kind') or tb
    if len(jn) != len(S.parts): raise ModError('The part list does not match the model. Run Inspect again.')
    if not any(j == 'body' for j in jn): raise ModError('No part has the kind "Body and outfit".')
    progress(.16, "Fitting the model to the character's body"); assembly = Assembly(S, C, R, jn, {k: v for k, v in p.get('settings', {}).items() if k in DEFAULTS}, log); O = assembly.O; materials = tk.material_table(R, assembly, log); progress(.28, 'Computing shading'); writer.prepare(O, materials)
    base = [('Mesh', R.b, [g['name'] for g in R.b['image']])]
    if assembly.iris and not assembly.iris['main']: base.append(('Eyes', assembly.iris['b'], [g['name'] for g in assembly.iris['b']['image']]))
    for o in O: o['draw'] = ('Mesh', assembly.hair_slot['name']) if o['slot'] == 'hair' else ('Mesh', assembly.body_slot['name']) if o['slot'] == 'body' else ('Mesh' if assembly.iris['main'] else 'Eyes', o['slot'].split(':', 1)[1])
    order = lambda o: (o['draw'], o['tex'] in ('Eyes', 'Cap', 'Neck'), o['tex']); O.sort(key=order); writer.ambient_occlusion(O, p['blender'], work); staging = os.path.join(work, name); shutil.rmtree(staging, ignore_errors=True); os.makedirs(staging); progress(.40, 'Writing mesh and weights'); st = writer.export(O, staging, X, base, materials, assembly.a['outline'])
    mat = {}; F = lambda n: os.path.join(staging, f'{X}{n}.dds'); ks, kt = tk.source_skin_color(S, jn), tk.example_skin_color(C, p.get('settings', {}).get('base_face')); kt = A(p['settings']['skin_color'], float) if p.get('settings', {}).get('skin_color') else kt; log(f'Model skin color {None if ks is None else ks.astype(int).tolist()} -> character {kt.astype(int).tolist()}'); assembly.skin = (ks, kt); at['shine_height'] = assembly.eye[1] + .075 * assembly.k; at['head_center'] = [0, assembly.eye[1] + .055 * assembly.k, assembly.eye[2] - .092 * assembly.k]; at['scale'] = assembly.k; at['skeleton'] = R; tex = [t for t in dict.fromkeys(o['tex'] for o in O) if t[0] in 'HO' and t[1:].isdigit()]; hair = A([60., 56, 60])
    for i, t in enumerate(tex):
        progress(.45 + .28 * i / len(tex), f'Texture {i + 1} of {len(tex)}'); c, al, lm, M = tk.part_textures(S, O, t, materials, (ks, kt), at, log); nm = ('Hair' if t[0] == 'H' else 'Outfit') + t[1:]; tk.save_dds(F(nm + 'Diffuse'), c, al); tk.save_dds(F(nm + 'LightMap'), lm[..., :3], lm[..., 3], False); mat[t] = (nm + 'Diffuse', nm + 'LightMap')
        if t[0] == 'H': hair = np.median(c[M], 0)
    progress(.75, 'Skin, iris and face'); ps = lambda n, c, k, al: (tk.save_dds(F(n + 'Diffuse'), tk.flat_color(c), al), tk.save_dds(F(n + 'LightMap'), tk.flat_color(materials[k]['lm'][:3]), materials[k]['lm'][3], False), mat.__setitem__(n, (n + 'Diffuse', n + 'LightMap')))
    if any(o['tex'] == 'Neck' for o in O): ps('Neck', kt, 'skin', materials['skin']['alpha'])
    if any(o['tex'] == 'Cap' for o in O): ps('Cap', hair * .72, 'hair', materials['hair']['alpha'])
    if any(o['tex'] == 'Eyes' for o in O):
        g, f = assembly.iris['parts'][0]; uv = assembly.iris['b']['UV'][f].mean(1); l = np.median(tk.sample(tk.read_image(g['tex']['LightMap']), uv), 0) if 'LightMap' in g['tex'] else [0, 255, 0, 0]; al = float(np.median(tk.sample(tk.read_image(g['tex']['Diffuse']), uv)[:, 3])) if 'Diffuse' in g['tex'] else materials['hair']['alpha']; tk.save_dds(F('EyesDiffuse'), tk.iris_texture(assembly, log), al); tk.save_dds(F('EyesLightMap'), tk.flat_color(l[:3]), l[3], False); mat['Eyes'] = ('EyesDiffuse', 'EyesLightMap')
    n = next((g['tex']['NormalMap'] for g in R.b['image'] if 'NormalMap' in g['tex']), None)
    if n: tk.save_dds(F('NormalMap'), tk.flat_color([128, 128, 128] if np.median(tk.read_image(n)[..., 2]) > 60 else [128, 128, 0]), 255, False)
    at['hair_color'] = hair; at.setdefault('skin_color', kt.tolist() if tk.original_skin(C) is not None and not at.get('base_face') else None); w = tk.face_texture(S, C, assembly, at, log)
    if w: tk.save_dds(F('FaceDiffuse'), *w)
    progress(.84, 'Writing .ini and README'); writer.write_ini(staging, X, f'{name}: {p["genshin"]} as {p["mod"]} ({p["origin"]}). XXMI/GIMI, Global client.', C, base, st, mat, bool(w)); writer.write_readme(staging, p, S, C); progress(.87, 'Packing and verifying the zip'); os.makedirs(out, exist_ok=True); zf = os.path.join(out, name + '.zip')
    if os.path.isfile(zf): backup = os.path.join(work, 'backups'); os.makedirs(backup, exist_ok=True); shutil.copy2(zf, os.path.join(backup, time.strftime(f'{name}_%Y%m%d_%H%M%S.zip')))
    facts = writer.pack_and_verify(staging, zf, name, X, C, base); log('Zip verified: ' + ', '.join(f'{k} {v}' for k, v in facts.items())); progress(.90, 'Rendering the result'); pr = render_result(O, R, mat, F, work, p['blender'], p.get('angles'), assembly); shutil.rmtree(staging, ignore_errors=True); progress(1, f'Finished in {time.time() - t0:.0f} seconds')
    return dict(zip=zf, info=facts, preview=pr, O=O, R=R, assembly=assembly)


def render_result(O, R, mat, F, work, blender, angles=None, assembly=None):
    """render the result; the face shown is a stand-in from the source model because the real face mesh lives in the game"""
    png = {}
    for t, (d, _) in mat.items():
        f = os.path.join(work, f'result_{d}.png'); im = Image.open(F(d)).convert('RGB'); im = im if t == 'Eyes' or t[0] in 'HO' else im.resize((64, 64)); im.save(f, compress_level=1); png[t] = f
    kl = lambda o: (.92, .74, .70) if o['material_class'] == 'skin' else (.74, .72, .86); al = lambda o: np.full(len(o['P']), .35 * min(o['alpha'], 1)); it = [dict(P=o['P'], F=o['F'], UV=o['UV'], N=o['n'], png=png[o['tex']], width=al(o), ao=.5 + .5 * o['ao'], shade=kl(o)) for o in O]; facial = _stand_in_face(assembly, work); it += facial; h = max(np.quantile(o['P'][:, 1], .999) for o in O); c = (h - .04) / 2; b = (h + .04) * 1.06; m = R.T['head'][1] + .05
    V = [('a', [0, c, 0], 0, 0, b), ('b', [0, c, -.1], 90, 0, b), ('c', [0, c, 0], 180, 0, b), ('d', [0, c, 0], 40, 5, b)]; r = [os.path.join(work, x + '.png') for x in ('result', 'result_head', 'result_run')]; preview.render(it, angles or V, r[0], work, blender)
    if angles: return r[:1]
    preview.render(it, [('a', [0, m, 0], 0, 0, .62), ('b', [0, m, 0], 90, 0, .62), ('c', [0, m, 0], 180, 0, .62), ('d', [0, m, 0], -45, 5, .62)], r[1], work, blender, (560, 560)); q = []
    M, B = preview.run_pose(R); q += facial
    for o, i in zip(O, it):
        if o['draw'][0] != 'Mesh': continue
        k = o['i'], o['w']; P = np.einsum('nk,nkab,nb->na', k[1], M[k[0]], o['P']) + np.einsum('nk,nka->na', k[1], B[k[0]]); q.append(dict(i, P=P, N=normal(P, o['F'])))
    preview.render(q, V, r[2], work, blender); return r


def _stand_in_face(assembly, work):
    o = []
    for b, j in zip(assembly.S.parts, assembly.kind) if assembly else ():
        if j == 'face' and b['image'] is not None and len(b['F']) > 400:
            f = os.path.join(work, f'face_{b["image"]}.png'); im = np.asarray(assembly.S.image[b['image']]).astype(float); q = tk.point_colors(im, b['UV'][b['F']].mean(1)); q = q[tk.looks_like_skin(q)]; r = assembly.skin[1] / np.median(q, 0) if len(q) > 40 else np.ones(3); w = (np.clip((im[..., 0] - 70) / 110, 0, 1) * np.clip((im[..., 0] - im[..., 2]) / 24, 0, 1))[..., None]; c = im * (1 + (r - 1) * w); im = c * np.minimum(1, 246 / np.maximum(c.max(-1, keepdims=True), 1)); Image.fromarray(np.clip(im, 0, 255).astype('u1')).save(f, compress_level=1); P = assembly.head(b['P']); F = b['F']; mt = A([a == 'eye' for a, _ in assembly.S.meaning]); F = F[b['B'][:, mt].sum(1)[F].mean(1) < .3] if mt.any() else F; o.append(dict(P=P - [0, 0, .001], F=F, UV=b['UV'], N=normal(P, F), png=f, width=np.zeros(len(P)), shade=(.92, .74, .70)))
    return o


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); p = json.load(open(sys.argv[1], encoding='utf-8')); p.setdefault('work', os.path.join(ROOT, 'otomod', 'work', safe_name(p))); ap = sys.argv[2] if len(sys.argv) > 2 else 'build'
    send = lambda j, **k: print(json.dumps(dict(j=j, **k), ensure_ascii=False), flush=True); log = lambda *a: send('log', t=' '.join(map(str, a))); progress = lambda f, t: send('progress', f=round(f, 3), t=t)
    try: r = (inspect if ap == 'inspect' else build)(p, log, progress); send('result', **{k: v for k, v in r.items() if k not in ('O', 'R', 'assembly')})
    except ModError as e: send('error', t=str(e)); sys.exit(2)
    except Exception as e:
        import traceback; send('error', t=f'Unexpected error: {type(e).__name__}: {e}', details=traceback.format_exc()); sys.exit(3)
