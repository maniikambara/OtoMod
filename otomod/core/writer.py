"""Writes the GIMI mod: buffers, .ini, README, zip, then verifies the zip's contents."""
import hashlib, os, re, shutil, struct, subprocess, tempfile, zipfile
from .optimize import reorder, shrink_flat
from .base import *

HERE = os.path.dirname(os.path.abspath(__file__))
COPYRIGHTS = {'Granblue Fantasy: Relink': 'Granblue Fantasy: Relink, its characters, models and textures: (c) Cygames, Inc.', 'NIKKE': 'GODDESS OF VICTORY: NIKKE, its characters, models and textures: (c) SHIFT UP Corp.', 'Honor of Kings': 'Honor of Kings, its characters, models and textures: (c) Tencent / TiMi Studio Group. Published globally by Level Infinite.', 'Arena of Valor': 'Arena of Valor, its characters, models and textures: (c) Tencent / TiMi Studio Group. Published by Garena and Level Infinite.', 'Zenless Zone Zero': 'Zenless Zone Zero, its characters, models and textures: (c) HoYoverse.', 'Honkai: Star Rail': 'Honkai: Star Rail, its characters, models and textures: (c) HoYoverse.', 'Honkai Impact 3rd': 'Honkai Impact 3rd, its characters, models and textures: (c) HoYoverse.', 'Wuthering Waves': 'Wuthering Waves, its characters, models and textures: (c) Kuro Games.'}


def back_faces(O, blender, tmp, log=print):
    """The game draws only the front of a triangle. Thin open cloth (sashes, panels, a hat brim) would show its dark outline from behind, so
    triangles whose back can be seen get a second side: the same points 0.4 mm further back, without an outline."""
    big = [o for o in O if o['material_class'] in ('cloth', 'hair') and not o.get('AO') and len(o['F'])]
    if not big: return
    seen = _exposure(O, [(o['P'], -o['n']) for o in big], blender, tmp); added = 0; lined = _lining(big)
    for o, a, own in zip(big, seen, lined):
        w = islands(o['P'], o['F']); F = o['F']; e = np.sort(weld(o['P'])[F][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1); _, i, c = np.unique(e, axis=0, return_inverse=True, return_counts=True); border = (c[i.ravel()] == 1).reshape(-1, 3).sum(1)
        n = w.max() + 1; area = np.bincount(w, minlength=n); open_edges = np.bincount(w, border, n); vis = a[F].mean(1); share = np.bincount(w, vis > .42, n) / np.maximum(area, 1); z = (open_edges > 0)[w] & ((vis > .42) | (share[w] > .6) & (vis > .15)) & ~own; o['front'] = len(F); m = len(o['P']); web = np.minimum(o['D'][:, o['legs'][0]], o['D'][:, o['legs'][1]]) > .03 if o.get('legs') else np.zeros(m, bool); z |= web[F].any(1) & ~own   # web: cloth stretched between the legs, seen from both sides
        if not z.any(): continue
        u, j = np.unique(F[z], return_inverse=True); o['edge'] = np.r_[np.where(web, 0., 1.), np.zeros(len(u))]; P = o['P'][u] - o['n'][u] * np.where(web[u], .00005, .0004)[:, None]; new = {'P': P, 'n': -o['n'][u], 't': -o['t'][u], 'N0': -o['N0'][u]}
        for k in ('P', 'n', 't', 'N0', 'UV', 'D', 'i', 'w'): o[k] = np.concatenate([o[k], new.get(k, o[k][u])])
        o['F'] = np.concatenate([F, j.reshape(-1, 3)[:, ::-1] + m]); added += int(z.sum())
    log(f'Second side added to {added} thin cloth triangles whose back can be seen')


def _lining(big, gap=.004):
    """triangles that already have a surface of their own right behind them, facing the other way (the inside of a hat); a second side would poke through it"""
    X, N, C = [], [], []
    for o in big: a = o['P'][o['F']]; X.append(sample_points(o['P'], o['F'], 40000 + 6 * len(o['F']))[:2]); C.append((a.mean(1), unit(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]))))
    X, N = [np.concatenate([x[k] for x in X]) for k in (0, 1)]; tree = cKDTree(X); r = []
    for c, n in C:
        d, i = tree.query(c, 24, distance_upper_bound=gap * 2.5); ok = np.isfinite(d); i = np.where(ok, i, 0); v = X[i] - c[:, None]; h = -(v * n[:, None]).sum(-1); r.append((ok & (h > -.0005) & (h < gap) & ((N[i] * n[:, None]).sum(-1) < -.5)).any(1))
    return r


def _exposure(O, points, blender, tmp):
    V = np.concatenate([o['P'] for o in O]); of = np.cumsum([0] + [len(o['P']) for o in O]); F = np.concatenate([o['F'] + k for o, k in zip(O, of)]); i, k = os.path.join(tmp, 'back.npz'), os.path.join(tmp, 'back.npy'); np.savez(i, P=np.concatenate([p for p, _ in points]), N=np.concatenate([n for _, n in points]), V=V, F=F, far=.22)
    r = subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', os.path.join(HERE, 'bl_ao.py'), '--', i, k], capture_output=True, text=True, errors='replace', creationflags=0x08000000)
    if r.returncode: raise ModError('Blender failed to check the backs of the cloth: ' + (r.stderr or r.stdout)[-400:])
    return np.split(np.load(k), np.cumsum([len(p) for p, _ in points])[:-1])


def ambient_occlusion(O, blender, tmp):
    """per-vertex ambient occlusion through Blender"""
    V = np.concatenate([o['P'] for o in O]); of = np.cumsum([0] + [len(o['P']) for o in O]); F = np.concatenate([o['F'] + k for o, k in zip(O, of)]); N = np.concatenate([o['n'] for o in O]); i, k = os.path.join(tmp, 'ao.npz'), os.path.join(tmp, 'ao.npy'); np.savez(i, P=V, N=N, V=V, F=F, far=.22)
    r = subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', os.path.join(HERE, 'bl_ao.py'), '--', i, k], capture_output=True, text=True, errors='replace', creationflags=0x08000000)
    if r.returncode: raise ModError('Blender failed to compute shading: ' + (r.stderr or r.stdout)[-400:])
    a = np.load(k)
    for o, x, y in zip(O, of, of[1:]): q = smooth_weights(o['P'], o['F'], a[x:y].astype(float)[:, None], 2)[:, 0]; o['ao'] = np.ones(len(q)) if o.get('AO') else sm(.10, .60, q)


def prepare(O, materials):
    for o in O:
        o['n'], o['t'] = normals_and_outline(o['P'], o['F'], o['N0']); o['i'], o['w'] = top_four(o['D'])
        if not (np.isfinite(o['P']).all() and np.isfinite(o['w']).all()): raise ModError(f'Part {o["tag"]} produced invalid numbers.')


def _jitter_uv(F, U, r=.002):
    """a constant UV gives zero tangents and speckled skin in game; each vertex is nudged very slightly"""
    u = U[F]; p, q = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]; dead = np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) < 1e-11
    if not dead.any(): return U
    v = np.setdiff1d(np.unique(F[dead]), np.unique(F[~dead])); U = U.copy(); a = np.random.RandomState(3).rand(len(U)) * 2 * np.pi; U[v] += r * np.c_[np.cos(a[v]), np.sin(a[v])]; return U


def export(O, OUT, X, base, materials, outline):
    """base: [(name, example component, [draw names])]. Returns index ranges per draw."""
    st = {}
    for nm, b, gb in base:
        pp, bb, tt, of = [], [], [], 0
        for g in gb:
            ib, r, pos = [], [], 0
            for o in [o for o in O if o['draw'] == (nm, g)]:
                n = len(o['P'])
                if o['i'].max() >= b['D'].shape[1]: raise ModError(f'Bone number in {o["tag"]} does not exist in the character skeleton.')
                p = np.zeros(n, PD); p['p'] = o['P'] * FX; p['n'] = o['n'] * FX; p['t'] = np.c_[o['t'] * FX, -np.ones(n)]; w = np.zeros(n, BD); w['w'] = o['w']; w['i'] = o['i']; k = materials['skin' if o['material_class'] == 'skin' else 'hair' if o['material_class'] in ('hair', 'eye') else 'cloth']['c']; T = np.zeros(n, np.dtype([('c', 'u1', 4), ('uv', 'f4', ((b['stride'] - 4) // 4,))]))
                T['c'][:, 0] = (255 * (.5 + .5 * o['ao'])).round(); T['c'][:, 1:3] = k[1:3]; T['c'][:, 3] = np.clip(k[3] * outline * o['alpha'] * o.get('edge', 1.), 0, 255); T['uv'] = np.tile(_jitter_uv(o['F'], o['UV']), (1, (b['stride'] - 4) // 8)); pp.append(p); bb.append(w); tt.append(T); ib.append(o['F'][:, ::-1] + of); of += n
                if r and r[-1][0] == o['tex']: r[-1][1] += int(o['F'].size); r[-1][3] += ', ' + o['tag']
                else: r.append([o['tex'], int(o['F'].size), pos, o['tag']])
                pos += int(o['F'].size)
            if ib: reorder(np.concatenate(ib), np.concatenate(pp)['p'], [(x[2], x[1]) for x in r]).astype('u4').tofile(os.path.join(OUT, f'{X}{nm}{g}.ib'))   # same triangles, faster order
            st[nm, g] = r
        for k, x in (('Position', pp), ('Blend', bb), ('Texcoord', tt)): np.concatenate(x).tofile(os.path.join(OUT, f'{X}{nm}{k}.buf'))
        st[nm] = of
    return st


def write_ini(OUT, X, heading, C, base, st, mat, face):
    L = [f'; {heading}', "; Built with OtoMod. Hashes and draw slots come from the character's example mod.", '']; w = L.append; used = {b['name'] for _, b, _ in base}
    for nm, b, gb in base:
        h, n = b['hash'], st[nm]
        w(f'[TextureOverride{X}{nm}Position]\nhash = {h["position"]}\nvb0 = Resource{X}{nm}Position\n\n[TextureOverride{X}{nm}Blend]\nhash = {h["blend"]}\nhandling = skip\nvb1 = Resource{X}{nm}Blend\ndraw = {n}, 0\n\n[TextureOverride{X}{nm}Texcoord]\nhash = {h["texcoord"]}\nvb1 = Resource{X}{nm}Texcoord\n')
        if h['vlr']: w(f'[TextureOverride{X}{nm}VertexLimitRaise]\nhash = {h["vlr"]}\noverride_vertex_count = {n}\noverride_byte_stride = 40\n')
        w(f'[TextureOverride{X}{nm}IB]\nhash = {h["ib"]}\nhandling = skip\n')
        for g in b['image']:
            r = st.get((nm, g['name']))
            if not r: continue
            w(f'[TextureOverride{X}{nm}{g["name"]}]\nhash = {h["ib"]}\nmatch_first_index = {g["first"]}\nib = Resource{X}{nm}{g["name"]}IB')
            for tx, n_, a, tag in r:
                D, M = mat[tx]; w(f'; {tag}\nResource\\GIMI\\Diffuse = ref Resource{X}{D}')
                if not (tx == 'Eyes' and 'LightMap' not in g['tex']): w(f'Resource\\GIMI\\LightMap = ref Resource{X}{M}')   # eyes drawn on their own have only a color
                if 'NormalMap' in g['tex']: w(f'Resource\\GIMI\\NormalMap = ref Resource{X}NormalMap')
                w(f'run = CommandList\\GIMI\\SetTextures\ndrawindexed = {n_}, {a}, 0')
            w('')
    for b in C.base:
        if b['name'] not in used: w(f'; original character part not used by this model\n[TextureOverride{X}Hidden{b["name"]}]\nhash = {b["hash"]["ib"]}\nhandling = skip\n')
    if face: w(f'; Face: only the texture is replaced\n[TextureOverride{X}FaceDiffuse]\nhash = {C.face["hash"]}\n{"match_priority = 1" + chr(10) if getattr(C, "opening", None) else ""}this = Resource{X}FaceDiffuse\n')
    w('; Resources -------------------------\n')
    for nm, b, gb in base:
        for k, s in (('Position', 40), ('Blend', 32), ('Texcoord', b['stride'])): w(f'[Resource{X}{nm}{k}]\ntype = Buffer\nstride = {s}\nfilename = {X}{nm}{k}.buf\n')
        for g in b['image']:
            if st.get((nm, g['name'])): w(f'[Resource{X}{nm}{g["name"]}IB]\ntype = Buffer\nformat = DXGI_FORMAT_R32_UINT\nfilename = {X}{nm}{g["name"]}.ib\n')
    picked = list(dict.fromkeys(re.findall(rf'(?:ref|this =) Resource{X}(\w+)', '\n'.join(L)))); [w(f'[Resource{X}{u}]\nfilename = {X}{u}.dds\n') for u in picked]
    open(os.path.join(OUT, f'{X}.ini'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L))
    for f in os.listdir(OUT):
        if f.endswith('.dds') and f[len(X):-4] not in picked: os.remove(os.path.join(OUT, f))


def write_readme(OUT, p, S, C):
    a = S.j.get('asset', {}).get('extras', {}); t = f'{p["genshin"]} - {p["mod"]} [{p["origin"]}]'; origin = p['origin']
    kr = [f'"{a["title"]}" by {re.sub(r" *[(]http.*", "", a.get("author", "?"))} on Sketchfab.\n  {a.get("source", "")}\n  License: {a.get("license", "?")}. Modified: refitted to the Genshin body, re-rigged and retextured.'] if a.get('title') else [f'{p["mod"]} model and textures: {origin}.']
    kr += [f'Hashes, {"neck mesh" if getattr(C, "original_iris", False) else "neck and iris mesh"}, bone weights and .ini base: reference {p["genshin"]} mod' + (f' ({p["example_credit"]}).' if p.get('example_credit') else '.')]
    if getattr(C, 'opening', None): kr += [f'Eye opening (shader and shape files): reference {p["genshin"]} mod.']
    changes = p.get('changes') or ['First release.']; v = p.get('version', 'V1')
    lines = [t, '=' * len(t), f'Version: {v}', '', 'WHAT IT DOES', *[f'- {x}' for x in [*(p.get('features') or [f"{p['mod']}'s outfit, hair and accessories, fitted to {p['genshin']}'s body.", f"{p['genshin']}'s face shape and body proportions are kept. Only the textures change."]), *([f"{p['genshin']}'s closed eyes are open."] if getattr(C, 'opening', None) else [])]], '', 'INSTALL', f'1. Remove or disable other {p["genshin"]} mods, because they use the same hashes.', f'2. Extract the "{p["name"]}" folder into your XXMI GIMI Mods folder.', '3. Press F10 in game.', '', 'CHANGES', f'{v}:', *[f'- {x}' for x in changes], *p.get('history', []), '', 'CREDITS', *[f'- {x}' for x in kr], '', 'COPYRIGHT', *[f'- {x}' for x in [COPYRIGHTS.get(origin, f'{origin}, its characters, models and textures belong to their owners.'), 'Genshin Impact and its characters: (c) HoYoverse.']], '- Free fan-made mod, not for sale. Not affiliated with or endorsed by these companies.', '']
    open(os.path.join(OUT, 'README.txt'), 'w', encoding='utf-8', newline='\r\n').write('\n'.join(lines))


def pack_and_verify(OUT, zipf, name, X, C, base):
    """make the zip, extract it again and match every file with the .ini"""
    os.makedirs(os.path.dirname(zipf), exist_ok=True); pending = zipf + '.new'
    for n in os.listdir(OUT):
        if n.endswith('.dds') and (small := shrink_flat(open(os.path.join(OUT, n), 'rb').read())): open(os.path.join(OUT, n), 'wb').write(small)
    with zipfile.ZipFile(pending, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as f: [f.write(os.path.join(OUT, n), name + '/' + n) for n in sorted(os.listdir(OUT))]
    def check(ok, m):
        if not ok: raise ModError('Zip verification failed: ' + m)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(pending) as f: check(f.testzip() is None, 'damaged zip'); f.extractall(tmp)
        d = os.path.join(tmp, name); t = open(os.path.join(d, f'{X}.ini'), encoding='utf-8').read(); fl = set(os.listdir(d)); every = '\n'.join(open(os.path.join(d, x), encoding='utf-8').read() for x in fl if x.endswith('.ini')); ref = set(re.findall(r'^(?:filename|cs) = (\S+)', every, re.M)); check(ref == {x for x in fl if not x.endswith('.ini')} - {'README.txt'}, f'files do not match the .ini: {ref ^ fl}')
        sections = re.findall(r'^\[(\w+)\]', t, re.M); check(len(sections) == len(set(sections)), 'duplicate .ini section names'); rs = {s for s in sections if s.startswith('Resource')}; us = set(re.findall(rf'(Resource{X}\w+)$', t, re.M)); check(us == rs, f'Resources do not match: {us ^ rs}'); check('orfix' not in t.lower() and 'd3dx' not in t.lower(), 'contains ORFix/d3dx'); hs = set(re.findall(r'hash = (\w+)', every)); check(hs <= C.known_hashes, f'hashes not from the example mod: {hs - C.known_hashes}'); kn = re.findall(r'hash = (\w+)\n(?:match_first_index = (\d+))?', t); check(len(kn) == len(set(kn)), 'duplicate hashes'); facts = {}
        for nm, b, _ in base:
            P, B = np.fromfile(os.path.join(d, f'{X}{nm}Position.buf'), PD), np.fromfile(os.path.join(d, f'{X}{nm}Blend.buf'), BD); n = len(P); check(len(B) == n and os.path.getsize(os.path.join(d, f'{X}{nm}Texcoord.buf')) == n * b['stride'] and f'draw = {n}, 0' in t, 'vertex counts differ'); check(np.abs(B['w'].sum(1) - 1).max() < 1e-4 and B['i'].max() < b['D'].shape[1], 'invalid weights'); check(np.isfinite(P['p']).all() and np.abs(np.linalg.norm(P['n'], axis=1) - 1).max() < 2e-3, 'invalid positions or normals'); facts['vertices ' + nm] = n
            for g in b['image']:
                q = os.path.join(d, f'{X}{nm}{g["name"]}.ib')
                if not os.path.isfile(q): continue
                I = np.fromfile(q, 'u4'); r = [tuple(map(int, m)) for m in re.findall(r'drawindexed = (\d+), (\d+), 0', t.split(f'[TextureOverride{X}{nm}{g["name"]}]')[1].split('\n[')[0])]; check(I.max() < n and sum(x for x, _ in r) == len(I) and all(a[0] + a[1] == c[1] for a, c in zip(r, r[1:])), f'index range of {g["name"]} is wrong'); facts[f'triangles {nm} {g["name"]}'] = len(I) // 3
        for g in fl:
            if g.endswith('.dds'): h, w = struct.unpack_from('<II', open(os.path.join(d, g), 'rb').read(20), 12); check(1080 <= min(h, w) and max(h, w) <= 2048, f'size of {g} {w}x{h}')
    os.replace(pending, zipf); return dict(facts, files=len(fl), MB=round(os.path.getsize(zipf) / 1e6, 1), MD5=hashlib.md5(open(zipf, 'rb').read()).hexdigest())
