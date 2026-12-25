"""Reads the source model (rigged GLB) and names its bones by meaning."""
import io, json, os, re, struct
from PIL import Image
from .base import *
Image.MAX_IMAGE_PIXELS = None

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def meaning(name):
    """bone name -> (meaning, side). Supports Bip001, ValveBiped, bip_, Mixamo, VRM and Blender (.L/.R)."""
    n = re.sub(r'(?i)valvebiped\.?|mixamorig\d*:?|bip0*\d+|j_bip|^bip_|cc_base', ' ', name)
    n = re.sub(r'(?<![A-Za-z])([LR])(?=(?:Up|Arm|Fore|Hand|Thigh|Calf|Leg|Foot)[A-Za-z]*)', r'\1 ', n)   # LUpArmTwist = left
    n = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', n); n = re.sub(r'[_\-.:|]+', ' ', n).lower().strip()
    t = n.split(); side = 'L' if 'left' in t or 'l' in t else 'R' if 'right' in t or 'r' in t else ''
    g = re.sub(r'\b(left|right|l|r)\b', ' ', n); g = re.sub(r'\s+', ' ', g).strip(); r = g.replace(' ', '')
    if r.endswith('end') or 'nub' in r: return 'tip', side
    if 'eye' in r and not any(x in r for x in ('brow', 'lid', 'lash')): return 'eye', side
    if any(x in r for x in ('mouth', 'jaw', 'brow', 'lid', 'lash', 'tongue', 'teeth', 'cheek', 'nose', 'lip')): return 'facial', ''
    if 'tail' in r and 'pony' not in r and 'twin' not in r and 'coat' not in r: return 'tail', side
    if 'ear' in t or re.search(r'\bear', g): return 'ear', side
    if any(x in r for x in ('hair', 'bang', 'ponytail', 'braid', 'twintail')): return 'hair', side
    if any(x in r for x in ('weapon', 'prop')): return 'weapon', side
    if any(x in r for x in ('skirt', 'cloth', 'dress', 'coat', 'cape', 'cloak', 'ribbon', 'sleeve', 'belt', 'scarf', 'piao', 'qun')): return 'cloth', side
    if side:
        m = re.search(r'finger\s*(\d)(\d?)', g)
        if m: return f'{FINGERS[min(int(m[1]), 4)]}{min(int(m[2] or 0), 2)}', side
        for k, w in zip(FINGERS, ('thumb', 'index', 'middle', 'ring', 'pinky|little')):
            m = re.search(rf'(?:{w})[a-z ]*(\d)?', g)
            if m: return f'{k}{_number(g, int(m[1] or 0))}', side
        if any(x in r for x in ('breast', 'bust', 'chest', 'pelvis', 'butt', 'hipadd')): return 'soft', side
        if 'twist' in r or 'fix' in r or 'adv' in r or 'helper' in r:
            b = 'helper_'
        else: b = ''
        for a, w in (('thigh', 'thigh|upleg|upperleg|^hip'), ('foot', 'foot|ankle'), ('toe', 'toe'), ('calf', 'calf|shin|lowerleg|knee|^leg'), ('forearm', 'fore|lowerarm|elbow'), ('hand', 'hand|wrist'), ('clavicle', 'clavicle|collar|^shoulder$'), ('upper_arm', 'upperarm|uparm|^arm')):
            if re.search(w, r): return b + a, side
        return 'others', side
    if re.search(r'pelvis|^hips?\b', g): return 'pelvis', ''
    if re.search(r'spine|chest|waist|torso', g): return 'spine', ''
    if 'neck' in r: return 'neck', ''
    if 'head' in t or r.startswith('head'): return 'head', ''
    return 'others', ''


def _number(g, k):
    # Mixamo and VRM number finger segments from 1 (or proximal/intermediate/distal)
    for i, w in enumerate(('proximal', 'intermediate', 'distal')):
        if w in g: return i
    return min(k, 2)


CORE_BONES = ('pelvis', 'thigh', 'calf', 'foot', 'upper_arm', 'forearm', 'hand', 'head')
CT = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class Source:
    """parts[]: name, P, N, UV, F, B (vertex x bone weights), image. Bones: name, parent_of, pos, meaning."""

    def __init__(s, path, log=print):
        b = open(path, 'rb').read()
        if b[:4] != b'glTF': raise ModError('The model file must be a .glb.')
        n = struct.unpack('<I', b[12:16])[0]; j = s.j = json.loads(b[20:20 + n]); s.d = b[28 + n:]
        if any('draco' in x.lower() or 'meshopt' in x.lower() for x in j.get('extensionsRequired', [])): raise ModError('This GLB uses Draco/meshopt compression. Export it again from Blender without compression.')
        if not j.get('skins'): raise ModError('This GLB has no skeleton (skin). OtoMod needs a rigged model.')
        s.path = path; s.image = [s._load_image(i) for i in j.get('images', [])]; W = s._world_matrices(); s._read_bones(W); V = s._bind_pose(W); score = [s._asymmetry(A([X[k][:3, 3] for k in s.ix])) if X else 9 for X in (W, V)]
        # the bind pose is usually straight; the node pose may be a bent animation pose
        s.bound = V is not None and score[1] < score[0] + .02
        if s.bound: s.pos = A([V[k][:3, 3] for k in s.ix]); log("Using the model's original pose (bind pose)")
        s._parts(W, log); s._upright(log)
        twins = {}   # images with identical content are shared
        for i, g in enumerate(s.image):
            if g is not None: twins[i] = next((k for k in range(i) if s.image[k] is not None and s.image[k].size == g.size and s.image[k].tobytes() == g.tobytes()), i)
        for b in s.parts: b['image'] = twins.get(b['image']); b['normal_map'] = twins.get(b['normal_map'])

    def _bind_pose(s, W):
        V = {}
        for sk in s.j['skins']:
            if 'inverseBindMatrices' not in sk: return None
            I = s._acc(sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype('f8')
            for k, m in zip(sk['joints'], I):
                if abs(np.linalg.det(m)) < 1e-14 or np.abs(m[:3, 3]).max() < 1e-7: continue   # bone without vertices: its matrix is empty
                v = np.linalg.inv(m)
                if k in V and np.abs(V[k][:3, 3] - v[:3, 3]).max() > .02 * max(1e-6, np.abs(v[:3, 3]).max()): return None
                V.setdefault(k, v)
        if not V: return None
        children_of = {}; [children_of.setdefault(p, []).append(c) for c, p in s.par.items()]
        for _ in range(12):   # bones without vertices store no bind pose: follow the parent or child
            remaining = [k for k in s.ix if k not in V]
            if not remaining: break
            for k in remaining:
                r = next((x for x in [*children_of.get(k, []), s.par.get(k, -1)] if x in V), None)
                if r is not None: V[k] = V[r] @ np.linalg.inv(W[r]) @ W[k]
        return V if all(k in V for k in s.ix) else {**{k: W[k] for k in s.ix}, **V}

    def _asymmetry(s, pos):
        """how far the pose is from standing straight and symmetric"""
        q = lambda a, sd='': next((pos[i] for i, x in enumerate(s.meaning) if x == (a, sd)), next((pos[i] for i, x in enumerate(s.meaning) if x == ('helper_' + a, sd)), None))
        t = [q(a, sd) for a in ('thigh', 'calf', 'foot', 'upper_arm', 'forearm', 'hand') for sd in 'LR'] + [q('pelvis'), q('head')]
        if any(x is None for x in t): return 5
        tg = np.linalg.norm(t[-1] - t[-2]) + 1e-9; x = unit(t[0] - t[1]); c = (t[0] + t[1]) / 2; o = 0
        for l, r in zip(t[:-2:2], t[1:-2:2]): m = r - 2 * ((r - c) @ x) * x; o += np.linalg.norm(m - l) / tg
        u = unit(t[-1] - t[-2]); o += sum(1 + unit(t[4 + i] - t[i]) @ u for i in (0, 1)); return o + 3 * (tg < 1e-6)

    def _acc(s, a, norm=False):
        a = s.j['accessors'][a]; dt = np.dtype(CT[a['componentType']]); nc = NC[a['type']]
        if 'bufferView' not in a: return np.zeros((a['count'], nc), dt)
        bv = s.j['bufferViews'][a['bufferView']]
        r = np.ndarray((a['count'], nc), dt, s.d, bv.get('byteOffset', 0) + a.get('byteOffset', 0), (bv.get('byteStride', dt.itemsize * nc), dt.itemsize)).copy()
        return r / np.iinfo(dt).max if dt.kind in 'ui' and (norm or a.get('normalized')) else r

    def _load_image(s, i):
        if 'bufferView' not in i:
            f = os.path.join(os.path.dirname(s.path), i.get('uri', '')); return Image.open(f).convert('RGB') if os.path.isfile(f) else None
        v = s.j['bufferViews'][i['bufferView']]; o = v.get('byteOffset', 0); return Image.open(io.BytesIO(s.d[o:o + v['byteLength']])).convert('RGB')

    def _world_matrices(s):
        N = s.j['nodes']; s.par = {c: i for i, x in enumerate(N) for c in x.get('children', [])}; W = {}
        def local(x):
            if 'matrix' in x: return A(x['matrix'], float).reshape(4, 4).T
            M = np.eye(4); x_, y, z, w = x.get('rotation', (0, 0, 0, 1))
            R = A([[1 - 2 * (y * y + z * z), 2 * (x_ * y - z * w), 2 * (x_ * z + y * w)], [2 * (x_ * y + z * w), 1 - 2 * (x_ * x_ + z * z), 2 * (y * z - x_ * w)], [2 * (x_ * z - y * w), 2 * (y * z + x_ * w), 1 - 2 * (x_ * x_ + y * y)]])
            M[:3, :3] = R * A(x.get('scale', (1, 1, 1)), float); M[:3, 3] = x.get('translation', (0, 0, 0)); return M
        def g(i):
            if i not in W: W[i] = (g(s.par[i]) if i in s.par else np.eye(4)) @ local(N[i])
            return W[i]
        for i in range(len(N)): g(i)
        return W

    def _read_bones(s, W):
        N = s.j['nodes']; jn = list(dict.fromkeys(k for sk in s.j['skins'] for k in sk['joints'])); s.ix = {k: i for i, k in enumerate(jn)}
        def parent_of(k):
            k = s.par.get(k, -1)
            while k >= 0 and k not in s.ix: k = s.par.get(k, -1)
            return s.ix.get(k, -1)
        # Sketchfab appends a running number to bone names (…_L_059); it is dropped when nearly every bone has one
        nm = [N[k].get('name', str(k)) for k in jn]; ek = [re.search(r'_0\d*$', x) for x in nm]
        if sum(map(bool, ek)) > .8 * len(nm): nm = [re.sub(r'_0\d*$', '', x) for x in nm]
        s.name = nm; s.parent_of = [parent_of(k) for k in jn]; s.pos = A([W[k][:3, 3] for k in jn]); s.meaning = [meaning(x) for x in nm]
        if not any(a == 'pelvis' for a, _ in s.meaning):   # skeleton without a named pelvis: use the thighs' common parent
            for i, (a, sd) in enumerate(s.meaning):
                if a == 'thigh' and s.parent_of[i] >= 0: s.meaning[s.parent_of[i]] = ('pelvis', ''); break

    def _parts(s, W, log):
        s.parts = []; j = s.j
        for ni, nd in enumerate(j['nodes']):
            if 'mesh' not in nd: continue
            for p in j['meshes'][nd['mesh']]['primitives']:
                at = p['attributes']
                if p.get('mode', 4) != 4 or 'POSITION' not in at or 'indices' not in p: continue
                P = s._acc(at['POSITION']).astype('f8'); n = len(P); B = np.zeros((n, len(s.ix)), 'f4')
                if 'skin' in nd and 'JOINTS_0' in at:
                    sk = j['skins'][nd['skin']]; I = s._acc(sk['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype('f8') if 'inverseBindMatrices' in sk else np.tile(np.eye(4), (len(sk['joints']), 1, 1))
                    M = A([W[k] @ i for k, i in zip(sk['joints'], I)]); gl = A([s.ix[k] for k in sk['joints']]); Q = np.zeros((n, 3)); R = np.zeros((n, 3)); N0 = s._acc(at['NORMAL']).astype('f8') if 'NORMAL' in at else np.zeros((n, 3)); tot = np.zeros(n); ps = []
                    for c in (0, 1):
                        if f'JOINTS_{c}' in at: ps.append((s._acc(at[f'JOINTS_{c}']).astype(int), s._acc(at[f'WEIGHTS_{c}'], True).astype('f8')))
                    for _, w in ps: tot += w.sum(1)
                    for J, w in ps:
                        w = w / np.maximum(tot, 1e-9)[:, None]
                        for k in range(4): m = M[J[:, k]]; Q += w[:, k:k + 1] * (np.einsum('nab,nb->na', m[:, :3, :3], P) + m[:, :3, 3]); R += w[:, k:k + 1] * np.einsum('nab,nb->na', m[:, :3, :3], N0); np.add.at(B, (np.arange(n), gl[J[:, k]]), w[:, k])
                    if not s.bound: P, N0 = Q, unit(R)
                    else: N0 = unit(N0)
                else:   # rigid mesh: follows its parent node
                    m = W[ni]; P = P @ m[:3, :3].T + m[:3, 3]; N0 = unit(s._acc(at['NORMAL']).astype('f8') @ m[:3, :3].T) if 'NORMAL' in at else np.zeros((n, 3)); k = ni
                    while k >= 0 and k not in s.ix: k = s.par.get(k, -1)
                    B[:, s.ix.get(k, 0)] = 1
                mt = j['materials'][p['material']] if 'material' in p else {}; tx = mt.get('pbrMetallicRoughness', {}).get('baseColorTexture', mt.get('emissiveTexture'))
                gb = lambda t: s.j['textures'][t['index']].get('source', next((e.get('source') for e in s.j['textures'][t['index']].get('extensions', {}).values()), None)) if t else None
                F = s._acc(p['indices']).reshape(-1, 3).astype(int); UV = s._acc(at['TEXCOORD_0']).astype('f8') if 'TEXCOORD_0' in at else np.zeros((n, 2))
                s.parts.append(dict(name=mt.get('name', nd.get('name', '?')), P=P, N=N0, UV=UV, F=F, B=B, image=gb(tx), normal_map=gb(mt.get('normalTexture')), double_sided=bool(mt.get('doubleSided')), tint=mt.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1, 1, 1, 1])[:3]))
        # identical mesh copies (usually outline shells) are drawn once
        found = {}
        for b in s.parts: found.setdefault((len(b['P']), len(b['F']), *np.round(b['P'].mean(0), 3)), []).append(b)
        kept = [max(g, key=lambda b: (b['normal_map'] is not None, b['image'] is not None)) for g in found.values()]
        if len(kept) < len(s.parts): log(f'{len(s.parts) - len(kept)} duplicate meshes (outline shells) skipped')
        s.parts = kept

    def joint(s, a, sd=''):
        """joint position by meaning; main bones win over helper bones"""
        for q in (a, 'helper_' + a):
            i = [k for k, x in enumerate(s.meaning) if x == (q, sd)]
            if i: return s.pos[i[0]]
        return None

    def _upright(s, log):
        """rotate to work space using the skeleton: pelvis-head = up, left-right thigh = sideways"""
        missing = [a for a in CORE_BONES if s.joint(a, '' if a in ('pelvis', 'head') else 'L') is None]
        if missing: raise ModError('These bones were not recognised in the source model: ' + ', '.join(missing) + '. Bone names in the file include: ' + ', '.join(s.name[:12]))
        y = unit(s.joint('head') - s.joint('pelvis')); x = s.joint('thigh', 'L') - s.joint('thigh', 'R'); x = unit(x - y * (x @ y)); R = A([x, y, np.cross(x, y)])
        if np.abs(R - np.eye(3)).max() < .2: R = np.eye(3)
        else:
            k = np.abs(R).argmax(1); T = np.zeros((3, 3)); T[range(3), k] = np.sign(R[range(3), k]); R = T; log('Model rotated to stand upright and face forward')
        o = R @ s.joint('pelvis') * [1, 0, 1]; k = .456 / np.linalg.norm(s.joint('head') - s.joint('pelvis'))   # size normalised to metres
        for b in s.parts: b['P'] = (b['P'] @ R.T - o) * k; b['N'] = b['N'] @ R.T
        s.pos = (s.pos @ R.T - o) * k
