"""Reads the source model (rigged GLB) and names its bones by meaning."""
import io, json, os, re, struct
from PIL import Image
from .base import *
from .words import translate
Image.MAX_IMAGE_PIXELS = None

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def meaning(name):
    """bone name -> (meaning, side). Supports Bip001, ValveBiped, bip_, Mixamo, VRM and Blender (.L/.R)."""
    n = re.sub(r'(?i)valvebiped\.?|mixamorig\d*:?|bip0*\d+|j_bip|^bip_|cc_base', ' ', name)
    n = re.sub(r'(?<![A-Za-z])([LR])(?=(?:Up|Arm|Fore|Hand|Thigh|Calf|Leg|Foot)[A-Za-z]*)', r'\1 ', n)   # LUpArmTwist = left
    n = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', n); n = re.sub(r'[_\-.:|]+', ' ', n).lower().strip()
    t = n.split(); side = 'L' if 'left' in t or 'l' in t else 'R' if 'right' in t or 'r' in t else ''
    g = re.sub(r'\b(left|right|l|r|c|m)\b', ' ', n); g = re.sub(r'\s+', ' ', g).strip(); r = g.replace(' ', '')
    if re.search('(?:(?<!b)|(?<=thumb))end$', r) or 'nub' in r: return 'tip', side
    if 'eye' in r and not any(x in r for x in ('brow', 'lid', 'lash')): return 'eye', side
    if any(x in r for x in ('mouth', 'jaw', 'brow', 'lid', 'lash', 'tongue', 'teeth', 'cheek', 'nose')) or re.search(r'(?<![a-z])lips?|(?:upper|lower|top|bot)lip', g): return 'facial', ''
    if re.search('(?<!de)tail', r) and 'pony' not in r and 'twin' not in r and 'coat' not in r: return 'tail', side
    if 'ear' in t or re.search(r'\bear', g): return 'ear', side
    if any(x in r for x in ('hair', 'bang', 'ponytail', 'braid', 'twintail')): return 'hair', side
    if any(x in r for x in ('weapon', 'prop')): return 'weapon', side
    if any(x in r for x in ('skirt', 'cloth', 'dress', 'coat', 'cape', 'cloak', 'ribbon', 'sleeve', 'belt', 'scarf', 'piao', 'qun', 'sash', 'strap', 'tassel', 'pendant', 'cloak')) or 'rope' in t or 'tie' in t or t[:1] == ['dyn']: return 'cloth', side   # dyn_ = simulated bone in Unreal rigs, also when its name mentions the waist
    if side:
        m = re.search(r'finger\s*(\d)(\d?)', g)
        if m and not re.search('thumb|index|middle|ring|pinky|pinkie|little', g): return f'{FINGERS[min(int(m[1]), 4)]}{min(int(m[2] or 0), 2)}', side
        for k, w in zip(FINGERS, ('thumb', 'index', 'middle', 'ring', 'pinky|pinkie|little')):
            m = re.search(rf'(?:{w})[a-z ]*0*(\d)?', g)
            if m: return f'{k}{_number(g, int(m[1] or 0))}', side
        if any(x in r for x in ('breast', 'bust', 'chest', 'pelvis', 'butt', 'hipadd')): return 'soft', side
        if 'twist' in r or 'fix' in r or 'adv' in r or 'helper' in r:
            b = 'helper_'
        else: b = ''
        for a, w in (('thigh', 'thigh|upleg|upperleg|^hip'), ('foot', 'foot|ankle'), ('toe', r'toe|^ball\d*$'), ('calf', 'calf|shin|lowerleg|knee|^leg'), ('forearm', 'fore|lowerarm|elbow'), ('hand', 'hand|wrist'), ('clavicle', 'clavicle|collar|^shoulder$'), ('upper_arm', 'upperarm|uparm|^arm|^bicep|^shldr')):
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


def number_fingers(names, found):
    """models that count finger segments 1, 2, 3 start at the root with 1; extra finger bones without a number move with the hand"""
    k = {}
    for i, (n, (a, sd)) in enumerate(zip(names, found)):
        m = re.search(r'(?<!\d)0*([0-4])(?=\D*$)', n) if a[:-1] in FINGERS and not re.search(r'(?i)finger\s*\d', n) else None
        if a[:-1] in FINGERS: k.setdefault((a[:-1], sd), []).append((i, int(m[1]) if m else None))
    for (a, sd), t in k.items():
        numbers = {q for _, q in t}
        if None in numbers and {1, 2} <= numbers:
            for i, q in t:
                if q is None: found[i] = ('helper_hand', sd)
        if 3 in numbers and 0 not in numbers:
            for i, q in t:
                if q is not None: found[i] = (f'{a}{q - 1}', sd) if q < 4 else ('tip', sd)
    return found


def palm_bones(found, pos, parent_of):
    """finger bones hang from the hand. With bones 0, 1, 2, 3 in a finger, bone 0 starts at the wrist and only shapes the palm, so the finger begins at bone 1"""
    for sd in 'LR':
        hand = next((i for i, x in enumerate(found) if x == ('hand', sd)), None)
        if hand is None: continue
        def on_hand(i):
            while i >= 0 and i != hand: i = parent_of[i]
            return i == hand
        fingers = [i for i, x in enumerate(found) if x[1] == sd and x[0][:-1] in FINGERS]; own = [i for i in fingers if on_hand(i)]
        if len(own) >= 9:   # an arm ring or earring is no ring finger
            for i in set(fingers) - set(own): found[i] = ('others', sd)
        for a in FINGERS[1:]:
            t = {k: [i for i, x in enumerate(found) if x == (f'{a}{k}', sd)] for k in range(3)}
            if not (len(t[0]) == 1 and len(t[1]) == 1 and len(t[2]) >= 2): continue
            r, n = t[0][0], t[1][0]; tip = max(t[2], key=lambda i: np.linalg.norm(pos[i] - pos[hand])); mid = min(t[2], key=lambda i: np.linalg.norm(pos[i] - pos[n]))
            if np.linalg.norm(pos[r] - pos[hand]) > .4 * np.linalg.norm(pos[n] - pos[hand]): continue
            found[r] = ('helper_hand', sd); found[n] = (f'{a}0', sd); found[mid] = (f'{a}1', sd); found[tip] = (f'{a}2', sd)
    return found


def settle(names, found, parent_of):
    """several bones may carry one limb's name (muscle helpers, collars); the one that hangs from the limb above it is the real one"""
    def above(i, want, sd):
        i = parent_of[i]
        while i >= 0:
            if found[i][0].replace('helper_', '') == want and found[i][1] == sd: return True
            i = parent_of[i]
        return False
    for sd in 'LR':   # rigs that call the clavicle a scapula and the upper arm a shoulder, or the thigh a leg and the calf a knee
        at = lambda a: [i for i, x in enumerate(found) if x == (a, sd)]
        if not at('upper_arm') and at('clavicle') and (blades := [i for i, n in enumerate(names) if found[i] == ('others', sd) and re.search('(?i)scapula', n)]):
            for i in at('clavicle'): found[i] = ('upper_arm', sd)
            for i in blades: found[i] = ('clavicle', sd)
        if not at('thigh') and len(c := at('calf')) >= 2 and (first := [i for i in c if any(above(k, 'calf', sd) for k in c if k != i) and not above(i, 'calf', sd)]): found[first[0]] = ('thigh', sd)
    if not any(a == 'head' for a, _ in found):   # a spine numbered up to the head: what lies above the shoulders is neck and head
        line = lambda i: [i, *(line(parent_of[i]) if parent_of[i] >= 0 else [])]; arms = {k for i, x in enumerate(found) if x[0] in ('clavicle', 'upper_arm') for k in line(i)}; high = [i for i, x in enumerate(found) if x[0] == 'spine' and i not in arms and any(k in arms and found[k][0] == 'spine' for k in line(i))]
        if arms and high: high.sort(key=lambda i: len(line(i))); [found.__setitem__(i, ('neck', '')) for i in high[:-1]]; found[high[-1]] = ('head', '')
    for a, up in (('calf', 'thigh'), ('foot', 'calf'), ('forearm', 'upper_arm'), ('hand', 'forearm')):
        for sd in 'LR':
            k = [i for i, x in enumerate(found) if x == (a, sd)]; ok = [i for i in k if above(i, up, sd)]
            if ok:
                for i in set(k) - set(ok): found[i] = ('helper_' + up, sd)
    for i, (a, sd) in enumerate(found):
        if a == 'others' and sd and parent_of[i] >= 0 and re.search('(?i)twist|roll', names[i]) and found[parent_of[i]][1] == sd: found[i] = ('helper_' + found[parent_of[i]][0].replace('helper_', ''), sd)   # a twist bone that does not say which limb it belongs to
    for i, (a, sd) in enumerate(found):
        if a == 'clavicle' and above(i, 'upper_arm', sd): found[i] = ('cloth', sd)   # the collar of a sleeve
    return found


def by_shape(pos, parent_of):
    """bones that carry only numbers are named by where they stand: two chains to the ground are legs, two chains that end in five fingers are arms"""
    pos = A(pos, float); n = len(pos); kids = [[] for _ in range(n)]; [kids[p].append(i) for i, p in enumerate(parent_of) if p >= 0]
    def under(i): return [i] + [y for k in kids[i] for y in under(k)]
    def up(i):
        o = []
        while i >= 0: o.append(i); i = parent_of[i]
        return o
    def longest(i): return [i] + max((longest(k) for k in kids[i]), key=len, default=[])
    tall = np.ptp(pos, axis=0).max(); best = None
    for axis in (1, 2):   # up is y in a .glb, z in some exports
        side = 0; hands = [i for i in range(n) if abs(pos[i, side]) > .03 * tall and sum(len(longest(k)) >= 3 for k in kids[i]) >= 4]
        L, R = [[i for i in hands if pos[i, side] * q > 0] for q in (1, -1)]
        if L and R: best = (axis, L[0], R[0]); break
    if best is None: return None
    axis, hl, hr = best; o = [('others', '')] * n; common = next((i for i in up(hl) if i in up(hr)), None)
    if common is None: return None
    middle = lambda i: abs(pos[i, 0]) < .012 * tall
    for sd, h in (('L', hl), ('R', hr)):
        c = [i for i in up(h) if i not in up(common)]; c = [i for k, i in enumerate(c) if k == 0 or np.linalg.norm(pos[i] - pos[c[k - 1]]) > .01 * tall]
        if len(c) < 3: return None
        for i, a in zip(c, ('hand', 'forearm', 'upper_arm', 'clavicle')): o[i] = (a, sd)
        f = [longest(k) for k in kids[h] if len(longest(k)) >= 3]; f = [x for x in f if len(x) == len(longest(x[0]))][:5]; d = [unit(pos[x[-1]] - pos[x[0]]) for x in f]; m = unit(np.sum(d, 0)); thumb = min(range(len(f)), key=lambda k: d[k] @ m); others = [k for k in range(len(f)) if k != thumb]; others.sort(key=lambda k: np.linalg.norm(pos[f[k][-1]] - pos[f[thumb][-1]]))
        for a, k in zip(FINGERS, [thumb] + others):
            for q, i in enumerate(f[k][-3:]): o[i] = (f'{a}{q}', sd)
            for i in f[k][:-3]: o[i] = ('helper_hand', sd)
    low = [i for i in range(n) if not middle(i) and i not in under(common)]; root = [i for i in up(common)]; legs = {}
    for sd, q in (('L', 1), ('R', -1)):
        start = [k for r in root for k in kids[r] if pos[k, 0] * q > .012 * tall and k not in root]; chains = [longest(k) for k in start]; chains = [c for c in chains if len(c) >= 3 and pos[c[0], axis] - pos[c, axis].min() > .3 * tall and min(np.linalg.norm(pos[c[1]] - pos[c[0]]), np.linalg.norm(pos[c[2]] - pos[c[1]])) > .12 * tall]
        if not chains: return None
        c = min(chains, key=lambda c: pos[c, axis].min()); legs[sd] = c
        for i, a in zip(c, ('thigh', 'calf', 'foot', 'toe')): o[i] = (a, sd)
    hip = next(i for i in up(legs['L'][0])[1:] if i in up(legs['R'][0])); o[hip] = ('pelvis', '')
    for i in up(common):
        if i == hip: break
        o[i] = ('spine', '')
    head = [common]
    while True:   # the middle chain above the shoulders: neck, then head
        k = [i for i in kids[head[-1]] if middle(i) and pos[i, axis] > pos[head[-1], axis] + .02 * tall]
        if not k or len(head) > 3: break
        head.append(max(k, key=lambda i: len(under(i))))
    if len(head) < 3: return None
    o[head[1]] = ('neck', ''); o[head[2]] = ('head', '')
    for i in range(n):
        if o[i][0] != 'others': continue
        p = next((j for j in up(i)[1:] if o[j][0] not in ('others', 'hair', 'cloth')), None); chain = max(len(longest(j)) for j in up(i) if o[j][0] in ('others', 'hair', 'cloth')) >= 3
        if p is None: continue
        a, sd = o[p]
        if a == 'head': o[i] = ('hair', '') if chain else ('facial', '')
        elif a in ('pelvis', 'spine', 'neck'): o[i] = ('cloth', '') if chain else ('helper_' + a, sd)
        elif a[:-1] in FINGERS: o[i] = ('tip', sd)
        else: o[i] = ('cloth' if chain else 'helper_' + a.replace('helper_', ''), sd)
    return o


def _depth(parent_of, i):
    n = 0
    while parent_of[i] >= 0: i = parent_of[i]; n += 1
    return n


def _triangles(i, mode):
    """corner numbers as triangles; mode 5 is a strip, 6 a fan"""
    if mode == 4: return i[:len(i) // 3 * 3].reshape(-1, 3)
    k = np.arange(len(i) - 2); F = np.c_[i[k], i[k + 1], i[k + 2]] if mode == 5 else np.c_[np.full(len(k), i[0]), i[k + 1], i[k + 2]]
    if mode == 5: F[1::2] = F[1::2][:, [1, 0, 2]]
    return F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]


CORE_BONES = ('pelvis', 'thigh', 'calf', 'foot', 'upper_arm', 'forearm', 'hand', 'head')
CT = {5120: 'i1', 5121: 'u1', 5122: 'i2', 5123: 'u2', 5125: 'u4', 5126: 'f4'}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class Source:
    """parts[]: name, P, N, UV, F, B (vertex x bone weights), image. Bones: name, parent_of, pos, meaning."""

    def __init__(s, path, log=print, blender=None):
        if path.lower().endswith(('.fbx', '.zip')):
            from .files import imported_glb
            path = imported_glb(path, blender, log)
        b = open(path, 'rb').read()
        if b[:4] != b'glTF': raise ModError('The model file must be a .glb, an .fbx, or a .zip with an .fbx and its textures.')
        n = struct.unpack('<I', b[12:16])[0]; j = s.j = json.loads(b[20:20 + n]); s.d = b[28 + n:]
        packed = ' '.join(j.get('extensionsRequired', [])).lower()
        if 'draco' in packed:
            from .files import plain_glb
            log('This GLB is Draco-compressed; opening an uncompressed copy'); s.__init__(plain_glb(path, blender), log); return
        if 'meshopt' in packed: raise ModError('This GLB uses meshopt compression. Export it again from Blender without compression.')
        if not j.get('skins'): raise ModError('This GLB has no skeleton (skin). OtoMod needs a rigged model.')
        s.path = path; s.alpha = {}; s.image = [s._load_image(i, n) for n, i in enumerate(j.get('images', []))]; W = s._world_matrices(); s._read_bones(W); V = s._bind_pose(W); score = [s._asymmetry(A([X[k][:3, 3] for k in s.ix])) if X else 9 for X in (W, V)]
        # the bind pose is usually straight; the node pose may be a bent animation pose
        s.bound = V is not None and score[1] < score[0] + .02
        if s.bound: s.pos = A([V[k][:3, 3] for k in s.ix]); log("Using the model's original pose (bind pose)")
        s._parts(W, log); s._plain_colors(log); s._layers(log); s._clear(log); s._upright(log); s._mend(log)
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

    def _load_image(s, i, n):
        if 'bufferView' not in i:
            f = os.path.join(os.path.dirname(s.path), i.get('uri', '')); return Image.open(f).convert('RGB') if os.path.isfile(f) else None
        v = s.j['bufferViews'][i['bufferView']]; o = v.get('byteOffset', 0); im = Image.open(io.BytesIO(s.d[o:o + v['byteLength']]))
        if im.mode in ('RGBA', 'LA', 'PA'):
            a = im.convert('RGBA').getchannel('A')
            if a.getextrema()[0] < 250: s.alpha[n] = a
        return im.convert('RGB')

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
        s.name = nm; s.parent_of = [parent_of(k) for k in jn]; s.pos = A([W[k][:3, 3] for k in jn]); s.english = translate(nm); s.meaning = settle(nm, palm_bones(number_fingers(s.english, [meaning(x) for x in s.english]), s.pos, s.parent_of), s.parent_of)
        if not any(a in CORE_BONES for a, _ in s.meaning): s.meaning = by_shape(s.pos, s.parent_of) or s.meaning   # numbered bones without a single word
        if not any(a == 'pelvis' for a, _ in s.meaning):   # skeleton without a named pelvis: use the thighs' common parent
            for i, (a, sd) in enumerate(s.meaning):
                if a == 'thigh' and s.parent_of[i] >= 0: s.meaning[s.parent_of[i]] = ('pelvis', ''); break
            else:   # the thighs hang from the armature itself, which is not a joint: the lowest spine bone carries the hips
                i = [k for k, (a, _) in enumerate(s.meaning) if a == 'spine']
                if i: s.meaning[min(i, key=lambda k: _depth(s.parent_of, k))] = ('pelvis', '')
        for k, (a, sd) in enumerate(s.meaning):   # a loose node such as "Prefab_Head_Show" is not the head bone
            if a in CORE_BONES[1:] and s.parent_of[k] < 0 and any(x == (a, sd) and s.parent_of[i] >= 0 for i, x in enumerate(s.meaning)): s.meaning[k] = ('others', '')
        core = [k for k, (a, _) in enumerate(s.meaning) if a in ('pelvis', 'spine')]   # soft bones that hang from the armature itself belong to the nearest part of the torso
        for i, (a, _) in enumerate(s.meaning):
            if a == 'soft' and s.parent_of[i] < 0 and core: s.parent_of[i] = min(core, key=lambda k: np.linalg.norm(s.pos[k] - s.pos[i]))
        s._attach_loose()

    def _attach_loose(s):
        """skirt, cape and hair bones that hang from the armature instead of the body belong to the nearest body part; without one they would turn with the head"""
        body = {'pelvis', 'spine', 'neck', 'head', 'clavicle', 'thigh', 'calf', 'foot', 'upper_arm', 'forearm', 'hand'}; n = len(s.name); main = [i for i in range(n) if s.meaning[i][0] in body]; holds = set(); s.attached = []
        for i in main:
            while i >= 0 and i not in holds: holds.add(i); i = s.parent_of[i]
        for i in range(n):
            a, p = s.meaning[i][0], s.parent_of[i]
            if a not in ('cloth', 'hair') or i in holds or not main or p >= 0 and p not in holds: continue
            q = p
            while q >= 0 and q not in main: q = s.parent_of[q]
            if q >= 0: continue
            pick = [k for k in main if s.meaning[k][0] in (('head', 'neck') if a == 'hair' else ('pelvis', 'spine', 'neck', 'head', 'clavicle'))]
            if pick: s.parent_of[i] = min(pick, key=lambda k: np.linalg.norm(s.pos[k] - s.pos[i])); s.attached.append((s.name[i], s.name[s.parent_of[i]]))

    def _parts(s, W, log):
        s.parts = []; j = s.j
        for ni, nd in enumerate(j['nodes']):
            if 'mesh' not in nd: continue
            for p in j['meshes'][nd['mesh']]['primitives']:
                at = p['attributes']
                if p.get('mode', 4) not in (4, 5, 6) or 'POSITION' not in at: log(f'{nd.get("name", "?")}: a mesh without triangles was left out'); continue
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
                empty = B.sum(1) < .05
                if empty.any() and not empty.all():   # a few models leave vertices without any weight: they follow their nearest weighted neighbour
                    _, near = cKDTree(P[~empty]).query(P[empty]); B[empty] = B[~empty][near]; log(f'{empty.sum()} vertices without bone weights follow their neighbours')
                mt = j['materials'][p['material']] if 'material' in p else {}; tx = mt.get('pbrMetallicRoughness', {}).get('baseColorTexture', mt.get('emissiveTexture'))
                gb = lambda t: s.j['textures'][t['index']].get('source', next((e.get('source') for e in s.j['textures'][t['index']].get('extensions', {}).values()), None)) if t else None
                F = _triangles(s._acc(p['indices']).ravel().astype(int) if 'indices' in p else np.arange(n), p.get('mode', 4)); UV = s._texture_place(at, tx, n)
                s.parts.append(dict(mesh=ni, name=mt.get('name', nd.get('name', '?')), words=s._part_words(mt, nd, gb(tx)), P=P, N=N0, UV=UV, F=F, B=B, image=gb(tx), normal_map=gb(mt.get('normalTexture')), glows=gb(mt.get('emissiveTexture')) not in (None, gb(tx)), double_sided=bool(mt.get('doubleSided')), blended=mt.get('alphaMode', 'OPAQUE') != 'OPAQUE', tint=s._tint(mt)))
        s._inside_out(log)
        # identical mesh copies (usually outline shells) are drawn once
        found = []; size = max((np.ptp(b['P'], axis=0).max() for b in s.parts), default=1); body = [i for i, (a, _) in enumerate(s.meaning) if a in CORE_BONES]; size = min(size, 2 * np.ptp(s.pos[body], axis=0).max()) if len(body) > 3 else size   # a ground or sky in the file says nothing about the model
        def copy(a, b): return len(a['P']) == len(b['P']) and len(a['F']) == len(b['F']) and np.abs(a['P'].mean(0) - b['P'].mean(0)).max() < 1e-3 * size and np.abs(np.sort(a['P'], 0) - np.sort(b['P'], 0)).max() < 6e-3 * size
        for b in s.parts:
            g = next((g for g in found if copy(g[0], b)), None); found.append([b]) if g is None else g.append(b)
        kept = [max(g, key=lambda b: (b['normal_map'] is not None, b['image'] is not None)) for g in found]
        if len(kept) < len(s.parts): log(f'{len(s.parts) - len(kept)} duplicate meshes (outline shells) skipped')
        s.parts = kept

    def _tint(s, mt):
        """the color that is laid over the base picture; white when the file leaves it out. None for a picture that glows, which has no base color"""
        p = mt.get('pbrMetallicRoughness', {})
        return [] if not mt or 'baseColorTexture' not in p and 'emissiveTexture' in mt or 'KHR_materials_pbrSpecularGlossiness' in mt.get('extensions', {}) else list(p.get('baseColorFactor', [1, 1, 1])[:3])

    def _texture_place(s, at, tx, n):
        """texture coordinates: the set the material asks for, moved and scaled when it uses a part of a larger picture"""
        x = (tx or {}).get('extensions', {}).get('KHR_texture_transform', {}); k = f"TEXCOORD_{x.get('texCoord', (tx or {}).get('texCoord', 0))}"; k = k if k in at else 'TEXCOORD_0'
        if k not in at: return np.zeros((n, 2))
        UV = s._acc(at[k], True).astype('f8'); (a, b), (c, d), r = x.get('scale', (1, 1)), x.get('offset', (0, 0)), x.get('rotation', 0); u, v = UV[:, 0] * a, UV[:, 1] * b; return np.c_[np.cos(r) * u + np.sin(r) * v + c, np.cos(r) * v - np.sin(r) * u + d] if x else UV

    def _plain_colors(s, log):
        """materials with only a color get a small picture of it, and a color laid over a texture is painted into it"""
        linear = lambda x: np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4); shown = lambda x: np.where(x <= .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055); made = {}; plain = []; shells = []; solid = [b['P'] for b in s.parts if b['image'] is not None]; near = cKDTree(np.concatenate(solid)) if solid else None; tall = np.ptp(s.pos[:, 1]) if len(s.pos) else 1
        for b in s.parts:
            if not b['tint']: continue
            c = np.clip(A(b['tint'], float), 0, 1); i = b['image']; key = (i, *np.round(c, 3))
            if i is None and not b['blended'] and (re.search('outline|contour', b['name'], re.I) or c.max() < .05 and near is not None and np.mean(near.query(b['P'][::max(1, len(b['P']) // 4000)])[0] < .006 * tall) > .9): b['shell'] = True; shells.append(b['name'])
            if i is None and not b['blended']: new = lambda: Image.new('RGB', (64, 64), tuple(int(x) for x in (shown(c) * 255).round())); plain.append(b['name'])
            elif i is not None and s.image[i] is not None and np.abs(c - 1).max() > .02: new = lambda: Image.fromarray((shown(linear(np.asarray(s.image[i]) / 255) * c) * 255).round().astype('u1'))
            else: continue
            if key not in made: s.image.append(new()); made[key] = len(s.image) - 1; s.alpha.update({made[key]: s.alpha[i]} if i in s.alpha else {})
            b['image'] = made[key]
        if shells: log('Black outline shells switched off; choose another kind for them if they are clothes: ' + ', '.join(dict.fromkeys(shells)))
        plain = [n for n in plain if n not in shells]
        if plain: log('Parts with a plain color instead of a texture: ' + ', '.join(dict.fromkeys(plain)))

    def _inside_out(s, log):
        """some exporters turn every triangle and normal of a mesh inwards; the game would then draw only the dark inside"""
        for m in dict.fromkeys(b['mesh'] for b in s.parts):
            g = [b for b in s.parts if b['mesh'] == m and len(b['F'])]; good = bad = 0.
            for b in g:
                a = b['P'][b['F']]; n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); w = islands(b['P'], b['F']); k = w.max() + 1; size = np.maximum(np.bincount(w, minlength=k), 1); c = a.mean(1); mid = np.stack([np.bincount(w, c[:, j], k) / size for j in range(3)], 1)[w]; v = np.bincount(w, (n * (c - mid)).sum(1), k); q = np.bincount(w, np.linalg.norm(n, axis=1) * np.linalg.norm(c - mid, axis=1), k); good += q[v > 0].sum(); bad += q[v < 0].sum()
            if bad > 4 * good:
                for b in g: b['F'] = b['F'][:, ::-1]; b['N'] = -b['N']
                log(f'{g[0]["name"]} and {len(g) - 1} more parts were inside out and have been turned' if len(g) > 1 else f'{g[0]["name"]} was inside out and has been turned')

    def _layers(s, log):
        """a skin layer drawn see-through over the cloth (same texture layout, clear where the cloth is) gets the cloth's colors in its clear parts"""
        for b in s.parts:
            i = b['image']
            if i is None or s.image[i] is None or not s.see_through(i): continue
            im = s.image[i]; c = np.asarray(im).astype(int); al = np.asarray(s.alpha[i]); solid = al > 250; best = None
            if (al < 5).mean() < .05 or solid.mean() < .05: continue
            for k in {x['image'] for x in s.parts} - {i, None}:
                q = s.image[k]
                if q is None or q.size != im.size: continue
                d = np.abs(np.asarray(q).astype(int) - c)[solid].mean()
                if d < 14 and (best is None or d < best[0]): best = (d, k)
            if best: s.image[i] = Image.composite(im, s.image[best[1]], s.alpha[i]); s.alpha.pop(i); log(f'{b["name"]}: see-through parts of the skin layer filled with the cloth under it')

    def _clear(s, log):
        """triangles that lie completely in the clear part of a see-through texture are invisible in the model, but the game would draw them solid"""
        w = A([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, 0], [0, 2, 2], [2, 0, 2]], float); w /= w.sum(1, keepdims=True)
        for b in s.parts:
            if b['image'] is None or not b['blended'] or not s.see_through(b['image']) or not len(b['F']): continue
            a = np.asarray(s.alpha[b['image']]); u = np.einsum('kc,ncd->nkd', w, b['UV'][b['F']]) % 1; v = a[(u[..., 1] * (a.shape[0] - 1)).astype(int), (u[..., 0] * (a.shape[1] - 1)).astype(int)].max(1); keep = v > 24
            if not keep.all(): log(f'{b["name"]}: {(~keep).sum()} invisible triangles left out'); b['F'] = b['F'][keep]

    def see_through(s, i): return s.alpha.get(i) is not None

    def _mend(s, log):
        """a dent or spike on one arm or leg of an otherwise symmetric mesh is replaced by the mirrored other side; the pairs are found through the mirrored texture"""
        fixed = 0; bones = A([a.replace('helper_', '') in ('upper_arm', 'forearm', 'thigh', 'calf') for a, _ in s.meaning])
        for b in s.parts:
            P, U = b['P'], b['UV']; x = P[:, 0]; far = .12 * np.abs(x).max(); L, R = np.where(x > far)[0], np.where(x < -far)[0]
            if min(len(L), len(R)) < 200: continue
            for uv in (U[R] * [-1, 1] + [1, 0], U[R]):
                d, i = cKDTree(U[L]).query(uv); ok = d < 1e-4; e = np.linalg.norm(P[R] * [-1, 1, 1] - P[L][i], axis=1)
                if ok.mean() < .9 or np.median(e[ok]) > .004: continue
                limb = b['B'][:, bones].sum(1) > .5; seed = ok & limb[R] & (e > .012); bad = seed.copy(); near = cKDTree(P[R]); uneven = ok & limb[R] & (e > .003)
                while True:   # the whole uneven patch around the damage, so no step is left at its border
                    q = near.query_ball_point(P[R][bad], .02) if bad.any() else []; g = bad.copy(); g[np.unique(np.concatenate([A(x, int) for x in q])) if len(q) else A([], int)] = True; g &= uneven
                    if (g == bad).all(): break
                    bad = g
                bad = np.where(bad)[0]
                if not 0 < len(bad) < .20 * len(R): break
                def rough(ids):   # the damaged side is the one with the more uneven edges
                    m = np.zeros(len(P), bool); m[ids] = True; f = b['F'][m[b['F']].any(1)]; n = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]); q = np.zeros_like(P); [np.add.at(q, f[:, k], n) for k in range(3)]; q, n = unit(q), unit(n); return 1 - (q[f] * n[:, None]).sum(2).mean()
                r, l = R[bad], L[i[bad]]; a, c = (r, l) if rough(r) > rough(l) else (l, r); b['P'] = P = P.copy(); b['N'] = b['N'].copy(); P[a] = P[c] * [-1, 1, 1]; b['N'][a] = b['N'][c] * [-1, 1, 1]; fixed += len(a); break
        if fixed: log(f'{fixed} damaged vertices on one arm or leg replaced by the mirrored other side')

    def _part_words(s, material, node, image):
        """English words from the material, or from the mesh and texture when the material's own name says nothing"""
        known = r'hair|bang|face|eye|brow|lash|mouth|teeth|tongue|iris|neck|body|cloth|skirt|dress|weapon|hat|crown|helmet|effect|skin|shoe|expression|toufa|chongwu'; names = [material.get('name', ''), node.get('name', ''), s.j['images'][image].get('name', '') if image is not None else '']; o = translate(names)
        if re.search(known, o[0].lower()): return o[0]
        for x in o[1:]:
            if len(set(re.findall('hair|face|eye|weapon|hat|effect', x.lower()))) == 1 and x != names[0]: return f'{o[0]} {x}'
        return o[0] or node.get('name', '?')

    def joint(s, a, sd=''):
        """joint position by meaning; main bones win over helper bones"""
        for q in (a, 'helper_' + a):
            i = [k for k, x in enumerate(s.meaning) if x == (q, sd)]
            if i: return s.pos[i[0]]
        return None

    def _straight(s, R, log):
        """some files store a straight standing pose that leans as a whole: turn it back exactly. A body that is itself bent is left alone"""
        q = lambda a, sd='': R @ s.joint(a, sd); head, hip = q('head'), (q('thigh', 'L') + q('thigh', 'R')) / 2; foot = (q('foot', 'L') + q('foot', 'R')) / 2
        y = unit(head - foot); lean = np.degrees(np.arccos(np.clip(y[1], -1, 1))); bend = np.degrees(np.arccos(np.clip(unit(head - hip) @ unit(hip - foot), -1, 1)))
        if lean < 6 or bend > 12: return np.eye(3)
        x = unit(q('thigh', 'L') - q('thigh', 'R')) + unit(q('upper_arm', 'L') - q('upper_arm', 'R')); x = unit(x - y * (x @ y)); log(f'The model leaned by {lean:.0f} degrees and was set upright'); return A([x, y, np.cross(x, y)])

    def _upright(s, log):
        """rotate to work space using the skeleton: pelvis-head = up, left-right thigh = sideways"""
        missing = [a for a in CORE_BONES if s.joint(a, '' if a in ('pelvis', 'head') else 'L') is None]
        if missing: raise ModError('These bones were not recognised in the source model: ' + ', '.join(missing) + '. Bone names in the file include: ' + ', '.join(s.name[:12]))
        # some skeletons (MMD) put the lower body's bone at the waist; the pelvis belongs a little above the hip joints
        up, hips = unit(s.joint('head') - s.joint('pelvis')), (s.joint('thigh', 'L') + s.joint('thigh', 'R')) / 2; i = next(k for k, x in enumerate(s.meaning) if x == ('pelvis', '')); rise, tall = (s.pos[i] - hips) @ up, (s.joint('head') - hips) @ up
        if rise > .24 * tall: s.pos = s.pos.copy(); s.pos[i] = s.pos[i] - up * (rise - .14 * tall)
        y = unit(s.joint('head') - s.joint('pelvis')); x = s.joint('thigh', 'L') - s.joint('thigh', 'R'); x = unit(x - y * (x @ y)); R = A([x, y, np.cross(x, y)])
        if np.abs(R - np.eye(3)).max() < .2: R = np.eye(3)
        else:
            k = np.abs(R).argmax(1); T = np.zeros((3, 3)); T[range(3), k] = np.sign(R[range(3), k]); R = T; log('Model rotated to stand upright and face forward')
        R = s._straight(R, log) @ R
        o = R @ s.joint('pelvis') * [1, 0, 1]; k = .456 / np.linalg.norm(s.joint('head') - s.joint('pelvis'))   # size normalised to metres
        for b in s.parts: b['P'] = (b['P'] @ R.T - o) * k; b['N'] = b['N'] @ R.T
        s.pos = (s.pos @ R.T - o) * k
