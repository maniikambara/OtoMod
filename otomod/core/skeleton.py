"""Recognises a Genshin character's skeleton from the example mod's weights: body type, the bone of each body part, and weight profiles along arms and legs."""
from .base import *
from .source import FINGERS

# Joints of the five Genshin body types (metres, left side), measured on earlier mods. leg = ankle, fingers = toe tip.
BODY_TYPES = {
    'Small female': dict(hip=[.050, .612, .016], knee=[.0465, .347, .008], leg=[.0430, .062, .002], fingers=[.0450, .010, .062], shoulder=[.0860, .938, -.005], elbow=[.1625, .8065, .001], hand=[.2430, .6830, .000], neck=[0, .995, .002], head=[0, 1.035, .006]),
    'Medium female': dict(hip=[.066, .862, .033], knee=[.0535, .488, .031], leg=[.0350, .107, -.008], fingers=[.0420, -.005, .066], shoulder=[.1025, 1.208, -.005], elbow=[.2180, 1.0205, -.008], hand=[.3175, .8815, .000], neck=[0, 1.275, -.004], head=[0, 1.318, .012]),
    'Tall female': dict(hip=[.086, .9655, .019], knee=[.0698, .5715, .0318], leg=[.0607, .1083, -.008], fingers=[.0799, -.0154, .0707], shoulder=[.105, 1.405, .003], elbow=[.2434, 1.2064, -.0082], hand=[.3792, 1.0275, -.0005], neck=[0, 1.482, .0], head=[0, 1.532, .024]),
    'Medium male': dict(hip=[.0720, .900, .032], knee=[.0640, .489, .0165], leg=[.0622, .094, .012], fingers=[.0730, .018, .113], shoulder=[.1330, 1.2895, .0140], elbow=[.2470, 1.1265, .0135], hand=[.3672, .9650, .0197], neck=[0, 1.382, .031], head=[0, 1.430, .040]),
    'Tall male': dict(hip=[.0720, 1.015, .0], knee=[.0620, .525, -.009], leg=[.0560, .086, -.018], fingers=[.0600, .010, .087], shoulder=[.1650, 1.458, -.020], elbow=[.2820, 1.287, -.045], hand=[.4208, 1.0706, -.026], neck=[0, 1.545, -.03], head=[0, 1.600, -.015]),
}
ARM, LEG = ('upper_arm', 'forearm', 'hand'), ('thigh', 'calf', 'foot', 'toe')


def project_onto(P, a, b):
    """position s (0..1) along segment a-b and distance to its axis"""
    a, b = A(a, float), A(b, float); e = b - a; s = (P - a) @ e / (e @ e); return s, np.linalg.norm(P - a - s[:, None] * e, axis=1)


def along(P, T, sd, leg=False):
    """limb parameter: 0-1 first segment, 1-2 second segment, >2 the end"""
    m = A([1 if sd == 'L' else -1, 1, 1.]); a, b, c = [A(T[k], float) * m for k in (('hip', 'knee', 'leg') if leg else ('shoulder', 'elbow', 'hand'))]
    s1, r1 = project_onto(P, a, b); s2, r2 = project_onto(P, b, c); k = s2 > 0 if leg else (s1 > 1) | (s2 > 0) & (r2 < r1)
    k = np.where(leg, P[:, 1] < b[1], (P - b) @ (unit(b - a) + unit(c - b)) > 0)
    return np.where(k, 1 + np.maximum(s2, 0), np.minimum(s1, 1)), np.where(k, r2, r1)


class Skeleton:
    def __init__(s, example, body_type=None, base=None, log=print):
        candidates = [b for b in example.base if b['D'].shape[1] >= 40]; s.log = log
        if not candidates: raise ModError("The example mod does not contain the character's body (too few bones).")
        result = []
        for b in candidates:
            if base and b['name'] != base: continue
            for F in s._find_fingers(b): result.append((F, b))
        if not result: raise ModError("No finger bones found in the example mod. Choose another example mod with this character's full body.")
        (_, s.fingers), s.b = max(result, key=lambda x: x[0][0]); b = s.b; s.nm = b['D'].shape[1]
        F = np.concatenate([g['F'] for g in b['image']]); u = np.unique(F); s.P, s.D = b['P'][u], b['D'][u]; m = s.D.sum(0); s.c = (s.D.T @ s.P) / np.maximum(m, 1e-9)[:, None]; s.m = m
        tj = s.c[[k for t in s.fingers['L'].values() for k in t]]; tip_center = tj[m[[k for t in s.fingers['L'].values() for k in t]] > .5].mean(0)
        jr = {n: np.linalg.norm(tip_center - (A(T['hand']) + unit(A(T['hand']) - A(T['elbow'])) * .10 * T['hand'][1] / .9)) for n, T in BODY_TYPES.items()}
        s.body_type = body_type or min(jr, key=jr.get); s.T = {k: A(v, float) for k, v in BODY_TYPES[s.body_type].items()}; s.H = s.T['head'][1]
        if body_type is None and jr[s.body_type] > .10: log(f'Warning: the example body does not exactly match any type (difference {jr[s.body_type] * 100:.0f} cm). Using: {s.body_type}.')
        s._find_body(); s._joint_estimates(); s._profile()

    def _find_fingers(s, b):
        """the fifteen finger bones are usually numbered in sequence: thumb, index, middle, ring, pinky; some characters store the thumbs elsewhere"""
        D, P = b['D'], b['P']; u = np.unique(np.concatenate([g['F'] for g in b['image']])); D, P = D[u], P[u]; m = D.sum(0); c = (D.T @ P) / np.maximum(m, 1e-9)[:, None]; o = {}; tot = 0
        for sd, sg in (('L', 1), ('R', -1)):
            best = None; x = c[:, 0] * sg
            for i in range(D.shape[1] - 14):
                k = np.arange(i, i + 15)
                if (m[k] > .3).sum() < 12: continue
                g = np.where(m[k] > .3, x[k], np.nan)
                if np.nanmin(g) < .12: continue
                t = g.reshape(5, 3); ascending = np.nansum(t[1:, 1] > t[1:, 0]) + np.nansum(t[1:, 2] > t[1:, 1]); y = np.where(m[k] > .3, c[k, 1], np.nan).reshape(5, 3); ascending += np.nansum(y[:, 1] < y[:, 0]) + np.nansum(y[:, 2] < y[:, 1])
                if ascending < 15: continue
                # fingers of one hand sit close together: small spread compared with the body
                if np.nanmax(np.nanstd(c[k][m[k] > .3], 0)) > .06: continue
                score = ascending + np.nanmin(g) * 4
                if best is None or score > best[0]: best = (score, i)
            if best is None:
                split = s._fingers_with_separate_thumb(m, c, x)
                if split is None: return s._fingers_by_position(m, c)
                tot += split[0]; o[sd] = split[1]; continue
            tot += best[0]; o[sd] = {j: [best[1] + 3 * n + q for q in range(3)] for n, j in enumerate(FINGERS)}
        return [((tot, o))]

    def _fingers_by_position(s, m, c):
        """early characters number their finger bones level by level; each bone is matched to the place it has in other characters of the same body type"""
        from scipy.optimize import linear_sum_assignment
        import json, os
        table = {k: A(v, float).reshape(15, 3) for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fingers.json'))).items()}; best = None
        for kind, X in table.items():
            o = {}; total = 0
            for sd, sg in (('L', 1), ('R', -1)):
                k = np.where((m > .3) & (c[:, 0] * sg > .12))[0]
                if len(k) < 13: break
                d = np.linalg.norm(c[k][None] * [sg, 1, 1] - X[:, None], axis=2); r, j = linear_sum_assignment(np.minimum(d, .05)); e = np.full(15, .05); pick = np.full(15, -1); e[r] = d[r, j]; pick[r] = k[j]; ok = e < .016
                if ok.sum() < 13 or np.ptp(pick[ok]) > 22: break
                for i in np.where(~ok)[0]: pick[i] = pick[i - 1] if i % 3 else pick[i + 1]   # a finger bone the character does not use: its neighbour moves that part
                total += np.minimum(e, .02).sum(); o[sd] = {f: [int(q) for q in pick[3 * n:3 * n + 3]] for n, f in enumerate(FINGERS)}
            if len(o) == 2 and (best is None or total < best[0]): best = (total, o)
        return [(10 - best[0] * 20, best[1])] if best else []

    def _fingers_with_separate_thumb(s, m, c, x):
        """four fingers in sequence (twelve bones) plus the three-bone chain nearest to the index finger, for one hand"""
        def outward(k): t, y = x[k].reshape(-1, 3), c[k, 1].reshape(-1, 3); return (np.diff(t, axis=1) > 0).sum() + (np.diff(y, axis=1) < 0).sum()
        best = None; n = len(m)
        for i in range(n - 11):
            k = np.arange(i, i + 12)
            if (m[k] <= .3).any() or x[k].min() < .12 or c[k].std(0).max() > .06 or outward(k) < 14: continue
            roots = c[k[::3]]; step = np.linalg.norm(np.diff(roots, axis=0), axis=1)
            if step.max() > .06: continue
            score = outward(k) + x[k].min() * 4
            if best is None or score > best[0]: best = (score, i)
        if best is None: return None
        i = best[1]; root = c[i]; pinky = c[i + 9]; thumb = None
        for j in range(n - 2):
            k = np.arange(j, j + 3)
            if (j + 2 >= i and j < i + 12) or (m[k] <= .3).any(): continue
            length = np.linalg.norm(np.diff(c[k], axis=0), axis=1); d = np.linalg.norm(c[k] - root, axis=1).max()
            if d > .13 or length.min() < .008 or length.max() > .06 or not (np.diff(c[k, 1]) < 0).all() or np.linalg.norm(c[k[2]] - pinky) < np.linalg.norm(c[k[2]] - root): continue
            if thumb is None or d < thumb[0]: thumb = (d, j)
        if thumb is None: return None
        starts = [thumb[1], i, i + 3, i + 6, i + 9]; return best[0], {f: [a, a + 1, a + 2] for f, a in zip(FINGERS, starts)}

    def _main_bone(s, m, drop=(), middle=None):
        w = s.D[m].sum(0).astype(float); w[[x for x in drop if x is not None]] = 0
        if middle is not None: w[np.abs(s.c[:, 0]) > middle] = 0
        return int(w.argmax()) if w.max() > 0 else None

    def _neighbour_bones(s, a, drop=()):
        """bones sharing vertices with bone a, strongest first"""
        if a is None: raise ModError("The character's legs or arms were not found in the example mod (it may be a mod for a special form).")
        w = np.minimum(s.D, s.D[:, [a]]).sum(0); w[[x for x in (a, *drop) if x is not None]] = 0; return w

    def _find_body(s):
        T, P, k = s.T, s.P, s.H / 1.318; s.v = {}; jr = [q for d in s.fingers.values() for t in d.values() for q in t]
        for sd, sg in (('L', 1), ('R', -1)):
            t, r = along(P, T, sd); w = np.zeros(s.nm)
            for f in s.fingers[sd].values(): w += s._neighbour_bones(f[0], jr)
            s.v['hand', sd] = int(w.argmax()); b = [*jr, s.v['hand', sd]]
            s.v['forearm', sd] = s._main_bone((t > 1.15) & (t < 1.60) & (r < .07 * k), b); central = list(np.where(np.abs(s.c[:, 0]) < .05 * k)[0]); s.v['upper_arm', sd] = s._main_bone((t > .30) & (t < .80) & (r < .08 * k), [*b, s.v['forearm', sd], *central])   # a coat over the arm may belong to the chest
            off = lambda q: project_onto((s.c[q] * [sg, 1, 1])[None], T['shoulder'], T['elbow'])[1][0]; u = s.v['upper_arm', sd]
            if u is not None and off(u) > .07 * k:   # an ornament behind the shoulder carries more points than the arm inside it
                q = s._main_bone((t > .30) & (t < .80) & (r < .055 * k), [*b, s.v['forearm', sd], *central, u])
                if q is not None and off(q) < .07 * k: s.v['upper_arm', sd] = q
            t, r = along(P, T, sd, True); near = P[:, 0] * sg > -.005; s.v['calf', sd] = s._main_bone(near & (t > 1.25) & (t < 1.75) & (r < .08 * k))
            s.v['foot', sd] = s._main_bone(near & (P[:, 1] < T['leg'][1] * .6) & (r < .16 * k), [s.v['calf', sd]])
            j = s._main_bone(near & (P[:, 1] < T['leg'][1] * .55) & (P[:, 2] > T['fingers'][2] + .02 * k), [s.v['calf', sd], s.v['foot', sd]]); 
            if j is not None and s.c[j][1] < T['leg'][1] and s.c[j][0] * sg > 0 and s._neighbour_bones(s.v['foot', sd])[j] > 1 and s.m[j] > .05 * s.m[s.v['foot', sd]]:
                if s.c[j][2] < s.c[s.v['foot', sd]][2]: s.v['foot', sd], j = j, s.v['foot', sd]
                s.v['toe', sd] = j
            w = s._neighbour_bones(s.v['calf', sd], [s.v['foot', sd]]); w[(s.c[:, 1] < T['knee'][1]) | (s.c[:, 1] > T['hip'][1] + .10 * k) | (s.c[:, 0] * sg < 0)] = 0; q = s.D[(t > .55) & (t < .95) & (r < .10 * k)].sum(0); w = w * (q > .1 * q.max()); s.v['thigh', sd] = int(w.argmax()) if w.max() > .5 else s._main_bone(near & (t > .30) & (t < .85) & (r < .08 * k), [*jr, s.v['calf', sd]])
        lim = [x for x in s.v.values()] + jr; tg = np.abs(P[:, 0]) < .09 * k; y = P[:, 1]; hy, by, ly, ky = T['hip'][1], T['shoulder'][1], T['neck'][1], T['head'][1]
        s.v['head', ''] = s._main_bone(y > ky + .10 * k, lim, .06 * k); lim.append(s.v['head', '']); core = tg & (np.abs(P[:, 2] - T['neck'][2]) < .125 * k)   # close to the body, so a scarf or backpack is not taken for the chest
        s.v['chest', ''] = s._main_bone(core & (y > by - .06 * k) & (y < by + .01 * k), lim, .03 * k); low = list(np.where((s.c[:, 1] < by) | (s.c[:, 1] > ky + .04 * k))[0]); s.v['neck', ''] = s._main_bone(tg & (y > (by + ly) / 2 + .012 * k) & (y < (ly + ky) / 2) & (np.hypot(P[:, 0], P[:, 2] - T['neck'][2]) < .048 * k), [*lim, s.v['chest', ''], *low], .03 * k); lim.append(s.v['neck', ''])
        for sd in 'LR':
            sg = 1 if sd == 'L' else -1; w = s._neighbour_bones(s.v['upper_arm', sd], [*lim, s.v['chest', '']]); w[(s.c[:, 0] * sg < .02 * k) | (s.c[:, 0] * sg > T['shoulder'][0] + .010 * k) | (s.c[:, 1] < by - .10 * k) | (s.c[:, 2] > T['shoulder'][2] + .10 * k)] = 0   # in front of that lie the breast bones
            if w.max() > .5: s.v['clavicle', sd] = int(w.argmax())
        s._mirror(k); lim += [s.v[x] for x in s.v if x[0] == 'clavicle']; w = np.minimum(s._neighbour_bones(s.v['thigh', 'L'], lim), s._neighbour_bones(s.v['thigh', 'R'], lim)); w[(np.abs(s.c[:, 0]) > .05 * k)] = 0; s.v['pelvis', ''] = int(w.argmax()) if w.max() > .05 else s._main_bone(tg & (np.abs(y - hy - .04 * k) < .04 * k), lim, .04)
        # spine bones: owners of horizontal slices from hips to chest, bottom to top
        s.spine = [s.v['pelvis', '']]
        for h in np.linspace(hy + .06 * k, by - .03 * k, 14):
            q = s._main_bone(tg & (np.abs(y - h) < .015 * k) & (np.abs(P[:, 2]) < .13 * k), [], .03 * k)
            if q is not None and q not in s.spine and q not in lim and s.D[tg & (np.abs(y - h) < .015 * k)][:, q].sum() > .30 * (tg & (np.abs(y - h) < .015 * k)).sum(): s.spine.append(q)
        if s.v['chest', ''] in s.spine: s.spine.remove(s.v['chest', ''])
        s.spine.append(s.v['chest', ''])
        s._game_order(k, jr)
        for a in s.v:
            if s.v[a] is None: raise ModError(f'Bone "{" ".join(a)}" was not found in the example mod.')
        s._doubtful(k)

    def _doubtful(s, k):
        """a main bone in the wrong place tears the new model, so it is named in the log"""
        T = s.T; bad = []; seen = {}
        for a, j in s.v.items():
            c = s.c[j]; sg = {'L': 1, 'R': -1}.get(a[1], 0); j = int(j)
            if s.m[j] < .5: continue   # a covered bone carries no points, so its place is unknown
            if sg and c[0] * sg < -.01 * k or a[0] in ('neck', 'chest', 'pelvis') and abs(c[0]) > .05 * k or a[0] in ('chest', 'pelvis') and abs(c[2]) > .14 * k or a[0] == 'neck' and j != s.v['chest', ''] and not T['shoulder'][1] - .03 * k < c[1] < T['head'][1] + .06 * k or j in seen and {a[0], seen[j][0]} != {'neck', 'chest'}: bad.append(' '.join(a).strip())
            seen[j] = a
        s.doubtful = bad
        if bad: s.log(f"Warning: the character's {', '.join(bad)} could not be recognised with certainty. Look at the running picture; if that part tears, use another example mod of this character.")

    def _plausible(s, a, j, k):
        """does bone j carry vertices where body part a of this body type is?"""
        if not 0 <= j < s.nm or s.m[j] < .5: return False
        T, c, sg = s.T, s.c[j], {'L': 1, 'R': -1}.get(a[1], 0); q = np.abs(c) if sg else c
        if sg and c[0] * sg < -.01 * k: return False
        ends = dict(thigh=('hip', 'knee'), calf=('knee', 'leg'), forearm=('elbow', 'hand'), clavicle=('neck', 'shoulder')).get(a[0])
        if ends: p, r = project_onto(q[None], T[ends[0]], T[ends[1]]); return bool(-.35 < p[0] < 1.35 and r[0] < .11 * k)
        if a[0] == 'foot': return bool(c[1] < T['leg'][1] * 1.4 and c[2] < T['fingers'][2] + .06 * k)
        if a[0] == 'toe': return bool(c[1] < T['leg'][1] and c[2] > T['leg'][2] + .03 * k)
        if a[0] == 'neck': return bool(abs(c[0]) < .03 * k and T['shoulder'][1] < c[1] < T['head'][1] + .06 * k)
        return bool(abs(c[0]) < .05 * k and c[1] > T['head'][1] - .03 * k)   # head

    def _game_order(s, k, finger_bones):
        """The game numbers its bones in one of two fixed orders, seen in all original characters. Counting from the hands gives every
        main bone; a counted bone replaces the guess only when it also sits in the right place."""
        L, R = s.v['hand', 'L'], s.v['hand', 'R']; v = {}; spine = []
        up = lambda j: 0 <= j < s.nm and j not in finger_bones and s.m[j] > .5 and abs(s.c[j][0]) < .04 * k and s.T['hip'][1] - .02 * k < s.c[j][1] < s.T['shoulder'][1] + .06 * k
        # by name: head, L calf, L clavicle, L fingers, L foot, L forearm, L hand, L thigh, L toe, neck, R calf, R clavicle, ..., spine, spine1, spine2
        if L < R and s._plausible(('foot', 'L'), L - 2, k) and s._plausible(('foot', 'R'), R - 2, k):
            s.order = 'by name'; gap = R - L - 6; calf = L - 2 - gap
            v = {('foot', 'L'): L - 2, ('forearm', 'L'): L - 1, ('thigh', 'L'): L + 1, ('toe', 'L'): L + 2, ('neck', ''): L + 3, ('calf', 'R'): L + 4, ('clavicle', 'R'): L + 5, ('foot', 'R'): R - 2, ('forearm', 'R'): R - 1, ('thigh', 'R'): R + 1, ('toe', 'R'): R + 2, ('calf', 'L'): calf, ('clavicle', 'L'): calf + 1, ('head', ''): calf - 1}; j = R + 3
            while up(j) and len(spine) < 3 and (not spine or s.c[j][1] > s.c[spine[-1]][1]): spine.append(j); j += 1
        # from the root up: spine, spine1, spine2, neck, head, clavicle ... forearm, hand, fingers; each leg from thigh to toe
        elif s.v['neck', ''] == 3 and s.v['head', ''] == 4 and s.v['chest', ''] == 2 and up(1):
            s.order = 'by hierarchy'; spine = [0, 1, 2]; v = {(n, sd): s.v['calf', sd] + d for sd in 'LR' for n, d in (('thigh', -1), ('foot', 1), ('toe', 2))} | {('forearm', sd): s.v['hand', sd] - 1 for sd in 'LR'}
        else: s.order = None
        s.corrected = {}
        for a, j in v.items():
            if s.v.get(a) != j and s._plausible(a, j, k): s.corrected[a] = (s.v.get(a), j); s.v[a] = j
        if s.v['neck', ''] is None: s.v['neck', ''] = L + 3 if s.order == 'by name' and s._plausible(('neck', ''), L + 3, k) else s.v['chest', '']   # a covered neck may carry no vertices
        if spine and s.c[spine[-1]][1] > s.T['shoulder'][1] - .20 * k:
            new = [s.v['pelvis', '']] + [x for x in spine if x != s.v['pelvis', '']]
            if new != s.spine: s.corrected['spine', ''] = (s.spine, new); s.spine = new; s.v['chest', ''] = new[-1]
        if s.corrected: s.log('Bones corrected with the game\'s own bone order: ' + ', '.join(' '.join(a).strip() for a in s.corrected))

    def _mirror(s, k):
        """Genshin skeletons are symmetric: right bones are matched to their left partners"""
        jr = [q for d in s.fingers.values() for t in d.values() for q in t]
        for a in ('upper_arm', 'clavicle', 'thigh'):
            if (a, 'L') not in s.v: s.v.pop((a, 'R'), None); continue
            b = s.v[a, 'L']; d = np.linalg.norm(s.c - s.c[b] * FX, axis=1) + .05 * np.abs(np.log(np.maximum(s.m, 1e-6) / s.m[b])); d[[*jr, b]] = 9; d[s.m < .5] = 9; j = int(d.argmin())
            if d[j] < .06 * k: s.v[a, 'R'] = j

    def joint_between(s, a, b):
        """joint estimate: centre of the vertices shared by bones a and b"""
        w = np.minimum(s.D[:, a], s.D[:, b]).astype(float); return (s.P * w[:, None]).sum(0) / w.sum() if w.sum() > .3 else None

    def _joint_estimates(s):
        for sd in 'LR':
            for t in s.fingers[sd].values():
                p = [s.joint_between(s.v['hand', sd], t[0]), s.joint_between(t[0], t[1]), s.joint_between(t[1], t[2])]; c = s.c[t]
                for i in range(3):
                    if p[i] is None: p[i] = c[i] - (c[2] - c[0]) * .25
                s.v['joint', sd, t[0]] = p + [c[2] + (c[2] - p[2]) * .9]
        p = [s.joint_between(s.v['chest', ''], s.v['neck', '']), s.joint_between(s.v['neck', ''], s.v['head', ''])]
        s.neck_ends = [x if x is not None else s.T[k] for x, k in zip(p, ('neck', 'head'))]
        # switch heights between spine bones, used to split torso weights
        s.switch_heights = []
        for a, b in zip(s.spine, s.spine[1:]): q = s.joint_between(a, b); s.switch_heights.append(q[1] if q is not None else (s.c[a][1] + s.c[b][1]) / 2)
        s.switch_heights = list(np.maximum.accumulate(s.switch_heights))

    def _profile(s):
        """weight split between bones (helpers included) by position along arms and legs"""
        s.prof = {}; k = s.H / 1.318; jr = [q for d in s.fingers.values() for t in d.values() for q in t]
        for sd in 'LR':
            for nm, leg in (('arm', False), ('leg', True)):
                t, r = along(s.P, s.T, sd, leg); group = [s.v[x, sd] for x in (LEG if leg else ARM) if (x, sd) in s.v]; sg = 1 if sd == 'L' else -1; m = (r < (.10 if leg else .07) * k) & (t > .02) & (t < 2.25) & (s.P[:, 0] * sg > 0); W = s.D[m].astype(float).copy(); drop = [*jr, *s.spine, *[s.v[x] for x in s.v if x[0] in ('clavicle', 'head', 'neck')]]; W[:, drop] = 0
                if leg:
                    others = np.setdiff1d(np.arange(s.nm), group); W[:, others] = 0
                else:   # arm helper bones: share vertices with the arm and sit near its axis
                    _, rc = along(s.c, s.T, sd); ik = sum(s._neighbour_bones(g) for g in group); helper = [q for q in range(s.nm) if q not in group and q not in drop and rc[q] < .035 * k and s.c[q][0] * sg > s.T['shoulder'][0] * .85 and ik[q] > 2]; W[:, np.setdiff1d(np.arange(s.nm), group + helper)] = 0; s.v['helper', sd] = helper
                g = np.linspace(0, 2.3, 47); Q = np.zeros((len(g), s.nm)); tm = t[m]
                for i, x in enumerate(g):
                    h = np.exp(-((tm - x) / .035) ** 2); q = h @ W; Q[i] = q / q.sum() if q.sum() > .5 else np.nan
                ok = np.isfinite(Q[:, 0]); 
                if ok.sum() < 8: raise ModError(f'Weights of {nm} in the example mod could not be read.')
                for j in range(s.nm): Q[:, j] = np.interp(g, g[ok], Q[ok, j])
                s.prof[nm, sd] = (g, Q)

    def limb_weights(s, P, sd, leg=False):
        t, _ = along(P, s.T, sd, leg); g, Q = s.prof['leg' if leg else 'arm', sd]; x = np.clip(np.interp(t, g, np.arange(len(g))), 0, len(g) - 1.001); i = x.astype(int); f = (x - i)[:, None]; return Q[i] * (1 - f) + Q[i + 1] * f

    def torso_weights(s, P):
        y = P[:, 1]; B = s.spine; D = np.zeros((len(P), s.nm))
        if len(B) == 1: D[:, B[0]] = 1; return D
        lb = .035 * s.H / 1.318; t = A([sm(h - lb, h + lb, y) for h in s.switch_heights]); upper = np.r_[np.ones((1, len(P))), t]; lower = np.r_[t, np.zeros((1, len(P)))]
        for k, b in enumerate(B): D[:, b] = np.clip(upper[k] - lower[k], 0, None)
        return D / np.maximum(D.sum(1, keepdims=True), 1e-9)

    def summary(s): return {f'{a[0]} {a[1]}'.strip(): int(v) for a, v in s.v.items() if a[0] not in ('joint', 'helper')} | {'spine': [int(x) for x in s.spine]}
