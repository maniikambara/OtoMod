"""Fits the source model to the character's body: shape, bone weights and piece assembly."""
import re
from .base import *
from .source import FINGERS
from .skeleton import ARM, LEG
from . import skullcap

KINDS = ('body', 'hair', 'accessory', 'neck', 'face', 'skip')
EYE_CENTERS = {'Small female': [.0400, 1.1060, .0860], 'Medium female': [.0403, 1.3820, .0910], 'Tall female': [.0400, 1.5840, .1035], 'Medium male': [.0400, 1.5000, .1150], 'Tall male': [.0400, 1.6750, .0600]}
DEFAULTS = dict(head=1.0, width=1.0, arm=1.0, leg=1.0, shoe=1.0, heel=1.0, cloth_sway=.25, hair_sway=.22, collar_lift=.0025, outline=.9)


def bone_groups(S):
    """meaning of each source bone after climbing to the nearest body bone, and its depth in a cloth or hair chain"""
    base = {'pelvis', 'spine', 'neck', 'head', 'clavicle', *ARM, *LEG, 'tail'} | {f'{j}{i}' for j in FINGERS for i in range(3)}; o = []; depth = np.zeros(len(S.name)); kind = []
    for i, (a, sd) in enumerate(S.meaning):
        j = i; n = 0; jn = ''
        while j >= 0:
            a, sd = S.meaning[j]; a = a.replace('helper_', '')
            if a in base: break
            if a in ('cloth', 'hair'): jn = jn or a; n += 1
            j = S.parent_of[j]
        o.append((a, sd) if j >= 0 else ('loose', '')); depth[i] = n; kind.append(jn)
    return o, depth, kind


def guess_kinds(S, log=print):
    """guessed kind of each model part; the user can change it in the GUI"""
    ar, _, jn = bone_groups(S); head_bones = A([a in ('head',) for a, _ in ar]); neck_bones = A([a == 'neck' for a, _ in ar]); loose_bones = A([a == 'loose' for a, _ in ar]); mt = A([a[0] in ('eye', 'facial') for a in S.meaning]); rb = A([j == 'hair' for j in jn]); o = []
    for b in S.parts:
        n = b['name'].lower(); u = np.unique(b['F']); m = b['B'][u].mean(0) if len(u) else b['B'].mean(0); h = m[head_bones].sum(); X = b['P'][u] if len(u) else b['P']; headwear = re.search(r'hat|cap(?!e)|crown|helm|tiara', n) and np.abs(X.mean(0) - S.joint('head')).max() < .4
        if np.abs(X).max() > 4 and b['image'] is not None and m[loose_bones].sum() < .5: log(f'Warning: {b["name"]} was skipped because its coordinates are broken in the model file.')
        if b['image'] is None or re.search(r'weapon(?!.*body)|prop\b|(?:^|_)ef(?:_|\d|$)|effect|glass_?fx|petb|chongwu', n) or m[loose_bones].sum() > .6 and not headwear or np.abs(X).max() > 4: j = 'skip'
        elif re.search(r'face|eye|brow|lash|mouth|teeth|tongue|iris|screen|skin_face', n) or m[mt].sum() > .02 and h > .9: j = 'face'
        elif re.search(r'hair|toufa|bangs', n) and not re.search('metal|acc|band', n) and h > .5 or m[rb].sum() > .5: j = 'hair'
        elif len(b['F']) < 900 and np.ptp(X, axis=0).max() < .2 and m[neck_bones].sum() > .15 and 'neck' in n + ' '.join(S.name[i].lower() for i in np.argsort(-m)[:2]): j = 'neck'
        else: j = 'accessory' if h > .9 else 'body'
        o.append(j)
    from .split_parts import split_parts
    return split_parts(S, o, bone_groups, log)


class Assembly:
    def __init__(s, S, C, R, kind, settings=None, log=print):
        s.S, s.C, s.R, s.kind, s.log = S, C, R, kind, log; s.a = {**DEFAULTS, **(settings or {})}; s.ar, s.depth, s.jn = bone_groups(S); s.O = []; s.k = R.H / 1.318
        s._find_slots(); s._find_iris(); s._find_neck(); s._build_transforms(); s._pair_tails(); s._transfer(); s._assemble()

    # ---------- material from the example mod
    def _find_slots(s):
        """draw slots for hair and body, following the example mod"""
        b, R = s.R.b, s.R; ba = [R.v[x] for x in R.v if x[0] in (*ARM, *LEG)]; nr, nb = [], []
        for g in b['image']:
            if not len(g['F']): nr.append(-1); nb.append(-1); continue
            D = b['D'][g['F']].mean(1); y = b['P'][g['F']].mean(1)[:, 1]; nr.append((D[:, R.v['head', '']] * (y > R.H + .06 * s.k)).sum()); nb.append(D[:, ba].sum())
        s.hair_slot, s.body_slot = b['image'][int(np.argmax(nr))], b['image'][int(np.argmax(nb))]

    def _find_iris(s):
        """the character's own iris in the example mod: a small symmetric bone pair at the front of the head"""
        s.iris = None; best = None; k = s.k
        for b in s.C.base:
            F = np.concatenate([g['F'] for g in b['image']]); 
            if not len(F): continue
            D, P = b['D'], b['P']; u = np.unique(F); m = D[u].sum(0); y0 = EYE_CENTERS[s.R.body_type]
            for i in range(D.shape[1]):
                if m[i] < 8 or m[i] > 1500: continue
                q = P[u][D[u, i] > .5]
                if len(q) < 8 or np.ptp(q, axis=0).max() > .075 or not .020 < q[:, 0].mean() < .075 or q[:, 2].mean() < .02 or abs(q[:, 1].mean() - y0[1]) > .06: continue
                c = (q.min(0) + q.max(0)) / 2
                for j in range(D.shape[1]):
                    if j == i or not .5 < m[j] / m[i] < 2: continue
                    r = P[u][D[u, j] > .5]
                    if len(r) and np.abs((r.min(0) + r.max(0)) / 2 * FX - c).max() < .006:
                        score = -np.linalg.norm(c - y0)
                        if best is None or score > best[0]: best = (score, b, i, j, c)
        if best is None: s.eye = A(EYE_CENTERS[s.R.body_type]); s.log("Warning: no iris found in the example mod; eye position uses the body type's standard values."); return
        _, b, i, j, c = best; s.eye = c; D = b['D']; o = []
        for g in b['image']:
            f = g['F'][(D[g['F']][:, :, [i, j]].max(2) > .5).all(1)] if len(g['F']) else g['F']
            if len(f): o.append((g, f))
        s.iris = dict(b=b, parts=o, main=b is s.R.b)

    def _find_neck(s):
        """the character's own neck, jaw and ear skin from the example mod"""
        b, R = s.R.b, s.R; s.neck = None; vl, vk = R.v['neck', ''], R.v['head', '']; best = None; T = R.T
        from .texture import point_colors, looks_like_skin, example_skin_color
        kw = example_skin_color(s.C)
        for g in b['image']:
            F = g['F']
            if not len(F) or 'Diffuse' not in g['tex']: continue
            c = b['P'][F].mean(1); m = (np.abs(c[:, 0]) < .12 * s.k) & (c[:, 1] > T['shoulder'][1]) & (c[:, 1] < s.eye[1] + .05 * s.k); F = F[m]
            if not len(F): continue
            col = point_colors(g['tex']['Diffuse'], b['UV'][F].mean(1)); kl = looks_like_skin(col); cp = islands(b['P'], F)
            for q in range(min(cp.max() + 1, 40)):
                f = F[cp == q]; w = b['D'][np.unique(f)][:, vl].mean(); x = b['P'][np.unique(f)]
                flat_color = kl[cp == q].mean() > .8 and g is s.body_slot and np.linalg.norm(np.median(col[cp == q], 0) - kw) < 45
                if not (flat_color or w >= .12 and kl[cp == q].mean() >= .3) or abs(x[:, 0].mean()) > .015 or not (x[:, 1].min() < R.neck_ends[1][1] < x[:, 1].max()): continue
                score = kl[cp == q].sum() * max(min(w, .5), .1)
                if best is None or score > best[0]: best = (score, g, f, kl[cp == q])
        if best is None: s.log("Warning: no neck skin found in the example mod; the model's own neck is used."); return
        _, g, f, kl = best; P = b['P']; y = P[f].mean(1)[:, 1]
        # lower limit: the lowest height that is skin all the way around (the example's collar below it is dropped)
        bk = y[~kl]; bk = bk[bk < R.neck_ends[1][1] + .02 * s.k]; y0 = np.quantile(bk, .9) if len(bk) > 6 else y.min(); f = f[(kl | (y > y0 + .02 * s.k)) & (y > T['neck'][1] - .006 * s.k)]; cp = islands(P, f); f = f[cp == 0]
        s.neck = f; X = P[np.unique(f)]; tg = np.hypot(X[:, 0], X[:, 2] - R.neck_ends[0][2]) < .065 * s.k; s.join_height = float(np.quantile(X[tg][:, 1], .02)) if tg.any() else float(X[:, 1].min()); s.neck_samples = sample_points(P, f, 60000)[:2]

    # ---------- shape
    def _build_transforms(s):
        S, T, a = s.S, s.R.T, s.a; q = lambda x, sd='': S.joint(x, sd); hs, ks = q('pelvis'), q('head'); s.sk = sk = (T['head'][1] - T['hip'][1]) / (ks[1] - q('thigh', 'L')[1])
        ba = (q('upper_arm', 'L') + q('upper_arm', 'R') * FX) / 2; lh = q('neck') if q('neck') is not None else (ba * [0, 1, 1] + ks) / 2; pa = (q('thigh', 'L') + q('thigh', 'R') * FX) / 2; lu = (q('calf', 'L') + q('calf', 'R') * FX) / 2
        ys = A([pa[1], ba[1], max(lh[1], ba[1] + .01), ks[1]]); yt = A([T['hip'][1], T['shoulder'][1], T['neck'][1], T['head'][1]]); ys = np.maximum.accumulate(ys + A([0, 1e-4, 2e-4, 3e-4])); zs = A([pa[2], ba[2], lh[2], ks[2]]); zt = A([T['hip'][2], T['shoulder'][2], T['neck'][2], T['head'][2]]); bw = (yt[0] - T['knee'][1]) / (ys[0] - lu[1])
        # torso depth follows the bone landmarks along the height, since games place spine bones differently
        def torso(P):
            y = P[:, 1]; ty = np.interp(y, ys, yt); ty = np.where(y < ys[0], yt[0] + (y - ys[0]) * bw, np.where(y > ys[-1], yt[-1] + (y - ys[-1]) * sk, ty)); x = P[:, 0] * sk * a['width']
            # games place the shoulder joint at different heights below the neck; only the shoulders follow the joint, while chest and collar keep the model's own proportions
            at_shoulder = sm(.55, 1.10, np.abs(P[:, 0]) / ba[0]) * sm(ys[1] - .025 * s.k, ys[1] + .015 * s.k, y); even = np.interp(y, ys[[0, 2, 3]], yt[[0, 2, 3]]); inside = (y > ys[0]) & (y < ys[-1]); ty = np.where(inside, ty + (even - ty) * (1 - at_shoulder), ty)
            # the difference in shoulder width is spread in proportion over the chest, so fabric panels widen together with the skin
            near = sm(T['shoulder'][1] - .20 * s.k, T['shoulder'][1] - .06 * s.k, ty) * (1 - sm(T['neck'][1] - .045 * s.k, T['neck'][1] + .02 * s.k, ty)); r = np.abs(P[:, 0]) / ba[0]; x = x + np.sign(x) * (T['shoulder'][0] - ba[0] * sk * a['width']) * np.where(r < 1, r, 1) * near
            return np.c_[x, ty, np.interp(y, ys, zt) + (P[:, 2] - np.interp(y, ys, zs)) * sk]
        s.torso = torso; s.M = {}; tn = s.ground = float(s._example_ground()); ts = min(b['P'][np.unique(b['F'])][:, 1].min() for b, j in zip(S.parts, s.kind) if j not in ('skip', 'face') and len(b['F']))
        leg_offsets = s._leg_gap(ts)
        for sd, sg in (('L', 1), ('R', -1)):
            m = A([sg, 1, 1.]); c = lambda k: T[k] * m + A([sg * leg_offsets.get(k, 0), 0, 0]); pg, bt, tp = q('thigh', sd), q('calf', sd), q('foot', sd); hp = c('hip').copy(); hp[0] += .5 * (pg[0] * sk - hp[0]); g = sk * a['leg']; sf = sk * a['shoe']
            tk = c('leg').copy(); hy = np.clip((tk[1] - tn) / ((tp[1] - ts) * sf), 1, 1.22) * a['heel']; tk[1] = tn + (tp[1] - ts) * sf * hy; s.M['thigh', sd] = segment_map(pg, bt, hp, c('knee'), g); s.M['calf', sd] = segment_map(bt, tp, c('knee'), tk, g)
            j = q('toe', sd); ps = lambda v: np.arctan2(v[0], v[2]); u = (j - tp) if j is not None else A([0, 0, 1.]); w = (T['fingers'] - T['leg']) * m; d = np.clip(ps(w) - ps(u), -.35, .35); cs, sn = np.cos(d), np.sin(d); Rt = A([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]]); Mf = np.diag([sf, sf * hy, sf]) @ Rt; s.M['foot', sd] = s.M['toe', sd] = (Mf, tk - Mf @ tp)
            la, lb, tg = q('upper_arm', sd), q('forearm', sd), q('hand', sd); g = sk * a['arm']; s.M['upper_arm', sd] = segment_map(la, lb, c('shoulder'), c('elbow'), g); s.M['forearm', sd] = segment_map(lb, tg, c('elbow'), c('hand'), g); m_ = segment_map(lb, tg, c('elbow'), c('hand'), sk, L=sk)[0]; s.M['hand', sd] = (m_, c('hand') - m_ @ tg)
            for jr in FINGERS:
                p = [q(f'{jr}{i}', sd) for i in range(3)]; vg = s.R.fingers[sd][jr]; t = s.R.v['joint', sd, vg[0]]
                if any(x is None for x in p): continue
                p.append(p[2] + (p[2] - p[1]) * .85)
                # example finger joints are used only when plausible next to the moved hand
                h = [m_ @ x + s.M['hand', sd][1] for x in p]
                if max(np.linalg.norm(x - y) for x, y in zip(h, t)) > .045: s.log(f'Finger {jr} {sd} keeps the hand shape of the model.'); t = h
                for i in range(3): s.M[f'{jr}{i}', sd] = segment_map(p[i], p[i + 1], t[i], t[i + 1], sk * .97) if np.linalg.norm(p[i + 1] - p[i]) > 1e-4 else s.M['hand', sd]
        # head: the model's eye point lands exactly on the character's eye
        s._find_source_iris(); e = s.source_eye; kh = (s.eye[0] / e[0]) if e is not None and e[0] > .008 else sk; kh = float(np.clip(kh, sk * .82, sk * 1.22)) * a['head']; s.kh = kh
        if e is None: s.log("Warning: the model's eyes were not recognised; the head is scaled by body height.")
        ps = e * [0, 1, 1] if e is not None else ks; pt = s.eye * [0, 1, 1] if e is not None else T['head']; s.head = lambda P: (P - ps) * kh + pt; s.log(f'Body scale {sk:.3f}, head scale {kh:.3f}, ground {tn:.3f}')

    def _leg_gap(s, ts):
        """legs and shoes wider than the character's body are moved outwards so left and right do not touch"""
        S, T, a = s.S, s.R.T, s.a; q = lambda x: (S.joint(x, 'L') + S.joint(x, 'R') * FX) / 2; pu = {'knee': ('calf', a['leg']), 'leg': ('foot', a['shoe'])}; o = {}
        for k, (x, g) in pu.items():
            j = [i for i, y in enumerate(s.ar) if y in ((x, 'L'), ('toe', 'L')) and (x == 'foot' or y[0] == x) and not s.jn[i]]; c = q(x); d = 0
            for b, jn in zip(S.parts, s.kind):
                if jn in ('skip', 'face') or not len(b['F']): continue
                u = np.unique(b['F']); u = u[b['B'][u][:, j].sum(1) > .6]; u = u[np.abs(b['P'][u, 1] - c[1]) < (.5 if x == 'foot' else .12)]
                if len(u): d = max(d, c[0] - np.quantile(b['P'][u, 0], .003))
            o[k] = float(np.clip(d * s.sk * g + .003 - T[k][0], 0, .035 if x == 'foot' else .015))
        if max(o.values()) > .001: s.log(f'Legs moved outwards {o["knee"] * 1000:.0f} mm at the knee, {o["leg"] * 1000:.0f} mm at the shoe')
        return o

    def _example_ground(s):
        b = s.R.b; u = np.unique(np.concatenate([g['F'] for g in b['image']])); q = b['D'][u][:, [s.R.v[x] for x in s.R.v if x[0] in ('foot', 'toe')]].sum(1) > .5; return np.clip(b['P'][u][q][:, 1].min(), -.075, .02)

    def _find_source_iris(s):
        """the model's iris islands: weighted to eye bones, or the most disc-like in the eye part"""
        s.iris_s = s.source_eye = None; im = A([a == 'eye' for a, _ in s.S.meaning]); candidates = []
        for n, (b, j) in enumerate(zip(s.S.parts, s.kind)):
            if j != 'face' or not len(b['F']): continue
            cp = islands(b['P'], b['F']); eye_share = b['B'][:, im].sum(1) if im.any() else np.zeros(len(b['P'])); nm = b['name'].lower(); bn = 'eye' in nm and 'brow' not in nm and 'lash' not in nm or 'iris' in nm
            for k in range(min(cp.max() + 1, 80)):
                f = b['F'][cp == k]; u = np.unique(f); x = b['P'][u]; sz = np.ptp(x, axis=0); c = (x.min(0) + x.max(0)) / 2
                if not (.012 < sz[0] < .055 and .014 < sz[1] < .06 and .6 < sz[1] / sz[0] < 2.2) or abs(c[0]) < .015: continue
                q = eye_share[u].mean() + .5 * bn
                if q > .3: candidates.append((q * 10 + len(f) / 50, n, f, c, sz))
        kk = {}
        for sg in (1, -1):
            z = [x for x in candidates if x[3][0] * sg > 0]
            if z: kk[sg] = max(z, key=lambda x: x[0])
        if len(kk) < 2: from .split_parts import eye_pair; kk = eye_pair(s.S, s.kind) or {}
        if len(kk) == 2: s.iris_s = kk; s.source_eye = (kk[1][3] + kk[-1][3] * FX) / 2

    def _pair_tails(s):
        """pair the model's tail chains with the character's; tail geometry is bent along the character's chain"""
        R, S = s.R, s.S; owned = {v for k, v in R.v.items() if isinstance(v, int)} | {q for d in R.fingers.values() for t in d.values() for q in t} | set(R.spine) | {q for x in 'LR' for q in R.v['helper', x]}; s.others = [i for i in range(R.nm) if i not in owned and R.m[i] > .5]; rt = []; run = []
        for i in s.others + [10 ** 6]:
            if run and i == run[-1] + 1 and R.joint_between(run[-1], i) is not None and np.linalg.norm(R.c[i] - R.c[run[-1]]) < .16 * s.k and R.c[i][2] < R.c[run[-1]][2]: run.append(i); continue
            if len(run) >= 4 and R.c[run[-1]][2] < -.24 * s.k and np.abs(R.c[run][:, 0]).max() < .20: rt.append(run)
            run = [i]
        # a base bone shared by several tails belongs to none of them
        if len(rt) > 1: rt = [r[next(i for i in range(len(r)) if i == len(r) - 3 or max(np.minimum(R.D[:, r[i]], R.D[:, o[0]]).sum() for o in rt if o is not r) < .5):] for r in rt]
        s.target_tails = []
        for r in rt:
            p = [R.joint_between(i, j) for i, j in zip(r, r[1:])]; c = R.c[r]; lim = [i for i in range(R.nm) if i not in r and abs(R.c[i][0]) < .03 and 0 < R.c[i][2] - c[0][2] < .16 * s.k and R.c[i][1] > c[0][1]]
            share = [np.minimum(R.D[:, i], R.D[:, r[0]]).sum() for i in lim]; base_bone = lim[int(np.argmax(share))] if share and max(share) > .5 else R.v['pelvis', '']; s.target_tails.append((r, A([c[0] - (p[0] - c[0]), *p, c[-1] + (c[-1] - p[-1]) * 1.1]), base_bone))
        ak = [i for i, (a, _) in enumerate(S.meaning) if a == 'tail' and S.meaning[S.parent_of[i]][0] != 'tail']; s.source_tails = []
        for i in ak:
            r = [i]
            while True:
                n = [k for k, p in enumerate(S.parent_of) if p == r[-1] and S.meaning[k][0] == 'tail']
                if not n: break
                r.append(n[0])
            if len(r) >= 3: s.source_tails.append(r)
        s.tail_match = {}
        if s.source_tails and s.target_tails:
            tt = sorted(s.target_tails, key=lambda x: x[1][:, 0].mean()); ss = sorted(s.source_tails, key=lambda r: S.pos[r][:, 0].mean())
            for k, r in enumerate(ss):
                for q in r: s.tail_match[q] = (r, tt[min(k * len(tt) // len(ss), len(tt) - 1)])
            s.log(f'Tails: {len(ss)} model chains mapped to {len(tt)} character tail chains')
        elif s.source_tails: s.log("This character has no tail bones; the model's tail is fixed rigidly to the hips.")

    def _sweep_tail(s, P, r, tj, scale):
        """sweep the tail's cross-sections from the model curve to the character curve; returns positions and weights"""
        ps = s.S.pos[r]; ps = np.r_[ps, [ps[-1] + (ps[-1] - ps[-2])]]; vg, pt, base_bone = tj; pt = np.r_[s.torso(ps[:1]) + A([0, 0, .03 * s.k]), pt]   # the tail starts where the model's does, a little inside the body so no gap opens
        def curve(p): L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return L, p
        Ls, ps = curve(ps); Lt, pt = curve(pt); g = np.linspace(-.1 * Ls[-1], Ls[-1] * 1.35, 160); f = lambda L, p, x: np.stack([np.where(x < 0, p[0, a] + x * (p[1] - p[0])[a] / (L[1] - L[0]), np.where(x > L[-1], p[-1, a] + (x - L[-1]) * (p[-1] - p[-2])[a] / (L[-1] - L[-2]), np.interp(x, L, p[:, a]))) for a in range(3)], 1)
        from scipy.ndimage import gaussian_filter1d as hl
        cs = hl(f(Ls, ps, g), 4, axis=0, mode='nearest'); _, i = cKDTree(cs).query(P); ds = unit(np.gradient(cs, axis=0)); u = g[i] + ((P - cs[i]) * ds[i]).sum(1); k = Lt[-1] / (g[i].max() if len(i) else 1); k = min(max(k, scale * .75), scale * 1.25); ct = hl(f(Lt, pt, g * k), 6, axis=0, mode='nearest'); dt = unit(np.gradient(ct, axis=0)); a = np.interp(u, g, np.arange(len(g))); j = np.clip(a.astype(int), 0, len(g) - 2); w = (a - j)[:, None]
        C = ct[j] * (1 - w) + ct[j + 1] * w; Q = np.zeros_like(P); Rm = {q: arc_rotation(ds[q], dt[q]) for q in np.unique(i)}
        for q, m in Rm.items(): z = i == q; v = P[z] - cs[q]; v = v - (v @ ds[q])[:, None] * ds[q]; Q[z] = C[z] + v @ m.T * scale
        t = np.interp(u * k, Lt, np.arange(len(Lt))) - 1; D = np.zeros((len(P), s.R.nm)); n = len(vg); x = np.clip(t - .5, 0, n - 1.0001); q = x.astype(int); h = sm(0, 1, x - q); D[np.arange(len(P)), A(vg)[q]] = 1 - h; D[np.arange(len(P)), A(vg)[np.minimum(q + 1, n - 1)]] += h
        ak = 1 - sm(-.25, .6, t); hp = ak * (1 - sm(-1., -.35, t)) * .7; D *= (1 - ak)[:, None]; D[:, base_bone] += ak - hp; D[:, s.R.v['pelvis', '']] += hp; return Q, D

    def _transfer(s):
        """move every vertex and compute its weights"""
        R, S = s.R, s.S; nm = R.nm; E = np.eye(nm); s.Q, s.D = [], []; b = R.b; u = np.unique(np.concatenate([g['F'] for g in b['image']])); Dl = b['D'][u][:, s.others].astype(float) if s.others else np.zeros((len(u), 0)); ok = Dl.sum(1) > .5; Xl = b['P'][u][ok]; Dl = Dl[ok]; Dl /= np.maximum(Dl.sum(1, keepdims=True), 1e-9); ek = {q for r, *_ in s.target_tails for q in r}; tl = A([q not in ek for q in s.others], bool); upper = Xl[:, 1] > R.T['shoulder'][1] - .30 * s.k; hair_bones = (Dl[:, tl].sum(1) > .5 if len(tl) else np.zeros(len(Xl), bool))
        for b, jn in zip(S.parts, s.kind):
            P, B = b['P'], b['B'].astype(float); n = len(P)
            if jn in ('skip', 'face'): s.Q.append(None); s.D.append(None); continue
            Bk = {}; [Bk.__setitem__(x, Bk.get(x, 0) + B[:, i]) for i, x in enumerate(s.ar) if i not in s.tail_match and B[:, i].any()]; H = np.zeros(n); Q = np.zeros((n, 3)); D = np.zeros((n, nm)); remaining = np.zeros(n)
            for (a, sd), w in Bk.items():
                if a in ('head', 'loose') or jn == 'hair' and a == 'neck': H += w
                elif (a, sd) in s.M: M, g = s.M[a, sd]; Q += w[:, None] * (P @ M.T + g)
                else: remaining += w
            if jn in ('hair',): H = H + remaining; remaining = remaining * 0
            Q += H[:, None] * s.head(P) + remaining[:, None] * s.torso(P)
            # the centre seam of shorts stays centred even when the legs move outwards
            w = sum((Bk.get(('thigh', sd), 0) for sd in 'LR'), np.zeros(n)); x = P[:, 0] * s.sk; h = 1 - sm(.004, .032, np.abs(x)); f = np.clip(w * 3, 0, 1) * h; Q[:, 0] = Q[:, 0] * (1 - f) + x * f
            for r, tj in {tuple(v[0]): v[1] for v in s.tail_match.values()}.items():
                w = B[:, list(r)].sum(1); z = w > 0
                if z.any(): q, d = s._sweep_tail(P[z], list(r), tj, s.sk); Q[z] += q * w[z, None]; D[z] += d * w[z, None]
            for sd in 'LR':
                for group, leg in ((ARM, False), (LEG, True)):
                    w = sum((Bk.get((a, sd), 0) for a in group if a != 'toe' or ('toe', sd) not in R.v), np.zeros(n)); z = w > 0
                    if z.any(): D[z] += R.limb_weights(Q[z], sd, leg) * w[z, None]
                if ('toe', sd) in R.v and ('toe', sd) in Bk: D[:, R.v['toe', sd]] += Bk['toe', sd]
                for jr in FINGERS:
                    for i in range(3): D[:, R.fingers[sd][jr][i]] += Bk.get((f'{jr}{i}', sd), 0)
                w = Bk.get(('clavicle', sd)); 
                if w is not None: D += w[:, None] * E[R.v.get(('clavicle', sd), R.v['chest', ''])]
            w = Bk.get(('neck', ''), 0) * (jn != 'hair') + np.zeros(n); D += w[:, None] * E[R.v['neck', '']]; D += H[:, None] * E[R.v['head', '']]; w = sum((Bk[x] for x in Bk if x[0] in ('pelvis', 'spine', 'tail')), np.zeros(n)) * (jn != 'hair'); z = w > 0
            if z.any(): D[z] += R.torso_weights(Q[z]) * w[z, None]
            D[D.sum(1) < 1e-6, R.v['head', ''] if jn == 'hair' else R.v['pelvis', '']] = 1; D /= D.sum(1, keepdims=True)
            # cloth and hair: a small share of the weight follows the character's nearby physics bones
            for x, strength, choose in (('cloth', s.a['cloth_sway'], ~upper), ('hair', s.a['hair_sway'], upper)):
                kj = A([q == x for q in s.jn]); w = (B[:, kj] * np.minimum(s.depth[kj] / 3, 1)).sum(1)
                if jn == 'hair' and x == 'hair' and w.max() < .05: y = Q[:, 1]; w = 1 - sm(s.eye[1] - .16 * s.k, s.eye[1] - .02 * s.k, y)   # hair without bones: tips only
                z = w > .02; q = choose & hair_bones
                if not z.any() or q.sum() < 30 or strength <= 0: continue
                d = cKDTree(Xl[q]).query(Q[z])[0]; G = np.zeros((z.sum(), nm)); G[:, s.others] = nearest_weights(Q[z], Xl[q], Dl[q], 40, .02); f = (np.clip(w[z], 0, 1) * strength * np.exp(-(d / (.12 * s.k)) ** 2))[:, None]; D[z] = D[z] * (1 - f) + G * f
            # long cloth below the hips follows the thigh on its side so the legs do not cut through
            kj = A([q == 'cloth' and a[0] in ('pelvis', 'spine') for q, a in zip(s.jn, s.ar)]); w = B[:, kj].sum(1); z = w > .02
            if z.any(): y, x = Q[z, 1], Q[z, 0]; hp = R.T['hip'][1]; dp = sm(-.06, .08, Q[z, 2]); f = w[z] * (1 - sm(hp - .16 * s.k, hp + .03 * s.k, y)) * (.42 * dp + .24 * (1 - dp)); kr = sm(-.06, .06, x)[:, None]; D[z] = D[z] * (1 - f[:, None]) + (E[R.v['thigh', 'L']] * kr + E[R.v['thigh', 'R']] * (1 - kr)) * f[:, None]
            # cloth and hair that would reach below the ground are shortened smoothly
            high = s.ground + .30 * s.k; loose_part = 1 - np.clip(sum((Bk.get((a, sd), 0) for a in LEG for sd in 'LR'), np.zeros(n)), 0, 1); z = (Q[:, 1] < high) & (loose_part > .5)
            if z.any() and Q[z, 1].min() < s.ground + .005: lowest = Q[z, 1].min(); Q[z, 1] += (high - Q[z, 1]) / (high - lowest) * (s.ground + .012 * s.k - lowest) * loose_part[z]
            D = smooth_weights(Q, b['F'], D, 2) if len(b['F']) else D; cp = islands(Q, b['F'])
            for k in range(cp.max() + 1 if len(cp) else 0):   # small ornaments are rigid so they do not stretch
                v = np.unique(b['F'][cp == k])
                size = np.ptp(P[v], axis=0) * s.sk
                if jn != 'hair' and len(v) > 20 and .015 * s.k < size.min() and size.max() < .07 * s.k and size.min() > .45 * size.max() and (Bk.get(('neck', ''), np.zeros(n))[v].mean() > .3 or abs(Q[v][:, 1].mean() - R.neck_ends[0][1]) < .035 * s.k and np.abs(Q[v][:, 0].mean()) < .02 * s.k):   # solid neck ornaments such as bells keep their own shape, because the neck may be shorter or longer
                    Q[v] = (Q[v].min(0) + Q[v].max(0)) / 2 + (P[v] - (P[v].min(0) + P[v].max(0)) / 2) * s.sk; s.log(f'Ornament kept in shape: {size[0] * 100:.1f} x {size[1] * 100:.1f} x {size[2] * 100:.1f} cm at height {Q[v][:, 1].mean():.2f}')
                if np.ptp(Q[v], axis=0).max() < .085 * s.k and D[v].max(0).sum() > 1.02 and not D[v][:, [q for d in R.fingers.values() for t in d.values() for q in t]].any(): D[v] = D[v].mean(0)
            s.Q.append(Q); s.D.append(D)

    # ---------- assembly
    def add_piece(s, slot, tag, tex, P, F, UV, D, N, material_class, alpha=1.0, **k):
        if not len(F): return
        F, P, UV, D, N = compact(F, P, UV, D, N); a = P[F]; F = F[np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) > 1e-10]
        if len(F): s.O.append(dict(slot=slot, tag=tag, tex=tex, P=P, F=F, UV=UV, D=soften_to_four(D / np.maximum(D.sum(1, keepdims=True), 1e-9)), N0=N, material_class=material_class, alpha=alpha, **k))

    def _assemble(s):
        R, S = s.R, s.S; E = np.eye(R.nm); T = R.T
        for n, (b, jn) in enumerate(zip(S.parts, s.kind)):
            Q = s.Q[n]
            if Q is None: continue
            F = b['F']; N = normal(Q, F); hard = (b['N'] ** 2).sum(1) > .5; welded = weld(b['P']); N0 = np.where(hard[:, None], b['N'], N)
            # smooth normals from the new shape; hard source edges stay hard
            spread = np.zeros(welded.max() + 1); r = np.zeros((welded.max() + 1, 3)); np.add.at(r, welded, unit(N0)); c = np.bincount(welded); spread = np.linalg.norm(r, axis=1) / np.maximum(c, 1); sharp = spread[welded] < .93
            if sharp.any(): fn = unit(np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])); v = np.zeros_like(Q); [np.add.at(v, F[:, a], fn) for a in range(3)]; N = np.where(sharp[:, None], unit(v + 1e-12), N)
            if s.neck is not None and jn in ('body', 'accessory', 'neck'):
                if jn == 'neck': c = Q[F].mean(1); F = F[c[:, 1] < s.join_height + .012 * s.k]; ax = np.c_[0 * Q[:, 0], Q[:, 1], np.full(len(Q), R.neck_ends[0][2])]; Q = ax + (Q - ax) * .96
                else:
                    from .texture import point_colors, looks_like_skin
                    c = Q[F].mean(1); rj = np.hypot(c[:, 0], c[:, 2] - R.neck_ends[0][2]) < .075 * s.k; dk = rj & (c[:, 1] > s.join_height + .012 * s.k)
                    if dk.any() and jn == 'body': kl = np.zeros(len(F), bool); kl[dk] = looks_like_skin(point_colors(S.image[b['image']], b['UV'][F[dk]].mean(1)));  F = F[~kl]   # the model's neck above the join is replaced by the original neck
                    u = np.unique(F); u = u[(np.hypot(Q[u, 0], Q[u, 2] - R.neck_ends[0][2]) < .11 * s.k) & (Q[u, 1] > s.join_height - .01 * s.k) & (Q[u, 1] < R.neck_ends[1][1] + .03 * s.k)]
                    if len(u): Q, remaining = push_out(Q, F, u, s.neck_samples, s.a['collar_lift']); s.log(f'{b["name"]}: {len(u)} vertices near the neck checked, still intersecting: {remaining}')
            rb = jn == 'hair'; tx = f'{"H" if rb else "O"}{b["image"]}'; s.add_piece('hair' if rb else 'body', f'{b["name"]}#{n}', tx, Q, F, b['UV'], s.D[n], N, 'hair' if rb else 'cloth', head=jn == 'accessory')
            s.Q[n] = Q
        b = R.b
        if s.neck is not None: s.add_piece('body', 'neck', 'Neck', b['P'], s.neck, np.full((len(b['P']), 2), .5), b['D'], b['N'], 'skin', .5, AO=1)
        if s.iris: s._add_iris()
        hr = [o for o in s.O if o['material_class'] == 'hair']
        if hr:   # skull cover behind the hair so there are no see-through gaps
            HP, HF, z = [], [], 0
            for o in hr: HP.append(o['P']); HF.append(o['F'] + z); z += len(o['P'])
            HP, HF = np.concatenate(HP), np.concatenate(HF); m = s.eye; c = A([0, m[1] + .055 * s.k, m[2] - .092 * s.k]); near = np.linalg.norm(HP[HF].mean(1) - c, axis=1) < .20 * s.k
            try: P, F, N = skullcap.skull_cover(HP, HF[near], c, m[1] - .055 * s.k, lambda y: np.interp(y, [m[1] - .01 * s.k, m[1] + .09 * s.k], [m[2] - .066 * s.k, m[2] - .030 * s.k]), (.078 * s.k, m[2] - .125 * s.k, m[2] - .09 * s.k, m[1] - .01 * s.k, m[1] + .08 * s.k), s.neck_samples if s.neck is not None else None); s.add_piece('hair', 'skull cover', 'Cap', P, F, np.full((len(P), 2), .5), np.tile(E[R.v['head', '']], (len(P), 1)), N, 'hair', 0, AO=1)
            except Exception as e: s.log(f'Skull cover skipped: {e}')

    def _add_iris(s):
        ir = s.iris; b = ir['b']; fs = np.concatenate([f for _, f in ir['parts']]); U = b['UV'][fs].reshape(-1, 2); lo, hi = U.min(0), U.max(0); ir['box'] = (lo, hi); UV = (b['UV'] - lo) / np.maximum(hi - lo, 1e-6) * .92 + .04; n = 0
        for g, f in ir['parts']: s.add_piece('iris:' + g['name'], 'iris', 'Eyes', b['P'], f, UV, b['D'], b['N'], 'eye', 0, AO=1, example_tex=g['tex'].get('Diffuse')); n += len(f)
