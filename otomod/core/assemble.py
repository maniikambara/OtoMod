"""Fits the source model to the character's body: shape, bone weights and piece assembly."""
import re
import cv2
import os
from .base import *
from .source import FINGERS
from .skeleton import ARM, LEG
from . import skullcap
from .feet import flatten_feet
from .hanging import let_hang, cape_chains, cape_weights
from .sway import physics_chains, hair_motion, tail_motion

KINDS = ('body', 'hair', 'accessory', 'neck', 'face', 'skip')
EYE_CENTERS = {'Small female': [.0456, 1.1021, .0898], 'Medium female': [.0421, 1.3824, .0917], 'Tall female': [.0408, 1.5642, .1070], 'Medium male': [.0418, 1.4575, .1111], 'Tall male': [.0381, 1.7016, .0791]}   # middle values of 126 original characters
DEFAULTS = dict(head=1.0, width=1.0, depth=1.0, arm=1.0, leg=1.0, shoe=1.0, heel=1.0, hang=1.0, cloth_sway=.25, hair_motion=.80, tail_motion=.70, collar_lift=.0025, collar=1.0, forehead=1.0, body_fit=1.0, skirt_follow=1.0, flow=1.0, outline=.9, glint=1.0)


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
        n = b.get('words', b['name']).lower(); u = np.unique(b['F']); m = b['B'][u].mean(0) if len(u) else b['B'].mean(0); h = m[head_bones].sum(); X = b['P'][u] if len(u) else b['P']; headwear = re.search(r'hat|cap(?!e)|crown|helm|tiara', n) and np.abs(X.mean(0) - S.joint('head')).max() < .4
        if np.abs(X).max() > 4 and b['image'] is not None and m[loose_bones].sum() < .5: log(f'Warning: {b["name"]} was skipped because its coordinates are broken in the model file.')
        if b['image'] is None or b.get('shell') or re.search(r'weapon(?!.*body)|prop\b|(?:^|_)ef(?:_|\d|$)|effect|glass_?fx|petb|chongwu', n) or m[loose_bones].sum() > .6 and not headwear or np.abs(X).max() > 4: j = 'skip'
        elif re.search(r'face|eye|brow|lash|mouth|teeth|tongue|iris|screen|skin_face|expression', n) or h > .5 and re.search(r'(?:^|[_ ])head(?:[_ ]|$)', n) and not re.search(r'hair|hat|dress|band|wear|gear|piece|acc|orn', n) or m[mt].sum() > .02 and h > .9: j = 'face'
        elif re.search(r'hair|toufa|bangs', n) and not re.search('metal|acc|band', n) and h > .5 or m[rb].sum() > .5: j = 'hair'
        elif len(b['F']) < 900 and np.ptp(X, axis=0).max() < .2 and m[neck_bones].sum() > .15 and 'neck' in n + ' '.join(S.english[i].lower() for i in np.argsort(-m)[:2]): j = 'neck'
        else: j = 'accessory' if h > .9 else 'body'
        o.append(j)
    # a head piece painted on the same picture as the eyes or face is the rest of that face
    facial = {b['image'] for b, j in zip(S.parts, o) if j == 'face'}
    for i, (b, j) in enumerate(zip(S.parts, o)):
        if j == 'accessory' and b['image'] in facial: o[i] = 'face'
    # a furry tail is often painted and stored with the hair; it must follow the hips, not the head
    low = A([a in ('pelvis', 'spine', 'tail', 'thigh') and j != 'hair' for (a, _), j in zip(ar, jn)])
    for b, j in list(zip(S.parts, o)):
        if j != 'hair' or not len(b['F']): continue
        cp = islands(b['P'], b['F']); w = b['B'][b['F']][:, :, low].sum(2).mean(1); off = (np.bincount(cp, w) / np.bincount(cp) > .7)[cp]
        if off.any() and not off.all(): S.parts.append({**b, 'name': b['name'] + ' (tail)', 'F': b['F'][off]}); o.append('body'); b['F'] = b['F'][~off]; log(f'{b["name"]}: {off.sum()} triangles below the head follow the hips')
    from .split_parts import split_parts
    return split_parts(S, o, bone_groups, log)


class Assembly:
    def __init__(s, S, C, R, kind, settings=None, log=print):
        s.S, s.C, s.R, s.kind, s.log = S, C, R, kind, log; s.a = {**DEFAULTS, **(settings or {})}; s.ar, s.depth, s.jn = bone_groups(S); s.O = []; s.k = R.H / 1.318
        flatten_feet(S, kind, log); s.strands = let_hang(S, kind, s.ar, s.depth, s.jn, s._source_ground(), s.a['hang'], log)
        s._find_slots(); s._find_iris(); s._find_neck(); s._build_transforms(); s._pair_tails(); s._transfer(); s._fit_body(); s._hair_over_forehead(); s._neck_behind_hair(); s._assemble(); s._bands_over_neck()

    kf = property(lambda s: HEAD_SIZE[s.R.body_type])   # head measures follow the head, body measures (k) the height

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
                if (np.abs(c - y0) > [.018, .045, .035]).any(): continue   # an ornament on the fringe
                for j in range(D.shape[1]):
                    if j == i or not .5 < m[j] / m[i] < 2: continue
                    r = P[u][D[u, j] > .5]
                    if len(r) and np.abs((r.min(0) + r.max(0)) / 2 * FX - c).max() < .006:
                        score = -np.linalg.norm(c - y0) + .05 * (D.shape[1] <= 4 or 'eye' in b['name'].lower())   # a part with two bones of its own is the eyes, one on the head may be an ornament
                        if best is None or score > best[0]: best = (score, b, i, j, c)
        if best is None: s.eye = A(EYE_CENTERS[s.R.body_type]); s.log("Warning: no iris found in the example mod; eye position uses the body type's standard values."); return
        _, b, i, j, c = best; s.eye = c; D = b['D']; o = []
        for g in b['image']:
            f = g['F'][(D[g['F']][:, :, [i, j]].max(2) > .5).all(1)] if len(g['F']) else g['F']
            if len(f): o.append((g, f))
        s.iris = dict(b=b, base=b, parts=o, main=b is s.R.b); s._original_iris(i, j)

    def _original_iris(s, i, j):
        """many example mods reshape the face and move the irises with it, but the finished mod shows the game's own face: irises that sit elsewhere are taken from the original files"""
        g = s.iris['base'].get('original')
        if g is None or max(i, j) >= g['D'].shape[1]: return
        D, P = g['D'], g['P']; o = []; first = {x['first']: x for x in s.iris['base']['image']}; spare = max(s.iris['parts'], key=lambda p: len(p[1]))[0]
        for x in g['image']:
            f = x['F'][(D[x['F']][:, :, [i, j]].max(2) > .5).all(1)] if len(x['F']) else x['F']
            if not len(f): continue
            cp = islands(P, f); height = A([np.ptp(P[f[cp == q]].reshape(-1, 3)[:, 1]) for q in range(cp.max() + 1)]); f = f[(height > .5 * height.max())[cp]]   # without the small light bars drawn over the original iris
            slot = first.get(x['first'], spare); o.append((dict(name=slot['name'], tex=x['tex']), f))
        if not o: return
        q = P[np.concatenate([f for _, f in o])].reshape(-1, 3); q = q[q[:, 0] * s.eye[0] > 0]
        if len(q) < 8: return
        c = (q.min(0) + q.max(0)) / 2; move = c - s.eye
        if not .001 < np.linalg.norm(move) < .03: return
        s.iris.update(b=g, parts=o); s.eye = c; s.log(f"The example mod moved the irises {np.linalg.norm(move) * 1000:.0f} mm for its own face; the original position is used, because the game's face stays")

    def _find_neck(s):
        """the character's own neck, jaw and ear skin from the example mod"""
        b, R = s.R.b, s.R; s.neck = None; vl, vk = R.v['neck', ''], R.v['head', '']; best = None; T = R.T
        from .texture import point_colors, looks_like_skin, example_skin_color
        if b.get('neck_faces') is not None:   # already cut out from the original files
            f = b['neck_faces']; X = b['P'][np.unique(f)]; s.neck = f; s.join_height = float(X[np.hypot(X[:, 0], X[:, 2] - R.neck_ends[0][2]) < .065 * s.k][:, 1].min()); s.neck_samples = sample_points(b['P'], f, 60000)[:2]; return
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
        if best is None and b.get('spare_neck'):
            b['neck_faces'], b['neck_picture'], name = b.pop('spare_neck'); s.log(f"The example mod's neck could not be told apart from its outfit: the original neck, jaw and ears of {name} are used"); return s._find_neck()
        if best is None: s.log("Warning: no neck skin found in the example mod; the model's own neck is used."); return
        _, g, f, kl = best; P = b['P']; y = P[f].mean(1)[:, 1]
        # lower limit: the lowest height that is skin all the way around (the example's collar below it is dropped)
        bk = y[~kl]; bk = bk[bk < R.neck_ends[1][1] + .02 * s.k]; y0 = np.quantile(bk, .9) if len(bk) > 6 else y.min(); keep = (kl | (y > y0 + .02 * s.k)) & (y > T['neck'][1] - .006 * s.k); keep |= s._neck_holes(P, f, keep); f = f[keep]; cp = islands(P, f); f = f[cp == 0]
        s.neck = f; X = P[np.unique(f)]; tg = np.hypot(X[:, 0], X[:, 2] - R.neck_ends[0][2]) < .065 * s.k; s.join_height = float(np.quantile(X[tg][:, 1], .02)) if tg.any() else float(X[:, 1].min()); s.neck_samples = sample_points(P, f, 60000)[:2]

    def _neck_holes(s, P, f, keep):
        """a band painted on the neck looks like cloth, but the surface under it is the neck: triangles that lie on it are kept too, or the neck ends in teeth"""
        k, z0 = s.k, s.R.neck_ends[0][2]; c = P[f].mean(1); r = np.hypot(c[:, 0], c[:, 2] - z0); a = np.arctan2(c[:, 0], c[:, 2] - z0); low, high = np.quantile(c[keep, 1], .02), s.R.neck_ends[1][1] + .03 * k; add = np.zeros(len(f), bool); mine = np.where(keep & (r < .075 * k) & (c[:, 1] < high))[0]
        n = unit(np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])); radial = np.abs(n[:, 0] * np.sin(a) + n[:, 2] * np.cos(a)); w = weld(P); known = np.zeros(w.max() + 1, bool); known[w[f[mine]]] = True
        if len(mine) < 6: return add
        for _ in range(6):
            near = known[w[f]].sum(1) >= 2; new = near & ~keep & ~add & (c[:, 1] > low) & (c[:, 1] < high) & (radial > .5)
            for i in np.where(new)[0]:
                m = mine[(np.abs(c[mine, 1] - c[i, 1]) < .015 * k) & (np.abs(np.angle(np.exp(1j * (a[mine] - a[i])))) < .8)]; new[i] = len(m) > 0 and r[i] < np.median(r[m]) + .005 * k
            if not new.any(): break
            add |= new; known[w[f[new]]] = True
        if add.any(): s.log(f'Neck: {int(add.sum())} triangles under a painted band kept')
        return add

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
            return np.c_[x, ty, np.interp(y, ys, zt) + (P[:, 2] - np.interp(y, ys, zs)) * sk * a['depth']]
        s.torso = torso; s.M = {}; tn = s.ground = float(s._example_ground()); ts = s._source_ground()
        leg_offsets = s._leg_gap(ts)
        for sd, sg in (('L', 1), ('R', -1)):
            m = A([sg, 1, 1.]); c = lambda k: T[k] * m + A([sg * leg_offsets.get(k, 0), 0, 0]); pg, bt, tp = q('thigh', sd), q('calf', sd), q('foot', sd); hp = c('hip').copy(); hp[0] += .5 * (pg[0] * sk - hp[0]); g = sk * a['leg']; sf = sk * a['shoe']
            tk = c('leg').copy(); hy = np.clip((tk[1] - tn) / ((tp[1] - ts) * sf), 1, 1.22) * a['heel']; tk[1] = tn + (tp[1] - ts) * sf * hy; s.M['thigh', sd] = segment_map(pg, bt, hp, c('knee'), g); s.M['calf', sd] = segment_map(bt, tp, c('knee'), tk, g)
            j = q('toe', sd); ps = lambda v: np.arctan2(v[0], v[2]); u = (j - tp) if j is not None else A([0, 0, 1.]); w = (T['fingers'] - T['leg']) * m; d = np.clip(ps(w) - ps(u), -.35, .35); cs, sn = np.cos(d), np.sin(d); Rt = A([[cs, 0, sn], [0, 1, 0], [-sn, 0, cs]]); Mf = np.diag([sf, sf * hy, sf]) @ Rt; s.M['foot', sd] = s.M['toe', sd] = (Mf, tk - Mf @ tp)
            la, lb, tg = q('upper_arm', sd), q('forearm', sd), q('hand', sd); g = sk * a['arm']; s.M['upper_arm', sd] = segment_map(la, lb, c('shoulder'), c('elbow'), g); s.M['forearm', sd] = segment_map(lb, tg, c('elbow'), c('hand'), g); m_ = segment_map(lb, tg, c('elbow'), c('hand'), sk, L=sk)[0]; s.M['hand', sd] = (m_, c('hand') - m_ @ tg)
            # the palm is turned as a whole so that the finger roots meet the character's, instead of pulling every finger there on its own
            roots = [(q(f'{jr}0', sd), A(s.R.v['joint', sd, s.R.fingers[sd][jr][0]][0]), 1. if jr != 'thumb' else .5) for jr in FINGERS if q(f'{jr}0', sd) is not None]
            if len(roots) >= 4:
                u, v, w = A([x[0] for x in roots]) - tg, A([x[1] for x in roots]) - c('hand'), A([x[2] for x in roots])[:, None]; a_, _, b_ = np.linalg.svd((v * w).T @ u); turn = a_ @ np.diag([1, 1, np.sign(np.linalg.det(a_ @ b_))]) @ b_; size = np.clip((w * (u @ turn.T) * v).sum() / (w * u * u).sum(), sk * .88, sk * 1.12); m0 = m_; m_ = turn * size
                dg = np.degrees(np.arccos(np.clip((np.trace(turn @ np.linalg.inv(m0 / np.cbrt(np.linalg.det(m0)))) - 1) / 2, -1, 1))); s.M['hand', sd] = (m_, c('hand') - m_ @ tg); s.log(f'Palm {sd} turned {dg:.0f} degrees to the character, size x{size / sk:.2f}, finger roots within {np.linalg.norm(u @ m_.T - v, axis=1).max() * 1000:.0f} mm')
            for jr in FINGERS:
                p = [q(f'{jr}{i}', sd) for i in range(3)]; vg = s.R.fingers[sd][jr]; t = s.R.v['joint', sd, vg[0]]
                if any(x is None for x in p): continue
                p.append(p[2] + (p[2] - p[1]) * .85)
                # example finger joints are used only when plausible next to the moved hand
                h = [m_ @ x + s.M['hand', sd][1] for x in p]
                if jr == 'thumb' and np.linalg.norm(A(t[1]) - t[0]) < .45 * np.linalg.norm(h[1] - h[0]): t = [h[0], *t[1:]]   # the ball of the thumb belongs mostly to the hand bone, so the first joint is estimated too far out and would squash the thumb
                turn = np.degrees(np.arccos(np.clip(unit(h[2] - h[0]) @ unit(A(t[2]) - t[0]), -1, 1)))
                if np.linalg.norm(h[0] - t[0]) > .05 or turn > 70:   # a curled finger is straightened to the character's joints, or it would bend around the wrong points
                     s.log(f'Finger {jr} {sd} keeps the hand shape of the model.'); t = h
                for i in range(3): s.M[f'{jr}{i}', sd] = segment_map(p[i], p[i + 1], t[i], t[i + 1], sk * .97) if np.linalg.norm(p[i + 1] - p[i]) > 1e-4 else s.M['hand', sd]
        # head: the model's eye point lands exactly on the character's eye
        s._find_source_iris(); e = s.source_eye; kh = (s.eye[0] / e[0]) if e is not None and e[0] > .008 else sk; kh = float(np.clip(kh, sk * .82, sk * 1.22)) * a['head']; s.kh = kh
        if e is None: s.log("Warning: the model's eyes were not recognised; the head is scaled by body height.")
        ps = e * [0, 1, 1] if e is not None else ks; pt = s.eye * [0, 1, 1] if e is not None else T['head']; s.head = lambda P: (P - ps) * kh + pt; s.log(f'Body scale {sk:.3f}, head scale {kh:.3f}, ground {tn:.3f}')
        s._keep_neck_visible(ba)

    def _keep_neck_visible(s, shoulder):
        """a head scaled up more than the body reaches further down: collar, scarf and shoulder pads go down with the chin, or the neck disappears"""
        S, k = s.S, s.k; face = [b for b, j in zip(S.parts, s.kind) if j == 'face' and len(b['F']) > 300]
        if not face or s.source_eye is None or s.a['collar'] <= 0: return
        P = np.concatenate([b['P'][np.unique(b['F'])] for b in face]); P = P[np.abs(P[:, 0]) < .012]
        if not len(P): return
        chin = P[P[:, 1].argmin()].astype(float); low = shoulder[1] - .16
        if not low < shoulder[1] < chin[1]: return
        # the game's own chin decides: the collar may come up to it with a small part of the gap the model has there
        real = s.eye[1] - .088 * np.sqrt(k); zn = s.R.neck_ends[0][2]; tops = []
        for b, j in zip(S.parts, s.kind):
            if j != 'body' or not len(b['F']) or b['image'] is None: continue
            u = np.unique(b['F']); u = u[(b['P'][u, 1] > shoulder[1]) & (b['P'][u, 1] < chin[1] + .04) & (np.abs(b['P'][u, 0]) < .05)]; Q = s.torso(b['P'][u].astype(float)); front = (np.hypot(Q[:, 0], Q[:, 2] - zn) < .085 * k) & (Q[:, 2] > zn + .015 * k); u, Q = u[front], Q[front]
            from .texture import point_colors, looks_like_skin
            if len(u): cloth = ~looks_like_skin(point_colors(S.image[b['image']], b['UV'][u]), True); tops.append(np.c_[Q[cloth, 1], b['P'][u][cloth, 1]])
        tops = np.concatenate(tops) if tops else np.zeros((0, 2))
        if len(tops) < 8: return
        i = int(np.argsort(tops[:, 0])[int(len(tops) * .97)]); gap = float(np.clip((chin[1] - tops[i, 1]) * s.sk * .6, .006 * k, .028 * k)); extra = float(np.clip(tops[i, 0] - (real - gap), 0, .05 * k))
        if extra < .002 * k: return
        old = s.torso; extra *= s.a['collar']
        def torso(P): Q = old(P); Q[:, 1] -= extra * sm(low, chin[1], P[:, 1]) * (1 - sm(.70, 1.35, np.abs(P[:, 0]) / shoulder[0])); return Q
        s.torso = torso; s.log(f'Collar and shoulder line lowered by up to {extra * 100:.1f} cm, so the neck stays visible under the chin')

    def _fit_body(s):
        """chest, waist, hips, shoulders and bending of the character's real body, when the original files are there"""
        from . import body_fit, skirt, sway
        r = body_fit.reference(s.R) if s.a['body_fit'] > 0 else None
        if r is None: body_fit.level_shoulders(s)
        else: body_fit.fit(s, r); body_fit.nape(s, r); body_fit.round_shoulders(s, r); body_fit.bend(s, r)
        skirt.follow(s, s.a['skirt_follow']); skirt.lay(s, s.a['skirt_follow']); sway.flow(s, s.a['flow']); sway.hold_armlets(s)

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

    def _source_ground(s):
        """the model's floor is the lowest point of its feet or shoes; sleeves and ornaments may hang lower"""
        feet = [i for i, (x, _) in enumerate(s.ar) if x in ('foot', 'toe')]; worn = [(b['P'][u][:, 1], b['B'][u][:, feet].sum(1) > .5) for b, j in zip(s.S.parts, s.kind) if j not in ('skip', 'face') and len(b['F']) for u in [np.unique(b['F'])]]
        y = np.concatenate([h[f] for h, f in worn]); return float(y.min()) if len(y) > 20 else float(min(h.min() for h, _ in worn))

    def _example_ground(s):
        b = s.R.b; u = np.unique(np.concatenate([g['F'] for g in b['image']])); q = b['D'][u][:, [s.R.v[x] for x in s.R.v if x[0] in ('foot', 'toe')]].sum(1) > .5; return np.clip(b['P'][u][q][:, 1].min(), -.075, .02)

    def _find_source_iris(s):
        """the model's iris islands: weighted to eye bones, or the most disc-like in the eye part"""
        s.iris_s = s.source_eye = None; im = A([a == 'eye' for a, _ in s.S.meaning]); candidates = []
        for n, (b, j) in enumerate(zip(s.S.parts, s.kind)):
            if j != 'face' or not len(b['F']): continue
            cp = islands(b['P'], b['F']); eye_share = b['B'][:, im].sum(1) if im.any() else np.zeros(len(b['P'])); nm = b.get('words', b['name']).lower(); bn = 'eye' in nm and 'brow' not in nm and 'lash' not in nm or 'iris' in nm
            for k in range(min(cp.max() + 1, 80)):
                f = b['F'][cp == k]; u = np.unique(f); x = b['P'][u]; sz = np.ptp(x, axis=0); c = (x.min(0) + x.max(0)) / 2
                if not (.010 < sz[0] < .055 and .010 < sz[1] < .06 and .6 < sz[1] / sz[0] < 2.2) or abs(c[0]) < .015: continue
                q = eye_share[u].mean() + .5 * bn - .4 * ('white' in nm)   # the white of the eye is an oval of the same size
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
        elif s.source_tails: s.log("This character has no tail bones; the model's tail hangs down behind the legs.")

    def _hang_tail(s, r, reach):
        """a tail drawn standing out is laid along a curve that hangs behind the legs, for characters without tail bones; None when it hangs already"""
        S, R, k = s.S, s.R, s.k; p = S.pos[r]; d = p[-1] - p[0]
        if -d[1] > .75 * np.linalg.norm(d): return None
        L = reach * s.sk; a = s.torso(p[:1])[0]; room = a[1] - s.ground - .10 * k; x = [0, .06, .12, .24, .5, .8, 1.]; back = A([0, .045, .075, .10, .115, .13, .17]) * k; low = A([0, .02, .06, .20, .50, .82, 1.]) * min(room, L * .93)
        c = np.c_[np.full(7, a[0]), a[1] - low, a[2] - back]; from scipy.interpolate import PchipInterpolator; c = PchipInterpolator(x, c)(np.linspace(0, 1, 24))[1:]; s.log(f'Tail of {L:.2f} m hung down behind the legs, tip {c[-1][1] - s.ground:.2f} m above the ground'); return [R.v['pelvis', '']] * len(c), c, R.v['pelvis', '']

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

    def _plain_tail(s):
        """bones of a tail for a character that has no tail of its own: a single chain behind the hips that is not cloth"""
        S = s.S; hip = S.joint('thigh', 'L'); hanging = lambda i: [k for k in range(len(S.name)) if S.parent_of[k] == i]; best = []
        for i, (a, _) in enumerate(S.meaning):
            if i in s.tail_match or s.jn[i] or a not in ('tail', 'others') or s.ar[i][0] not in ('pelvis', 'spine', 'tail') or S.parent_of[i] in best: continue
            q = [i]
            while (c := [k for k in hanging(q[-1]) if S.meaning[k][0] in ('tail', 'others')]): q.append(c[0])
            if len(q) >= 3 and S.pos[i][2] < hip[2] and abs(S.pos[q][:, 0]).max() < .12 * s.k and np.linalg.norm(S.pos[q[-1]] - S.pos[i]) > .15 * s.k and len(q) > len(best): best = q
        return best

    def _transfer(s):
        """move every vertex and compute its weights"""
        R, S = s.R, s.S; nm = R.nm; E = np.eye(nm); s.Q, s.D = [], []; b = R.b; u = np.unique(np.concatenate([g['F'] for g in b['image']])); Dl = b['D'][u][:, s.others].astype(float) if s.others else np.zeros((len(u), 0)); ok = Dl.sum(1) > .5; Xl = b['P'][u][ok]; Dl = Dl[ok]; Dl /= np.maximum(Dl.sum(1, keepdims=True), 1e-9); ek = {q for r, *_ in s.target_tails for q in r}; tl = A([q not in ek for q in s.others], bool); upper = Xl[:, 1] > R.T['shoulder'][1] - .30 * s.k; hair_bones = (Dl[:, tl].sum(1) > .5 if len(tl) else np.zeros(len(Xl), bool))
        s.chains = cape_chains(R, s.others, s.k) if s.strands else []
        if s.strands: s.log(f'Long sleeves and hair move with {len(s.chains)} cape bone chains' if s.chains else 'This character has no cape bones; long sleeves and hair follow the torso.')
        s.physics = physics_chains(R, getattr(R, 'meshes', [R.b]), s.eye); R.head_chains = [i for h in s.physics if h['root'] == 'head' for i in h['bones']]; count = lambda *r: sum(h['root'] in r for h in s.physics); s.log(f'Physics bones of the character: {count("head")} hair chains, {count("hips", "back")} chains at the hips and back'); s.motion = {}; tail_bones = s._plain_tail()
        tail_points = [b['P'][b['B'][:, tail_bones].sum(1) > .6] for b, j in zip(S.parts, s.kind) if tail_bones and j not in ('skip', 'face') and len(b['P'])]; tail_points = np.concatenate(tail_points) if tail_points else np.zeros((0, 3)); hung = s._hang_tail(tail_bones, float(np.linalg.norm(tail_points - S.pos[tail_bones[0]], axis=1).max())) if len(tail_points) else None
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
            # long sleeves keep their own length and shape from the point where they leave the arm
            for r in {x[1] for x in s.strands.values() if x[0] == 'cloth'}:
                h = sum(B[:, i] * x[2] for i, x in s.strands.items() if x[1] == r); z = h > 0   # shape only; the bones are chosen below
                if z.any(): p = S.pos[r]; m = s.M.get(s.ar[r]); g = m[0] @ p + m[1] if m else s.torso(p[None])[0]; Q[z] = Q[z] * (1 - h[z, None]) + (g + (P[z] - p) * s.sk) * h[z, None]
            # the centre seam of shorts stays centred even when the legs move outwards
            w = sum((Bk.get(('thigh', sd), 0) for sd in 'LR'), np.zeros(n)); x = P[:, 0] * s.sk; h = 1 - sm(.004, .032, np.abs(x)); f = np.clip(w * 3, 0, 1) * h; Q[:, 0] = Q[:, 0] * (1 - f) + x * f
            for r, tj in {tuple(v[0]): v[1] for v in s.tail_match.values()}.items():
                w = B[:, list(r)].sum(1); z = w > 0
                if z.any(): q, d = s._sweep_tail(P[z], list(r), tj, s.sk); Q[z] += q * w[z, None]; D[z] += d * w[z, None]
            if hung and (w := B[:, tail_bones].sum(1)).max() > .3:
                z = w > 0; q, _ = s._sweep_tail(P[z], tail_bones, hung, s.sk); w = np.clip(w[z], 0, 1)[:, None]; Q[z] = Q[z] * (1 - w) + q * w
            for sd in 'LR':
                for group, leg in ((ARM, False), (LEG, True)):
                    w = sum((Bk.get((a, sd), 0) for a in group if a != 'toe' or ('toe', sd) not in R.v), np.zeros(n)); z = w > 0
                    if z.any(): D[z] += R.limb_weights(Q[z], sd, leg) * w[z, None]
                if ('toe', sd) in R.v and ('toe', sd) in Bk: D[:, R.v['toe', sd]] += Bk['toe', sd]
                if any(x[0] == 'cloth' and s.ar[x[1]][1] == sd and s.ar[x[1]][0] in ARM for x in s.strands.values()): s._elbow_split(D, Bk, sd)
                for jr in FINGERS:
                    for i in range(3): D[:, R.fingers[sd][jr][i]] += Bk.get((f'{jr}{i}', sd), 0)
                w = Bk.get(('clavicle', sd)); 
                if w is not None: D += w[:, None] * E[R.v.get(('clavicle', sd), R.v['chest', ''])]
            w = Bk.get(('neck', ''), 0) * (jn != 'hair') + np.zeros(n); D += w[:, None] * E[R.v['neck', '']]; D += H[:, None] * E[R.v['head', '']]; w = sum((Bk[x] for x in Bk if x[0] in ('pelvis', 'spine', 'tail')), np.zeros(n)) * (jn != 'hair'); z = w > 0
            if z.any(): D[z] += R.torso_weights(Q[z]) * w[z, None]
            D[D.sum(1) < 1e-6, R.v['head', ''] if jn == 'hair' else R.v['pelvis', '']] = 1; D /= D.sum(1, keepdims=True)
            # long sleeves and hair hang from the back and move with the cape, so a lowered arm does not swing them through the body
            for r, kd in {(x[1], x[0]) for x in s.strands.values()}:
                root = s.ar[r]
                if kd == 'cloth' and root in R.v:   # the part still held by the arm follows the bone the model hangs it from, not the elbow below it
                    h = sum(B[:, i] for i, x in s.strands.items() if x[1] == r); D = D * (1 - h[:, None]) + E[R.v[root]] * h[:, None]
                h = s._leaving(B, Q, r); z = h > 0
                if z.any(): D[z] = D[z] * (1 - h[z, None]) + cape_weights(R, s.chains, Q[z], {'L': 1, 'R': -1}.get(s.ar[r][1], 0), s.k, min(1., s.a['cloth_sway'] * 2.8 if kd == 'cloth' else s.a['hair_motion'] * .85)) * h[z, None]
            # cloth and hair: a small share of the weight follows the character's nearby physics bones
            kj = A([q == 'hair' and i not in s.strands for i, q in enumerate(s.jn)]); hw = B[:, kj].sum(1)   # pigtails may be stored in an outfit part
            if jn == 'hair' or hw.max() > .3:
                w = (B[:, kj] * np.minimum(s.depth[kj] / 3, 1)).sum(1); held = sum((B[:, i] * x[2] for i, x in s.strands.items()), np.zeros(n)); m = hair_motion(R, s.physics, Q, b['F'], s.eye, s.k, s.a['hair_motion'], w)
                if m: f = (m[0] * (1 - held) * (1 if jn == 'hair' else np.clip(hw * 1.3, 0, 1)))[:, None]; D = D * (1 - f) + m[1] * f; s.motion['hair'] = s.motion.get('hair', 0) + float(f.sum()) / max(n, 1)
            if tail_bones:
                w = B[:, tail_bones].sum(1)
                if w.max() > .3:
                    x = np.linalg.norm(P - S.pos[tail_bones[0]], axis=1); m = tail_motion(R, s.physics, Q, x / np.quantile(x[w > .3], .98), s.k, s.a['tail_motion'])
                    if m: f = (m[0] * w)[:, None]; D = D * (1 - f) + m[1] * f; s.motion['tail'] = 1
            for x, strength, choose in (('cloth', s.a['cloth_sway'], ~upper), ('hair', 0 if any(h['root'] == 'head' for h in s.physics) else s.a['hair_motion'], upper)):
                kj = A([q == x and i not in s.strands for i, q in enumerate(s.jn)]); w = (B[:, kj] * np.minimum(s.depth[kj] / 3, 1)).sum(1)
                if jn == 'hair' and x == 'hair' and w.max() < .05: y = Q[:, 1]; w = 1 - sm(s.eye[1] - .16 * s.k, s.eye[1] - .02 * s.k, y)   # hair without bones: tips only
                z = w > .02; q = choose & hair_bones; Dx = Dl
                if x == 'cloth':   # long hair hangs from the head: cloth following it would twist when the head turns
                    from_head = np.isin(s.others, [i for h in s.physics if h['root'] == 'head' for i in h['bones']])
                    if from_head.any(): q = q & (Dl[:, from_head].sum(1) < .2); Dx = Dl * ~from_head; Dx = Dx / np.maximum(Dx.sum(1, keepdims=True), 1e-9)
                if not z.any() or q.sum() < 30 or strength <= 0: continue
                d = cKDTree(Xl[q]).query(Q[z])[0]; G = np.zeros((z.sum(), nm)); G[:, s.others] = nearest_weights(Q[z], Xl[q], Dx[q], 40, .02); f = (np.clip(w[z], 0, 1) * strength * np.exp(-(d / (.12 * s.k)) ** 2))[:, None]; D[z] = D[z] * (1 - f) + G * f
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
        if s.strands: s._join_layers()

    def _leaving(s, B, Q, r):
        """share of each vertex that no longer follows the bone its sleeve or strand hangs from"""
        t = [(i, x) for i, x in s.strands.items() if x[1] == r]
        if t[0][1][0] == 'hair': return sum(B[:, i] * x[2] for i, x in t) * .88
        a, sd = s.ar[r]
        if a == 'clavicle' or (a, sd) not in s.M: return sum(B[:, i] * x[2] for i, x in t)
        # a lowered arm should carry the sleeve sideways, not swing it: the arm's share falls with the distance from the shoulder
        c = s.R.T['shoulder'] * A([1 if sd == 'L' else -1, 1, 1.]); g = s.M[a, sd][0] @ s.S.pos[r] + s.M[a, sd][1]; d = np.linalg.norm(Q - c, axis=1); held = np.clip(np.linalg.norm(g - c) * 1.1 / np.maximum(d, 1e-6), 0, 1) * (1 - sm(0, 1.0 * s.k, g[1] - Q[:, 1]))
        return sum(B[:, i] for i, _ in t) * (1 - held)

    def _elbow_split(s, D, Bk, sd):
        """wide sleeves: upper arm or forearm as the model has it, because the position alone cannot tell a sleeve from the arm inside it"""
        R = s.R; up, fo = Bk.get(('upper_arm', sd), 0) + np.zeros(len(D)), Bk.get(('forearm', sd), 0) + np.zeros(len(D)); w = up + fo; z = w > .05; bt = R.v['helper', sd]; bs = [R.v['upper_arm', sd]] + [k for k in bt if abs(R.c[k][0]) < R.T['elbow'][0]]; bb = [R.v['forearm', sd]] + [k for k in bt if k not in bs]
        f = np.where(z, fo / np.maximum(w, 1e-6), 0); u0, f0 = D[:, bs].sum(1), D[:, bb].sum(1); t = u0 + f0
        for v, old, new in ((bs, u0, t * (1 - f)), (bb, f0, t * f)):
            q = z & (old > .02); D[np.ix_(q, v)] *= (new[q] / old[q])[:, None]; q = z & (old <= .02); D[np.ix_(q, v)] = 0; D[q, v[0]] = new[q]

    def _join_layers(s):
        """cloth layers a few millimetres apart get the same weights, or the inner one shows through when the arm moves"""
        cols = [i for i, (a, _) in enumerate(s.ar) if a == 'upper_arm' and i not in s.strands or i in s.strands and s.strands[i][0] == 'cloth' and s.ar[s.strands[i][1]][0] in ARM]; rows = [(n, np.where(b['B'][:, cols].sum(1) > .6)[0]) for n, b in enumerate(s.S.parts) if s.Q[n] is not None and s.kind[n] == 'body']; rows = [(n, z) for n, z in rows if len(z)]
        if not rows: return
        X = np.concatenate([s.Q[n][z] for n, z in rows]); W = np.concatenate([s.D[n][z] for n, z in rows]).astype(float); _, first = np.unique(np.round(X / .0005).astype(int), axis=0, return_index=True); T, V = X[first], W[first]
        d, i = cKDTree(T).query(X, 48); g = np.exp(-(d / (.010 * s.k)) ** 2); g /= g.sum(1, keepdims=True); N = np.zeros_like(W)
        for k in range(i.shape[1]): N += V[i[:, k]] * g[:, k:k + 1]
        c = 0
        for n, z in rows: s.D[n][z] = N[c:c + len(z)]; c += len(z)
        s._tuck_sleeves(rows, X)

    def _tuck_sleeves(s, rows, X):
        """a sleeve worn under another one stays 6 mm below it on the upper arm, so the two never touch"""
        k = s.k; NX, IV, C, IC, first = [], [], [], [], 0
        for n, z in rows:
            F = s.S.parts[n]['F']; q = normal(s.Q[n], F); m = np.zeros(len(q), bool); m[z] = True; cp = islands(s.Q[n], F); v = np.full(len(q), -1); v[F.ravel()] = np.repeat(cp, 3) + first; NX.append(q[z]); IV.append(v[z]); f = m[F].all(1)
            if f.any(): x, _, t = sample_points(s.Q[n], F[f], 60000); C.append(x); IC.append(cp[f][t] + first)
            first += cp.max() + 1
        if not C: return
        NX, IV, C, IC = map(np.concatenate, (NX, IV, C, IC)); side = np.where(X[:, 0] > 0, 1, -1)[:, None] * A([1, 0, 0]) + A([0, 1, 1]); p, e = s.R.T['shoulder'] * side, s.R.T['elbow'] * side; v = unit(e - p); along = ((X - p) * v).sum(1); axis = p + along[:, None] * v
        reach = np.linalg.norm(e - p, axis=1); use = (((X - axis) * NX).sum(1) > 0) & (along < reach * 1.05) & (IV >= 0); u = np.where(use)[0]
        if not len(u): return
        d, i = cKDTree(C).query(X[u], 64, distance_upper_bound=.014 * k); ok = np.isfinite(d); i = np.where(ok, i, 0); o = C[i] - X[u][:, None]; h = (o * NX[u][:, None]).sum(-1); near = ok & (np.linalg.norm(o - h[..., None] * NX[u][:, None], axis=-1) < .005 * k) & (IC[i] != IV[u][:, None])
        # which island is worn underneath is decided once for each pair, by the majority of places
        T = np.zeros((first, first)); a = np.repeat(IV[u][:, None], i.shape[1], 1); np.add.at(T, (a[near], IC[i][near]), np.sign(h[near])); under = T - T.T > 20
        w = near & under[a, IC[i]]; gap = np.where(w, h, 9.).min(1); push = np.zeros(len(X)); push[u] = np.where(w.any(1), np.clip(.006 * k - gap, 0, .014 * k), 0)
        if not push.any(): return
        j = cKDTree(X).query(X, 16)[1]; same = (IV[j] == IV[:, None]) & ((NX[j] * NX[:, None]).sum(-1) > .3); push = np.maximum(push, (push[j] * same).max(1) * .8) * use * sm(.12, .40, along / reach); c = 0
        for n, z in rows: s.Q[n][z] -= NX[c:c + len(z)] * push[c:c + len(z), None]; c += len(z)

    # ---------- assembly
    def _bands_over_neck(s):
        """a choker is a closed band close to the skin: where the character's neck is wider or shaped differently it is moved out, together with its bow and buckle, until it lies on the skin"""
        k, R = s.k, s.R; low, high = R.neck_ends[0][1] - .03 * k, R.neck_ends[1][1] + .02 * k; X = []
        from .texture import point_colors, looks_like_skin
        bare = lambda o: np.ones(len(o['F']), bool) if o['tex'] == 'Neck' else looks_like_skin(point_colors(s.S.image[int(o['tex'][1:])], o['UV'][o['F']].mean(1)), True)
        body = [o for o in s.O if o['slot'] == 'body' and (o['tex'] == 'Neck' or o['tex'][1:].isdigit())]
        for o in body:
            c = o['P'][o['F']].mean(1); F = o['F'][(c[:, 1] > low) & (c[:, 1] < high) & (np.hypot(c[:, 0], c[:, 2] - R.neck_ends[0][2]) < .06 * k)]
            if len(F): f = F[bare(dict(o, F=F))]; X += [sample_points(o['P'], f, 40000)[0]] if len(f) else []
        if not X: return
        X = np.concatenate(X)
        for o in body:
            if o['tex'] == 'Neck' or not len(o['F']): continue
            P, F = o['P'], o['F']; cp = islands(P, F); V = [np.unique(F[cp == q]) for q in range(cp.max() + 1)]; bands = []
            for q, v in enumerate(V):
                x = P[v]; size = np.ptp(x, axis=0)
                if not (low < x[:, 1].mean() < high and size[1] < .035 * k and .04 * k < size[0] < .10 * k and size[2] > .6 * size[0]): continue
                m = (x.min(0) + x.max(0)) / 2; a = np.arctan2(x[:, 0] - m[0], x[:, 2] - m[2])
                if len(np.unique(((a + np.pi) / (2 * np.pi) * 12).astype(int) % 12)) == 12 and not looks_like_skin(point_colors(s.S.image[int(o['tex'][1:])], o['UV'][F[cp == q]].mean(1)), True).mean() > .5: bands.append((v, m))
            for v, m in bands:
                polar = lambda Q: (np.arctan2(Q[:, 0] - m[0], Q[:, 2] - m[2]), np.hypot(Q[:, 0] - m[0], Q[:, 2] - m[2])); n = 48; bins = lambda a: ((a + np.pi) / (2 * np.pi) * n).astype(int) % n; x = P[v]; a, r = polar(x); tilt = np.linalg.lstsq(np.c_[x[:, [0, 2]], np.ones(len(x))], x[:, 1], rcond=None)[0]; off = lambda Q: Q[:, 1] - np.c_[Q[:, [0, 2]], np.ones(len(Q))] @ tilt; h = np.abs(off(x)).max()
                near = X[np.abs(off(X)) < h + .002 * k]; sa, sr = polar(near)
                fill = lambda a, r, f: (lambda y, ok: np.interp(np.arange(n), np.where(ok)[0], y[ok], period=n))(*(lambda y: (y, np.isfinite(y)))(A([f(r[bins(a) == j]) if (bins(a) == j).any() else np.nan for j in range(n)])))
                if len(near) < 200: continue
                reach, inner = fill(sa, sr, lambda z: np.quantile(z, .995)), fill(*polar(sample_points(P, F[np.isin(F, v).all(1)], 20000)[0]), np.min); push = np.clip(reach + .0012 * k - inner, 0, .02 * k); wide = np.max([np.roll(push, d) for d in (-1, 0, 1)], 0); push = np.mean([np.roll(wide, d) for d in (-1, 0, 1)], 0)
                if push.max() < .0005 * k: continue
                group = [v]; seen = cKDTree(x)   # bow and buckle touch the band
                for w in V:
                    y = P[w]
                    if w is not v and np.ptp(y, axis=0).max() < .05 * k and y[:, 1].min() > x[:, 1].min() - .012 * k and seen.query(y)[0].min() < .006 * k: group.append(w)
                P = o['P'] = P.copy()
                for w in group:
                    y = P[w]; a, r = polar(y); g = np.interp((a + np.pi) / (2 * np.pi) * n - .5, np.arange(n), push, period=n); g = g if w is v else np.full(len(w), np.interp((np.arctan2(*(y.mean(0) - m)[[0, 2]]) + np.pi) / (2 * np.pi) * n - .5, np.arange(n), push, period=n)); d = np.c_[y[:, 0] - m[0], np.zeros(len(y)), y[:, 2] - m[2]]
                    P[w] = y + (d if w is v else np.broadcast_to(d.mean(0), d.shape)) / np.maximum(np.hypot(*(d if w is v else np.broadcast_to(d.mean(0), d.shape))[:, [0, 2]].T), 1e-6)[:, None] * g[:, None]
                s.log(f'Neck band moved out by up to {push.max() * 1000:.0f} mm with {len(group) - 1} attached pieces, so it lies on the skin')

    def _real_face(s, az, el):
        """distance of the game's face from the middle of the head in the given directions (degrees); NaN where the head is open"""
        g = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'real_face.npy')); i, j = np.round((np.asarray(el) + 54) / 1.5).astype(int), np.round((np.asarray(az) + 96) / 1.5).astype(int); ok = (i >= 0) & (i < g.shape[0]) & (j >= 0) & (j < g.shape[1]); return np.where(ok, g[i.clip(0, g.shape[0] - 1), j.clip(0, g.shape[1] - 1)], np.nan) * s.kf

    def _hair_over_forehead(s):
        """the game keeps the character's own face and forehead: hair that dips below it is raised, and slits between locks through which the forehead shows are closed from behind"""
        k = s.kf; c = s.head_middle = A([0, s.eye[1], s.eye[2] - .085 * k]); hair = [n for n, j in enumerate(s.kind) if j == 'hair' and s.Q[n] is not None and len(s.S.parts[n]['F'])]; s.slits = None
        if not hair or s.a['forehead'] <= 0: return
        step = 1.5; az, el = np.meshgrid(np.arange(-90, 91, step), np.arange(-20, 52, step)); face = s._real_face(az, el); v = np.stack([np.sin(np.radians(az)) * np.cos(np.radians(el)), np.sin(np.radians(el)), np.cos(np.radians(az)) * np.cos(np.radians(el))], -1).reshape(-1, 3)
        def directions(points=500000):
            d = np.concatenate([sample_points(s.Q[n], s.S.parts[n]['F'], points)[0] for n in hair]) - c; r = np.linalg.norm(d, axis=1); d /= r[:, None]; m = (d[:, 2] > -.25) & (r < .30 * k); return d[m], r[m]
        most = 0
        for turn in range(2):
            d, r = directions(200000); high = A([np.quantile(r[i], .85) if len(i) > 6 else np.nan for i in cKDTree(d).query_ball_point(v, .030)]).reshape(az.shape); lift = np.clip(face + .005 * k - high, 0, .035 * k); lift[~np.isfinite(lift)] = 0; lift[lift < .001 * k] = 0
            if lift.max() <= 0: break
            lift = cv2.GaussianBlur(cv2.dilate(lift.astype('f4'), np.ones((5, 5))), (0, 0), 1.6)
            for n in hair:
                Q = s.Q[n]; d = Q - c; r = np.linalg.norm(d, axis=1); x = (np.degrees(np.arctan2(d[:, 0], d[:, 2])) + 90) / step; y = (np.degrees(np.arcsin(np.clip(d[:, 1] / np.maximum(r, 1e-6), -1, 1))) + 20) / step; w = cv2.remap(lift, x.astype('f4')[:, None], y.astype('f4')[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0] * (np.abs(x - az.shape[1] / 2) < az.shape[1] / 2 + 3) * (y > -4) * sm(.05 * k, .08 * k, r) * (1 - sm(.17 * k, .24 * k, r)); most = max(most, float(w.max(initial=0))); Q += d / np.maximum(r, 1e-6)[:, None] * (w * s.a['forehead'])[:, None]
        if most > .001 * k: s.log(f"Hair raised by up to {most * 1000:.0f} mm where it dipped below the game's face")
        # slits: places on the forehead or temples without hair that the open face does not reach
        d, r = directions(700000); near = cKDTree(d).query(v)[0].reshape(az.shape) < np.radians(1.0); bare = (~near & np.isfinite(face) & (el > -8)).astype('u1'); core = cv2.erode(bare, np.ones((5, 5), 'u1'), borderValue=1); n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
        if n < 2: return
        i0, j0 = int(np.argmin(np.abs(el[:, 0]))), az.shape[1] // 2; main = lab == (lab[i0, j0] or 1 + int(np.argmax(st[1:, 4]))); opened = cv2.dilate(main.astype('u1'), np.ones((7, 7), 'u1')); slit = (bare > 0) & (opened == 0) & (el > 30 - 20 * sm(46, 62, np.abs(az)))   # gaps between the tips of a fringe stay open
        if slit.sum() < 2: return
        s.slits = (cv2.dilate(slit.astype('u1'), np.ones((5, 5), 'u1')) > 0) & np.isfinite(face) & ((opened == 0) | near) & (el > 26 - 22 * sm(46, 62, np.abs(az))), face, v.reshape(*az.shape, 3); s.log(f'Slits between the locks of hair closed: {int(slit.sum())} places')

    def _add_slit_cover(s, E):
        if getattr(s, 'slits', None) is None: return
        m, face, v = s.slits; P = (s.head_middle + v * (np.where(np.isfinite(face), face, 0) + .0022 * s.kf)[..., None]).reshape(-1, 3); h, w = m.shape; i = np.arange(h * w).reshape(h, w); q = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]; a, b, c, d = i[:-1, :-1][q], i[:-1, 1:][q], i[1:, 1:][q], i[1:, :-1][q]
        if len(a): s.add_piece('hair', 'slit cover', 'Cap', P, np.r_[np.c_[a, b, c], np.c_[a, c, d]], np.full((len(P), 2), .5), np.tile(E[s.R.v['head', '']], (len(P), 1)), unit(P - s.head_middle), 'hair', 0, AO=1)

    def _neck_behind_hair(s):
        """the head is scaled to the character's eyes but the neck is not, so the nape can stick out through the hair: it is drawn in until it lies 5 mm inside"""
        hair = [s.Q[n][np.unique(b['F'])] for n, b in enumerate(s.S.parts) if s.kind[n] == 'hair' and s.Q[n] is not None and len(b['F'])]
        if not hair: return
        k = s.k; T = s.R.T; low, high = T['shoulder'][1] + .015 * k, T['head'][1] + .03 * k; z0 = s.R.neck_ends[0][2]; polar = lambda P: (np.arctan2(P[:, 0], -(P[:, 2] - z0)), np.hypot(P[:, 0], P[:, 2] - z0)); H = np.concatenate(hair); ha, hr = polar(H); m = (H[:, 1] > low - .02 * k) & (H[:, 1] < high + .03 * k) & (np.abs(ha) < 1.9) & (hr < .16 * k) & (hr > .02 * k); tree = cKDTree(np.c_[ha[m] * .05 * k, H[m, 1]]); hr = hr[m]
        if m.sum() < 60: return
        neck = [] if s.neck is None else [('neck', s.R.b['P'].copy(), None)]
        from .texture import point_colors, looks_like_skin
        for name, Q, D, b in [(b['name'], s.Q[n], s.D[n], b) for n, b in enumerate(s.S.parts) if s.Q[n] is not None and s.kind[n] in ('body', 'neck') and len(b['F'])] + [(*x, None) for x in neck]:
            a, r = polar(Q); u = np.where((Q[:, 1] > low) & (Q[:, 1] < high) & (np.abs(a) < 1.5) & (r < .115 * k) & (True if D is None else D[:, [s.R.v[x] for x in s.R.v if x[0] in ('neck', 'chest', 'head', 'clavicle')]].sum(1) > .6))[0]
            if D is None: u = np.intersect1d(u, s.neck)
            elif b['image'] is not None: u = u[looks_like_skin(point_colors(s.S.image[b['image']], b['UV'][u]), True)]   # only skin: collars, tails and backpacks keep their place
            if not len(u): continue
            d, i = tree.query(np.c_[a[u] * .05 * k, Q[u, 1]], 12, distance_upper_bound=.016 * k); ok = np.isfinite(d); near = np.where(ok, hr[np.where(ok, i, 0)], np.nan); some = ok.sum(1) >= 3; q = np.full(len(u), 9.); q[some] = np.nanquantile(near[some], .35, axis=1)
            pull = np.clip(r[u] - (q - .005 * k), 0, .45 * r[u]) * sm(low, low + .03 * k, Q[u, 1]) * (1 - sm(1.2, 1.5, np.abs(a[u])))
            pull *= 1 - sm(.024 * k, .034 * k, pull)   # more than that is not a nape showing through
            if not len(pull) or pull.max() < .0005: continue
            j = cKDTree(Q[u]).query(Q[u], min(10, len(u)))[1]; pull = np.maximum(pull, pull[j].mean(1)); f = 1 - pull / np.maximum(r[u], 1e-6); Q[u, 0] *= f; Q[u, 2] = z0 + (Q[u, 2] - z0) * f; s.log(f'{name}: nape drawn in by up to {pull.max() * 1000:.0f} mm so it stays behind the hair')
            if D is None: s.neck_shape = Q

    def add_piece(s, slot, tag, tex, P, F, UV, D, N, material_class, alpha=1.0, **k):
        if not len(F): return
        F, P, UV, D, N = compact(F, P, UV, D, N); a = P[F]; F = F[np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) > 1e-10]
        if len(F): s.O.append(dict(slot=slot, tag=tag, tex=tex, P=P, F=F, UV=UV, D=soften_to_four(D / np.maximum(D.sum(1, keepdims=True), 1e-9)), N0=N, material_class=material_class, alpha=alpha, **k))

    def _neck_foot(s, P, F, UV, D, N):
        """the lower edge of the neck continues 5 cm down into the body, so a low or open collar shows skin instead of a gap"""
        k = s.k; w = weld(P); G = w[F]; e = np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]); v = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); _, i, c = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); third = np.concatenate([F[:, 2], F[:, 0], F[:, 1]]); v = v[(c[i.ravel()] == 1) & (P[third, 1] > P[v, 1].mean(1))]   # the lower edge only, not the jaw's
        low = P[np.unique(F), 1].min() + .035 * k; near = np.hypot(P[:, 0], P[:, 2] - s.R.neck_ends[0][2]) < .07 * k; v = v[(P[v, 1] < low).all(1) & near[v].all(1)]
        z0 = s.R.neck_ends[0][2]; g = np.unique(F); az, ra = np.arctan2(P[:, 0], P[:, 2] - z0), np.hypot(P[:, 0], P[:, 2] - z0); jaw = A([bool(((P[g, 1] < P[i, 1] - .008 * k) & (ra[g] < ra[i] - .010 * k) & (np.abs(np.angle(np.exp(1j * (az[g] - az[i])))) < .35)).any()) for i in v.ravel()], bool).reshape(v.shape)
        v = v[~jaw.any(1)]   # an edge with neck below and behind it is the jaw's: a strip from there hangs as a dark flap under the chin
        if len(v) < 6: return P, F, UV, D, N
        u = np.unique(v); at = {int(a): j for j, a in enumerate(u)}; m = np.vectorize(at.get)(v); g = np.unique(F); g = g[(P[g, 1] > low - .012 * k) & (P[g, 1] < low + .012 * k) & near[g]]; g = g if len(g) else u
        clean = UV[g[cKDTree(P[g][:, [0, 2]]).query(P[u][:, [0, 2]])[1]]]   # the picture is dark right at the edge: the colour comes from a little higher
        mid = A([0, 0, P[u, 2].mean()]); Pn, Fn, Un, Dn, Nn = [P, P[u]], [F], [UV, clean], [D, D[u]], [N, N[u]]; above = m + len(P); n = len(P) + len(u); chest = np.eye(D.shape[1])[s.R.v['chest', '']]
        box = lambda q: (np.hypot(q[:, 0], q[:, 2]) < .12 * k) & (q[:, 1] < low + .03 * k) & (q[:, 1] > low - .13 * k); body = [sample_points(s.Q[n], g, 60000)[0] for n, j in enumerate(s.kind) if j in ('body', 'accessory') and s.Q[n] is not None and len(g := s.S.parts[n]['F'][box(s.Q[n][s.S.parts[n]['F']].mean(1))])]; body = np.concatenate(body) - mid if body else np.zeros((0, 3)); rb = np.hypot(body[:, 0], body[:, 2]); az = np.arctan2(body[:, 0], body[:, 2])
        def inside(X):   # the added skin stays behind plates and cloth that lie close to the neck
            q = X - mid; r0 = np.hypot(q[:, 0], q[:, 2]); a0 = np.arctan2(q[:, 0], q[:, 2])
            for j in range(len(q)):
                c = (np.abs(body[:, 1] - q[j, 1]) < .007 * k) & (np.abs(np.angle(np.exp(1j * (az - a0[j])))) < .30) & (rb > .012 * k) & (rb < r0[j] + .006 * k)
                if c.sum() > 3: q[j, [0, 2]] *= max(.3, (np.quantile(rb[c], .05) - .004 * k) / r0[j])
            return q + mid
        for down, share, wide in ((.008, .15, .90), (.025, .4, .78), (.05, .8, .74)):
            Pn.append(inside((P[u] - mid) * np.c_[np.full(len(u), wide), np.ones(len(u)), np.where(P[u, 2] < s.R.neck_ends[0][2], .5 + wide / 2, wide)] + mid - A([0, down * k, 0]))); Un.append(clean); Dn.append(D[u] * (1 - share) + chest * share); Nn.append(N[u]); below = m + n; Fn += [np.c_[above[:, 1], above[:, 0], below[:, 0]], np.c_[above[:, 1], below[:, 0], below[:, 1]]]; above = below; n += len(u)
        # under a closed collar no added skin is needed, and it would only show through
        from .texture import point_colors, looks_like_skin
        Pn = np.concatenate(Pn); extra = np.concatenate(Fn[1:]).astype(int); cloth = []
        for n, b in enumerate(s.S.parts):
            if s.kind[n] not in ('body', 'accessory') or s.Q[n] is None or not len(b['F']): continue
            g = b['F'][box(s.Q[n][b['F']].mean(1))]
            if len(g) and b['image'] is not None: g = g[~looks_like_skin(point_colors(s.S.image[b['image']], b['UV'][g].mean(1)), True)]
            if len(g): cloth.append(sample_points(s.Q[n], g, 80000)[0] - mid)
        def under_collar(c, reach, up):
            if not cloth: return np.zeros(len(c), bool)
            o = A([0, 0, s.R.neck_ends[0][2]]); B = np.concatenate(cloth) + mid - o; rb = np.hypot(B[:, 0], B[:, 2]); az = np.arctan2(B[:, 0], B[:, 2]); c = c - o
            return np.array([abs(a_) < .85 and all(((np.abs(B[:, 1] - y - u) < .004 * k) & (np.abs(np.angle(np.exp(1j * (az - a_)))) < .10) & (rb > max(.006 * k, r_ - reach * k)) & (rb < r_ + .045 * k)).any() for u in up) for y, a_, r_ in zip(c[:, 1], np.arctan2(c[:, 0], c[:, 2]), np.hypot(c[:, 0], c[:, 2]))], bool)
        z = np.where(P[F].mean(1)[:, 1] < low)[0]; lower = np.zeros(len(F), bool); lower[z] = under_collar(P[F[z]].mean(1), .016, (0, .009 * k, .019 * k)); Fn = [F[~lower], extra[~under_collar(Pn[extra].mean(1), .028, (0,))]]
        return Pn, np.concatenate(Fn).astype(int), np.concatenate(Un), np.concatenate(Dn), np.concatenate(Nn)

    def _collar_front(s):
        """a closed collar must stand in front of the character's neck, which often lies further forward than the model's: its front is brought forward by what is missing at each height"""
        if s.neck is None: return
        k, X = s.k, s.neck_samples[0]; zc = s.R.neck_ends[0][2]; top = s.R.neck_ends[1][1]; ring = lambda q, y: q[(np.abs(q[:, 1] - y) < .007 * k) & (np.abs(q[:, 0]) < .016 * k) & (np.abs(q[:, 2] - zc) < .10 * k), 2]
        parts = [s.Q[n][np.unique(b['F'])] for n, b in enumerate(s.S.parts) if s.kind[n] == 'body' and s.Q[n] is not None and len(b['F'])]; ys = np.arange(s.join_height - .06 * k, top, .004 * k); need = np.zeros(len(ys)); mid = np.zeros(len(ys)); last = None
        for i, y in enumerate(ys):
            f = ring(X, max(y, s.join_height + .006 * k)); r = [z for z in (ring(q, y) for q in parts) if len(z) > 4 and np.ptp(z) > .035 * k]
            if len(f) < 5 or not r: need[i] = need[i - 1] * .7 if i else 0; mid[i] = mid[i - 1] if i else zc; continue
            z = max(r, key=lambda z: z.max()); need[i] = np.clip(np.quantile(f, .9) + .005 * k - z.max(), 0, .05 * k); mid[i] = (z.max() + z.min()) / 2
        if need.max() < .004 * k: return
        need = np.convolve(np.pad(need, 3, mode='edge'), np.hanning(9)[1:-1] / np.hanning(9).sum(), 'valid')
        for n, j in enumerate(s.kind):
            if j not in ('body', 'accessory') or s.Q[n] is None: continue
            Q = s.Q[n]; e = np.interp(Q[:, 1], ys, need, left=0); m = np.interp(Q[:, 1], ys, mid); w = sm(.080 * k, .045 * k, np.abs(Q[:, 0])) * sm(m - .025 * k, m + .012 * k, Q[:, 2]); s.Q[n] = Q + np.c_[0 * e, 0 * e, e * w]
        s.log(f'Collar front brought forward by up to {need.max() * 1000:.0f} mm, so the neck stays behind it')

    def _assemble(s):
        s._collar_front(); R, S = s.R, s.S; E = np.eye(R.nm); T = R.T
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
                    c = Q[F].mean(1); rj = np.hypot(c[:, 0], c[:, 2] - R.neck_ends[0][2]) < .075 * s.k; dk = rj & (c[:, 1] > s.join_height + .012 * s.k) & (c[:, 1] < s.eye[1] + .05 * s.k)   # higher up it is a hat, whose lining may look like skin
                    if dk.any() and jn == 'body': kl = np.zeros(len(F), bool); kl[dk] = looks_like_skin(point_colors(S.image[b['image']], b['UV'][F[dk]].mean(1)), True);  F = F[~kl]   # the model's neck above the join is replaced by the original neck
                    u = np.unique(F); u = u[(np.hypot(Q[u, 0], Q[u, 2] - R.neck_ends[0][2]) < .11 * s.k) & (Q[u, 1] > s.join_height - .01 * s.k) & (Q[u, 1] < R.neck_ends[1][1] + .03 * s.k)]
                    if len(u): Q, remaining = push_out(Q, F, u, s.neck_samples, s.a['collar_lift']); s.log(f'{b["name"]}: {len(u)} vertices near the neck checked, still intersecting: {remaining}')
            rb = jn == 'hair'; tx = f'{"H" if rb else "O"}{b["image"]}'; s.add_piece('hair' if rb else 'body', f'{b["name"]}#{n}', tx, Q, F, b['UV'], s.D[n], N, 'hair' if rb else 'cloth', head=jn == 'accessory', **({'legs': (R.v['thigh', 'L'], R.v['thigh', 'R'])} if b.get('web') else {}))
            s.Q[n] = Q
        b = R.b
        if s.neck is not None:
            uv = np.full((len(b['P']), 2), .5)
            if b.get('neck_picture'): u = b['UV'][np.unique(s.neck)]; lo, size = u.min(0) - .01, float(np.ptp(u, axis=0).max()) + .02; uv = (b['UV'] - lo) / size; s.neck_picture = (b['neck_picture'], lo, size, uv[s.neck])
            s.neck_slot = len(s.O); s.add_piece('body', 'neck', 'Neck', *s._neck_foot(getattr(s, 'neck_shape', b['P']), s.neck, uv, b['D'], b['N']), 'skin', .5, AO=1)
        if s.iris: s._add_iris()
        s._add_ears(); s._add_slit_cover(E)
        hr = [o for o in s.O if o['material_class'] == 'hair']
        if hr:   # skull cover behind the hair so there are no see-through gaps
            HP, HF, z = [], [], 0
            for o in hr: HP.append(o['P']); HF.append(o['F'] + z); z += len(o['P'])
            HP, HF = np.concatenate(HP), np.concatenate(HF); m = s.eye; c = A([0, m[1] + .055 * s.kf, m[2] - .092 * s.kf]); near = np.linalg.norm(HP[HF].mean(1) - c, axis=1) < .20 * s.kf
            try: P, F, N = skullcap.skull_cover(HP, HF[near], c, m[1] - .055 * s.kf, lambda y: np.interp(y, [m[1] - .01 * s.kf, m[1] + .09 * s.kf], [m[2] - .066 * s.kf, m[2] - .030 * s.kf]), (.078 * s.kf, m[2] - .125 * s.kf, m[2] - .09 * s.kf, m[1] - .01 * s.kf, m[1] + .08 * s.kf), s.neck_samples if s.neck is not None else None); s.add_piece('hair', 'skull cover', 'Cap', P, F, np.full((len(P), 2), .5), np.tile(E[R.v['head', '']], (len(P), 1)), N, 'hair', 0, AO=1)
            except Exception as e: s.log(f'Skull cover skipped: {e}')

    def _add_ears(s):
        """human ears belong to the model's face mesh, which is not used because the game has its own face; they are taken from there and fixed to the head"""
        n = 0; k = s.kf; ey = s.eye
        whole = s.neck is not None and s.R.b.get('neck_faces') is not None   # the original piece has fitting human ears; only pointed ears of the model take their place
        for b, j in zip(s.S.parts, s.kind):
            if j != 'face' or b['image'] is None or len(b['F']) < 400: continue
            P = s.head(b['P']); used = np.zeros(len(P), bool); used[np.unique(b['F'])] = True
            for sg in (1, -1):
                x = P[:, 0] * sg; near = used & (P[:, 1] > ey[1] - .07 * k) & (P[:, 1] < ey[1] + .07 * k) & (P[:, 2] < ey[2] - .03 * k) & (P[:, 2] > ey[2] - .14 * k)
                if near.sum() < 40: continue
                tip = P[near][x[near].argmax()]; cheek = used & (np.abs(P[:, 1] - tip[1]) < .02 * k) & (P[:, 2] > tip[2] + .030 * k) & (P[:, 2] < tip[2] + .050 * k)
                if not cheek.any(): continue
                side = np.quantile(x[cheek], .95)
                if tip[0] * sg - side < .008 * k: continue   # nothing stands out from the head
                if whole and tip[0] * sg - side < .035 * k: continue
                core = P[near & (x > side + .005 * k) & (np.linalg.norm(P - tip, axis=1) < .062 * k)][:, 1:]
                if len(core) < 12: continue
                mid, r = (core.max(0) + core.min(0)) / 2, np.ptp(core, axis=0) / 2 + .002 * k; m = used & (x > side - .022 * k) & ((((P[:, 1:] - mid) / r) ** 2).sum(1) < 1.12); f = b['F'][m[b['F']].all(1)]   # by outline, so the hollow of the ear comes along
                if len(f) < 30: continue
                if tip[0] * sg - side > .035 * k:   # a pointed ear slants backwards, so one outline cannot hold both its root and its tip: everything beside the head at its height, with one more row of triangles at the root
                    lo, hi = core.min(0), core.max(0); m = used & (x > side - .006 * k) & (P[:, 1] > lo[0] - .004 * k) & (P[:, 1] < hi[0] + .004 * k) & (P[:, 2] > lo[1] - .004 * k) & (P[:, 2] < hi[1] + .022 * k); f = b['F'][m[b['F']].any(1) & (x[b['F']].min(1) > side - .030 * k)]; w = weld(P); cp = islands(w[:, None] * 0 + P, w[f]); f = f[cp == np.bincount(cp).argmax()]
                else: cp = islands(P, f); f = f[cp == np.bincount(cp).argmax()]
                own = x > side + .002 * k
                Q = P.copy(); root = ~own & ((((P[:, 1:] - mid) / r) ** 2).sum(1) > .72); Q[root, 0] -= sg * .004 * k; s.add_piece('body', f'ear {"L" if sg > 0 else "R"}', f'O{b["image"]}', Q, f, b['UV'], np.tile(np.eye(s.R.nm)[s.R.v['head', '']], (len(P), 1)), normal(P, b['F']), 'cloth'); n += 1
        if n and whole:
            o = s.O[s.neck_slot]; c = o['P'][o['F']].mean(1); keep = ~((np.abs(c[:, 0]) > .052 * k) & (c[:, 1] > ey[1] - .060 * k)); o['F'] = o['F'][keep]; Q = o['P']; e = sm(ey[1] - .080 * k, ey[1] - .062 * k, Q[:, 1]); wide = np.abs(Q[:, 0]); Q[:, 0] = np.sign(Q[:, 0]) * np.where(wide > .070 * k, wide + (.070 * k - wide) * e, wide); o['N0'] = normal(Q, o['F']); o['F'], o['P'], o['UV'], o['D'], o['N0'] = compact(o['F'], o['P'], o['UV'], o['D'], o['N0'])   # the character's own round ears go; what is left of the lobe lies flat against the head
        if n: s.log(f"Ears: {n} taken from the model's face and fixed to the head")

    def _iris_size(s, b, F):
        """a model whose irises are under three quarters of the character's gets them smaller too, at most by 18 %, so the character's eyelids still cover the edge"""
        P = b['P'].copy(); own = [float(x[4][:2].max()) * s.kh for x in (s.iris_s or {}).values()]
        if not own: return P
        for sd in (1, -1):
            u = np.unique(F[b['P'][F][:, :, 0].mean(1) * sd > 0])
            if not len(u): continue
            lo, hi = P[u].min(0), P[u].max(0); r = float(np.mean(own) / (hi - lo)[:2].max()); k = max(r, .82)
            if r < .76: c = (lo + hi) / 2; P[u, :2] = c[:2] + (P[u, :2] - c[:2]) * k; s.log(f'Iris {"L" if sd > 0 else "R"} made {(1 - k) * 100:.0f}% smaller, closer to the model')
        return P

    def _add_iris(s):
        ir = s.iris; b = ir['b']; UV = b['UV'].astype(float).copy(); n = 0; fs = np.concatenate([f for _, f in ir['parts']]); left = b['P'][fs][:, :, 0].mean(1) > 0
        box = lambda f: (b['UV'][f].reshape(-1, 2).min(0), b['UV'][f].reshape(-1, 2).max(0))
        # a pupil that is a piece of its own can lie far from its iris in the texture: it takes the texture place of the iris behind it
        b = ir['b'] = {**b, 'UV': b['UV'].astype(float).copy()}
        for side in (left, ~left):
            f = fs[side]
            if not len(f): continue
            cp = islands(b['P'], f); disc = f[cp == np.bincount(cp).argmax()]; lo, hi = box(disc)
            for q in (f[cp == k] for k in range(cp.max() + 1)):
                a, c = box(q)
                if np.all(a >= lo - .3 * (hi - lo)) and np.all(c <= hi + .3 * (hi - lo)): continue
                u = np.unique(disc); v = np.unique(q); at = lambda i: np.c_[b['P'][i][:, :2], np.ones(len(i))]
                if len(set(u) & set(v)) or len(u) < 6: continue
                b['UV'][v] = at(v) @ np.linalg.lstsq(at(u), b['UV'][u], rcond=None)[0]
        UV = b['UV'].copy()
        # characters with two eye colors keep each iris in its own place of the texture; the two then get their own halves of the new one
        l, r = (box(fs[left]), box(fs[~left])) if left.any() and not left.all() else (box(fs),) * 2; apart = np.any((l[0] > r[1]) | (r[0] > l[1]))
        ir['eyes'] = [(1, fs[left], l, A([.02, .02]), .46), (-1, fs[~left], r, A([.52, .02]), .46)] if apart else [(1, fs, box(fs), A([.04, .04]), .92)]
        for _, f, (lo, hi), at, size in ir['eyes']: u = np.unique(f); UV[u] = (b['UV'][u] - lo) / np.maximum(hi - lo, 1e-6) * size + at
        ir['UV'] = UV
        P = s._iris_size(b, fs)
        for g, f in ir['parts']: s.add_piece('iris:' + g['name'], 'iris', 'Eyes', P, f, UV, b['D'], b['N'], 'eye', 0, AO=1, example_tex=g['tex'].get('Diffuse')); n += len(f)
