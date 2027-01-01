"""Motion of hair and tails: finds the character's own physics bones, what each chain hangs from, and spreads weights over them."""
from .base import *


def physics_chains(R, meshes, eye):
    """[dict(bones, centre, root)]: root is 'head', 'hips' or 'back'. eye: centre of the left eye. meshes: components of the example mod and, when known, the original"""
    n = R.nm; main = {int(v): a[0] for a, v in R.v.items() if a[0] not in ('joint', 'helper')} | {b: ('pelvis' if i == 0 else 'waist' if i < len(R.spine) - 1 else 'chest') for i, b in enumerate(R.spine)}; hand = {q for d in R.fingers.values() for t in d.values() for q in t}
    best = {}
    for b in meshes:
        u = np.unique(np.concatenate([g['F'] for g in b['image']])); D = b['D'][u].astype(float); P = b['P'][u]; m = D.sum(0)
        for i in range(min(n, D.shape[1])):
            if i in main or i in hand or m[i] < 1: continue
            w = np.minimum(D, D[:, [i]]).sum(0); w[i] = 0
            if i in best: continue   # the example mod comes first; the original only adds bones it does not use
            best[i] = (D[:, i] @ P / m[i], w, m[i])
    chains = []; k = R.H / 1.318
    for i in sorted(best):
        c, w, m = best[i]; pick = None
        for q in chains:   # left and right are often numbered in turn, so the bone before last may be the parent
            e = q[-1]; b = best[e]
            if i - e in (1, 2) and max(b[1][i], w[e]) > .02 * min(m, b[2]) and c[1] < b[0][1] + .02 * k and np.linalg.norm(c - b[0]) < .45 * k and not (c[0] * b[0][0] < 0 and min(abs(c[0]), abs(b[0][0])) > .025 * k):
                score = np.linalg.norm(c - b[0])
                if pick is None or score < pick[0]: pick = (score, q)
        if pick: pick[1].append(i)
        else: chains.append([i])
    o = []
    for q in chains:
        c = A([best[i][0] for i in q]); link = {}
        for i in q[:2]:
            for j, name in main.items():
                if j < len(best[i][1]) and best[i][1][j] > .3: link[name] = link.get(name, 0) + best[i][1][j]
        name = max(link, key=link.get) if link else None   # bones that share no weight with the body move eyes and loose ornaments, never hair
        root = {'head': 'head', 'neck': 'head', 'chest': 'back', 'pelvis': 'hips', 'waist': 'hips', 'thigh': 'hips'}.get(name)
        if root is None and len(q) >= 3 and c[0][1] - c[-1][1] > .15 * k and c[0][1] < eye[1] - .25 * k and np.hypot(c[0][0], c[0][2]) < .25 * k and not any(i in best and max(best[i][1][j] for j in main if j < len(best[i][1])) > .3 for i in q[:1]): root = 'back' if c[0][2] < 0 else 'hips'   # a long tail of cloth may hang from a helper bone
        if root == 'head' and c[:, 1].min() > eye[1] + .055 * k and (len(q) == 1 or c[:, 2].max() > -.09 * k): root = None   # animal ears and hats; a high ponytail sits further back
        if root == 'back' and c[0][2] > -.02 * k: root = None   # chest ornaments
        if root: o.append(dict(bones=q, centre=c, root=root))
    # chains numbered separately may hang from another chain
    return o


def _spread(R, chains, Q, width, hang=0.):
    """weights over chains by distance; along a chain by position between its bone centres. hang: hair longer than its chain hangs on from the last bone"""
    W = np.zeros((len(Q), R.nm)); r = np.arange(len(Q)); d, place = [], []; strands = any(len(h['bones']) > 1 for h in chains)
    for h in chains:
        c, b = h['centre'], list(h['bones'])
        if hang and (len(b) > 1 or not strands): c, b = np.r_[c, [c[-1] + [0, -hang, 0]]], b + b[-1:]
        if len(b) == 1: d.append(np.linalg.norm(Q - c[0], axis=1)); place.append((A(b), np.zeros(len(Q), int), np.zeros(len(Q)))); continue
        e, s = [], []
        for x, y in zip(c, c[1:]): v = y - x; q = np.clip((Q - x) @ v / (v @ v), 0, 1); e.append(np.linalg.norm(Q - x - q[:, None] * v, axis=1)); s.append(q)
        e, s = A(e), A(s); i = e.argmin(0); d.append(e.min(0)); place.append((A(b), i, s[i, r]))
    # far from the bones neighbouring chains blend more softly, so locks between them do not tear
    d = A(d); near = d.min(0); g = np.exp(-(d ** 2 - near ** 2) / (width ** 2 + (1.2 * near) ** 2))
    if len(g) > 2: g = np.maximum(g - np.sort(g, 0)[-3], 0) + 1e-9 * g   # at most two chains share a place: the game keeps four bones per vertex
    g /= g.sum(0)
    for w, (b, i, s) in zip(g, place): np.add.at(W, (r, b[i]), w * (1 - s)); np.add.at(W, (r, b[np.minimum(i + 1, len(b) - 1)]), w * s)
    return W, near


def hair_motion(R, chains, Q, F, eye, k, strength, leaving=None):
    """(share 0..1, weights): hair close to the skull stays with the head, free hair follows the character's own hair bones"""
    c = [h for h in chains if h['root'] == 'head' and not _long(h, k)] or [h for h in chains if h['root'] == 'head']   # long back hair is draped later as a whole
    if not c or strength <= 0 or not len(Q): return None
    kf = HEAD_SIZE[R.body_type]; skull = A([0, eye[1] + .045 * kf, eye[2] - .085 * kf]); r = np.linalg.norm((Q - skull) / A([.098, .118, .112]) / kf, axis=1); free = sm(1.12, 2.0, r) * (1 - sm(skull[1] - .02 * kf, skull[1] + .09 * kf, Q[:, 1]))
    if leaving is not None: free = np.maximum(free, leaving * sm(1.0, 1.35, r))
    W, d = _spread(R, c, Q, .075 * k, .9 * k); low = min(h['centre'][:, 1].min() for h in c); under = np.clip(low - .10 * k - Q[:, 1], 0, None)
    # locks far beside a chain, such as long back hair behind front curls, would swing on a lever: they stay with the head or the back
    aside = np.min([np.min([np.hypot(Q[:, 0] - x[0], Q[:, 2] - x[2]) for x in h['centre']], 0) for h in c], 0)
    share = strength * free * np.exp(-(np.clip(d - .10 * k, 0, None) / (.22 * k)) ** 2) * np.exp(-(under / (.30 * k)) ** 2) * (1 - sm(.045 * k, .11 * k, aside)); return smooth_weights(Q, F, share[:, None], 6)[:, 0], W


def tail_motion(R, chains, Q, along, k, strength):
    """(share, weights) for a tail: still at the root, swinging with the coat tails and back of the skirt towards the tip"""
    c = [h for h in chains if h['root'] in ('hips', 'back') and h['centre'][-1][2] < R.T['hip'][2] - .05 * k and h['centre'][-1][1] < R.T['hip'][1] + .08 * k and abs(h['centre'][:, 0]).max() < .20 * k]
    c = [h for h in c if len(h['bones']) >= 3] or c   # one kind of chain only: skirt panels and coat tails swing differently and would kink the tail
    if not c or strength <= 0: return None
    # a vertex holds four bones: hips, two of one chain and room for a leg. More would be cut off and tear the tail
    x = float(np.median(Q[:, 0])); h = min(c, key=lambda h: (round(abs(h['centre'][:, 0].mean() - x) / k, 2), -len(h['bones']))); n = len(h['bones']); W = np.zeros((len(Q), R.nm)); r = np.arange(len(Q))
    if n == 1: W[:, h['bones'][0]] = 1; return strength * sm(.08, .60, along), W
    t = np.interp(-Q[:, 1], np.maximum.accumulate(-h['centre'][:, 1] + np.arange(n) * 1e-6), np.arange(n)); i = np.minimum(t.astype(int), n - 2); e = sm(0, 1, t - i); W[r, A(h['bones'])[i]] = 1 - e; W[r, A(h['bones'])[i + 1]] += e
    return strength * sm(.08, .60, along), W


def _long(h, k): return len(h['bones']) >= 3 and h['centre'][0][1] - h['centre'][-1][1] > .35 * k


def _drape(R, chains, Q, k, most):
    """(weights, distance): the place along a chain comes from the height alone and the mix of chains from the width alone, so locks and panels stay smooth when neighbouring chains swing differently"""
    W = np.zeros((len(Q), R.nm)); r = np.arange(len(Q)); d, side, place = [], [], []
    for h in chains:
        c, b = h['centre'][:most], h['bones'][:most]; y = np.maximum.accumulate(-c[:, 1] + np.arange(len(b)) * 1e-6); t = np.interp(-Q[:, 1], y, np.arange(len(b))); i = np.minimum(t.astype(int), max(len(b) - 2, 0)); place.append((A(b), i, sm(0, 1, t - i)))
        v = np.c_[[np.interp(t, np.arange(len(b)), c[:, a]) for a in range(3)]].T; q = Q - v; q[:, 1] = np.where(Q[:, 1] < c[-1][1], np.minimum(q[:, 1] + .35 * k, 0), q[:, 1]); d.append(np.linalg.norm(q, axis=1)); side.append(np.abs(Q[:, 0] - c[:, 0].mean()) + .6 * np.abs(np.where(np.sign(Q[:, 2]) == np.sign(c[:, 2].mean()), 0, Q[:, 2])))
    side = A(side); g = np.exp(-(side ** 2 - side.min(0) ** 2) / (.09 * k) ** 2)
    if len(g) > 2: g = np.maximum(g - np.sort(g, 0)[-3], 0) + 1e-9 * g
    g /= g.sum(0)
    for w, (b, i, e) in zip(g, place): np.add.at(W, (r, b[i]), w * (1 - e)); np.add.at(W, (r, b[np.minimum(i + 1, len(b) - 1)]), w * e)
    return W, A(d).min(0)


def flow(s, amount=1.):
    """long hair and loose cloth below the neck swing with the character's own coat, skirt and hair chains instead of standing still with the hips"""
    R, k = s.R, s.k; low = [h for h in s.physics if h['root'] in ('hips', 'back') and (len(h['bones']) > 1 or h['centre'][0][1] < 1.02 * k)]; top = [h for h in s.physics if h['root'] == 'head']; trunk = [int(i) for i in R.spine] + [int(R.v['pelvis', ''])]; head = int(R.v['head', '']); done = {}
    if amount <= 0 or not (low or top): return
    depth = np.minimum(np.asarray(s.depth, float) / 3, 1); kinds = {x: A([q == x for q in s.jn]) for x in ('hair', 'cloth')}
    for n, (b, j) in enumerate(zip(s.S.parts, s.kind)):
        if s.Q[n] is None or j not in ('hair', 'body', 'accessory') or not len(b['F']): continue
        Q, D = s.Q[n], s.D[n]; B = b['B']; hair = (B[:, kinds['hair']] * depth[kinds['hair']]).sum(1); cloth = (B[:, kinds['cloth']] * depth[kinds['cloth']]).sum(1)
        if j == 'hair' and hair.max() < .05: hair = sm(s.eye[1] - .10 * k, s.eye[1] - .25 * k, Q[:, 1])
        if n in getattr(s, 'on_thighs', {}): cloth = cloth * (1 - s.on_thighs[n])   # a skirt that already follows the thighs would be swung into them
        own = [h for h in top if _long(h, k)]; back = [h for h in low if len(h['bones']) >= 3 and h['centre'][:, 2].mean() < 0] or low
        high = max((h['centre'][0][1] for h in back), default=0); back = [h for h in back if h['centre'][0][1] > high - .09 * k]   # chains that start lower turn around other points and would fold the hair
        for chains, loose, strength, cols, limit in ((own or back, hair, .72, trunk + [head], 1.25 if own else 1.05), (low, cloth, .60, trunk, 1.10)):
            if not chains or loose.max() < .05: continue
            W, d = _drape(R, chains, Q, k, 5 if chains is own else 3); f = strength * amount * loose * np.exp(-(np.clip(d - .10 * k, 0, None) / (.17 * k)) ** 2) * sm(limit * k + .12 * k, limit * k - .18 * k, Q[:, 1]); f = smooth_weights(Q, b['F'], f[:, None], 10)
            if f.max() < .05: continue
            cut = D[:, cols] * f; D = D.copy(); D[:, cols] -= cut; D += W * cut.sum(1, keepdims=True); near = np.clip(3 * smooth_weights(Q, b['F'], f, 6), 0, 1); D = D * (1 - near) + smooth_weights(Q, b['F'], D, 8) * near if chains is low and loose is cloth else D; done[b['name']] = done.get(b['name'], 0) + int((f[:, 0] > .2).sum())
        if top and j != 'hair':   # earrings swing with the locks beside the face
            lb = islands(b['P'], b['F'])
            for i in range(lb.max() + 1):
                u = np.unique(b['F'][lb == i]); q = Q[u]; size = np.ptp(q, axis=0); c = q.mean(0)
                if not (.008 * k < size[1] < .09 * k and max(size[0], size[2]) < .035 * k and abs(c[0]) > .065 * k and s.eye[1] - .13 * k < c[1] < s.eye[1] + .02 * k and c[2] < s.eye[2] - .03 * k and D[u, head].mean() > .8): continue
                h = min(top, key=lambda h: np.linalg.norm(h['centre'][0] - c)); f = .55 * amount * sm(q[:, 1].max(), q[:, 1].min(), q[:, 1])
                if np.linalg.norm(h['centre'][0] - c) > .14 * k: continue
                D = D.copy() if D is s.D[n] else D; g = D[u, head] * f; D[u, head] -= g; D[u, h['bones'][0]] += g; done['earrings'] = done.get('earrings', 0) + 1
        if j == 'hair' and D is not s.D[n]:   # both sides of a flat lock must move alike, or it turns inside out
            lb = islands(b['P'], b['F']); D = D.copy()
            for i in range(lb.max() + 1):
                u = np.unique(b['F'][lb == i])
                if len(u) < 12: continue
                e, v = cKDTree(Q[u]).query(Q[u], min(72, len(u))); g = np.exp(-(e / (.026 * k)) ** 2); D[u] = (D[u][v] * g[..., None]).sum(1) / g.sum(1, keepdims=True)
        s.D[n] = D
    if done: s.log('Swinging with the character\'s own bones: ' + ', '.join(f'{a} {v}' for a, v in done.items()))


def hold_armlets(s):
    """bands and chains around the upper arm stay with the arm instead of being pulled apart between arm and chest"""
    R, k, n = s.R, s.k, 0; trunk = [int(i) for i in R.spine] + [int(R.v[x, sd]) for x, sd in (('neck', ''), ('clavicle', 'L'), ('clavicle', 'R')) if (x, sd) in R.v]
    for m, (b, j) in enumerate(zip(s.S.parts, s.kind)):
        if s.Q[m] is None or j not in ('body', 'accessory') or not len(b['F']): continue
        lb = islands(b['P'], b['F']); D = s.D[m]; hit = False
        for i in range(lb.max() + 1):
            u = np.unique(b['F'][lb == i]); size = np.ptp(s.Q[m][u], axis=0).max()
            if size > .13 * k: continue
            c = s.Q[m][u].mean(0); sd = 'L' if c[0] > 0 else 'R'; a = int(R.v['upper_arm', sd]); w = D[u].mean(0)
            if w[a] < .25 or c[1] > R.T['shoulder'][1] - .03 * k or w[trunk].sum() < .02: continue
            if not hit: D = D.copy(); hit = True
            D[u, a] += D[np.ix_(u, trunk)].sum(1); D[np.ix_(u, trunk)] = 0; n += 1
        s.D[m] = D
    if n: s.log(f'Bands on the upper arm: {n} pieces follow the arm only')
