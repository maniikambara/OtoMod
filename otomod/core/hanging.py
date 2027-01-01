"""Long sleeves, ribbons and long hair: hang them down in the rest pose and let the character's cape bones move them."""
from .base import *

DOWN = A([0., -1, 0])
ARM_ROOTS = ('upper_arm', 'forearm', 'hand', 'clavicle')


def find_strands(S, ar, depth, jn, floor):
    """bones of long loose pieces: {bone: (kind, root bone, share that leaves the root 0..1)}"""
    n = len(S.name); loose = [bool(jn[i]) and S.meaning[i][0] in ('cloth', 'hair') for i in range(n)]; children = [[k for k in range(n) if S.parent_of[k] == i and loose[k]] for i in range(n)]; o = {}
    shoulder = S.joint('upper_arm', 'L')[1]; hip = S.joint('thigh', 'L')[1]
    def subtree(i): return [i] + [k for c in children[i] for k in subtree(c)]
    for r in range(n):
        if not loose[r] or (S.parent_of[r] >= 0 and loose[S.parent_of[r]]): continue
        t = subtree(r); low = min(S.pos[k][1] for k in t)
        if jn[r] == 'cloth' and ar[r][0] in ARM_ROOTS and sum(not children[k] and depth[k] - depth[r] >= 6 for k in t) >= 4:   # many chains side by side are a cape: it keeps its width and hangs from the back, not from the arm
            for k in t: ar[k] = ('spine', '')
            continue
        long_enough = max(depth[k] for k in t) >= 4
        if jn[r] == 'hair' and ar[r][0] == 'head' and long_enough and low < shoulder - .25 * (shoulder - hip): kind, start, full = 'hair', 1.5, 5.5
        elif jn[r] == 'cloth' and ar[r][0] in ARM_ROOTS and long_enough and low < hip + .15 * (shoulder - hip): kind, start, full = 'cloth', .8, 4.2
        else: continue
        for k in t: o[k] = (kind, r, float(np.clip((depth[k] - start) / (full - start), 0, 1)))
    return o, children


def _back_surface(S, kinds, ar, strands):
    """depth of the back at every height: (heights, lowest z)"""
    core = A([a in ('spine', 'pelvis', 'clavicle', 'neck') and i not in strands for i, (a, _) in enumerate(ar)]); X = [b['P'][u][(b['B'][u][:, core].sum(1) > .7) & (np.abs(b['P'][u][:, 0]) < .10)] for b, j in zip(S.parts, kinds) if j == 'body' and len(b['F']) for u in [np.unique(b['F'])]]; X = np.concatenate(X) if X else np.zeros((0, 3))
    if len(X) < 50: return None
    g = np.linspace(X[:, 1].min(), X[:, 1].max(), 24); z = [np.quantile(q, .03) if len(q := X[np.abs(X[:, 1] - y) < .03][:, 2]) > 4 else np.nan for y in g]; z = A(z); ok = ~np.isnan(z); return g[ok], z[ok]


def let_hang(S, kinds, ar, depth, jn, floor, droop, log=print):
    """bend the model's long sleeves and hair from their posed shape towards a natural hanging shape; changes the parts in place"""
    strands, children = find_strands(S, ar, depth, jn, floor)
    if not strands or droop <= 0: return strands
    back = _back_surface(S, kinds, ar, strands); n = len(S.name); new = S.pos.copy(); M = np.tile(np.eye(3), (n, 1, 1)); most = {}
    def main_child(i): return max(children[i], key=lambda c: (max(depth[k] for k in _below(children, c)), -S.pos[c][1])) if children[i] else None
    def place(i, shrink):
        kind, _, _ = strands[i]; c = main_child(i); p = S.parent_of[i]; v = S.pos[c] - S.pos[i] if c is not None else S.pos[i] - S.pos[p]; d = unit(v)
        t = droop * (np.clip((depth[i] - 1) * .22, 0, .72) if kind == 'hair' else np.clip(.35 + .12 * depth[i], 0, .72))
        e = unit(d * (1 - t) + DOWN * t); k = shrink if c is not None and kind == 'cloth' else 1.
        if kind == 'hair' and back is not None and c is not None and v[1] < 0:   # long hair rests on the back, not inside it
            q = new[i] + e * np.linalg.norm(v); lim = np.interp(q[1], *back) - .045
            if q[1] < back[0][-1] and q[2] > lim and S.pos[c][2] < 0: q[2] = min(lim, new[i][2] + .02); e = unit(q - new[i])
        M[i] = arc_rotation(d, e) @ (np.eye(3) + (k - 1) * np.outer(d, d))
        for q in children[i]: new[q] = new[i] + M[i] @ (S.pos[q] - S.pos[i]); place(q, shrink)
    for r in {x[1] for x in strands.values()}:
        t = _below(children, r); place(r, 1.)
        low = min(new[k][1] for k in t)
        if strands[r][0] == 'cloth':
            # sleeves drawn for raised arms are longer than the standing height: shorten the whole length evenly instead of squashing the end
            tip = max(t, key=lambda k: depth[k]); z = S.pos[tip][1]; W = [b['P'][b['B'][:, t].sum(1) > .6] for b, j in zip(S.parts, kinds) if j == 'body']; W = np.concatenate(W); end = max(0., z - W[:, 1].min()) if len(W) else 0.; room = new[r][1] - (floor + .05) - end; drop = new[r][1] - low
            if drop > room > .2: place(r, room / drop); most[S.name[r]] = room / drop
    for b, j in zip(S.parts, kinds):
        w = b['B'][:, list(strands)]; z = w.sum(1) > 1e-4
        if j in ('skip', 'face') or not z.any(): continue
        P, N, w = b['P'][z].astype(float), b['N'][z].astype(float), w[z]; Q = P * (1 - w.sum(1, keepdims=True)); K = N * (1 - w.sum(1, keepdims=True))
        for k, i in enumerate(strands):
            a = w[:, k:k + 1]
            if a.any(): Q += a * ((P - S.pos[i]) @ M[i].T + new[i]); K += a * (N @ np.linalg.inv(M[i]))
        b['P'], b['N'] = b['P'].astype(float).copy(), b['N'].astype(float).copy(); b['P'][z] = Q; b['N'][z] = unit(K)
    S.pos = new; log(f'Hanging pieces: {len({x[1] for x in strands.values() if x[0] == "cloth"})} sleeves or ribbons and {len({x[1] for x in strands.values() if x[0] == "hair"})} long hair strands' + (f'; length x{min(most.values()):.2f} so they stay above the ground' if most else '')); return strands


def _below(children, i): return [i] + [k for c in children[i] for k in _below(children, c)]


def cape_chains(R, others, scale):
    """the character's bone chains that hang down the back: [(bones, centres)]. Wings and side pieces fold in game, so only steep chains count."""
    o, run = [], []
    for i in list(others) + [10 ** 6]:
        if run and i == run[-1] + 1 and .05 * scale < R.c[run[-1]][1] - R.c[i][1] < .40 * scale and np.linalg.norm(R.c[i] - R.c[run[-1]]) < .42 * scale and abs(R.c[i][0] - R.c[run[-1]][0]) < .06 * scale: run.append(i); continue
        if len(run) >= 3:
            c = R.c[run]; d = c[-1] - c[0]
            if -d[1] / np.linalg.norm(d) > .85 and c[-1][2] < -.10 * scale and c[0][1] > R.T['hip'][1] + .5 * (R.T['shoulder'][1] - R.T['hip'][1]): o.append((run, c))
        run = [i]
    return o


def cape_weights(R, chains, Q, side, scale, physics):
    """weights of hanging pieces: mostly the nearest cape chain, the rest the torso. side: +1, -1 or 0 (chosen by position)"""
    y = np.maximum(Q[:, 1], R.T['hip'][1]); body = R.torso_weights(np.c_[Q[:, 0], y, Q[:, 2]])
    if not chains or physics <= 0: return body
    near = [(c, v) for c, v in chains if not side or np.sign(np.round(v[:, 0].mean(), 2)) == side] or chains; W = np.zeros((len(Q), R.nm)); g = np.stack([np.exp(-((Q[:, 0] - v[:, 0].mean()) / (.09 * scale)) ** 2) + 1e-6 for _, v in near]); g /= g.sum(0)
    for (c, v), s in zip(near, g):
        t = np.interp(-Q[:, 1], -v[:, 1], np.arange(len(c))); i = np.minimum(t.astype(int), len(c) - 2); h = sm(0, 1, t - i); r = np.arange(len(Q)); np.add.at(W, (r, A(c)[i]), s * (1 - h)); np.add.at(W, (r, A(c)[i + 1]), s * h)
    return body * (1 - physics) + W * physics
