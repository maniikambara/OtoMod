"""Skirts, tunics and short dresses go with the thighs, so a raised leg lifts the cloth instead of coming through it."""
from .base import *

MIDDLE, HEM = .012, .012   # half the width in which the cloth passes from one thigh to the other, and what is added to it at the hem, where the legs are farthest apart


def _half(y, hp, k): return (MIDDLE + HEM * sm(hp - .12 * k, hp - .38 * k, y)) * k


def loose_cloth(s, n, skin):
    """0/1 for each point of part n: 1 where it belongs to a piece of cloth that hangs over both thighs; a shirt that ends at the hips keeps the weights of the body"""
    b, Q, k, R = s.S.parts[n], s.Q[n], s.k, s.R; F = b['F']; hp, kn = R.T['hip'][1], R.T['knee'][1]; g = np.zeros(len(Q)); leg = [R.v[a, e] for a in ('thigh', 'calf', 'foot') for e in 'LR' if (a, e) in R.v]; lb = islands(b['P'], F)
    for i in range(lb.max() + 1):
        f = F[lb == i]; u = np.unique(f); y = Q[u, 1]
        if len(u) < 60 or skin[lb == i].mean() > .5 or y.min() > hp - .11 * k or y.max() < hp - .03 * k or y.min() < kn - .13 * k: continue
        low = u[y < hp - .03 * k]
        if Q[low, 0].min() > -.03 * k or Q[low, 0].max() < .03 * k or s.D[n][low][:, leg].sum(1).mean() > .8: continue   # on one side only, or trousers
        g[u] = 1
    return g


def _even(Q, X, g, k, reach=.006):
    """weights averaged over the neighbourhood in space, so the outside and the lining of one cloth move alike"""
    i = np.where(g > 0)[0]; _, back = np.unique(np.round(Q[i] / (.002 * k)).astype(int), axis=0, return_inverse=True); back = back.ravel(); n = np.bincount(back); mid = np.stack([np.bincount(back, Q[i, a]) for a in range(3)], 1) / n[:, None]; use = np.where(X[i].max(0) > 0)[0]; Y = np.stack([np.bincount(back, X[i, a]) for a in use], 1) / n[:, None]
    d, j = cKDTree(mid).query(mid, min(24, len(mid))); w = np.exp(-(d / (reach * k)) ** 2); w /= w.sum(1, keepdims=True); r = X.copy(); r[np.ix_(i, use)] = (Y[j] * w[..., None]).sum(1)[back]; return r


def _covered(P, N, tree, k, far=.05):
    """points with cloth in front of them"""
    c = np.zeros(len(P), bool)
    for h in np.arange(-.003, far, .004): c |= tree.query(P + N * h * k)[0] < .005 * k
    return c


def _open_middle(s, n, g, k):
    """in the middle the cloth is stretched from one leg to the other: with a lining, one of its two layers would come out in front as a dark patch. The lining is left out there and the writer gives the outside a second side"""
    b, Q = s.S.parts[n], s.Q[n]; F = b['F']; c = Q[F].mean(1); m = unit(np.cross(Q[F[:, 1]] - Q[F[:, 0]], Q[F[:, 2]] - Q[F[:, 0]])); area = (g[F].min(1) > 0) & (c[:, 1] < s.R.T['hip'][1] + .10 * k); strip = area & (np.abs(Q[F][:, :, 0]).min(1) < 1.4 * _half(c[:, 1], s.R.T['hip'][1], k))
    if not strip.any(): return 0
    z0 = np.median(c[area, 2]); out = m[:, 2] * np.sign(c[:, 2] - z0); front, back = np.where(area & (out > .3))[0], np.where(strip & (out < -.3))[0]
    if len(front) < 20 or not len(back): return 0
    d, j = cKDTree(c[front]).query(c[back]); behind = d < .016 * k; b['F'] = np.delete(F, back[behind], 0); return int(behind.sum())


def follow(s, amount=1.):
    """cloth over the thighs turns with them; what lies under it is drawn in a little, and the inner thighs keep clear of the middle"""
    from .texture import point_colors, looks_like_skin
    R, k = s.R, s.k; hp = R.T['hip'][1]; parts = [n for n, j in enumerate(s.kind) if j in ('body', 'accessory') and s.Q[n] is not None and len(s.S.parts[n]['F'])]; skin = {}; G = {}; leg = [R.v[a, e] for a in ('thigh', 'calf', 'foot') for e in 'LR' if (a, e) in R.v]
    if amount <= 0: return
    for n in parts:
        b = s.S.parts[n]; skin[n] = looks_like_skin(point_colors(s.S.image[b['image']], b['UV'][b['F']].mean(1)), True) if b['image'] is not None else np.zeros(len(b['F']), bool)
        if s.kind[n] == 'body': g = loose_cloth(s, n, skin[n]); G.update({n: g} if g.any() else {})
    if not G: return
    cloth = np.concatenate([sample_points(s.Q[n], s.S.parts[n]['F'][g[s.S.parts[n]['F']].min(1) > 0], 150000)[0] for n, g in G.items()]); tree = cKDTree(cloth); mid = cloth[np.abs(cloth[:, 0]) < .03 * k]; low = mid[:, 1].min() if len(mid) else hp
    for n in parts:   # underneath
        b = s.S.parts[n]; F = b['F']; u = np.unique(F); u = u[(G[n][u] == 0) if n in G else np.ones(len(u), bool)]; Q = s.Q[n]; u = u[(Q[u, 1] < hp + .12 * k) & (Q[u, 1] > low - .02 * k) & (np.abs(Q[u, 0]) < .2 * k)]
        if not len(u): continue
        N = normal(Q, F); ax = np.c_[np.sign(Q[u, 0]) * np.where(Q[u, 1] < hp - .06 * k, .07 * k, 0), Q[u, 1], np.zeros(len(u))]; N = N * (1 if np.median((N[u] * (Q[u] - ax)).sum(1)) > 0 else -1); c = np.zeros(len(Q)); c[u] = _covered(Q[u], N[u], tree, k); c = smooth_weights(Q, F, c[:, None], 8)[:, 0]; Q = Q - N * (c * .007 * k * sm(hp + .12 * k, hp + .06 * k, Q[:, 1]) * sm(low, low + .08 * k, Q[:, 1]))[:, None]
        x = np.abs(Q[u, 0]); e = .016 * k * sm(low - .01 * k, low + .06 * k, Q[u, 1]) * sm(hp + .03 * k, hp - .05 * k, Q[u, 1]) * sm(.3, .7, s.D[n][u][:, leg].sum(1)); Q[u, 0] = np.sign(Q[u, 0]) * np.where(x < .06 * k, e + x * (1 - e / (.06 * k)), x); s.Q[n] = Q
    under = [(s.Q[n][u], s.D[n][u]) for n in parts if skin[n].any() for u in [np.unique(s.S.parts[n]['F'][skin[n]])] for u in [u[(s.Q[n][u, 1] < hp + .12 * k) & (np.abs(s.Q[n][u, 0]) < .2 * k)]] if len(u)]; X, W = [np.concatenate(x) for x in zip(*under)] if under else (None, None); arms = [R.v[a, e] for a in ('upper_arm', 'forearm', 'hand') for e in 'LR']
    if X is not None: ok = W[:, arms].sum(1) < .05; X, W = X[ok], W[ok]
    for n, g in G.items():
        Q, D = s.Q[n], s.D[n]; w = g * (np.abs(Q[:, 0]) < .24 * k) * sm(hp + .09 * k, hp - .01 * k, Q[:, 1]) * amount; r = np.clip(Q[:, 0] / _half(Q[:, 1], hp, k) / 2 + .5, 0, 1)[:, None]; th = R.limb_weights(Q, 'L', True) * r + R.limb_weights(Q, 'R', True) * (1 - r)
        at = X[(np.abs(X[:, 1] - hp) < .03 * k) & (np.abs(X[:, 0]) > .08 * k)] if X is not None else np.zeros((0, 3))
        if min((at[:, 0] > 0).sum(), (at[:, 0] < 0).sum()) >= 10:   # only when the leg skin goes on past the hips; at each height the cloth takes the share of thigh and hip that the leg under it has
            side = []; near = np.zeros(len(Q))
            for e in 'LR':
                m = (X[:, 0] > 0) == (e == 'L')
                if m.sum() < 30: side = None; break
                q = A([.15, 1., .3]); d, j = cKDTree(X[m] * q).query(Q * q, min(40, int(m.sum()))); y = np.exp(-(d / (.018 * k)) ** 2) + 1e-6; y /= y.sum(1, keepdims=True); side.append((W[m][j] * y[..., None]).sum(1)); near = np.maximum(near, sm(.05 * k, .02 * k, np.abs(X[m][j[:, :8], 1] - Q[:, 1:2]).min(1)))
            if side: th = th * (1 - near[:, None]) + (side[0] * r + side[1] * (1 - r)) * near[:, None]
        w = w[:, None]; s.D[n] = _even(Q, D * (1 - w) + th * w, g, k); left = _open_middle(s, n, g, k); s.log(f"{s.S.parts[n]['name']}: {int((w > .5).sum())} points of the skirt follow the thighs, {left} lining triangles left out in the middle"); s.S.parts[n]['web'] = True; s.on_thighs = {**getattr(s, 'on_thighs', {}), n: g.astype(float)}
