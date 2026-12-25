"""Raised heels with nothing under them (bare feet or flat shoes posed on tiptoe) are set flat on the ground. Real high heels are not changed."""
from .base import *


def flatten_feet(S, kinds, log=print):
    done = []
    for sd in 'LR':
        a, t = S.joint('foot', sd), S.joint('toe', sd)
        if t is None: continue
        find = lambda x: [i for i, q in enumerate(S.meaning) if q == (x, sd)]; f, o = find('foot'), find('toe'); parts = [b for b, j in zip(S.parts, kinds) if j not in ('skip', 'face') and len(b['F'])]
        X = [(b['P'][u], b['B'][u][:, f].sum(1), b['B'][u][:, o].sum(1)) for b in parts for u in [np.unique(b['F'])]]; P = np.concatenate([x[0] for x in X]); wf = np.concatenate([x[1] for x in X]); wo = np.concatenate([x[2] for x in X]); s = P[wf + wo > .5]
        if len(s) < 60: continue
        d = unit((t - a) * [1, 0, 1]); u = (s - a) @ d; ut = (t - a) @ d; back = u.min(); heel = s[u < back + .35 * (ut - back)]; ball = s[(u > ut - .012) & (u < ut + .02)]
        if len(heel) < 8 or len(ball) < 8: continue
        h, b = heel[heel[:, 1].argmin()], ball[ball[:, 1].argmin()]; lift = h[1] - b[1]
        if lift < .015: continue   # already flat, or a heel that reaches the ground
        side = unit(np.cross(DOWN, d)); lowest = lambda v, Q: (Q @ v.T)[:, 1].min(); best = 0.
        for g in np.radians(np.arange(0, 50, .5)):   # turn at the ankle until heel and ball are level
            M = _turn(side, g); best = g
            if lowest(M, heel - a) <= lowest(M, ball - a): break
        M = _turn(side, best); move = M @ (t - a) + a - t; done.append((lift, np.degrees(best)))
        for q in parts:
            w, v = q['B'][:, f].sum(1, keepdims=True).astype(float), q['B'][:, o].sum(1, keepdims=True).astype(float); z = (w + v)[:, 0] > 1e-4
            if z.any(): p, n = q['P'][z].astype(float), q['N'][z].astype(float); w, v = w[z], v[z]; q['P'], q['N'] = q['P'].astype(float).copy(), q['N'].astype(float).copy(); q['P'][z] = p * (1 - w - v) + w * ((p - a) @ M.T + a) + v * (p + move); q['N'][z] = unit(n * (1 - w) + w * (n @ M.T))
        _level_sole(parts, f + o, a, d)
        S.pos = S.pos.copy()
        for i in o: S.pos[i] = S.pos[i] + move
    if done: log(f'Feet set flat: heels were {max(x[0] for x in done) * 100:.0f} cm above the ground without support, turned {max(x[1] for x in done):.0f} degrees')


def _level_sole(parts, bones, ankle, d, reach=.055, arch=.004):
    """the turned sole is still wavy: bring heel, ball and toes to one height and keep a small arch; the change fades out towards the ankle"""
    pick = [q['B'][:, bones].sum(1).astype(float) if len(bones) else np.zeros(len(q['P'])) for q in parts]; P = np.concatenate([q['P'][w > .5] for q, w in zip(parts, pick)]); u = (P - ankle) @ d; lo, hi = u.min(), u.max(); n = 24
    if len(P) < 60 or hi - lo < .08: return
    e = np.linspace(lo, hi, n + 1); c = (e[1:] + e[:-1]) / 2; low = A([P[(u >= x - .004) & (u <= y + .004), 1].min() if ((u >= x - .004) & (u <= y + .004)).any() else np.nan for x, y in zip(e, e[1:])]); ok = ~np.isnan(low); low = np.interp(c, c[ok], low[ok]); low = np.convolve(np.pad(low, 2, 'edge'), [.1, .2, .4, .2, .1], 'valid')
    k = (c - lo) / (hi - lo); floor = np.quantile(low, .1); goal = floor + arch * np.exp(-((k - .42) / .13) ** 2)
    goal += .006 * np.clip((.10 - k) / .10, 0, 1) ** 2 + .003 * np.clip((k - .93) / .07, 0, 1) ** 2   # the rounded back of the heel and the toe tips
    for q, w in zip(parts, pick):
        z = w > 1e-4
        if not z.any(): continue
        x = (q['P'][z] - ankle) @ d; h = q['P'][z][:, 1] - np.interp(x, c, low); t = np.clip(1 - h / reach, 0, 1); q['P'] = q['P'].astype(float).copy(); q['P'][z, 1] += np.clip(np.interp(x, c, goal - low), -.02, .02) * t * t * (3 - 2 * t) * np.clip(w[z], 0, 1)


DOWN = A([0., -1, 0])


def _turn(axis, g):
    x, y, z = axis; K = A([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(g) * K + (1 - np.cos(g)) * K @ K
