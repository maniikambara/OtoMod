"""Give the model the character's own build: chest, waist, hips and the shoulder line follow the real body, and skin near it bends with the real weights."""
import os
from scipy.ndimage import gaussian_filter
from .base import *
from .skeleton import Skeleton

DEBUG = False
BARE = {'Medium female': 'Mualani'}   # characters of one body type share a body; this one shows most of it


def reference(R, log=print):
    """(points, faces, weights on the bones of R) of the character's body without an outfit, or None when the original files are not installed"""
    from . import originals
    folder = os.path.join(originals.FOLDER, BARE.get(R.body_type, '-'))
    if not os.path.isdir(folder): return None
    try: G = originals.Original(folder, log); T = Skeleton(G, None, None, lambda *a: None)
    except (ModError, OSError, ValueError): return None
    b = T.b; F = np.concatenate([g['F'] for g in b['image']]); cp = islands(b['P'], F); n = [np.ptp(b['P'][np.unique(F[cp == i])][:, 1]) for i in range(min(cp.max() + 1, 12))]; F = F[cp == int(np.argmax(n))]; D = np.zeros((len(b['P']), R.nm)); used = b['D'].astype(float); known = {}
    for a, v in T.v.items():
        if a[0] not in ('joint', 'helper') and a in R.v: known[int(v)] = int(R.v[a])
    if len(T.spine) == len(R.spine): known.update({int(x): int(y) for x, y in zip(T.spine, R.spine)})
    for sd in 'LR':
        for h in T.v['helper', sd]:
            near = [q for q in R.v['helper', sd] if np.linalg.norm(R.c[q] - T.c[h]) < .04]; known[int(h)] = int(near[0]) if near else int(R.v['upper_arm' if abs(T.c[h][0]) < T.T['elbow'][0] else 'forearm', sd])
    core = {i: j for i, j in known.items() if j in {int(x) for x in R.spine} | {int(v) for a, v in R.v.items() if a[0] == 'clavicle'}}
    for i in np.where(used[np.unique(F)].sum(0) > .5)[0]:   # bones only this character has go to the nearest part of the trunk
        j = known.get(int(i))
        if j is None:   # helper bones of the knee or elbow belong to that limb, everything else to the trunk
            legs = T.c[i][1] < T.T['hip'][1] - .06; arms = abs(T.c[i][0]) > T.T['shoulder'][0] + .03; side = 'L' if T.c[i][0] > 0 else 'R'; pool = core
            if legs or arms: q = int(T.v[(('thigh' if T.c[i][1] > T.T['knee'][1] else 'calf') if legs else ('upper_arm' if abs(T.c[i][0]) < T.T['elbow'][0] else 'forearm')), side]); pool = {q: known[q]} if q in known else core
            j = pool[min(pool, key=lambda q: np.linalg.norm(T.c[q] - T.c[i]))]
        D[:, j] += used[:, i]
    return b['P'].astype(float), F, D / np.maximum(D.sum(1), 1e-6)[:, None]


def _ring(X, ys, step, quantile, n=40, z0=.045):
    a = np.arctan2(X[:, 0], X[:, 2] - z0); r = np.hypot(X[:, 0], X[:, 2] - z0); i = np.round((X[:, 1] - ys[0]) / step).astype(int); j = np.floor((a + np.pi) / (2 * np.pi) * n).astype(int) % n; ok = (i >= 0) & (i < len(ys)); c = i[ok] * n + j[ok]; r = r[ok]; s = np.lexsort((r, c)); c, r = c[s], r[s]; u, st, m = np.unique(c, return_index=True, return_counts=True); g = m >= 6; o = np.full(len(ys) * n, np.nan); o[u[g]] = r[st[g] + (m[g] * quantile).astype(int).clip(0, m[g] - 1)]; return o.reshape(len(ys), n)


def _fill(v, s):
    ok = np.isfinite(v); w = gaussian_filter(ok.astype(float), s, mode=('nearest', 'wrap')); return gaussian_filter(np.where(ok, v, 0), s, mode=('nearest', 'wrap')) / np.maximum(w, 1e-6), w


def _groups(s, D):
    v = s.R.v; arm = [int(v[a, d]) for a in ('upper_arm', 'forearm', 'hand') for d in 'LR'] + [int(q) for d in 'LR' for q in v['helper', d]] + [int(q) for d in s.R.fingers.values() for t in d.values() for q in t]; top = [int(v['head', '']), int(v['neck', ''])]; leg = [int(v[a, d]) for a in ('thigh', 'calf', 'foot') for d in 'LR']; return D[:, arm].sum(1), D[:, top].sum(1), D[:, leg].sum(1)


def fit(s, ref):
    """move the torso and shoulders of every part onto the real body; outer layers keep their distance from the skin below them"""
    P, F, D0 = ref; k = s.k; T = s.R.T; parts = [n for n, j in enumerate(s.kind) if j in ('body', 'neck', 'accessory') and s.Q[n] is not None and len(s.S.parts[n]['F'])]; amount = s.a['body_fit']
    if not parts or amount <= 0: return
    a0 = _groups(s, D0)[0]; XR = sample_points(P, F[a0[F].max(1) < .35], 250000)[0]; shapes = {n: _groups(s, s.D[n]) for n in parts}
    def surface(limit, skin=False):
        o = []
        for n in parts:
            if s.kind[n] == 'accessory': continue
            f = s.S.parts[n]['F']; a, t, l = shapes[n]; f = f[(a[f].max(1) < limit) & (t[f].max(1) < .5)]
            if len(f): o.append(sample_points(s.Q[n], f, 160000)[0])
        return np.concatenate(o) if o else np.zeros((0, 3))
    XS = surface(.35)
    if len(XS) < 1000: return
    step = .02 * k; ys = np.arange(T['hip'][1] - .04 * k, T['shoulder'][1] + .03 * k, step); r0, r1 = _ring(XR, ys, step, .5), _ring(XS, ys, step, .25); near = r1 < .24 * k; high = sm(T['shoulder'][1] - .14 * k, T['shoulder'][1] - .07 * k, ys)[:, None]; q = np.where(near, np.clip(r0 / r1, .82 + .08 * high, 1.12 - .04 * high), np.nan); K, w = _fill(q, (2., 1.6)); K2, _ = _fill(q, (4, 4)); m = np.clip(w * 3, 0, 1); K = K * m + K2 * (1 - m); base, _ = _fill(r1, (1.5, 2)); most = 0
    for n in parts:
        Q = s.Q[n]; a, t, l = shapes[n]; y = Q[:, 1]; u = np.where((y > ys[0] - .05 * k) & (y < ys[-1] + .03 * k))[0]
        if not len(u): continue
        an = np.arctan2(Q[u, 0], Q[u, 2] - .045); r = np.hypot(Q[u, 0], Q[u, 2] - .045); i = np.clip((y[u] - ys[0]) / step, 0, len(ys) - 1.001); j = (an + np.pi) / (2 * np.pi) * K.shape[1] - .5; i0, j0 = i.astype(int), np.floor(j).astype(int); fi, fj = i - i0, j - j0; g = lambda G: (G[i0, j0 % 40] * (1 - fj) + G[i0, (j0 + 1) % 40] * fj) * (1 - fi) + (G[i0 + 1, j0 % 40] * (1 - fj) + G[i0 + 1, (j0 + 1) % 40] * fj) * fi
        f, b = g(K), np.maximum(g(base), .01); move = np.where(r <= b, (f - 1) * r, (f - 1) * b * np.exp(-np.clip(r - b - .03 * k, 0, None) / (.06 * k))); e = sm(ys[0] - .02 * k, ys[0] + .05 * k, y[u]) * (1 - sm(T['shoulder'][1] - .015 * k, T['shoulder'][1] + .025 * k, y[u])) * (1 - np.clip(t[u] * 2, 0, 1)) * (1 - a[u]) * amount; move *= e; most = max(most, float(np.quantile(np.abs(move), .98))); h = 1 + move / np.maximum(r, 1e-4); Q[u, 0] *= h; Q[u, 2] = .045 + (Q[u, 2] - .045) * h
    # shoulder line
    X0 = sample_points(P, F, 300000)[0]; XS = surface(2.); x = np.arange(.062, .20, .01) * k
    def top(X): return A([np.quantile(q, .985) if len(q := X[(np.abs(np.abs(X[:, 0]) - v) < .007 * k) & (X[:, 1] < T['neck'][1] + .02 * k)][:, 1]) > 20 else np.nan for v in x])
    bare = [sample_points(s.Q[n], f, 120000)[0] for n in parts if s.kind[n] != 'accessory' and len(f := s.S.parts[n]['F'][skin_faces(s, n)]) > 20]; t0, t1 = top(X0), top(XS)
    if bare: q = top(np.concatenate(bare)); t1 = np.where(np.isfinite(q), q, t1)   # armour and straps on the shoulder keep their height above the skin
    d = np.clip(t0 + .004 * k - t1, -.036 * k, .015 * k); ok = np.isfinite(d)
    if DEBUG: print(np.round(x, 3), np.round(t0, 3), np.round(t1, 3), np.round(d, 3))
    if ok.sum() > 6:
        d = gaussian_filter(np.interp(x, x[ok], d[ok]), 1.0, mode='nearest'); t1 = np.interp(x, x[ok], t1[ok])
        for n in parts:
            Q = s.Q[n]; a, t, _ = shapes[n]; ax = np.abs(Q[:, 0]); h = np.interp(ax, x, t1); e = sm(h - .17 * k, h - .01 * k, Q[:, 1]) * (1 - sm(x[-1], x[-1] + .07 * k, ax)) * (1 - np.clip(t * 2, 0, 1)) * sm(.035 * k, .066 * k, ax); Q[:, 1] += np.interp(ax, x, d) * e * amount
        s.log(f"Body fitted to the character's own: chest, waist and hips moved by up to {most * 1000:.0f} mm, shoulders by {d[np.abs(d).argmax()] * 1000:+.0f} mm")


def nape(s, ref):
    """upper back and collar follow the real back and neck: a model whose neck leans further back would otherwise carry a hump behind the character's neck"""
    P, F, _ = ref; k = s.k; T = s.R.T; zc = float(s.R.neck_ends[0][2]); parts = [n for n, j in enumerate(s.kind) if j in ('body', 'neck', 'accessory') and s.Q[n] is not None and len(s.S.parts[n]['F'])]
    if s.neck is None or s.a['body_fit'] <= 0: return
    step = .01 * k; ys = np.arange(T['shoulder'][1] - .16 * k, s.R.neck_ends[1][1] + .01 * k, step); xs = np.arange(-.12, .1201, .01) * k; cut = s.join_height
    def back(X):   # the back surface as a map over width and height
        X = X[X[:, 2] < zc + .01 * k]; i = np.round((X[:, 1] - ys[0]) / step).astype(int); j = np.round((X[:, 0] - xs[0]) / (.01 * k)).astype(int); ok = (i >= 0) & (i < len(ys)) & (j >= 0) & (j < len(xs)); c = i[ok] * len(xs) + j[ok]; z = X[ok, 2]; o = np.full(len(ys) * len(xs), np.nan); q = np.lexsort((z, c)); c, z = c[q], z[q]; u, st, m = np.unique(c, return_index=True, return_counts=True); g = m >= 4; o[u[g]] = z[st[g] + (m[g] * .3).astype(int)]; return o.reshape(len(ys), -1)
    real = sample_points(P, F, 300000)[0]; real = np.concatenate([real[real[:, 1] < cut], s.neck_samples[0][s.neck_samples[0][:, 1] >= cut]]); own = np.concatenate([sample_points(s.Q[n], s.S.parts[n]['F'], 200000)[0] for n in parts if s.kind[n] == 'body']); own = own[np.abs(own[:, 2] - zc) < .14 * k]; mine = back(own); d = back(real) - .006 * k - mine; d = np.where(np.abs(d) < .08 * k, d, np.nan); d = np.clip(d, 0, .06 * k)
    if np.isfinite(d).sum() < 40 or np.nanmax(d) < .008 * k: return
    ok = np.isfinite(d); w = gaussian_filter(ok.astype(float), (1.5, 1.5)); D = gaussian_filter(np.where(ok, d, 0), (1.5, 1.5)) / np.maximum(w, 1e-6) * np.clip(w * 3, 0, 1); most = float(D.max()); ok = np.isfinite(mine); B0 = gaussian_filter(np.where(ok, mine, 0), 1.5) / np.maximum(gaussian_filter(ok.astype(float), 1.5), 1e-6)
    for n in parts:
        Q = s.Q[n]; a, t, _ = _groups(s, s.D[n]); u = np.where((Q[:, 1] > ys[0] - .02 * k) & (Q[:, 1] < ys[-1] + .06 * k) & (np.abs(Q[:, 0]) < .2 * k) & (Q[:, 2] > zc - .16 * k))[0]
        if not len(u): continue
        fy = np.clip((Q[u, 1] - ys[0]) / step, 0, len(ys) - 1.001); fx = np.clip((Q[u, 0] - xs[0]) / (.01 * k), 0, len(xs) - 1.001); i, j = fy.astype(int), fx.astype(int); fy, fx = fy - i, fx - j; v = (D[i, j] * (1 - fx) + D[i, j + 1] * fx) * (1 - fy) + (D[i + 1, j] * (1 - fx) + D[i + 1, j + 1] * fx) * fy
        far = B0[i, j] - Q[u, 2]; v = v * (1 - sm(.025 * k, .06 * k, far))   # clips and braids that hang behind the back stay with the hair
        Q[u, 2] += v * sm(zc + .035 * k, zc - .035 * k, Q[u, 2]) * sm(ys[0] - .02 * k, ys[0] + .05 * k, Q[u, 1]) * (1 - np.clip(a[u] * 1.3 - .3, 0, 1)) * (1 - sm(.12 * k, .19 * k, np.abs(Q[u, 0]))) * s.a['body_fit']
    s.log(f"Upper back and collar brought up to the real back: by up to {most * 1000:.0f} mm")


def skin_faces(s, n):
    """triangles of a part that show skin"""
    from .texture import point_colors, looks_like_skin
    b = s.S.parts[n]; return looks_like_skin(point_colors(s.S.image[b['image']], b['UV'][b['F']].mean(1)), True) if b['image'] is not None else np.zeros(len(b['F']), bool)


def round_shoulders(s, ref):
    for radius in (.020, .009): _round(s, ref, radius)   # first the whole shoulder, then its small bumps


def _round(s, ref, radius):
    """bare shoulders move towards the real body with one smooth field, so an arm lowered from another rest pose leaves no corner; straps, armour and sleeves move with the skin under them"""
    P, F, _ = ref; k = s.k; T = s.R.T; X, NX, _ = sample_points(P, F, 200000); tree = cKDTree(np.c_[X, NX * .03 * k]); known, step = [], []; v = T['elbow'] - T['shoulder']
    def region(Q): m = np.c_[np.abs(Q[:, 0]), Q[:, 1:]]; t = ((m - T['shoulder']) @ v) / (v @ v); return sm(.06 * k, .10 * k, m[:, 0]) * (1 - sm(.40, .85, t)) * sm(T['shoulder'][1] - .13 * k, T['shoulder'][1] - .06 * k, Q[:, 1])
    parts = [n for n, j in enumerate(s.kind) if j in ('body', 'accessory') and s.Q[n] is not None and len(s.S.parts[n]['F'])]
    for n in parts:
        f = s.S.parts[n]['F'][skin_faces(s, n)]
        if len(f) < 40: continue
        q, nq, _ = sample_points(s.Q[n], f, 40000); on = region(q) > .02; q, nq = q[on], nq[on]
        if len(q) < 60: continue
        d, i = tree.query(np.c_[q, nq * .03 * k], 8); g = X[i].mean(1) - q; g *= np.minimum(1, .02 * k / np.maximum(np.linalg.norm(g, axis=1), 1e-9))[:, None]; known.append(q); step.append(g)
    if not known: return
    K, G = np.concatenate(known), np.concatenate(step); M = A([-1., 1, 1]); K, G = np.concatenate([K, K * M]), np.concatenate([G, G * M]); pick = np.random.default_rng(0).permutation(len(K))[:9000]; K, G = K[pick], G[pick]; most = 0
    for n in parts:
        Q = s.Q[n]; e = region(Q); z = np.where(e > 0)[0]
        for c in np.array_split(z, len(z) // 4000 + 1):
            if not len(c): continue
            r = ((Q[c][:, None] - K[None]) ** 2).sum(2); w = np.exp(-r / (2 * (radius * k) ** 2)); u = w.sum(1); m = (w @ G) / np.maximum(u, 1e-9)[:, None] * (u / (u + (2 if radius > .015 else .6)))[:, None] * e[c, None]; most = max(most, float(np.linalg.norm(m, axis=1).max())); Q[c] = Q[c] + m
    s.log(f'Bare shoulders brought to the real body ({radius * 1000:.0f} mm steps): up to {most * 1000:.0f} mm')


def level_shoulders(s):
    """without a body to compare with: the shoulder line falls away from the collar as steeply as the model's own does"""
    k = s.k; T = s.R.T; parts = [n for n, j in enumerate(s.kind) if j == 'body' and s.Q[n] is not None and len(s.S.parts[n]['F'])]; x = np.arange(.06, .22, .01) * k; src = s.S.joint('upper_arm', 'L')
    def top(X, x, h, w): return A([np.quantile(q, .985) if len(q := X[(np.abs(np.abs(X[:, 0]) - v) < w) & (X[:, 1] < h)][:, 1]) > 20 else np.nan for v in x])
    f = {n: s.S.parts[n]['F'] for n in parts}; new = np.concatenate([sample_points(s.Q[n], f[n], 150000)[0] for n in parts]); old = np.concatenate([sample_points(s.S.parts[n]['P'].astype(float), f[n], 150000)[0] for n in parts]); g = T['shoulder'][0] / src[0]; a, b = top(new, x, 9., .006 * k), top(old, x / g, 9., .006 * k / g); want = a[0] + (b - b[0]) * s.sk; d = np.clip(want - a, -.06 * k, 0); ok = np.isfinite(d)
    if ok.sum() < 6 or np.nanmin(d) > -.01 * k: return
    d = gaussian_filter(np.interp(x, x[ok], d[ok]), 1.2, mode='nearest'); a = np.interp(x, x[ok], a[ok])
    for n in parts: Q = s.Q[n]; ax = np.abs(Q[:, 0]); h = np.interp(ax, x, a); Q[:, 1] += np.interp(ax, x, d) * sm(h - .20 * k, h - .01 * k, Q[:, 1]) * (1 - sm(x[-1], x[-1] + .10 * k, ax)) * (1 - np.clip(_groups(s, s.D[n])[1] * 2, 0, 1))
    s.log(f"Shoulder line lowered by up to {-d.min() * 1000:.0f} mm to the slope of the model's own")


def bend(s, ref):
    """skin and tight clothes take the weights of the real body beside them, so shoulders, elbows and hips bend as in the game. Only surface that faces the same way counts: the inside of the arm must not take weights from the chest"""
    P, F, D = ref; k = s.k; X, NX, i = sample_points(P, F, 120000)[:3]; W = D[F[i]].mean(1); hand = [int(s.R.v[a, d]) for a in ('hand', 'foot', 'toe') for d in 'LR' if (a, d) in s.R.v] + [int(q) for d in s.R.fingers.values() for t in d.values() for q in t]; tree = cKDTree(X); n = 0; main = np.where(D[np.unique(F)].sum(0) > .5)[0]
    for m, j in enumerate(s.kind):
        if j not in ('body', 'neck') or s.Q[m] is None or not len(s.S.parts[m]['F']): continue
        Q, B = s.Q[m], s.D[m]; loose = 1 - s.S.parts[m]['B'][:, A([q == '' for q in s.jn])].sum(1); d, q = tree.query(Q, 24); g = np.exp(-(d / (.012 * k + d[:, :1])) ** 2); same = g * ((NX[q] * normal(Q, s.S.parts[m]['F'])[:, None]).sum(-1) > .5); g = np.where(same.sum(1, keepdims=True) > .05 * g.sum(1, keepdims=True), same, g); g /= g.sum(1, keepdims=True); N = np.zeros_like(B)
        for c in range(24): N += W[q[:, c]] * g[:, c:c + 1]
        for d_, other in (('L', 'R'), ('R', 'L')):   # skin and shoes of one leg never follow the other leg
            mine, not_mine = ([int(s.R.v[a, e]) for a in ('thigh', 'calf', 'foot', 'toe') if (a, e) in s.R.v] for e in (d_, other)); one = (B[:, not_mine].sum(1) < .04) & (B[:, mine].sum(1) > .3); N[np.ix_(one, not_mine)] = 0
        N /= np.maximum(N.sum(1, keepdims=True), 1e-9)
        alike = np.minimum(N, B).sum(1); f = (1 - sm(.012 * k, .045 * k, d[:, 0])) * sm(.10, .45, alike) * (1 - np.clip(loose * 2, 0, 1)) * (1 - np.clip(B[:, hand].sum(1) * 1.5, 0, 1)); f = smooth_weights(Q, s.S.parts[m]['F'], f[:, None], 3); s.D[m] = B * (1 - f) + N * f; n += int((f > .3).sum())
    s.log(f"{n} points of skin and tight clothes bend with the weights of the character's real body")
