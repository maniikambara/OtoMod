"""Last pass over the finished pieces: touching points share their weights, doubled triangles go, and places that tear in the test poses are repaired."""
from .base import *
from .preview import test_poses, move

TEAR, SLACK = 2.2, .012   # an edge is torn when it grows to more than TEAR times its length plus SLACK metres


def _worn(O): return [o for o in O if o['slot'] in ('hair', 'body') and len(o['F'])]   # separate eyes have a skeleton of their own


def drop_doubles(O, log=print):
    """the same triangle drawn twice flickers and costs time: same corners, same side, same picture and same place in it"""
    W = _worn(O); gone = 0
    if not W: return 0
    w = np.split(weld(np.concatenate([o['P'] for o in W])), np.cumsum([len(o['P']) for o in W])[:-1]); rows = []; tex = {t: i for i, t in enumerate(dict.fromkeys(o['tex'] for o in W))}
    for o, q in zip(W, w):
        G = q[o['F']]; r = G.argmin(1); i = np.arange(len(G)); rows.append(np.c_[np.full(len(G), tex[o['tex']]), *(G[i, (r + j) % 3] for j in range(3)), np.round(o['UV'][o['F']].mean(1) * 4096).astype(np.int64)])
    R = np.concatenate(rows); _, first = np.unique(R, axis=0, return_index=True); keep = np.zeros(len(R), bool); keep[first] = True
    for o, z in zip(W, np.split(keep, np.cumsum([len(x) for x in rows])[:-1])):
        if z.all(): continue
        if not z.any(): gone += len(z); O[:] = [x for x in O if x is not o]; continue
        gone += int((~z).sum()); n = len(o['P']); names = [k for k, v in o.items() if isinstance(v, np.ndarray) and k != 'F' and len(v) == n]; o['F'], *new = compact(o['F'][z], *[o[k] for k in names]); o.update(zip(names, new))
    if gone: log(f'{gone} triangles that were in the model twice removed')
    return gone


def stitch(O, k=1., log=print):
    """points of different pieces that lie on each other get one common weight, or a gap opens between them when the body moves"""
    W = _worn(O)
    if not W: return 0
    cut = np.cumsum([len(o['P']) for o in W])[:-1]; P = np.concatenate([o['P'] for o in W]); D = np.concatenate([o['D'] for o in W]).astype(float); w = weld(P, 1e-4); c = np.bincount(w); M = np.zeros((len(c), D.shape[1])); np.add.at(M, w, D); M /= c[:, None]; off = np.abs(D - M[w]).sum(1); bad = (c[w] > 1) & (off > .02)
    if not bad.any(): return 0
    tree = cKDTree(P[bad])
    for o, b, q in zip(W, np.split(bad, cut), np.split(w, cut)):
        near = tree.query(o['P'], distance_upper_bound=.016 * k)[0]; f = (1 - sm(0, .015 * k, np.where(np.isfinite(near), near, 9)))[:, None]
        if f.max() <= 0: continue
        D1 = o['D'].astype(float).copy(); D1[b] = M[q[b]]; S = smooth_weights(o['P'], o['F'], D1, 4); D1 = D1 * (1 - f) + S * f; D1[b] = M[q[b]]; o['D'] = soften_to_four(D1 / np.maximum(D1.sum(1, keepdims=True), 1e-9))
    # the cut to four bones is the same for equal rows, so the common points stay together
    log(f'{int(bad.sum())} points on the borders between pieces got equal weights (largest difference was {off[bad].max() / 2:.0%})'); return int(bad.sum())


def _edges(F): return np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)


def _web(o, e, R):
    """cloth between the two legs has to stretch in a stride"""
    a, b = (o['D'][:, [int(R.v[x, sd]) for x in ('thigh', 'calf', 'foot') if (x, sd) in R.v]].sum(1) for sd in 'LR'); return np.abs((a - b)[e[:, 0]] - (a - b)[e[:, 1]]) > .25


def torn_edges(o, poses, R, k=1.):
    """{pose: (edges, lengths at rest, lengths in the pose, torn)}"""
    e = _edges(o['F']); i, w = top_four(o['D']); rest = np.linalg.norm(o['P'][e[:, 0]] - o['P'][e[:, 1]], axis=1); web = _web(o, e, R); r = {}
    for name, (M, B) in poses.items(): X = move(o['P'], i, w, M, B); long = np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1); r[name] = (e, rest, long, (long > TEAR * rest + SLACK * k) & ~web)
    return r


def mend(O, R, k=1., rounds=6, log=print):
    """weights are evened out around edges that tear in a test pose, as long as that helps"""
    poses = test_poses(R); total = [0, 0]; worst = [0., 0.]; first, last = ({n: 0 for n in poses} for _ in 'ab')
    def judge(o):
        t = torn_edges(o, poses, R, k); bad, run_bad = np.zeros((2, len(o['P'])), bool); extra = run = 0.; n = {}; top = 0.
        for name, (e, a, b, z) in t.items(): x = float((b[z] - a[z]).sum()); bad[e[z].ravel()] = True; run_bad[e[z].ravel()] |= name.startswith('running'); extra += x; run += x * name.startswith('running'); n[name] = int(z.sum()); top = max(top, float(b[z].max(initial=0)))
        return bad, extra, n, top, run, run_bad
    def repair(o, guard):
        """guard: the run is seen all the time, so it must not pay for the other poses; its stretched cloth stays as it is"""
        o = dict(o); state = judge(o); keep = np.zeros(len(o['P']))
        for turn in range(rounds):
            bad, extra, n, top, run, run_bad = state
            if not sum(n.values()): break
            f = np.clip(smooth_weights(o['P'], o['F'], bad[:, None].astype(float), 3 + turn) * 3, 0, 1) * (1 - keep[:, None]); D = o['D'] * (1 - f) + smooth_weights(o['P'], o['F'], o['D'].astype(float), 4 + 2 * turn) * f; D = soften_to_four(D / np.maximum(D.sum(1, keepdims=True), 1e-9)); new = judge({**o, 'D': D}); worse = guard and new[4] > run + .01
            if worse and not keep.any(): keep = np.clip(smooth_weights(o['P'], o['F'], run_bad[:, None].astype(float), 6)[:, 0] * 4, 0, 1); continue
            if worse or new[1] >= extra * .98: break
            o['D'] = D; state = new
        return o['D'], state
    for o in _worn(O):
        if o['tex'] == 'Neck': continue   # its edge has to follow the game's own face
        start = judge(o); D, end = repair(o, False)
        if end[4] > start[4] + .01: D, end = repair(o, True)
        o['D'] = D; total[0] += sum(start[2].values()); total[1] += sum(end[2].values()); worst = [max(worst[0], start[3]), max(worst[1], end[3])]; first = {q: first[q] + x for q, x in start[2].items()}; last = {q: last[q] + x for q, x in end[2].items()}
    if total[0]: log(f'Pose test: {total[0]} stretched edges (up to {worst[0] * 100:.1f} cm) repaired to {total[1]} (up to {worst[1] * 100:.1f} cm). ' + ', '.join(f'{q} {first[q]} to {last[q]}' for q in first if first[q] or last[q]))
    return total, worst


def unify(O):
    """points that lie on each other end with exactly the same weights"""
    W = _worn(O)
    if not W: return
    P = np.concatenate([o['P'] for o in W]); D = np.concatenate([o['D'] for o in W]).astype(float); w = weld(P, 1e-4); c = np.bincount(w); M = np.zeros((len(c), D.shape[1])); np.add.at(M, w, D); s = c[w] > 1; D[s] = soften_to_four(M / c[:, None])[w[s]]
    for o, d in zip(W, np.split(D, np.cumsum([len(o['P']) for o in W])[:-1])): o['D'] = d


def finish(O, R, k=1., log=print): drop_doubles(O, log); stitch(O, k, log); mend(O, R, k, log=log); unify(O)
