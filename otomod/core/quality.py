"""Numbers about the finished mesh in five test poses, written to the log so a fault shows before the mod is opened in the game."""
from .base import *
from .preview import test_poses, move
from .finish import _worn, torn_edges, TEAR, SLACK


def measure(O, R, k=1.):
    """{name: value} over all pieces that hang on the body's skeleton"""
    W = _worn(O); poses = test_poses(R); edges = torn = flipped = faces = thin = 0; longest = legs = 0.; seam = 0.
    for o in W:
        o = {**o, 'F': o['F'][:o.get('front', len(o['F']))]}; F = o['F']   # the added back sides move with the front
        for e, a, b, z in torn_edges(o, poses, R, k).values(): edges += len(e); torn += int(z.sum()); longest = max(longest, float(b[z].max(initial=0))); legs = max(legs, float(b[(b > TEAR * a + SLACK * k) & ~z].max(initial=0)))
        P = o['P'][F]; n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); area = np.linalg.norm(n, axis=1) / 2; big = area > 1e-7; n = unit(n); side = np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1); thin += int((side ** 2 > 100 * np.maximum(area, 1e-14)).sum()); faces += len(F); i, w = top_four(o['D'])
        for M, B in poses.values():
            X = move(o['P'], i, w, M, B)[F]; turned = sum((w[F[:, c], j, None] * np.einsum('nab,nb->na', M[i[F[:, c], j]], n) for c in range(3) for j in range(4)), np.zeros_like(n)); flipped += int((big & ((unit(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])) * unit(turned)).sum(1) < -.2)).sum())
    if W:
        P = np.concatenate([o['P'] for o in W]); D = np.concatenate([o['D'] for o in W]); w = weld(P, 1e-5); c = np.bincount(w); M = np.zeros((len(c), D.shape[1])); np.add.at(M, w, D); seam = float(np.abs(D - M[w] / c[w][:, None]).sum(1).max()) / 2
    return dict(triangles=faces, torn=torn, torn_share=torn / max(edges, 1), longest=longest, legs=legs, flipped=flipped / max(faces * len(poses), 1), seam=seam, thin=thin / max(faces, 1))


def report(O, R, k=1., log=print):
    q = measure(O, R, k); log(f"Quality in five test poses: {q['torn']} stretched edges" + (f" (longest {q['longest'] * 100:.1f} cm)" if q['torn'] else '') + (f", cloth between the legs stretches to {q['legs'] * 100:.1f} cm" if q['legs'] else '') + f", {q['flipped']:.2%} turned triangles, largest weight difference on a border {q['seam']:.0%}")
    if q['torn_share'] > .002 or q['longest'] > .12 * k: log('Warning: part of the mesh stretches in motion. Look at the running picture before using the mod.')
    if q['seam'] > .02: log('Warning: pieces that touch have different weights, so a gap can open there.')
    if q['flipped'] > .02: log('Warning: many triangles turn over in motion. Look at the running picture before using the mod.')
    return q
