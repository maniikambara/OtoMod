import sys, numpy as np
from mathutils.bvhtree import BVHTree; from mathutils import Vector
i, o = sys.argv[sys.argv.index('--') + 1:]; d = np.load(i); T = BVHTree.FromPolygons(d['V'].tolist(), d['F'].tolist()); P, N, far = d['P'], d['N'], float(d['far']); n = 48
k = np.arange(n) + .5; ph = np.arccos(1 - 2 * k / n); th = np.pi * (1 + 5 ** .5) * k; S = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]; A = np.zeros(len(P), 'f4'); rc = T.ray_cast
D = N[:, None] + S[None] * .995; D /= np.linalg.norm(D, axis=2, keepdims=True); Q = P + N * .0015
for a in range(len(P)):
    q = Vector(Q[a]); s = 0.
    for v in D[a].tolist():
        t = rc(q, v, far)[3]
        if t is not None: s += 1 - t / far
    A[a] = 1 - s / n
np.save(o, A)
