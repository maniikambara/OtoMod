"""Basics: buffer data types, geometry, weights. Work space: Y up, face towards +Z, the body's left side at +X (the game buffer's X is flipped)."""
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

A = np.array
FX = A([-1, 1, 1.])
PD = np.dtype([('p', 'f4', 3), ('n', 'f4', 3), ('t', 'f4', 4)])
BD = np.dtype([('w', 'f4', 4), ('i', 'u4', 4)])


class ModError(Exception):
    """An error whose message is meant for the user."""


def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def sm(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def weld(P, tol=1e-5):
    """vertex numbers after merging vertices at the same position"""
    return np.unique(np.round(P / tol).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


def islands(P, F):
    """island number per triangle, 0 = largest"""
    if not len(F): return np.zeros(0, int)
    w = weld(P); G = w[F]; n = w.max() + 1
    M = sp.coo_matrix((np.ones(len(G) * 2), (np.r_[G[:, 0], G[:, 1]], np.r_[G[:, 1], G[:, 2]])), shape=(n, n))
    l = connected_components(M, False)[1][G[:, 0]]
    u, i, c = np.unique(l, return_inverse=True, return_counts=True)
    r = np.empty(len(u), int); r[np.argsort(-c, kind='stable')] = np.arange(len(u))
    return r[i.ravel()]


def normal(P, F):
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); w = weld(P); N = np.zeros((w.max() + 1, 3))
    for a in range(3): np.add.at(N, w[F[:, a]], fn)
    return unit(N[w] + 1e-15)


def sample_points(P, F, n, seed=0):
    """evenly random surface points: (position, normal, triangle number)"""
    rs = np.random.RandomState(seed); cr = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); ar = np.linalg.norm(cr, axis=1)
    fi = rs.choice(len(F), n, p=ar / ar.sum()); w = rs.dirichlet([1, 1, 1], n)
    return (P[F[fi]] * w[..., None]).sum(1), unit(cr)[fi], fi


def compact(F, *arr):
    """drop unused vertices"""
    u, i = np.unique(F, return_inverse=True)
    return (i.reshape(-1, 3), *[x[u] for x in arr])


def _adjacent(P, F):
    w = weld(P); n = w.max() + 1; G = w[F]
    r = np.r_[G[:, 0], G[:, 1], G[:, 2], G[:, 1], G[:, 2], G[:, 0]]; c = np.r_[G[:, 1], G[:, 2], G[:, 0], G[:, 0], G[:, 1], G[:, 2]]
    M = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr(); M.data[:] = 1
    return w, n, sp.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M


def smooth_weights(P, F, X, it=4, wavelength=.5):
    """smooth attribute X over welded mesh neighbours"""
    w, n, M = _adjacent(P, F); Y = np.zeros((n, X.shape[1])); np.add.at(Y, w, X); Y /= np.bincount(w, minlength=n)[:, None]
    found = np.zeros(n, bool); found[w[np.unique(F)]] = True
    for _ in range(it): Y = np.where(found[:, None], (1 - wavelength) * Y + wavelength * (M @ Y), Y)
    return Y[w]


def push_out(P, F, u, S, distance, it=4, joint_between=.03, transition=.005):
    """push vertices u that lie below surface S = (points, normals) out by the given distance"""
    P = P.copy(); T = cKDTree(S[0])
    for _ in range(it):
        d, i = T.query(P[u], k=24); w = 1 / (d + .0006) ** 2; w /= w.sum(1, keepdims=True); m = unit((S[1][i] * w[..., None]).sum(1))
        v = P[u] - (S[0][i] * w[..., None]).sum(1); h = (v * m).sum(1); lt = np.linalg.norm(v - h[:, None] * m, axis=1)
        e = np.where((lt < transition) & (np.abs(h) < joint_between), np.clip(distance - h, 0, None), 0)
        g = np.zeros_like(P); g[u] = m * e[:, None]; g2 = smooth_weights(P, F, g, 2)
        P = P + np.where((g2 ** 2).sum(1)[:, None] > (g ** 2).sum(1)[:, None], g2, g)
    return P, int((e > .0004).sum())


def nearest_weights(Q, P, D, k=12, eps=.006):
    """weights from the nearest vertices"""
    k = min(k, len(P)); d, i = (x.reshape(len(Q), k) for x in cKDTree(P).query(Q, k=k)); w = 1 / (d + eps) ** 2; w /= w.sum(1, keepdims=True); o = np.empty((len(Q), D.shape[1]), np.result_type(w, D))
    for a in range(0, len(Q), 4000): o[a:a + 4000] = np.einsum('ij,ijk->ik', w[a:a + 4000], D[i[a:a + 4000]])   # in blocks: a detailed model would need several GB at once
    return o


def soften_to_four(D, band=.5):
    """keep 4 bones without jumps: weights close to the fifth one fade out, clearly larger ones stay as they are"""
    if D.shape[1] < 5: return D
    q = np.partition(D, -5, axis=1)[:, -5][:, None]; E = np.where(D > q, D * np.clip((D - q) / np.maximum(band * q, 1e-9), 0, 1), 0); s = E.sum(1, keepdims=True)
    return np.where(s > 1e-3, E / np.maximum(s, 1e-9), D)


def top_four(D):
    D = np.pad(D, ((0, 0), (0, max(0, 4 - D.shape[1]))))
    i = np.argsort(-D, 1)[:, :4]; w = np.take_along_axis(D, i, 1); w[w < .012] = 0; w /= np.maximum(w.sum(1, keepdims=True), 1e-9); i[w == 0] = 0
    return i, w


def corner_sum(P, F, key):
    """face normals added up at every number in key, weighted by the angle of the corner"""
    a = P[F]; fu = unit(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])); X = np.zeros((key.max() + 1, 3))
    for j in range(3): u, v = a[:, (j + 1) % 3] - a[:, j], a[:, (j + 2) % 3] - a[:, j]; np.add.at(X, key[F[:, j]], fu * np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(1))[:, None])
    return X


def normals_and_outline(P, F, N0):
    """shading normals (source hard edges kept) and outline normals (merged by position)"""
    w = weld(P); X = corner_sum(P, F, w); n = unit(N0); o, Lo = unit(X)[w], np.linalg.norm(X, axis=1)[w]; bad = np.linalg.norm(n, axis=1) < .5; n[bad] = o[bad]
    m = np.linalg.norm(n, axis=1) < .5; n[m] = [0, 1, 0]
    bad = Lo < 1e-3; o[bad] = n[bad]; op = (o * n).sum(1) < .1; o[op] = n[op]; return n, o


HEAD_SIZE = {'Small female': 1.03, 'Medium female': 1., 'Tall female': .96, 'Medium male': .95, 'Tall male': .89}   # head width of the original characters compared with a medium female; heads do not grow with the height


def arc_rotation(a, b):
    """shortest rotation from direction a to direction b"""
    a, b = unit(A(a, float)), unit(A(b, float)); v = np.cross(a, b); c = a @ b
    if c < -.9999: return np.diag([1., -1, -1])
    K = A([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)


def segment_map(s0, s1, t0, t1, g, L=None):
    """map segment s0-s1 onto t0-t1 with thickness scale g; returns (M, offset)"""
    s0, s1, t0, t1 = [A(x, float) for x in (s0, s1, t0, t1)]; us, ut = unit(s1 - s0), unit(t1 - t0); R = arc_rotation(us, ut)
    L = np.linalg.norm(t1 - t0) / np.linalg.norm(s1 - s0) if L is None else L
    M = (g * np.eye(3) + (L - g) * np.outer(ut, ut)) @ R; return M, t0 - M @ s0
