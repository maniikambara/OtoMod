"""A closed surface inside the hair so the head is not see-through."""
import cv2
from .base import *


def skull_cover(HP, HF, c, ymin, zmax, narrow, neck=None, nu=72, nv=40, gap=.004):
    az, el = np.meshgrid(np.linspace(-np.pi, np.pi, nu + 1), np.linspace(-np.pi / 2, np.pi / 2, nv + 1)); d = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], 2)
    X = sample_points(HP, HF, 200000)[0] - c; r = np.linalg.norm(X, axis=1); L = cKDTree(X / r[:, None]).query_ball_point(d.reshape(-1, 3), .10); q = A([np.quantile(r[i], .01) if len(i) > 8 else np.nan for i in L]).reshape(d.shape[:2]); m = np.isfinite(q)
    if m.sum() < 200: raise ValueError('too little hair')
    dd, ii = cKDTree(d[m]).query(d.reshape(-1, 3), k=12); w = 1 / (dd + .02) ** 2; content = ((q[m][ii] * w).sum(1) / w.sum(1)).reshape(q.shape); r = np.where(m, q, content) - gap
    z = np.c_[r[:, -9:-1], r, r[:, 1:9]].astype('f4'); z = cv2.erode(z, np.ones((3, 3))); z = cv2.GaussianBlur(z, (0, 0), 1.6)[:, 8:-8]; r = np.minimum(z, r); r[:, -1] = r[:, 0]; r[0] = r[0].mean(); r[-1] = r[-1].mean(); P = d * r[..., None]
    f = np.where(P[..., 1] < ymin - c[1], (ymin - c[1]) / np.minimum(P[..., 1], -1e-6), 1.); P = P * f[..., None]; zm = zmax(P[..., 1] + c[1]) - c[2]; f = np.where(P[..., 2] > zm, np.maximum(zm, .001) / np.maximum(P[..., 2], 1e-6), 1.); P = (P * f[..., None]).reshape(-1, 3) + c
    x0, z0, z1, ya, yb = narrow; w = sm(z0, z1, P[:, 2]) * (1 - sm(ya, yb, P[:, 1])); lx = np.minimum(np.abs(P[:, 0]), x0); P[:, 0] = np.sign(P[:, 0]) * (np.abs(P[:, 0]) * (1 - w) + lx * w)
    i = np.arange(nv * (nu + 1)).reshape(nv, nu + 1)[:, :-1].ravel(); F = np.r_[np.c_[i, i + 1, i + nu + 2], np.c_[i, i + nu + 2, i + nu + 1]]; n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); F = F if (n * (P[F].mean(1) - c)).sum() > 0 else F[:, ::-1]; F = F[np.linalg.norm(n, axis=1) > 1e-9]
    if neck is not None:   # do not stick out below the ears and jaw
        t = cKDTree(neck[0])
        for _ in range(4): e, i = t.query(P, k=12); w = 1 / (e + .002) ** 2; w /= w.sum(1, keepdims=True); x, k = (neck[0][i] * w[..., None]).sum(1), unit((neck[1][i] * w[..., None]).sum(1)); h = ((P - x) * k).sum(1) + .0025; P = P - k * np.where((e[:, 0] < .035) & (h > 0), np.minimum(h, .03), 0)[:, None]
    return P, F, unit(P - c)
