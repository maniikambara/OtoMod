"""Splits face, hair and head accessories when the model keeps them in one mesh (common in Honor of Kings and Arena of Valor)."""
import cv2
from .base import *


def split_parts(S, kind, bone_groups, log=print, dark=False):
    """splits S.parts in place; returns the new list of kinds"""
    from .texture import point_colors, looks_like_skin, find_dark_skin, DARK
    if 'face' in kind and 'hair' in kind: return kind
    DARK[0] = dark
    ar, _, jn = bone_groups(S); head_bones = A([a[0] == 'head' for a in ar]); ks = S.joint('head'); K = []   # K: islands attached to the head
    for n, (b, j) in enumerate(zip(S.parts, kind)):
        if j == 'skip' or b['image'] is None or not len(b['F']): continue
        cp = islands(b['P'], b['F']); h = b['B'][:, head_bones].sum(1); col = point_colors(S.image[b['image']], b['UV'][b['F']].mean(1)); X = b['P'][b['F']]; areas = np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
        ht = h[b['F']].mean(1); total = np.bincount(cp); found = np.bincount(cp, ht) / total
        for k in np.flatnonzero((found > .5) | (np.bincount(cp, ht > .8) > 60)):
            t = np.flatnonzero((cp == k) & ((ht > .5) if found[k] <= .9 else True)); x = b['P'][np.unique(b['F'][t])]
            if len(t): K.append(dict(n=n, t=t, x=x, lo=x.min(0), hi=x.max(0), skin_share=float((looks_like_skin(col[t], True) * areas[t]).sum() / max(areas[t].sum(), 1e-12)), col=np.median(col[t], 0), area=areas[t].sum(), h=found[k], origin_kind=kind[n]))
    if not K: return kind
    facial = [k for k in K if k['skin_share'] > .45 and k['lo'][0] < -.03 and k['hi'][0] > .03 and k['hi'][1] - k['lo'][1] > .08 and abs(k['x'][:, 0].mean()) < .02] if 'face' not in kind else [k for k in K if k['origin_kind'] == 'face']
    if not facial and not dark and find_dark_skin(S, kind, lambda *a: None, ('body',)): return split_parts(S, kind, bone_groups, log, True)   # the hands are dark, so the face is looked for again as dark skin
    if not facial: log("Warning: the model's face could not be separated automatically."); return kind
    f = max(facial, key=lambda k: k['area'])
    if 'face' not in kind:
        f['kind'] = 'face'; dp = f['x'][f['x'][:, 2] > np.quantile(f['x'][:, 2], .35)]; tr = cKDTree(dp); y0, y1 = f['x'][:, 1].min(), np.quantile(f['x'][:, 1], .98); L = f['hi'][0] - f['lo'][0]
        for k in K:   # eyes, brows, lashes, teeth: small and close to the front of the face
            if k is f or np.ptp(k['x'], axis=0).max() > .75 * L: continue
            d = tr.query(k['x'])[0]
            if np.quantile(d, .9) < .11 * L and k['x'][:, 2].mean() > np.median(f['x'][:, 2]) and k['x'][:, 1].min() > y0 and k['x'][:, 1].max() < y1 and np.quantile(np.abs(k['x'][:, 0]), .95) < .42 * L: k['kind'] = 'face'
    if 'hair' not in kind:
        lab = lambda c: cv2.cvtColor((A(c, 'f4').reshape(1, 1, 3) / 255).astype('f4'), cv2.COLOR_RGB2LAB)[0, 0]; remaining = [k for k in K if 'kind' not in k and k['origin_kind'] != 'face' and k['h'] > .5]; upper = [k for k in remaining if k['hi'][1] > f['x'][:, 1].mean()]
        if upper:   # hair color: the most widespread head color other than skin
            w = [sum(q['area'] for q in upper if np.linalg.norm(lab(q['col']) - lab(k['col'])) < 16) * (k['skin_share'] < .6 or .3) for k in upper]; r = lab(upper[int(np.argmax(w))]['col'])
            for k in remaining:
                if np.linalg.norm(lab(k['col']) - r) < 24: k['kind'] = 'hair'
    picked = {}
    for k in K:
        if 'kind' in k: picked.setdefault((k['n'], k['kind']), []).append(k['t'])
        elif k['h'] > .9 and k['origin_kind'] == 'body': picked.setdefault((k['n'], 'accessory'), []).append(k['t'])
    B, J = [], []; name = dict(face='face', hair='hair', accessory='head accessory')
    for n, (b, j) in enumerate(zip(S.parts, kind)):
        sample = np.zeros(len(b['F']), bool)
        for q in ('face', 'hair', 'accessory'):
            t = picked.get((n, q))
            if t: t = np.concatenate(t); sample[t] = True; B.append({**b, 'name': f'{b["name"]} ({name[q]})', 'F': b['F'][t]}); J.append(q); log(f'{b["name"]}: {len(t)} triangles split off as {name[q]}')
        if (~sample).any(): B.append({**b, 'F': b['F'][~sample]}); J.append(j)
    S.parts[:] = B; return J


def eye_pair(S, kind):
    """symmetric pair of discs on the face, for models without eye bones or clear names"""
    k = []
    for n, (b, j) in enumerate(zip(S.parts, kind)):
        if j != 'face' or not len(b['F']): continue
        cp = islands(b['P'], b['F'])
        for c in range(min(cp.max() + 1, 200)):
            f = b['F'][cp == c]; x = b['P'][np.unique(f)]; s = np.ptp(x, axis=0); m = (x.min(0) + x.max(0)) / 2
            if .010 < s[0] < .05 and .010 < s[1] < .05 and .55 < s[1] / s[0] < 1.8 and abs(m[0]) > .015: k.append((n, f, m, s))
    o = []
    for a in k:
        for b in k:
            if a[2][0] > 0 > b[2][0] and np.linalg.norm(a[2] * FX - b[2]) < .006 and np.abs(a[3] - b[3]).max() < .004: o.append((a[2][2] + .3 * min(a[3][:2]), a, b))
    if not o: return None
    _, a, b = max(o, key=lambda x: x[0]); return {1: (0, *a), -1: (0, *b)}
