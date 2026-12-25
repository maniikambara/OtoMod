"""Lossless speed-ups for a finished mod: triangle order for the vertex cache, and small files for single-color textures."""
import struct
import numpy as np
try: from numba import njit
except ImportError: njit = None

CACHE = 32


def _order(I, n):
    """greedy vertex-cache order (Forsyth); returns the new order of the triangles"""
    m = len(I); count = np.zeros(n + 1, np.int64)
    for t in range(m):
        for k in range(3): count[I[t, k] + 1] += 1
    start = np.cumsum(count); fill = start[:-1].copy(); tris = np.zeros(3 * m, np.int64)
    for t in range(m):
        for k in range(3): v = I[t, k]; tris[fill[v]] = t; fill[v] += 1
    left = count[1:].copy(); where = np.full(n, -1, np.int64); done = np.zeros(m, np.bool_); cs = np.zeros(CACHE + 1); vs = np.zeros(4096)
    for i in range(CACHE): cs[i] = .75 if i < 3 else (1 - (i - 3) / (CACHE - 3)) ** 1.5
    for i in range(1, 4096): vs[i] = 2 / np.sqrt(i)
    score = lambda v: (cs[where[v]] if where[v] >= 0 else 0.) + vs[min(left[v], 4095)]
    out = np.zeros(m, np.int64); cache = np.full(CACHE + 3, -1, np.int64); size = 0; best = 0; cursor = 0
    for o in range(m):
        if best < 0:
            while done[cursor]: cursor += 1
            best = cursor
        out[o] = best; done[best] = True; fresh = np.full(CACHE + 3, -1, np.int64); q = 0
        for k in range(3):
            v = I[best, k]; fresh[q] = v; q += 1; a, b = start[v], start[v] + left[v]
            for j in range(a, b):
                if tris[j] == best: tris[j] = tris[b - 1]; break
            left[v] -= 1
        for j in range(size):
            v = cache[j]
            if v != I[best, 0] and v != I[best, 1] and v != I[best, 2]: fresh[q] = v; q += 1
        for j in range(q): where[fresh[j]] = j if j < CACHE else -1
        cache = fresh; size = min(q, CACHE); best = -1; top = -1.
        for j in range(size):
            v = cache[j]
            for x in range(start[v], start[v] + left[v]):
                t = tris[x]; s = score(I[t, 0]) + score(I[t, 1]) + score(I[t, 2])
                if s > top: top = s; best = t
    return out


if njit: _order = njit(cache=True)(_order)


def shading_per_triangle(I, size=24):
    """vertices processed per triangle with a simple first-in-first-out cache; lower is faster"""
    seen = np.full(int(I.max()) + 1, -10 ** 9); c = 0
    for v in I.ravel():
        if c - seen[v] >= size: seen[v] = c; c += 1
    return c / max(len(I), 1)


def reorder(I, P, ranges=()):
    """reorder triangles inside each draw range; triangles lying exactly on each other keep their mutual order, because the first one drawn is the visible one"""
    I = np.asarray(I, 'u4').reshape(-1, 3)
    if njit is None or not len(I): return I
    cuts = sorted({0, len(I), *(x // 3 for a, n in ranges for x in (a, a + n) if 0 <= x // 3 <= len(I))}); out = I.copy(); _, place = np.unique(np.ascontiguousarray(P, 'f4').view('V12').ravel(), return_inverse=True); place = place.ravel()
    for a, b in zip(cuts, cuts[1:]):
        J = I[a:b]
        if len(J) < 16: continue
        _, local = np.unique(J, return_inverse=True); order = _order(local.reshape(-1, 3).astype('i8'), int(local.max()) + 1)
        _, g, c = np.unique(np.sort(place[J], 1), axis=0, return_inverse=True, return_counts=True); g = g.ravel(); slots = np.where(c[g[order]] > 1)[0]
        if len(slots): s = slots[np.lexsort((slots, g[order[slots]]))]; t = order[slots]; order[s] = t[np.lexsort((t, g[t]))]
        out[a:b] = J[order]
    return out


def shrink_flat(b, side=1088, tolerance=3):
    """a block-compressed texture of one color, rebuilt at a smaller size from its own most common block; None if it is not flat"""
    import io
    from PIL import Image
    h, w = struct.unpack_from('<II', b, 12)
    if b[84:88] != b'DX10' or struct.unpack_from('<I', b, 128)[0] not in (98, 99) or min(h, w) <= side: return None
    a = np.asarray(Image.open(io.BytesIO(b)).convert('RGBA')).reshape(-1, 4)
    if np.ptp(a, axis=0).max() > tolerance: return None
    top = np.frombuffer(b, 'V16', (w // 4) * (h // 4), 148); u, c = np.unique(top.view('u1').reshape(-1, 16), axis=0, return_counts=True); block = u[c.argmax()].tobytes(); mips = side.bit_length(); head = bytearray(b[:148]); struct.pack_into('<III', head, 12, side, side, (side // 4) ** 2 * 16); struct.pack_into('<I', head, 28, mips); r = bytes(head)
    for i in range(mips): s = max(side >> i, 1); r += block * (((s + 3) // 4) ** 2)
    return r
