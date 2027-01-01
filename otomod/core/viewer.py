"""Interactive 3D preview of a .glb model or an example mod. Reading runs in its own process: python -m core.viewer model|example path output.npz"""
import hashlib, os, sys
from .base import *
try: from numba import njit
except ImportError: njit = None
TEXTURE_SIZE = 1024


def cache_file(kind, path, folder):
    """one file per input and state of its files, so an edited model is read again"""
    files = [path] if os.path.isfile(path) else [os.path.join(d, f) for d, _, n in os.walk(path) for f in n]
    state = [(os.path.relpath(f, os.path.dirname(path)), os.path.getmtime(f), os.path.getsize(f)) for f in sorted(files)]
    return os.path.join(folder, hashlib.md5(repr((kind, os.path.abspath(path), TEXTURE_SIZE, state)).encode()).hexdigest() + '.npz')


def read_scene(kind, path, log=print):
    """vertices, triangles, texture coordinates, a texture number per triangle, and the textures"""
    from PIL import Image
    V, T, U, K, images, number = [], [], [], [], [], {}
    def add(P, F, UV, key, load):
        if key is not None and key not in number:
            im = load(); number[key] = len(images); images.append(np.asarray(im.convert('RGB').resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.LANCZOS)))
        z = sum(map(len, V)); u, f = np.unique(F, return_inverse=True); V.append(P[u]); U.append(UV[u]); T.append(f.reshape(-1, 3) + z); K.append(np.full(len(F), number.get(key, -1)))
    if kind == 'model':
        from .source import Source
        from .engine import find_blender
        S = Source(path, log, find_blender())
        for b in S.parts:
            i = b['image'] if b['image'] is not None and S.image[b['image']] is not None else None
            if len(b['F']): add(b['P'], b['F'], b['UV'], i, lambda: S.image[i])
        title = f'{len(S.parts)} parts, {len(S.name)} bones'
    else:
        from .example import Example
        from .texture import read_image
        C = Example(path, log)
        for b in C.base:
            for g in b['image']:
                f = g['tex'].get('Diffuse'); f = f if f and os.path.isfile(f) else None
                if len(g['F']): add(b['P'], g['F'], b['UV'], f, lambda: Image.fromarray(np.asarray(read_image(f))[..., :3].astype('u1')))
        title = ', '.join(b['name'] for b in C.base)
    if not V: raise ModError('Nothing to show was found in this file.')
    F = np.concatenate(T); return dict(P=np.concatenate(V).astype('f4'), F=F.astype('i4'), UV=np.concatenate(U).astype('f4'), K=np.concatenate(K).astype('i4'), images=np.stack(images) if images else np.zeros((0, 1, 1, 3), 'u1'), title=np.array(f'{title}, {len(F):,} triangles'))


def _draw(P, F, UV, K, L, images, W, H, out, depth):
    """fill the picture triangle by triangle, nearest surface wins"""
    n = images.shape[1]
    for t in range(len(F)):
        a, b, c = F[t]; x0, y0, x1, y1, x2, y2 = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]; d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-9: continue
        l, r = max(0, int(np.ceil(min(x0, x1, x2) - .5))), min(W - 1, int(np.floor(max(x0, x1, x2) - .5))); u, v = max(0, int(np.ceil(min(y0, y1, y2) - .5))), min(H - 1, int(np.floor(max(y0, y1, y2) - .5)))
        for y in range(u, v + 1):
            for x in range(l, r + 1):
                px, py = x + .5, y + .5; i = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / d; j = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / d; k = 1 - i - j
                if i < 0 or j < 0 or k < 0: continue
                z = i * P[a, 2] + j * P[b, 2] + k * P[c, 2]
                if z <= depth[y, x]: continue
                depth[y, x] = z; s = i * L[a] + j * L[b] + k * L[c]
                if K[t] < 0:
                    for q in range(3): out[y, x, q] = 190 * s
                else:
                    tu = i * UV[a, 0] + j * UV[b, 0] + k * UV[c, 0]; tv = i * UV[a, 1] + j * UV[b, 1] + k * UV[c, 1]; tx = min(n - 1, int((tu - np.floor(tu)) * n)); ty = min(n - 1, int((tv - np.floor(tv)) * n))
                    for q in range(3): out[y, x, q] = images[K[t], ty, tx, q] * s


if njit: _draw = njit(cache=True, fastmath=True)(_draw)


class Scene:
    def __init__(s, file):
        z = np.load(file); s.P, s.F, s.UV, s.K, s.images, s.title = z['P'], z['F'], z['UV'], z['K'], z['images'], str(z['title']); s.N = normal(s.P, s.F).astype('f4')
        lo, hi = s.P.min(0), s.P.max(0); s.center = ((lo + hi) / 2).astype('f4'); s.height = float(max(hi[1] - lo[1], (hi[0] - lo[0]) * .8, 1e-3))

    def render(s, W, H, turn=0., tilt=0., zoom=1., shift=(0., 0.), background=(255, 255, 255), smooth=True):
        """turn and tilt in degrees; shift in model heights"""
        from PIL import Image
        q = 2 if smooth else 1; w, h = W * q, H * q; a, b = np.radians(turn), np.radians(tilt); R = A([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ A([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]); k = min(h, w * 1.25) / (s.height * 1.10) * zoom
        p = ((s.P - s.center) @ R.T).astype('f4'); p = np.c_[w / 2 + (p[:, 0] + shift[0] * s.height) * k, h / 2 - (p[:, 1] + shift[1] * s.height) * k, p[:, 2]].astype('f4'); light = np.clip(.80 + .20 * np.abs((s.N @ R.T) @ unit(A([.35, .45, .82]))), 0, 1).astype('f4')
        out = np.empty((h, w, 3), 'f4'); out[:] = background; _draw(p, s.F, s.UV, s.K, light, s.images if len(s.images) else np.zeros((1, 1, 1, 3), 'u1'), w, h, out, np.full((h, w), -1e9, 'f4')); im = Image.fromarray(np.clip(out, 0, 255).astype('u1')); return im.resize((W, H), Image.BOX) if smooth else im


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    try:
        d = read_scene(sys.argv[1], sys.argv[2], lambda *a: None); t = f'{sys.argv[3]}.{os.getpid()}.tmp'
        with open(t, 'wb') as f: np.savez(f, **d)
        os.replace(t, sys.argv[3])
    except ModError as e: print(e); sys.exit(2)
    except Exception as e: print(f'This file could not be read ({type(e).__name__}: {e}).'); sys.exit(3)
