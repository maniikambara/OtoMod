"""Textures: BC7 encoder, upscaling, skin color, LightMap, iris and face."""
import functools, io, os, struct
import cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt
from .base import *
from .files import open_image

G = lambda a, s: cv2.GaussianBlur(np.ascontiguousarray(a).astype('f4'), (0, 0), s)
SM = lambda a, b, x: sm(a, b, x).astype('f4')
luminance = lambda a: a[..., :3].mean(-1)
Z = 2048


@functools.lru_cache(12)
def read_image(path): return np.array(open_image(path).convert('RGBA'))


def sample(a, uv):
    uv = uv % 1; return a[np.minimum((uv[:, 1] * a.shape[0]).astype(int), a.shape[0] - 1), np.minimum((uv[:, 0] * a.shape[1]).astype(int), a.shape[1] - 1)]


def point_colors(img, uv): return sample(read_image(img) if isinstance(img, str) else np.asarray(img), uv)[:, :3].astype(int)


DARK = [False]   # set by find_dark_skin() when the model has dark skin; brown leather would pass the same test, so it stays off for everyone else


def looks_like_skin(c, model=False):
    """model: the color comes from the source model, which may have dark skin"""
    c = c.astype(int); r, g, b = c[..., 0], c[..., 1], c[..., 2]; light = (r > 140) & (r - g > 8) & (g - b > -4) & (r - b > 18) & (r - b < 105) & (g > .62 * r)
    return light | (r > 60) & (r <= 175) & (g > .52 * r) & (g < .82 * r) & (b > .34 * r) & (b < .95 * g) if model and DARK[0] else light


def find_dark_skin(S, kind, log=print, places=('body', 'face')):
    """does the model have dark skin? The fingers and the face decide, because they are bare on nearly every model"""
    DARK[0] = False; c = []; bare = A([a == 'hand' or a[:-1] in ('thumb', 'index', 'middle', 'ring', 'pinky') for a, _ in S.meaning])
    for b, j in zip(S.parts, kind):
        if b['image'] is None or not len(b['F']) or j not in ('body', 'face'): continue
        q = sample(np.asarray(S.image[b['image']]), b['UV'][b['F']].mean(1)).astype(int)[:, :3]; c.append((j, q if j == 'face' else q[b['B'][b['F']][:, :, bare].sum(2).mean(1) > .5]))
    found = []
    for j in places:
        q = [x for k, x in c if k == j and len(x)]
        if q and len(q := np.concatenate(q)) > 60: DARK[0] = False; light = looks_like_skin(q).mean(); DARK[0] = True; found.append(looks_like_skin(q, True).mean() > .5 and light < .15)
    DARK[0] = len(found) == len(places) and all(found)   # dark gloves alone are not skin
    if DARK[0]: log('The model has dark skin')
    return DARK[0]


# ---------- DDS files
def _bc7(a):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; WT = torch.tensor([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], device=dev).float() / 64
    H, W = a.shape[:2]; a = np.pad(a, ((0, -H % 4), (0, -W % 4), (0, 0)), 'edge'); h, w = a.shape[0] // 4, a.shape[1] // 4; out = []; X = torch.tensor(a.reshape(h, 4, w, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4).copy())
    for x in X.split(32768):
        x = x.to(dev).float(); mu = x.mean(1, keepdim=True); c = x - mu; v = torch.ones_like(mu); C = c.transpose(1, 2) @ c
        for _ in range(8): v = v @ C; v = v / v.norm(dim=2, keepdim=True).clamp_min(1e-6)
        t = (c * v).sum(2); e = torch.stack([mu[:, 0] + v[:, 0] * t.amin(1, keepdim=True), mu[:, 0] + v[:, 0] * t.amax(1, keepdim=True)], 1); best = None
        for _ in range(3):
            p = (e[:, :, 3:] >= 128).float(); q = ((e - p) / 2).round().clamp(0, 127); r = q * 2 + p; palette = (r[:, :1] * (1 - WT)[None, :, None] + r[:, 1:] * WT[None, :, None]).round(); d = ((x[:, :, None] - palette[:, None]) ** 2).sum(3); er, i = d.min(2); er = er.sum(1)
            if best is None: best = [er, q, p, i]
            else: m = er < best[0]; best = [torch.where(m.view(-1, *[1] * (n.dim() - 1)), n, o) for n, o in zip((er, q, p, i), best)]
            k = WT[i]; a11 = ((1 - k) ** 2).sum(1); a12 = ((1 - k) * k).sum(1); a22 = (k * k).sum(1); det = a11 * a22 - a12 ** 2; b1 = ((1 - k)[..., None] * x).sum(1); b2 = (k[..., None] * x).sum(1); g = det.abs() > 1e-3; dd = torch.where(g, det, torch.ones_like(det))[:, None]
            n = torch.stack([(a22[:, None] * b1 - a12[:, None] * b2) / dd, (a11[:, None] * b2 - a12[:, None] * b1) / dd], 1).clamp(0, 255); e = torch.where(g[:, None, None], n, e)
        _, q, p, i = best; q, p, i = q.long(), p.long()[:, :, 0], i.long(); s = i[:, 0] >= 8; q = torch.where(s[:, None, None], q.flip(1), q); p = torch.where(s[:, None], p.flip(1), p); i = torch.where(s[:, None], 15 - i, i)
        lo = torch.full((len(x),), 64, dtype=torch.int64, device=dev); pos = 7
        for ch in range(4):
            for en in range(2): lo |= q[:, en, ch] << pos; pos += 7
        lo |= p[:, 0] << 63; hi = p[:, 1].clone(); pos = 1
        for k in range(16): hi |= i[:, k] << pos; pos += 3 if k == 0 else 4
        out.append(torch.stack([lo, hi], 1).cpu().numpy().astype('<i8').tobytes())
    return b''.join(out)


def _dds_header(h, w, mip, srgb):
    return b'DDS ' + struct.pack('<7I', 124, 0xA1007, h, w, ((w + 3) // 4) * ((h + 3) // 4) * 16, 1, mip) + bytes(44) + struct.pack('<2I4s5I', 32, 4, b'DX10', 0, 0, 0, 0, 0) + struct.pack('<5I', 0x401008, 0, 0, 0, 0) + struct.pack('<5I', 99 if srgb else 98, 3, 0, 1, 0)


def half_light(m):
    """half-size picture; colors are averaged as light, the way the graphics card reads them, so fine bright detail does not darken with distance"""
    h, w = max(1, m.shape[0] // 2), max(1, m.shape[1] // 2); q = m / 255; q[..., :3] = np.where(q[..., :3] <= .04045, q[..., :3] / 12.92, ((q[..., :3] + .055) / 1.055) ** 2.4); q = cv2.resize(q, (w, h), interpolation=cv2.INTER_AREA).reshape(h, w, 4)
    q[..., :3] = np.where(q[..., :3] <= .0031308, q[..., :3] * 12.92, 1.055 * np.maximum(q[..., :3], 1e-9) ** (1 / 2.4) - .055); return (q * 255).astype('f4')


def half_material(m):
    """half-size LightMap; its alpha is the number of a material, and the average of two numbers is a third material. The most common one of four texels wins"""
    h, w = m.shape[0] // 2, m.shape[1] // 2
    if min(h, w) < 1: h, w = max(1, h), max(1, w); return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).reshape(h, w, 4)
    q = m[:h * 2, :w * 2].reshape(h, 2, w, 2, 4).transpose(0, 2, 1, 3, 4).reshape(h, w, 4, 4); r = REGION(q[..., 3]); win = np.take_along_axis(r, (r[..., None] == r[..., None, :]).sum(-1).argmax(-1)[..., None], -1); s = (r == win)[..., None]; return ((q * s).sum(2) / s.sum(2)).astype('f4')


def save_dds(path, rgb, alpha, srgb=True):
    """save BC7 with a full mip chain; every file is read back and compared. Shortest side at least 1088, longest 2048."""
    a = np.dstack([rgb, np.broadcast_to(np.asarray(alpha, 'f4'), rgb.shape[:2])]); f = lambda n: 2048 if n > 1088 else 1088; H, W = f(a.shape[0]), f(a.shape[1])
    if (H, W) != a.shape[:2]: a = np.dstack([cv2.resize(a[..., :3].astype('f4'), (W, H), interpolation=cv2.INTER_AREA if H < a.shape[0] else cv2.INTER_CUBIC), cv2.resize(a[..., 3].astype('f4'), (W, H), interpolation=cv2.INTER_NEAREST if not srgb else cv2.INTER_LINEAR)])
    m = np.clip(a, 0, 255).astype('f4'); lv = []
    while True:
        lv.append(m.round().astype('u1'))
        if max(m.shape[:2]) == 1: break
        m = half_light(m) if srgb else half_material(m)
    open(path, 'wb').write(_dds_header(H, W, len(lv), srgb) + b''.join(_bc7(l) for l in lv)); b = np.array(Image.open(path).convert('RGBA')).astype(int); e = np.abs(b - lv[0]).mean((0, 1)).max()
    if e > 6: raise ModError(f'File {os.path.basename(path)} was damaged while encoding (error {e:.1f}).')
    return lv[0]


def flat_color(c, z=1088): return np.broadcast_to(A(c, 'f4'), (z, z, 3)).copy()


# ---------- upscaling
def enlarge(a, log=print):
    """images under 1600 pixels are upscaled 4x with RealESRGAN when its weights exist, then resized to 2048"""
    if max(a.shape[:2]) >= 1600: return cv2.resize(a, (Z, Z), interpolation=cv2.INTER_AREA) if a.shape[:2] != (Z, Z) else a
    try:
        from . import upscaler; b = upscaler.upscale(a); log('Small texture upscaled with RealESRGAN')
    except Exception as e: log(f'RealESRGAN not used ({type(e).__name__}); using plain resizing'); b = a
    return cv2.resize(b, (Z, Z), interpolation=cv2.INTER_AREA if max(b.shape[:2]) > Z else cv2.INTER_CUBIC)


# ---------- rasterising into UV space
def _draw(T, V, buf, msk, most):
    """the loop of raster(), compiled when numba is installed"""
    size = len(buf); n = V.shape[2]
    for q in range(len(T)):
        t, v = T[q], V[q]; x0, x1 = np.floor(min(t[0, 0], t[1, 0], t[2, 0])), np.ceil(max(t[0, 0], t[1, 0], t[2, 0])); y0, y1 = np.floor(min(t[0, 1], t[1, 1], t[2, 1])), np.ceil(max(t[0, 1], t[1, 1], t[2, 1]))
        if x1 - x0 > size * 4 or y1 - y0 > size * 4: continue
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-9: continue
        for y in range(int(max(y0, 0)), int(min(y1, size - 1)) + 1):
            for x in range(int(max(x0, 0)), int(min(x1, size - 1)) + 1):
                a = ((t[1, 1] - t[2, 1]) * (x - t[2, 0]) + (t[2, 0] - t[1, 0]) * (y - t[2, 1])) / d; b = ((t[2, 1] - t[0, 1]) * (x - t[2, 0]) + (t[0, 0] - t[2, 0]) * (y - t[2, 1])) / d; c = 1 - a - b
                if not (a > -.02 and b > -.02 and c > -.02): continue
                for k in range(n):
                    z = a * v[0, k] + b * v[1, k] + c * v[2, k]; buf[y, x, k] = max(buf[y, x, k], z) if most and msk[y, x] else z
                msk[y, x] = True


try: from numba import njit; _draw = njit(cache=True)(_draw)
except ImportError: _draw = None


def raster(UV, F, size, attr, mode='over', buf=None, msk=None):
    """draw vertex attributes into UV space; mode 'max' keeps the largest value where texels are shared"""
    n = attr.shape[1]; buf = np.zeros((size, size, n), 'f4') if buf is None else buf; msk = np.zeros((size, size), bool) if msk is None else msk; u = UV[F]; u = u - np.floor(u.mean(1, keepdims=True)); T = (u * size - .5).astype('f4'); V = attr[F].astype('f4')
    lo, hi = np.floor(u.min(1) + 1e-4).astype(int), np.ceil(u.max(1) - 1e-4).astype(int) - 1; over = np.where(((lo < 0) | (hi > 0)).any(1) & (np.ptp(u, axis=1).max(1) < 4))[0]; more = [(k, x, y) for k in over for x in range(lo[k, 0], hi[k, 0] + 1) for y in range(lo[k, 1], hi[k, 1] + 1) if x or y]   # a triangle across the edge of a repeating picture continues on the other side
    if more: k, x, y = A(more).T; T = np.concatenate([T, T[k] - (np.c_[x, y][:, None] * size).astype('f4')]); V = np.concatenate([V, V[k]])
    if _draw is not None and len(T): _draw(T, V, buf, msk, mode == 'max'); return buf, msk
    for t, v in zip(T, V):
        x0, y0 = np.floor(t.min(0)).astype(int); x1, y1 = np.ceil(t.max(0)).astype(int)
        if x1 - x0 > size * 4 or y1 - y0 > size * 4: continue
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0: continue
        d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
        if abs(d) < 1e-9: continue
        X = np.arange(x0, x1 + 1, dtype='f4')[None]; Y = np.arange(y0, y1 + 1, dtype='f4')[:, None]
        a = ((t[1, 1] - t[2, 1]) * (X - t[2, 0]) + (t[2, 0] - t[1, 0]) * (Y - t[2, 1])) / d; b = ((t[2, 1] - t[0, 1]) * (X - t[2, 0]) + (t[0, 0] - t[2, 0]) * (Y - t[2, 1])) / d; c = 1 - a - b; m = (a > -.02) & (b > -.02) & (c > -.02)
        if not m.any(): continue
        s = buf[y0:y1 + 1, x0:x1 + 1]; k = msk[y0:y1 + 1, x0:x1 + 1]; q = a[m][:, None] * v[0] + b[m][:, None] * v[1] + c[m][:, None] * v[2]
        s[m] = np.where(k[m][:, None], np.maximum(s[m], q), q) if mode == 'max' else q; k[m] = True
    return buf, msk


def fill_outside(img, m):
    i = distance_transform_edt(~m, return_distances=False, return_indices=True); return img[i[0], i[1]]


# ---------- material values from the example mod
REGION = lambda a: np.digitize(a, [40, 102, 153, 217])   # LightMap alpha: five regions, each with its own shading ramp and outline color


def original_skin_material(G, T):
    """LightMap value of bare skin in the original character files, or None when they do not show it clearly. It chooses the shadow color, so skin with the value of cloth turns violet in the shade next to the game's own face."""
    face = _face_skin(read_image(G.face['files'][0])) if G.face else None
    if face is None: return None
    b = T.b; k = T.H / 1.318; lo, top = T.T['neck'][1] - .05 * k, T.T['neck'][1] + .07 * k; found = {True: [], False: []}
    limbs = [v for a, v in T.v.items() if a[0] in ('hand', 'forearm', 'upper_arm', 'thigh', 'calf') and isinstance(v, (int, np.integer))]
    for g in b['image']:
        if not len(g['F']) or not {'Diffuse', 'LightMap'} <= set(g['tex']): continue
        uv = b['UV'][g['F']].mean(1); P = b['P'][g['F']]; c = P.mean(1); D = b['D'][g['F']].mean(1); area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        d = sample(read_image(g['tex']['Diffuse']), uv).astype(float)[:, :3]; l = sample(read_image(g['tex']['LightMap']), uv).astype(float); hue = np.abs(d / np.maximum(d.max(1, keepdims=True), 1) - face / face.max()).max(1)
        skin = (hue < .14) & (d[:, 0] > .75 * face[0]) & (1 - d.min(1) / np.maximum(d.max(1), 1) > .7 * (1 - face.min() / face.max())) & (l[:, 0] < 40)   # pale cloth is grayer than skin
        neck = skin & (np.hypot(c[:, 0], c[:, 2] - T.T['neck'][2]) < .075 * k) & (c[:, 1] > lo) & (c[:, 1] < top)
        for w, m in ((True, neck), (False, skin & (hue < .05) & (D[:, limbs].sum(1) > .5))): found[w] += [(area[m] * np.exp(-(hue[m] / .05) ** 2), l[m, 3])]
    for w in (True, False):   # the neck is bare in nearly every outfit; arms and legs are the second choice
        if not found[w]: continue
        area, alpha = (np.concatenate(x) for x in zip(*found[w]))
        if len(area) < 12: continue
        share = np.bincount(REGION(alpha), area, 5); r = int(share.argmax())
        if share[r] > .7 * share.sum(): return [0., 128., 0., float(np.median(alpha[REGION(alpha) == r]))]
    return None


def _separate_regions(R, assembly, o, log):
    """hair and cloth that share the skin's region would get its pink outline; they take a dark region of the original character instead"""
    for k, slot in (('hair', assembly.hair_slot), ('cloth', assembly.body_slot), ('metal', assembly.body_slot)):
        same = REGION(o[k]['lm'][3]) == REGION(o['skin']['lm'][3]); pick = None
        for b in getattr(R, 'meshes', [])[1:]:
            g = next((g for g in b['image'] if g['first'] == slot['first'] and len(g['F']) and {'Diffuse', 'LightMap'} <= set(g['tex'])), None)
            if g is None: continue
            uv = b['UV'][g['F']].mean(1); P = b['P'][g['F']]; ar = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1); d = sample(read_image(g['tex']['Diffuse']), uv).astype(int); l = sample(read_image(g['tex']['LightMap']), uv).astype(int)[:, 3]; r = REGION(l); sk = looks_like_skin(d) & (d[:, 0] > 185); mine = r == REGION(o[k]['lm'][3])
            same = mine.sum() < 12 and same or mine.sum() >= 12 and sk[mine].mean() > .8; c = [(luminance(np.median(d[r == q][:, :3], 0).astype(float)), float(np.median(l[r == q]))) for q in range(5) if ar[r == q].sum() > .10 * ar.sum() and sk[r == q].mean() < .3]; pick = min(c)[1] if c else None; break
        if not same: continue
        old = o[k]['lm'][3]; o[k]['lm'][3] = pick if pick is not None else 0. if REGION(o['skin']['lm'][3]) != 0 else 127.; log(f'{k.capitalize()} shared the skin region (pink outline): LightMap alpha {old:.0f} -> {o[k]["lm"][3]:.0f}')


def material_table(R, assembly, log=print):
    """LightMap values, vertex color and Diffuse alpha per material, read from the character's own example mod"""
    b = R.b; o = {}; fallback = dict(hair=[0, 128, 0, 0], skin=[0, 128, 0, 255], cloth=[0, 128, 0, 0], metal=[255, 128, 76, 127])
    vk = R.v['head', '']
    for nm, g in (('hair', assembly.hair_slot), ('body', assembly.body_slot)):
        F = g['F']; F = F[F.max(1) < b.get('own', len(b['P']))]; t = g['tex']; uv = b['UV'][F].mean(1); d = sample(read_image(t['Diffuse']), uv).astype(int) if 'Diffuse' in t else None; l = sample(read_image(t['LightMap']), uv).astype(int) if 'LightMap' in t else None; C = b['C'][F].reshape(len(F), 3, 4).mean(1); P = b['P'][F]; ar = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1); D = b['D'][F].mean(1)
        def mode_value(m):
            if l is None or m.sum() < 12: return None
            lit = m & (l[:, 1] >= 90); m = lit if lit.sum() >= 12 else m   # the game's own maps have painted shadows, which are not the material's value
            k = (l[m] // 16); u, i = np.unique(k, axis=0, return_inverse=True); w = np.bincount(i.ravel(), ar[m]); return np.median(l[m][i.ravel() == w.argmax()], 0).round().tolist()
        kl = looks_like_skin(d) & (d[:, 0] > 185) if d is not None else np.zeros(len(F), bool); lg = l[:, 0] >= 225 if l is not None else np.zeros(len(F), bool); alpha = float(np.median(d[:, 3])) if d is not None else 0.
        if nm == 'hair': material_class = {'hair': (D[:, vk] > .5) & ~lg}
        else: material_class = {'skin': kl & ~lg & (P[:, :, 1].mean(1) < R.T['neck'][1]), 'metal': lg, 'cloth': ~kl & ~lg}
        for k, m in material_class.items():
            v = mode_value(m) or fallback[k]; w = np.median(C[m], 0).round().tolist() if m.sum() > 12 else [255, 128, 128, 102]; o[k] = dict(lm=v, c=w, alpha=alpha)
    real = getattr(R, 'skin_material', None)
    if real is not None:
        if REGION(real[3]) != REGION(o['skin']['lm'][3]): log(f"The example mod's skin uses LightMap {[int(x) for x in o['skin']['lm']]}; the original's {[int(x) for x in real]} is used, so the neck and body match the face in the shade")
        o['skin']['lm'] = list(real)
    o['skin']['lm'][1] = 128; o['hair']['lm'][1] = min(o['hair']['lm'][1], 140);   # 255 would keep the hair lit even in shadow
    o['hair']['lm'][2] = min(o['hair']['lm'][2], 40)
    if o['cloth']['lm'][1] < 90: o['cloth']['lm'][1] = 128
    _separate_regions(R, assembly, o, log)
    log('Example materials (LightMap): ' + ', '.join(f'{k} {[int(x) for x in v["lm"]]}' for k, v in o.items())); return o


def _face_skin(a):
    h, w = a.shape[:2]; q = a[int(.30 * h):int(.50 * h), int(.30 * w):int(.70 * w), :3].reshape(-1, 3); m = looks_like_skin(q) & (q[:, 0] > 200)
    if m.sum() > 200: return np.median(q[m], 0).astype(float)
    q = q.astype(float); u, i = np.unique((q // 8).astype(int), axis=0, return_inverse=True); i = i.ravel(); c = np.median(q[i == np.bincount(i).argmax()], 0); near = np.abs(q - c).max(1) < 14   # dark or grayish skin: the color that covers most of the cheeks
    return np.median(q[near], 0) if near.mean() > .35 and c.mean() > 70 else None


def original_skin(C):
    """some example mods repaint only the face with a tan; the untouched arm skin in the outfit texture and the swatches beside the face then agree on the character's real color"""
    if not C.face: return None
    a = read_image(C.face['files'][0])[..., :3]; face = _face_skin(a); h, w = a.shape[:2]; q = a[:int(.13 * h), :int(.14 * w)].reshape(-1, 3); q = q[looks_like_skin(q) & (q[:, 0] > 200)]
    if face is None or len(q) < 500: return None
    swatch = _most_common(q); best = None
    for f in dict.fromkeys(g['tex']['Diffuse'] for b in C.base for g in b['image'] if 'Diffuse' in g['tex']):
        x = read_image(f)[::4, ::4, :3].reshape(-1, 3); x = x[looks_like_skin(x) & (x[:, 0] > 200)]
        if len(x) > 800:
            c = _most_common(x); n = (np.abs(x - c).max(1) < 8).sum()
            if np.abs(c - swatch).max() < 16 and n > 500 and (best is None or n > best[0]): best = (n, c)
    return best[1] if best and best[1].sum() - face.sum() > 75 else None


def example_skin_color(C, base_face=None):
    """the character's face skin color in the example face texture"""
    c = None if base_face else original_skin(C)
    if c is not None: return c
    f = base_face if base_face and os.path.isfile(base_face) else C.face['files'][0] if C.face else None; c = _face_skin(read_image(f)) if f else None
    return A([250., 226, 210]) if c is None else c


def source_skin_color(S, kind):
    """the model's skin color: the most common skin tone on arms and legs"""
    limb_bones = A([a.replace('helper_', '') in ('hand', 'upper_arm', 'forearm', 'thigh', 'calf') or a[:-1] in ('thumb', 'index', 'middle', 'ring', 'pinky') for a, _ in S.meaning]); c, limbs = [], []
    for b, j in zip(S.parts, kind):
        if j != 'body' or b['image'] is None or not len(b['F']): continue
        q = sample(np.asarray(S.image[b['image']]), b['UV'][b['F']].mean(1)).astype(int); c.append(q[looks_like_skin(q, True) & (q[:, 0] > (70 if DARK[0] else 170))]); q = q[b['B'][b['F']][:, :, limb_bones].sum(2).mean(1) > .5]; limbs.append(q)
    c = np.concatenate(c) if c else np.zeros((0, 3), int)
    c = _most_common(c) if len(c) >= 40 else np.zeros((0, 3))
    # reddish skin half fails the standard test: use the warm color if it covers clearly more of the arms and legs
    q = np.concatenate(limbs) if limbs else np.zeros((0, 3), int); warm = (q[:, 0] > 130) & (q[:, 0] - q[:, 1] > 25) & (q[:, 1] > .48 * q[:, 0]) & (q[:, 1] - q[:, 2] > -8) & (q[:, 0] - q[:, 2] < 125)
    if len(q) > 400 and warm.mean() > .35:
        w = _most_common(q[warm]); near = lambda x: (np.abs(q - x).max(1) < 16).mean()
        if len(c) != 3 or near(w) > 2 * near(c): return w
    return c if len(c) == 3 else None


def _most_common(c):
    u, i = np.unique(c // 10, axis=0, return_inverse=True); return np.median(c[i.ravel() == np.bincount(i.ravel()).argmax()], 0).astype(float)


def _reddish(ks): return ks[1] < .72 * ks[0] and ks[1] - ks[2] < 12


def skin_mask(a, ks, tol=1.):
    """skin texels: close to the model's skin in hue, may be darker or redder"""
    lab = cv2.cvtColor((a / 255).astype('f4'), cv2.COLOR_RGB2LAB); q = cv2.cvtColor((A(ks, 'f4') / 255).reshape(1, 1, 3).astype('f4'), cv2.COLOR_RGB2LAB)[0, 0]; dl = lab[..., 0] - q[0]; dc = np.hypot(lab[..., 1] - q[1], lab[..., 2] - q[2]); d = dc[(dc < 24) & (np.abs(dl) < 26)]; ds = float(np.clip(np.quantile(d, .8) * 1.15, 11, 17)) if len(d) and _reddish(ks) else 11; m = (dc < ds * tol) & (dl > -26 * tol) & (dl < 12 * tol)
    m &= lab[..., 1] * q[1] + lab[..., 2] * q[2] > .5 * (q[1] ** 2 + q[2] ** 2)   # pale skin is close to white: a texel must have at least half of the skin's own color
    m = cv2.morphologyEx(m.astype('u1'), cv2.MORPH_OPEN, np.ones((3, 3), 'u1')); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), 'u1')); n, l, st, _ = cv2.connectedComponentsWithStats(m); large = np.zeros(n, bool); large[1:] = st[1:, 4] > 500; m = large[l]
    # the brownish edge between skin and cloth is skin shadow, so it counts as skin
    r, g, b = a[..., 0], a[..., 1], a[..., 2]; edge = (r > g + 12) & (g > b + 2) & (lab[..., 0] > 30) & (dc < 40) & (r - b < 135)
    for _ in range(3): m = m | (cv2.dilate(m.astype('u1'), np.ones((5, 5), 'u1')) > 0) & edge
    # small warm spots fully inside skin are nails and creases
    n, l, st, _ = cv2.connectedComponentsWithStats((~m).astype('u1')); warm = (r > g + 6) & (r > b) & (lab[..., 0] > 30) & (dc < 40)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if 12 < area < .0008 * m.size and x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]:
            q = l[y:y + h, x:x + w] == i
            if warm[y:y + h, x:x + w][q].mean() > .8: m[y:y + h, x:x + w] |= q
    return m


def compress_highlights(c, a, k):
    """compress luminance above a to keep bloom low"""
    L = luminance(c)[..., None]; q = np.where(L > a, a + (L - a) * k, L); return c * q / np.maximum(L, 1)


def folds(c, sg, k, lo):
    l = G(luminance(c), 1.2); b = G(l, sg); return np.clip(1 + k * (l - b) / np.maximum(b, 20), lo, 1)


def creases(nm):
    """crease lines from the model's normal map: -1 crease, +1 fold ridge"""
    n = nm.astype('f4'); x, y = (n[..., 0] - 128) / 127, (n[..., 1] - 128) / 127; f = lambda s: (cv2.Sobel(G(x, s), cv2.CV_32F, 1, 0) / 8 * s, cv2.Sobel(G(y, s), cv2.CV_32F, 0, 1) / 8 * s); a, b = f(1.2); sg = np.sign((a * b).mean()) or 1; o = 0
    for s, k, w in ((1.2, 9, .10), (5., 7, .13)): a, b = f(s); o = o + np.tanh((a + sg * b) * k) * w
    return -o   # positive Sobel = concave in a GL-style normal map


def bake(O, choose, score, size=1024, blur=2.0):
    buf = msk = None
    for o in O:
        if choose(o): buf, msk = raster(o['UV'], o['F'][:o.get('front')], size, np.asarray(score(o), 'f4').reshape(-1, 1), 'max', buf, msk)
    if buf is None: return None, None
    if not msk.any(): return np.ones((Z, Z), 'f4'), np.zeros((Z, Z), bool)   # a part with a single color has no place in the picture
    a = fill_outside(buf[..., 0], msk); return cv2.resize(G(a, blur) if blur else a, (Z, Z), interpolation=cv2.INTER_LINEAR), cv2.resize(msk.astype('u1'), (Z, Z), interpolation=cv2.INTER_NEAREST) > 0


def dark_skin(a, ks, O, tex, R, k, tol, kl):
    """skin on neck, upper chest and hands painted darker: recognised by its place on the body and its hue"""
    vg = [R.v['neck', ''], *(R.v['hand', x] for x in 'LR'), *(q for d in R.fingers.values() for t in d.values() for q in t)]; buf = msk = None
    for o in O:
        if o['tex'] != tex or not len(o['F']): continue
        c = o['P'][o['F']].mean(1); w = o['D'][o['F']][:, :, vg].sum(2).mean(1) > .5; dd = (c[:, 1] > R.T['shoulder'][1] - .10 * k) & (c[:, 1] < R.T['head'][1]) & (np.abs(c[:, 0]) < .075 * k) & (c[:, 2] > 0)
        if (w | dd).any(): buf, msk = raster(o['UV'], o['F'][w | dd], 1024, np.ones((len(o['P']), 1)), 'over', buf, msk)
    if msk is None: return np.zeros(a.shape[:2], bool)
    lab = cv2.cvtColor((np.clip(a, 0, 255) / 255).astype('f4'), cv2.COLOR_RGB2LAB); q = cv2.cvtColor((A(ks, 'f4') / 255).reshape(1, 1, 3).astype('f4'), cv2.COLOR_RGB2LAB)[0, 0]; C = np.hypot(lab[..., 1], lab[..., 2]); d = np.abs((np.arctan2(lab[..., 2], lab[..., 1]) - np.arctan2(q[2], q[1]) + np.pi) % (2 * np.pi) - np.pi)
    lt = cv2.resize(msk.astype('u1'), a.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    if kl[lt].mean() > .15: return np.zeros(a.shape[:2], bool)   # the skin was already recognised the usual way
    Cq = np.hypot(q[1], q[2]); m = lt & (d < np.radians(30 * tol)) & (C > .35 * Cq) & (C < 1.5 * Cq) & (lab[..., 0] > 30) & (lab[..., 0] < 94)
    m = cv2.morphologyEx(m.astype('u1'), cv2.MORPH_OPEN, np.ones((5, 5), 'u1')); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), 'u1')) * lt.astype('u1'); n, l, st, _ = cv2.connectedComponentsWithStats(m); b = np.zeros(n, bool); b[1:] = st[1:, 4] > 1500; return b[l]


def _hair_only(S, i):
    """texels used only by hair or tail geometry; brown strands can be as warm as skin"""
    kj = A([a in ('hair', 'tail') for a, _ in S.meaning]); buf = msk = None
    for value in (1., 0.):
        for b in S.parts:
            if b['image'] != i or not len(b['F']): continue
            F = b['F'][(b['B'][b['F']][:, :, kj].sum(2).max(1) > .3 if not b['name'].endswith('(tail)') else np.ones(len(b['F']), bool)) == bool(value)]
            if len(F): buf, msk = raster(b['UV'], F, 1024, np.full((len(b['P']), 1), value), 'over', buf, msk)
    return np.zeros((Z, Z), bool) if msk is None else cv2.resize(((buf[..., 0] > .5) & msk).astype('u1'), (Z, Z), interpolation=cv2.INTER_NEAREST) > 0


def _cloth_only(S, i):
    """texels used only by geometry on cloth bones; with a reddish skin color, pink ribbons would otherwise pass as skin"""
    free = lambda k: k >= 0 and S.meaning[k][0] in ('cloth', 'others')
    def is_cloth(k):
        """named cloth, or part of a chain of loose bones that hangs from the body"""
        chain = [k] if free(k) else []
        while chain and free(S.parent_of[chain[-1]]): chain.append(S.parent_of[chain[-1]])
        if not chain or S.parent_of[chain[-1]] < 0: return False
        return len(chain) > 1 or any(q >= 0 and S.parent_of[q] == k and free(q) for q in range(len(S.name))) or any(S.meaning[q][0] == 'cloth' for q in chain)
    kj = A([is_cloth(k) for k in range(len(S.meaning))]); buf = msk = None
    for value in (1., 0.):
        for b in S.parts:
            if b['image'] != i or not len(b['F']): continue
            w = b['B'][b['F']][:, :, kj].sum(2).mean(1) > .6; F = b['F'][w == bool(value)]
            if len(F): buf, msk = raster(b['UV'], F, 1024, np.full((len(b['P']), 1), value), 'over', buf, msk)
    return np.zeros((Z, Z), bool) if msk is None else cv2.resize(((buf[..., 0] > .5) & msk).astype('u1'), (Z, Z), interpolation=cv2.INTER_NEAREST) > 0


def _skin_share(S, O, ks):
    """share of the surface that has the model's skin color, for every image of the outfit"""
    o = {}; q = cv2.cvtColor((A(ks, 'f4') / 255).reshape(1, 1, 3).astype('f4'), cv2.COLOR_RGB2LAB)[0, 0]
    for t in {x['tex'] for x in O if x['tex'][0] == 'O' and x['tex'][1:].isdigit()}:
        c, a = [], []
        for x in (x for x in O if x['tex'] == t): F = x['F'][:x.get('front')]; P = x['P'][F]; c.append(point_colors(np.asarray(S.image[int(t[1:])]), x['UV'][F].mean(1))); a.append(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1))
        lab = cv2.cvtColor((np.concatenate(c)[None] / 255).astype('f4'), cv2.COLOR_RGB2LAB)[0]; a = np.concatenate(a); m = (np.hypot(lab[:, 1] - q[1], lab[:, 2] - q[2]) < 11) & (np.abs(lab[:, 0] - q[0] + 7) < 19) & (lab[:, 1] * q[1] + lab[:, 2] * q[2] > .5 * (q[1] ** 2 + q[2] ** 2)); o[t] = (float(a[m].sum() / max(a.sum(), 1e-9)), float(a[m].sum()))
    return o


def _outside_sheet(u):
    """triangles over several repeats of the picture, which raster() does not draw completely"""
    return bool((np.ptp(u, axis=1).max(1) >= 4).any())


def part_textures(S, O, tex, materials, tint, settings, log):
    """one model image -> Genshin-style Diffuse and LightMap"""
    i = int(tex[1:]); rb = tex[0] == 'H'; a = enlarge(np.asarray(S.image[i]), log).astype('f4'); nm = next((b['normal_map'] for b in S.parts if b['image'] == i and b['normal_map'] is not None), None); ao, M = bake(O, lambda o: o['tex'] == tex, lambda o: o['ao'] * (.6 + .4 * np.clip(o['n'][:, 1] * .5 + .75, 0, 1)))
    ck = cv2.resize(creases(np.asarray(S.image[nm])), (Z, Z), interpolation=cv2.INTER_LINEAR) if nm is not None else np.zeros((Z, Z), 'f4'); L = luminance(a)[..., None]; dt = np.clip((L - G(L[..., 0], 14)[..., None]) / np.maximum(L, 24), -.3, .3); ks, kt = tint; kl = skin_mask(a, ks, settings['skin']) if ks is not None and not rb else np.zeros((Z, Z), bool); kl = kl & ~_cloth_only(S, i) if kl.any() and _reddish(ks) else kl; kl = kl & ~_hair_only(S, i) if kl.any() else kl; gl = dark_skin(a, ks, O, tex, settings['skeleton'], settings['scale'], settings['skin'], kl) if kl.any() else kl; kl = kl | gl
    if kl.any():   # a separate gear texture with next to no skin color has only wood, leather or a drink that happen to look like it
        share = settings.setdefault('_skin_share', None) or _skin_share(S, O, ks); settings['_skin_share'] = share; most = max(v for _, v in share.values()); mine = share.get(tex, (1, most))
        if mine[0] < .03 and mine[1] < .15 * most: log(f'{tex}: only {mine[0] * 100:.1f}% skin color, treated as gear without skin'); kl = np.zeros_like(kl)
    kw = G(kl, 1.1)[..., None]
    c = a * (1 + dt * .35); f = ck[..., None] * settings['folds']; c = np.where(f < 0, c * (1 + f * 1.5 * (1 - A([.55, .56, .74], 'f4'))), c + (255 - c) * f * .45); k = np.clip(1 - ao, 0, 1)[..., None] * settings['shadow']; c = c * (1 - k * (1 - A([.64, .62, .78], 'f4'))); mu = luminance(c)[..., None]; c = mu + (c - mu) * settings['saturation']
    if rb and settings['hair_shine'] > 0:   # the ring of shine typical of Genshin hair
        hr = lambda o: o['tex'] == tex; r, _ = bake(O, hr, lambda o: np.linalg.norm(o['P'] - A(settings['head_center']), axis=1), 1024, 0); y, _ = bake(O, hr, lambda o: np.clip(o['P'][:, 1], .5, None), 1024, 0); n, _ = bake(O, hr, lambda o: np.clip(o['n'][:, 1] * .5 + .5, 0, 1), 1024, 1); rs = np.random.RandomState(5); z = np.convolve(rs.randn(Z + 40), np.hanning(21) / 4, 'same')[20:-20][None]; y = y - settings['shine_height'] + z * .0022
        q = SM(-.013, -.003, y) * (1 - SM(.003, .013, y)) * SM(.42, .62, n) * (1 - SM(.135, .160, r / settings['head_scale'])); md = np.median(c[M] if M.any() else c.reshape(-1, 3), 0); kc = np.minimum(md * .45 + A([120, 122, 142.]), 235); c = c + (kc - c) * (G(q, 1.6) * settings['hair_shine'])[..., None]
    c = compress_highlights(np.clip(c, 0, 255), 205 if rb else 212, settings['bloom'])
    if kl.any():   # body skin is matched to the face; broad painted shadows are removed, fine lines stay
        w = kl.astype('f4')[..., None]; kc = lambda q: cv2.resize(G(cv2.resize(q, (512, 512), interpolation=cv2.INTER_AREA), 7), (Z, Z)); base = kc(a * w) / np.maximum(kc(np.repeat(w, 3, 2)), 1e-3); rt = 1 + (np.clip(a / np.maximum(base, 1), .70, 1.06) - 1) * .45; rn = np.clip((base / A(ks, 'f4')) / np.maximum(luminance(base / A(ks, 'f4'))[..., None], .1), .92, 1.06); rn = 1 + (rn - 1) * .25 * (1 - G(gl, 6)[..., None]); q = np.clip(1 - ao, 0, 1)[..., None]; skin_share = A(kt, 'f4') * rt * rn * (1 - q * .30 * (1 - A([.92, .74, .72], 'f4'))); c = c * (1 - kw) + np.clip(skin_share, 0, 255) * kw
    soft = settings['soft']
    if soft > 0:   # painted soft shading: cool towards the edges and undersides of cloth, a warm blush on skin, no hard patches
        g, _ = bake(O, lambda o: o['tex'] == tex, lambda o: 1 - np.clip(.50 * (1 - o['ao']) + .42 * (1 - np.abs(o['n'][:, 2])) ** 1.6 + .30 * np.clip(-o['n'][:, 1], 0, 1), 0, 1), 1024, 3.0); s = (np.clip(1 - g, 0, 1) * soft)[..., None]; cool = A([.60, .64, .78] if not rb else [.62, .60, .74], 'f4'); warm = A([.94, .76, .72], 'f4')
        c = c * (1 - s * (1 - (cool * (1 - kw) + warm * kw)))
        if not rb: l = luminance(c); lift = np.clip(cv2.morphologyEx(l, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) - l, 0, None); thin = SM(120, 170, l + lift) * lift; c = c * ((l + thin * .5 * soft) / np.maximum(l, 1))[..., None]   # thin ink lines on light cloth
    c = c * (settings['tone'] * (1 - kw) + (1 - (1 - settings['tone']) * .5) * kw)
    kd = materials['hair' if rb else 'cloth']; lm = np.empty((Z, Z, 4), 'f4'); lm[:] = kd['lm']; lp = folds(c, 26, 1.5, .5) * (.70 + .30 * ao); lp = 1 - (1 - lp) * (1 - .8 * soft); lm[..., 1] *= lp   # soft shading lives in the Diffuse, so the LightMap stays nearly flat
    if not rb:
        hsv = cv2.cvtColor((np.clip(a, 0, 255) / 255).astype('f4'), cv2.COLOR_RGB2HSV); em = (hsv[..., 0] > 32) & (hsv[..., 0] < 52) & (hsv[..., 1] > .55) & (hsv[..., 2] > .45) & ~kl if settings['metal'] else np.zeros((Z, Z), bool); em = cv2.morphologyEx(em.astype('u1'), cv2.MORPH_OPEN, np.ones((5, 5), 'u1')) > 0; area = em[M].mean()
        if area > .10: log(f'{tex}: gold color covers {area * 100:.0f}%, too much to be metal, so it is treated as cloth'); em[:] = False
        lm[em] = materials['metal']['lm']; lm[em, 1] = 128 * np.maximum(lp[em], .7); lm[em, 2] = np.minimum(lm[em, 2], 90); lm[kl] = materials['skin']['lm']; log(f'{tex}: skin {kl[M].mean() * 100:.0f}%, gold {em[M].mean() * 100:.0f}% of used texels')
    wide = any(_outside_sheet(o['UV'][o['F']]) for o in O if o['tex'] == tex and len(o['F']))
    if M.any() and not wide:   # the empty space between the pieces of the picture takes the color beside it, or smaller mip levels mix the background into the edges
        u = np.concatenate([o['UV'][o['F']] for o in O if o['tex'] == tex and len(o['F'])]); u = u - np.floor(u.mean(1, keepdims=True)); e, g = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]; small = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) * Z * Z < 2; dots = np.zeros((Z, Z), 'u1'); cv2.polylines(dots, list(np.round(u[small] * Z - .5).astype(np.int32)), True, 1)   # triangles that take one color from one point of the picture
        keep = (cv2.dilate(M.astype('u1'), np.ones((5, 5), 'u1')) | cv2.dilate(dots, np.ones((11, 11), 'u1'))) > 0; i = distance_transform_edt(~keep, return_distances=False, return_indices=True); c, lm = c[i[0], i[1]], lm[i[0], i[1]]
    return np.clip(c, 0, 255), kd['alpha'], lm, M


# ---------- iris
def iris_texture(assembly, log):
    """the model's irises seen from the front, transferred to the character's iris shape; each eye keeps its own color"""
    ir = assembly.iris; o = np.zeros((Z, Z, 3), 'f4'); done = np.zeros((Z, Z), bool); state = set()
    for sg, f, *_ in ir['eyes']:
        c, m, t = _one_iris(assembly, sg, f if len(ir['eyes']) > 1 else f[ir['b']['P'][f][:, :, 0].mean(1) > 0]); m &= ~done; o[m] = c[m]; done |= m; state.add(t)
    log(' '.join(sorted(state)) + (f' Both eyes have their own iris.' if len(ir['eyes']) > 1 else '')); return np.clip(fill_outside(o, done), 0, 255)


def _iris_in_eyeball(im):
    """some models have whole eyeballs: find the colored disc inside the white as (x, y, radius) in fractions; None when the picture is only iris"""
    n = len(im); V, U = np.mgrid[0:n, 0:n] / n - .5; ball = np.hypot(U, V) < .47; light = luminance(im); m = ((np.ptp(im, axis=-1) > 60) | (light < .45 * np.quantile(light[ball], .9))) & ball
    m = cv2.morphologyEx(cv2.morphologyEx(m.astype('u1'), cv2.MORPH_CLOSE, np.ones((25, 25), 'u1')), cv2.MORPH_OPEN, np.ones((9, 9), 'u1')); k, l, st, ce = cv2.connectedComponentsWithStats(m)
    c = [i for i in range(1, k) if st[i, 4] > .02 * n * n and np.hypot(*(ce[i] / n - .5)) < .2]
    if not c: return None
    i = max(c, key=lambda i: st[i, 4]); w, h = st[i, 2] / n, st[i, 3] / n; r = (w + h) / 4
    return (float((st[i, 0] + st[i, 2] / 2) / n), float((st[i, 1] + st[i, 3] / 2) / n), float(r)) if r < .40 and .7 < w / h < 1.4 else None


def _iris_in_painted_eye(im):
    """some models paint a complete eye with lids and white on one ball: find the round edge between iris and white with a dark pupil inside; None when there is none"""
    n = 192; a = cv2.GaussianBlur(cv2.resize(im.astype('f4'), (n, n), interpolation=cv2.INTER_AREA), (0, 0), 1.5); light = luminance(a); th = np.radians(np.r_[np.arange(-40, 41, 8), np.arange(140, 221, 8)]); ring = lambda cx, cy, r: a[np.clip(cy + r * np.sin(th), 0, n - 1).astype(int), np.clip(cx + r * np.cos(th), 0, n - 1).astype(int)]; best = None; V, U = np.mgrid[0:n, 0:n]
    for r in np.arange(.13, .33, .01) * n:   # only left and right count: the lids cover the iris above and below
        for cy in range(int(.32 * n), int(.68 * n), 4):
            for cx in range(int(.30 * n), int(.70 * n), 4):
                i, o = ring(cx, cy, r * .86), ring(cx, cy, r * 1.16); d = luminance(o) - luminance(i)
                if (d > 18).mean() < .8 or np.median(np.ptp(o, axis=-1)) > 90: continue   # a strongly colored ring is the iris around its pupil, not the white
                c = light[int(cy - .15 * r):int(cy + .15 * r) + 1, int(cx - .15 * r):int(cx + .15 * r) + 1].mean(); m = luminance(ring(cx, cy, r * .62)).mean()
                if c > m - 6: continue
                e = np.quantile(d, .25) + .5 * (m - c)
                if best is None or e > best[0]: best = (e, cx / n, cy / n, r / n)
    return None if best is None else (float(best[1]), float(best[2]), float(best[3]) * .92)   # a little inside, so no white stays at the rim


def _without_lid_shadow(im, at):
    """dark lid paint that reaches into the iris takes the iris's own color"""
    n = im.shape[0]; V, U = np.mgrid[0:n, 0:n] / n; d = np.hypot(U - at[0], V - at[1]) / at[2]; hsv = cv2.cvtColor((np.clip(im, 0, 255) / 255).astype('f4'), cv2.COLOR_RGB2HSV); core = (d > .4) & (d < .85) & (V < at[1] + .3 * at[2]) & (hsv[..., 1] > .2)
    if core.sum() < 100: return im
    c = np.median(im[core], 0); h = cv2.cvtColor((c[None, None] / 255).astype('f4'), cv2.COLOR_RGB2HSV)[0, 0, 0]; off = np.abs((hsv[..., 0] - h + 180) % 360 - 180); w = cv2.GaussianBlur(((off > 55) & (hsv[..., 1] > .15) & (d < 1.1)).astype('f4'), (0, 0), 5)[..., None]; own = c * (luminance(im) / max(luminance(c), 1))[..., None]; return (im * (1 - w) + own * w).astype('f4')


def _without_highlights(im):
    """paint out the white shapes drawn on an iris: first with the mirrored other half, then from the surrounding colors"""
    n = im.shape[1]; white = ((im.min(-1) > 165) & (np.ptp(im, axis=-1) < 45)).astype('u1')
    if not white.any(): return im
    white = cv2.dilate(white, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0; best = None
    for c in range(int(n * .80), int(n * 1.20), 4):   # the iris is rarely centred exactly: find the axis where both halves agree best
        x = c - np.arange(n); ok = (x >= 0) & (x < n); t = im[:, np.clip(x, 0, n - 1)]; free = ~white & ~white[:, np.clip(x, 0, n - 1)] & ok[None]; free[:, :n // 8] = free[:, -n // 8:] = False
        e = np.abs(t - im).mean(-1)[free].mean() if free.mean() > .15 else 1e9
        if best is None or e < best[0]: best = (e, t, free | (white & ~white[:, np.clip(x, 0, n - 1)] & ok[None]))
    _, twin, valid = best; o = im.copy(); use = white & valid; o[use] = twin[use]; rest = (white & ~use).astype('u1')
    if rest.any(): o = cv2.inpaint(np.clip(o, 0, 255).astype('u1'), rest, 9, cv2.INPAINT_TELEA).astype('f4')
    soft = cv2.GaussianBlur(o, (0, 0), 3); w = cv2.GaussianBlur(white.astype('f4'), (0, 0), 3)[..., None]; return (o * (1 - w) + soft * w).astype('f4')


def _light_up(g, positions, mask, glows):
    """irises made to glow in their own game are dark without that glow: lit like the game's own, dark above and bright below, with pattern and hue kept"""
    d = np.hypot(*np.moveaxis((positions - .5) * 2, -1, 0)); ring = mask & (d > .45) & (d < .85); light = luminance(g)
    if not ring.any() or np.median(light[ring]) >= (75 if glows else 40): return g, False
    s = Z / 40; w = mask.astype('f4'); low = cv2.GaussianBlur(light * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3); h = np.clip((.95 - positions[..., 1]) / .85, 0, 1); h = h * h * (3 - 2 * h); gain = np.clip((52 + 78 * h) / np.maximum(low, 1), 1, 3.5) * np.clip((1.06 - d) / .22, .35, 1)
    return np.where(mask[..., None], np.clip(g * np.maximum(gain, 1 - .5 * (d > .9))[..., None], 0, 255), g), True


def _one_iris(assembly, sg, f):
    ir, S = assembly.iris, assembly.S; b = ir['b']; UV = ir['UV']; base = np.zeros((Z, Z, 3), 'f4'); positions = np.zeros((Z, Z, 2), 'f4'); mask = np.zeros((Z, Z), bool); disc = None; cp = islands(b['P'], f); part = {tuple(t): g for g, q in ir['parts'] for t in q}
    for k in range(cp.max() + 1):
        q = f[cp == k]; x = b['P'][np.unique(q)]; tex = part[tuple(q[0])]['tex']
        if disc is None: disc = (x.min(0), x.max(0))
        p = np.c_[(b['P'][:, 0] - disc[0][0]) / (disc[1][0] - disc[0][0]), (b['P'][:, 1] - disc[0][1]) / (disc[1][1] - disc[0][1]), b['UV']]; w, m = raster(UV, q, Z, p); m &= ~mask
        if 'Diffuse' in tex: base[m] = sample(read_image(tex['Diffuse']).astype('f4'), w[m][:, 2:4])[:, :3]
        positions[m] = w[m][:, :2]; mask |= m
    if assembly.iris_s is None: return base, mask, "The model's iris was not recognised; the example's iris colors are kept."
    n = 768; _, ib, _, c, sz = assembly.iris_s[sg]; im = np.zeros((n, n, 3), 'f4'); zb = np.full((n, n), -9., 'f4'); ms = np.zeros((n, n), bool); eye = A([a == 'eye' for a, _ in S.meaning])
    for bi, (bg, j) in enumerate(zip(S.parts, assembly.kind)):
        if j != 'face' or bg['image'] is None: continue
        P, F = bg['P'], bg['F']; m = (np.abs(P[F].mean(1)[:, :2] - c[:2]) < sz[:2] * .6).all(1) & (bg['B'][:, eye].sum(1)[F].mean(1) > .3 if eye.any() else bi == ib)
        if not m.any(): continue
        q = (P[:, :2] - c[:2]) / sz[:2] + .5; w, k = raster(np.clip(q, .0005, .9995), F[m][np.argsort(P[F[m]][:, :, 2].mean(1))], n, np.c_[bg['UV'], P[:, 2]]); k &= w[..., 2] > zb; im[k] = sample(np.asarray(S.image[bg['image']]), w[k][:, :2])[:, :3]; zb[k] = w[k][:, 2]; ms |= k
    if ms.mean() < .2: return base, mask, "The model's iris is too small to transfer; the example's iris colors are kept."
    im = fill_outside(im, ms); glint = assembly.a['glint']; im = im if glint >= 1 else im * glint + _without_highlights(im) * (1 - glint); x = np.clip(positions, 0, .999); at = _iris_in_eyeball(im)
    if at is None and (at := _iris_in_painted_eye(im)): im = _without_lid_shadow(im, at)
    if at: cx, cy, r = at; x = A([cx, cy], 'f4') + (x - .5) * 2 * r
    v = x - (A([at[0], at[1]], 'f4') if at else .5); l = np.linalg.norm(v, axis=-1, keepdims=True); top = at[2] * .97 if at else .495; x = np.where(l > top, x - v + v * top / np.maximum(l, 1e-6), x)   # the corners of the mesh repeat the rim
    g = cv2.remap(im, (x[..., 0] * (n - 1)).astype('f4'), (x[..., 1] * (n - 1)).astype('f4'), cv2.INTER_CUBIC); highlight = (base.min(-1) > 240) & mask   # pure white only; tinted shapes belong to the example's own iris design
    g, lit = _light_up(g, positions, mask, S.parts[ib].get('glows', False))
    if glint > 0 and highlight.sum() < .2 * mask.sum() and (g.min(-1) > 215)[mask].mean() < .02: w = np.clip(cv2.GaussianBlur(highlight.astype('f4'), (0, 0), Z / 400), 0, 1)[..., None]; g = g * (1 - w) + 245 * w
    return g, mask, "The model's iris was transferred to the character's iris shape." + (' It was dark without the glow of its own game and was brightened.' if lit else '')


# ---------- face
def _eye_whites(a):
    """the two eye whites in a face texture: [(x, y, width, height)], left then right, as fractions of the side"""
    h, w = a.shape[:2]; m = (a[..., :3].min(-1) > 222) & (np.ptp(a[..., :3].astype(int), axis=-1) < 22); V, U = np.mgrid[0:h, 0:w]; m &= (V > .42 * h) & (V < .72 * h) & (U > .2 * w) & (U < .8 * w); m = cv2.morphologyEx(m.astype('u1'), cv2.MORPH_CLOSE, np.ones((9, 9), 'u1')); n, _, st, ce = cv2.connectedComponentsWithStats(m); k = [i for i in range(1, n) if st[i, 4] > .0015 * h * w]
    if len(k) < 2: return None
    k = sorted(k, key=lambda i: -st[i, 4])[:2]; k = sorted(k, key=lambda i: ce[i][0]); return [((st[i, 0] + st[i, 2] / 2) / w, (st[i, 1] + st[i, 3] / 2) / h, st[i, 2] / w, st[i, 3] / h) for i in k]


def _best_face(fs, hair, log):
    """if the example mod has several face textures, use the one whose brows are closest to the model's hair color"""
    q = [read_image(f)[..., :3].astype('f4') for f in fs]; q = [x for x in q if x.shape == q[0].shape]
    if len(q) < 2 or len(q) != len(fs): return fs[0]
    # a variant with another skin tone would not match the neck and body
    base = _face_skin(q[0]); same = [k for k, x in enumerate(q) if base is None or (c := _face_skin(x)) is not None and np.abs(c - base).max() < 10] or [0]; q, fs = [q[k] for k in same], [fs[k] for k in same]
    if len(q) < 2: log(f'Base face texture: {os.path.basename(fs[0])}'); return fs[0]
    h, w = q[0].shape[:2]; V, U = np.mgrid[0:h, 0:w]; m = (np.max(q, 0) - np.min(q, 0)).max(-1) > 24; m &= (V > .70 * h) | (V < .16 * h)
    if m.sum() < 200: return fs[0]
    j = [np.linalg.norm(x[m].mean(0) - hair) for x in q]; i = int(np.argmin(np.round(j, 1))); log(f'Base face texture: {os.path.basename(fs[i])}'); return fs[i]


def _blend_face(t, eyes, hair, log):
    """the example's face is painted for its own hair: fade its baked bangs shadow and give brows and lashes the model's hair color"""
    base = _face_skin(t)
    if base is None: return t
    V, U = np.mgrid[0:Z, 0:Z].astype('f4') / Z; vt = (eyes[0][1] + eyes[1][1]) / 2; lum = luminance(t); mx, mn = t.max(-1), t.min(-1); chroma = t / np.maximum(lum, 1)[..., None]; sb = base / luminance(base)
    skin = (np.abs(chroma - sb).max(-1) < .26) & (lum > .62 * luminance(base)) & (t[..., 0] >= t[..., 2]) & (mn < 250); skin = cv2.morphologyEx(skin.astype('u1'), cv2.MORPH_OPEN, np.ones((5, 5), 'u1')) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(skin.astype('u1')); face = lab == 1 + int(np.argmax(st[1:, 4])) if n > 1 else skin
    # brows and lashes: painted pieces in the upper corners, outside the face itself
    piece = ~face & (V > vt + .17); piece = cv2.morphologyEx(piece.astype('u1'), cv2.MORPH_OPEN, np.ones((7, 7), 'u1')) > 0
    drawn = piece & ~((np.abs(chroma - sb).max(-1) < .55) & (lum > 95) & (t[..., 0] > t[..., 1] * 1.12)); c = t.copy()
    if drawn.any():
        h = np.asarray(hair, 'f4'); h = h * min(.55, 62 / max(luminance(h), 1)); shade = .62 + .55 * np.clip(lum / 200, 0, 1); w = G(drawn.astype('f4'), 1)[..., None]; c = c * (1 - w) + np.clip(h * shade[..., None], 0, 255) * w
    # only skin darker than the base color is faded, pixel by pixel; mouth, nose, eyelid pieces and the lower swatches stay as drawn
    ut = (eyes[0][0] + eyes[1][0]) / 2; near = np.minimum(*[np.hypot((U - e[0]) / (e[2] * .80), (V - e[1]) / (e[3] * 1.05)) for e in eyes])
    tone = SM(.52, .34, np.abs(chroma - sb).max(-1)) * SM(.40, .52, lum / luminance(base)) * SM(1.0, .97, lum / luminance(base)); lines = (np.abs(U - ut) < .075) & (V < vt) & (V > vt - .28)
    swatch = ((V < .185) & (U < .14)) | ((V < .135) & (U > .57))
    w = tone * SM(1.0, 1.06, t[..., 0] / np.maximum(t[..., 2], 1)) * SM(.85, 1.35, near) * (1 - SM(.26, .40, np.abs(U - ut)) * SM(.76, .90, V)) * ~swatch * ~drawn * ~lines; w = (G(w, 1.5) * .87)[..., None]; c = c + (base - c) * w
    log(f'Face blended: shading faded on {float((w > .4).mean()) * 100:.0f}% and brows and lashes recolored on {float(drawn.mean()) * 100:.1f}% of the texture'); return np.clip(c, 0, 255)


def _tint_face(t, target, log):
    """shift the face skin to the chosen skin color, so face, neck and body match; eye whites, brows, lashes and mouth pieces keep their colors"""
    base = _face_skin(t)
    if target is not None and base is not None and sum(target) - base.sum() > 75: return _untan_face(t, base, A(target, 'f4'), log)
    if target is None or base is None or np.abs(A(target, float) - base).max() < 4: return t
    V, U = np.mgrid[0:Z, 0:Z].astype('f4') / Z; lum = luminance(t); warm = t[..., 0] / np.maximum(t[..., 2], 1); rb = base[0] / base[2] - 1
    swatch = ((V < .185) & (U < .14)) | ((V < .135) & (U > .57)); colored = SM(12, 19, np.ptp(t, axis=-1)); near = SM(.16, .07, np.abs(t / np.maximum(lum, 1)[..., None] - base / luminance(base)).max(-1)) if rb < .08 else colored * SM(1 + .25 * rb, 1 + .6 * rb, warm); w = near * SM(.30, .48, lum / luminance(base)) * ~(swatch & (np.abs(t / np.maximum(lum, 1)[..., None] - base / luminance(base)).max(-1) > .12))
    log(f'Face skin shifted from {base.astype(int).tolist()} to {A(target).astype(int).tolist()}'); c = np.clip(t * (1 + (A(target, 'f4') / base - 1) * G(w, 1)[..., None]), 0, 255)
    if np.abs(A(target, float) - base).sum() > 60:   # a large shift makes leftover shading look like stains: broad skin gets one even tone, drawn lines stay
        tone = SM(.40, .22, np.abs(t / np.maximum(lum, 1)[..., None] - base / luminance(base)).max(-1)) * SM(.55, .70, lum / luminance(base)) * colored * ~swatch; floor = np.where((U < .24) & (V > .70), .80, .95); even = A(target, 'f4') * np.clip(lum / luminance(base), floor, 1.02)[..., None]; k = G(tone, 1)[..., None] * (t.min(-1) < 250)[..., None]; c = c * (1 - k) + even * k
    return c


def _color_brows(t, hair, log):
    """light brows are drawn as a grey piece in the lower right corner of the face texture: they take the model's hair color, their highlight stays"""
    V, U = np.mgrid[0:Z, 0:Z].astype('f4') / Z; lum = luminance(t); m = ((V > .70) & (U > .68) & (np.ptp(t, axis=-1) < 42) & (lum > 70) & (lum < 215)).astype('u1'); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), 'u1'))
    if hair is None or m.mean() < .01: return t
    h = np.asarray(hair, 'f4'); h = h * np.clip(62 / max(luminance(h), 1), .6, 1.3); w = G(m.astype('f4'), 1)[..., None]; log('Brows take the hair color of the model'); return t * (1 - w) + np.clip(h * np.clip(lum / np.median(lum[m > 0]), .7, 1.35)[..., None], 0, 255) * w


def _untan_face(t, base, target, log):
    """a repainted tan has a strong dark rim: replace its broad color with the target and keep only lips, nose, eyelids and fine lines"""
    V, U = np.mgrid[0:Z, 0:Z].astype('f4') / Z; warm = t[..., 0] / np.maximum(t[..., 2], 1); lum = luminance(t); inside = (V > .17) & (V < .90) & (U > .05) & (U < .95)
    m = ((warm > 1.44) & (lum > 60) & inside).astype('u1'); n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (Z // 9, Z // 9))))
    if n < 2: return t
    oval = (lab == 1 + int(np.argmax(st[1:, 4]))).astype('u1'); c, _ = cv2.findContours(oval, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); oval = cv2.fillPoly(np.zeros_like(oval), [cv2.convexHull(np.concatenate(c))], 1); rim = SM(1.28, 1.0, np.hypot((U - .5) / .33, (V - .46) / .235)); oval = oval > 0
    skin = oval & (warm > 1.3) & (lum > 60); w = skin.astype('f4'); broad = G(t * w[..., None], 26) / np.maximum(G(w, 26), 1e-3)[..., None]
    detail = np.clip(t / np.maximum(broad, 1), .45, 1.12); strength = SM(.02, .14, 1 - detail.min(-1)); detail = 1 + (detail - 1) * (.35 + .65 * strength)[..., None]
    even = luminance(detail)[..., None]; red = (SM(.0, .10, detail[..., 0] - detail[..., 1]) * SM(.47, .43, V))[..., None]; detail = detail * red + (1 - (1 - even) * .6) * (1 - red)   # yellowish eyelid shade becomes neutral, lips stay red
    c = target * (1 + (detail - 1) * rim[..., None]); o = G((~oval & (V > .6) & (warm > 1.75) & (warm < 2.4) & (lum > 105)).astype('f4'), 1)[..., None]; t = t * (1 - o) + target * np.clip(lum / luminance(base), .6, 1)[..., None] * o
    swatch = ((V < .10) & (U < .20)) | ((V < .16) & (U > .33)); left = ~oval & (~swatch | (np.abs(t - base).max(-1) < 16)) & (warm > 1.22) & (warm < 2.4) & (lum > 95) & (t[..., 0] > t[..., 1] * 1.08)   # skin outside the oval: forehead rim, eyelids and cheeks near the ears
    left = G(left.astype('f4'), 1.2)[..., None]; t = t * (1 - left) + target * np.clip(lum / luminance(base), .90, 1)[..., None] * left
    a = G(w, 1.2)[..., None] * oval[..., None]; log(f'Face: the example has a repainted tan {base.astype(int).tolist()}; the original skin {target.astype(int).tolist()} is restored'); return np.clip(t * (1 - a) + c * a, 0, 255)


def face_texture(S, C, assembly, settings, log):
    """the example's face texture is the base; the model's eye makeup and face marks are moved over using both eyes as anchors"""
    if not C.face: log("The example mod has no face texture; the character's face is not changed."); return None
    f = settings.get('base_face'); f = f if f and os.path.isfile(f) else _best_face(C.face['files'], settings['hair_color'], log); d = read_image(f); alpha = cv2.resize(d[..., 3], (Z, Z), interpolation=cv2.INTER_LINEAR); t = cv2.resize(d[..., :3].astype('f4'), (Z, Z), interpolation=cv2.INTER_CUBIC); et = _eye_whites(np.clip(t, 0, 255))
    if et is None: log('The eyes in the example face texture could not be located; makeup is not transferred.'); return _color_brows(_tint_face(np.clip(t, 0, 255), settings.get('skin_color'), log), settings['hair_color'], log), alpha
    t = _tint_face(_blend_face(np.clip(t, 0, 255), et, settings['hair_color'], log), settings.get('skin_color'), log)
    candidates = []
    for b, j in zip(S.parts, assembly.kind):
        if j == 'face' and b['image'] is not None and len(b['F']) > 400:
            s = cv2.resize(np.asarray(S.image[b['image']]), (Z, Z), interpolation=cv2.INTER_CUBIC); e = _eye_whites(s)
            if e: candidates.append((len(b['F']), s.astype('f4'), e))
    if not candidates or settings['makeup'] <= 0: log("The model's makeup is not transferred (its face texture layout was not recognised)." if not candidates else 'Face makeup is turned off.'); return np.clip(t, 0, 255), alpha
    _, s, es = max(candidates, key=lambda x: x[0]); k = (es[1][0] - es[0][0]) / (et[1][0] - et[0][0]); us, ut = (es[0][0] + es[1][0]) / 2, (et[0][0] + et[1][0]) / 2; vs, vt = (es[0][1] + es[1][1]) / 2, (et[0][1] + et[1][1]) / 2
    V, U = np.mgrid[0:Z, 0:Z].astype('f4') / Z; mx, my = us + (U - ut) * k, vs + (V - vt) * k; w = cv2.remap(s, mx.astype('f4') * Z, my.astype('f4') * Z, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    skin_share = looks_like_skin(np.clip(w, 0, 255), True) & (w[..., 0] > (70 if DARK[0] else 150)); lb = 60; g = skin_share.astype('f4'); ds = G(w * g[..., None], lb) / np.maximum(G(g, lb), 1e-3)[..., None]; r = np.clip(w / np.maximum(ds, 1), 0, 1.15)
    lm = 1 - np.clip(luminance(r), 0, 1); mr = np.clip((r[..., 0] - r[..., 1] - .05) / .16, 0, 1); jr = np.minimum(*[np.hypot((U - e[0]) / (e[2] * .95), (V - e[1]) / (e[3] * 1.35)) for e in et]); wm = np.hypot((U - ut) / .40, (V - vt - .02) / .34) < 1; sk = skin_share | (mr > .3)
    makeup = np.clip(mr * 1.3, 0, 1) * SM(1.45, .75, jr) * sk * (jr > .45) * settings['makeup']; marks = SM(.30, .55, lm) * (V > vt + .085) * (np.abs(U - ut) < .16) * wm * (luminance(np.clip(w, 0, 255)) < 150) * (V < vt + .30) * min(settings['makeup'], 1)
    dk = luminance(np.clip(t, 0, 255)) < 120; makeup *= ~dk & ~((np.clip(t, 0, 255).min(-1) > 205) & (jr < .9)); c = t * (1 - G(makeup, 1.2)[..., None] * .8) + t * np.clip(r, .3, 1.05) * G(makeup, 1.2)[..., None] * .8; tw = G(marks, .7)[..., None]; c = c * (1 - tw) + np.clip(w, 0, 255) * tw; log(f'Eye makeup {float((makeup > .2).mean()) * 100:.1f}% and face marks {float((marks > .5).mean()) * 100:.2f}% transferred'); return np.clip(c, 0, 255), alpha


def neck_texture(path, lo, size, corners, color, n=1088):
    """the original's neck and ear picture alone, brought to the skin color in use"""
    im = np.asarray(read_image(path))[..., :3].astype('f4'); h, w = im.shape[:2]; g = (np.arange(n) + .5) / n * size; x, y = np.meshgrid((g + lo[0]) * w - .5, (g + lo[1]) * h - .5); c = cv2.remap(im, x.astype('f4'), y.astype('f4'), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP); m = np.zeros((n, n), 'u1'); [cv2.fillConvexPoly(m, q, 1) for q in (corners * n).round().astype('i4')]
    main = np.median(c[m > 0], 0); r = np.clip(c / np.maximum(main, 1), .55, 1.06); r = np.where(cv2.dilate(m, np.ones((9, 9), 'u1'))[..., None] > 0, r, 1); return np.clip(r * np.asarray(color, 'f4'), 0, 255)
