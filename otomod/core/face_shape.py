"""Some characters keep their eyes closed. Example mods open them with a small shader that moves the points of the game's own face; only that opening is taken over."""
import glob, os, re
from .base import *
from .files import read_text

ROW = np.dtype([('p', '<f4', 3), ('rest', '<f4', 7)])


def _resized(a, b):
    """b as a plain resize and shift of a, and how far each point is from that"""
    M = np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0]; q = np.c_[a, np.ones(len(a))] @ M; return M, np.linalg.norm(q - b, axis=1)


def find_opening(folder, log):
    """the example's face shape file that opens closed eyes: dict(hash, face, shader, base, key), or None. Example authors also shrink the face to their own head, which is left out"""
    for f in glob.glob(os.path.join(glob.escape(folder), '**', '*.ini'), recursive=True):
        t = read_text(f); d = os.path.dirname(f); cs = re.search(r'(?mi)^\s*cs\s*=\s*(\S+)', t); n = re.search(r'(?mi)^\s*dispatch\s*=\s*(\d+)', t); hs = re.findall(r'(?mi)^\s*hash\s*=\s*(\w{8})', t); fs = re.findall(r'(?mi)^\s*filename\s*=\s*(\S+\.buf)', t)
        if not cs or not n or len(hs) != 2 or len(fs) != 3 or not all(os.path.isfile(os.path.join(d, x)) for x in fs + [cs.group(1)]): continue
        B = [np.fromfile(os.path.join(d, x), ROW) for x in fs]
        if len({len(x) for x in B}) != 1 or len(B[0]) < 200: continue
        P = [x['p'].astype('f8') for x in B]; far = [_resized(P[0], p)[1].max() for p in P[1:]]
        shut, wide = (1, 2) if far[0] < far[1] else (2, 1)
        if max(far) < .004 or min(far) > .6 * max(far): continue
        M, _ = _resized(P[shut], P[0]); own = np.c_[P[shut], np.ones(len(P[0]))] @ M; key = B[0].copy(); key['p'] = P[0] + np.c_[P[wide], np.ones(len(P[0]))] @ M - own; move = np.linalg.norm(key['p'] - P[0], axis=1)
        log(f"The character's eyes are closed: the example's eye opening is used, {(move > .0005).sum()} points up to {move.max() * 1000:.0f} mm, without its resize of the face")
        return dict(hash=hs[1], face=hs[0], shader=read_text(os.path.join(d, cs.group(1))), base=B[0], key=key)
    return None


def write(OUT, X, o):
    o['base'].tofile(os.path.join(OUT, f'{X}EyesClosed.buf')); o['key'].tofile(os.path.join(OUT, f'{X}EyesOpen.buf')); open(os.path.join(OUT, f'{X}EyesOpen.hlsl'), 'w', encoding='utf-8', newline='\n').write(o['shader'])
    open(os.path.join(OUT, f'{X}Eyes.ini'), 'w', encoding='utf-8', newline='\n').write(f"""; Opens the eyes of the game's own face. Method, hashes and shader: example mod.

[Constants]
global $is = 0

[Present]
post $is = 0

[TextureOverride{X}FaceSeen]
hash = {o['face']}
match_priority = 0
$is = 1
post $is = 0

[TextureOverride{X}Eyelids]
hash = {o['hash']}
if $is
	run = CommandList{X}Eyelids
endif

[CommandList{X}Eyelids]
Resource{X}EyelidPoints = copy this
run = CustomShader{X}Eyelids
this = Resource{X}EyelidPoints

[Resource{X}EyelidPoints]

[Resource{X}EyesClosed]
type = RWBuffer
stride = 40
filename = {X}EyesClosed.buf

[Resource{X}EyesOpen]
type = RWBuffer
stride = 40
filename = {X}EyesOpen.buf

[CustomShader{X}Eyelids]
cs = {X}EyesOpen.hlsl

cs-u1 = copy Resource{X}EyelidPoints
cs-t0 = copy Resource{X}EyesClosed
cs-t1 = copy Resource{X}EyesOpen

Dispatch = {len(o['base'])}, 1, 1
Resource{X}EyelidPoints = copy cs-u1
post cs-u1 = null
""")
