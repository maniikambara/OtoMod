"""Reads a GIMI/XXMI example mod: hashes, draw order, buffers and default textures."""
import glob, os, re
from PIL import Image
from .base import *
from .files import open_image, read_text


def read_ini(path):
    sections = {}; cur = None
    for l in read_text(path).splitlines(keepends=True):
        l = l.strip()
        if not l or l[0] == ';': continue
        if l[0] == '[' and ']' in l: cur = sections.setdefault(l[1:l.index(']')], []); continue
        if cur is not None: cur.append(l)
    return sections


def _evaluate(e, var):
    e = re.sub(r'\$([\w\\.]+)', lambda m: str(var.get(m[1].lower(), 0)), e).replace('&&', ' and ').replace('||', ' or ')
    e = re.sub(r'!(?!=)', ' not ', e)
    if not re.fullmatch(r'[\d\s.()=!<>+\-*/%a-z]*', e) or re.search(r'[a-z]+', re.sub(r'\b(and|or|not)\b', '', e)): return True
    try: return bool(eval(e, {'__builtins__': {}}))
    except Exception: return True


def active_lines(add_row, var, sections, depth=0):
    """lines active in the initial toggle state; the mod's own CommandLists are expanded"""
    st = []; o = []
    for l in add_row:
        k = l.lower()
        if not st and k.startswith(('else if ', 'elif ', 'elseif ')): k = 'if ' + k.split('if ', 1)[1]   # some mods forget the opening if
        if not st and k == 'else': continue
        if k.startswith('if '): v = _evaluate(k[3:], var); st.append([v, v]); continue
        if k.startswith(('else if ', 'elif ', 'elseif ')): v = not st[-1][1] and _evaluate(k.split('if ', 1)[1], var); st[-1] = [v, st[-1][1] or v]; continue
        if k == 'else': st[-1] = [not st[-1][1], True]; continue
        if k == 'endif': st.pop() if st else None; continue
        if not all(a for a, _ in st) or '=' not in l: continue
        a, b = [x.strip() for x in l.split('=', 1)]
        if a.lower() == 'run' and b in sections and depth < 4: o += active_lines(sections[b], var, sections, depth + 1); continue
        o.append((a, b))
    return o


TAIL = ('VertexLimitRaise', 'Position', 'Blend', 'Texcoord', 'TexCoord', 'IB')


class Example:
    """base[]: drawn components (name, hash, buffers, image[]). face: hash and list of face texture files."""

    def __init__(s, folder, log=print):
        inis = [f for f in glob.glob(os.path.join(glob.escape(folder), '**', '*.ini'), recursive=True) if os.path.basename(f).lower() != 'desktop.ini']
        if not inis: raise ModError('The example mod folder has no .ini file.')
        candidates = []
        for f in inis:
            try: d = s._read(f)
            except Exception as e: log(f'{os.path.basename(f)} skipped: {e}'); continue
            if d: candidates.append((sum('Diffuse' in g['tex'] and 'LightMap' in g['tex'] for x in d for g in x['image']), sum(x['n'] for x in d), f, d))   # a variant without its own textures says nothing about the materials
        if not candidates: raise ModError('No readable character mesh in the example mod. It must contain Position.buf, Blend.buf, Texcoord.buf and .ib files.')
        _, _, s.ini, s.base = max(candidates, key=lambda x: x[:2]); s.folder = folder; s.face = s._find_face([s.ini] + inis); s.known_hashes = {h for f in inis for h in re.findall(r'(?mi)^\s*hash\s*=\s*(\w+)', read_text(f))}

    def _read(s, ini):
        sections = read_ini(ini); d = os.path.dirname(ini); var = {}
        for l in sections.get('Constants', []):
            m = re.match(r'(?:global\s+)?(?:persist\s+)?\$(\w+)\s*=\s*(-?[\d.]+)', l)
            if m: var[m[1].lower()] = float(m[2]) if '.' in m[2] else int(m[2])
        res = {k: dict(x.split('=', 1) for x in v if '=' in x) for k, v in sections.items() if k.lower().startswith('resource')}
        res = {k.lower(): {a.strip().lower(): b.strip() for a, b in v.items()} for k, v in res.items()}
        def files(r):
            f = res.get(re.sub(r'^(ref|copy|reference)\s+', '', r).lower(), {}).get('filename'); f = f and os.path.normpath(os.path.join(d, f)); return f if f and os.path.isfile(f) else None
        ov = {k[15:]: active_lines(v, var, sections) for k, v in sections.items() if k.startswith('TextureOverride')}; ds = {}
        for k, v in ov.items():
            a = {x.lower(): y for x, y in v}
            for e in TAIL[1:4]:
                if k.endswith(e): ds.setdefault(k[:-len(e)], {})[e.lower()] = (a.get('hash'), next((files(y) for x, y in v if x.lower() in ('vb0', 'vb1', 'vb2') and files(y)), None))
            if k.endswith(TAIL[0]): ds.setdefault(k[:-len(TAIL[0])], {})['vlr'] = (a.get('hash'), None)
        for k, v in ov.items():   # a vertex limit under another name
            a = {x.lower(): y for x, y in v}; nm = max((x for x in ds if k.startswith(x)), key=len, default=next(iter(ds)) if len(ds) == 1 else None)
            if nm is not None and 'vlr' not in ds[nm] and 'override_vertex_count' in a and a.get('hash'): ds[nm]['vlr'] = (a['hash'], None)
        o = []
        for nm, b in ds.items():
            if not all(b.get(x, (0, 0))[1] for x in ('position', 'blend', 'texcoord')): continue
            P = np.fromfile(b['position'][1], PD); n = len(P); B = np.fromfile(b['blend'][1], BD); st = os.path.getsize(b['texcoord'][1]) // max(n, 1)
            if len(B) != n or st not in (12, 20, 28, 36) or os.path.getsize(b['texcoord'][1]) != n * st: continue
            T = np.fromfile(b['texcoord'][1], np.dtype([('c', 'u1', 4), ('uv', 'f4', ((st - 4) // 8, 2))])); g = []; h_ib = None
            for k, v in ov.items():
                if max((x for x in ds if k.startswith(x)), key=len, default=None) != nm or k[len(nm):] in TAIL[:5]: h_ib = h_ib or (dict(v).get('hash') if k == nm + 'IB' else None); continue
                a = {x.lower(): y for x, y in v}; ib = a.get('ib') and files(a['ib'])
                if 'match_first_index' not in a: continue
                h_ib = h_ib or a.get('hash'); F = np.zeros((0, 3), int)
                if ib:
                    I = np.fromfile(ib, 'u2' if 'R16' in res.get(re.sub(r'^ref\s+', '', a['ib']).lower(), {}).get('format', '') else 'u4').astype(int); rg = []
                    for x, y in v:
                        if x.lower() == 'drawindexed': rg.append(I if y.lower() == 'auto' else (lambda q: I[int(q[1]):int(q[1]) + int(q[0])])(y.split(',')))
                    F = (np.concatenate(rg) if rg else I); F = F[:len(F) // 3 * 3].reshape(-1, 3)[:, ::-1]; F = F[F.max(1) < n]
                tx = {}
                for x, y in v:
                    f = files(y)
                    if f and f.lower().endswith(('.dds', '.png', '.jpg')):
                        for t in ('Diffuse', 'LightMap', 'NormalMap'):
                            if t.lower() in x.lower() or (x.lower().startswith('ps-t') and t.lower() in os.path.basename(f).lower()): tx[t] = f
                g.append(dict(name=re.sub(r'^(Head|Body|Dress|Extra)\w*Remap\w*$', r'\1', k[len(nm):]) or 'A', first=int(a['match_first_index']), F=F, tex=tx, gimi=any('gimi' in x.lower() for x, _ in v)))
            if not g or not h_ib: continue
            D = np.zeros((n, int(B['i'].max()) + 1), 'f4'); np.add.at(D, (np.arange(n)[:, None], B['i'].astype(int)), B['w'])
            o.append(dict(name=nm, n=n, stride=st, hash=dict(position=b['position'][0], blend=b['blend'][0], texcoord=b['texcoord'][0], vlr=b.get('vlr', (None,))[0], ib=h_ib), P=P['p'].astype('f8') * FX, N=P['n'].astype('f8') * FX, UV=T['uv'][:, 0].astype('f8'), C=T['c'], D=D, image=sorted(g, key=lambda x: x['first'])))
        return o

    def _find_face(s, inis):
        for f in dict.fromkeys(inis):
            sections = read_ini(f); d = os.path.dirname(f)
            for k, v in sections.items():
                if not k.startswith('TextureOverride') or 'face' not in k.lower() or any(l.lower().startswith('ib') for l in v): continue
                h = next((l.split('=')[1].strip() for l in v if l.lower().startswith('hash')), None); fs = []
                for l in v:
                    m = re.search(r'=\s*(?:ref\s+)?(Resource\w+)\s*$', l)
                    if not m or 'lightmap' in l.lower(): continue
                    q = next((x.split('=', 1)[1].strip() for x in sections.get(m[1], []) if x.lower().startswith('filename')), None); q = q and os.path.normpath(os.path.join(d, q))
                    if q and os.path.isfile(q) and q not in fs and min(open_image(q).size) >= 512: fs.append(q)
                if h and fs: return dict(hash=h, files=fs)
        return None
