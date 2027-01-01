"""Original character files from SilentNightSound/GI-Model-Importer-Assets (GPL-3.0): list, download and check them.
Usage from the otomod folder: python -m core.originals [list | all | Name ...]"""
import glob, hashlib, json, os, re, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from .base import *

REPO, TOP = 'SilentNightSound/GI-Model-Importer-Assets', 'PlayerCharacterData/'
FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'originals')


def _open(url): return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'OtoMod'}), timeout=60)


def listing():
    """{character: [(file, size, git id)]}; identical files (one vertex buffer is stored once per part) are listed once"""
    with _open(f'https://api.github.com/repos/{REPO}/git/trees/main?recursive=1') as r: tree = json.load(r)
    if tree.get('truncated'): raise OSError('GitHub returned an incomplete file list.')
    out = {}
    for x in tree['tree']:
        if x['type'] != 'blob' or not x['path'].startswith(TOP): continue
        rel = x['path'][len(TOP):]; name, _, f = rel.rpartition('/'); parts = rel.split('/')
        if not name or any(p in ('', '.', '..') or ':' in p or '\\' in p for p in parts) or not f.lower().endswith(('.txt', '.dds', '.json')): continue
        if x['sha'] not in {s for _, _, s in out.setdefault(name, [])}: out[name].append((f, x['size'], x['sha']))
    return out


def fetch(name, files, folder=FOLDER, log=print):
    """download one character; every file is compared with its git id, finished files are skipped"""
    d = os.path.join(folder, *name.split('/')); os.makedirs(d, exist_ok=True); new = 0
    for f, size, sha in files:
        p = os.path.join(d, f)
        if os.path.isfile(p) and os.path.getsize(p) == size: continue
        for attempt in range(3):
            try:
                with _open(f'https://raw.githubusercontent.com/{REPO}/main/' + urllib.parse.quote(f'{TOP}{name}/{f}')) as r: b = r.read(size + 1)
                if hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest() == sha: break
            except OSError as e: b = None; error = e
        else: raise OSError(f'{name}/{f} could not be downloaded correctly.')
        open(p + '.part', 'wb').write(b); os.replace(p + '.part', p); new += len(b)
    log(f'{name}: {len(files)} files, {new / 1e6:.1f} MB downloaded'); return new


# ---------- reading
KEYS = ('position', 'blend', 'texcoord', 'draw', 'ib')


def _hashes(folder):
    j = json.load(open(os.path.join(folder, 'hash.json'), encoding='utf-8')); return [{**{k: c.get(k if k == 'ib' else k + '_vb') or None for k in KEYS}, 'name': c.get('component_name') or '', 'first': c.get('object_indexes') or [], 'part': c.get('object_classifications') or [], 'texture': c.get('texture_hashes') or []} for c in j]


def index(folder=FOLDER):
    """[(character, folder, components)] of everything downloaded"""
    o = []
    for f in sorted(glob.glob(os.path.join(glob.escape(folder), '**', 'hash.json'), recursive=True)):
        d = os.path.dirname(f)
        try: o.append((os.path.relpath(d, folder).replace(os.sep, '/'), d, _hashes(d)))
        except (ValueError, KeyError, AttributeError): continue
    return o


def _numbers(b, name, width):
    r = re.findall(rb'\]\+\d+ ' + name + rb': ([^\r\n]+)', b)
    return np.fromstring(b','.join(r).decode(), sep=',').reshape(len(r), -1)[:, :width] if r else None


def read_vertices(path):
    """vertex text dump of the GIMI collect script -> arrays; the parsed copy is kept next to it"""
    c = path + '.npz'
    if os.path.isfile(c) and os.path.getmtime(c) >= os.path.getmtime(path): z = np.load(c); return {k: z[k] for k in z.files}
    b = open(path, 'rb').read(); b = b[b.index(b'vertex-data'):]; o = {k: _numbers(b, n, w) for k, n, w in (('P', b'POSITION', 3), ('N', b'NORMAL', 3), ('T', b'TANGENT', 4), ('W', b'BLENDWEIGHTS?', 4), ('I', b'BLENDINDICES', 4), ('C', b'COLOR', 4), ('UV', b'TEXCOORD', 2), ('UV1', b'TEXCOORD1', 2))}
    o = {k: v.astype('i4' if k == 'I' else 'f4') for k, v in o.items() if v is not None and len(v) == len(o['P'])}; o['stride'] = A(int(re.search(rb'stride: (\d+)', open(path, 'rb').read(200))[1])); np.savez(c, **o); return o


class Original:
    """an untouched game character with the same fields as Example: base[], face, plus face_mesh"""

    def __init__(s, folder, log=print):
        s.folder = folder; s.name = os.path.basename(folder); s.base = []; s.face = None; s.face_mesh = None; files = os.listdir(folder); s.known_hashes = set()
        for c in _hashes(folder):
            s.known_hashes |= {c[k] for k in KEYS if c[k]} | {x[2] for q in c['texture'] for x in q if len(x) > 2}; g = []; v = None
            for first, part, tx in zip(c['first'], c['part'], c['texture'] + [[]] * len(c['part'])):
                stem = s.name + c['name'] + part; pick = lambda e: next((os.path.join(folder, f) for f in files if f.startswith(stem) and re.fullmatch(e, f[len(stem):])), None); ib, vb = pick(r'-ib=\w+\.txt'), pick(r'-vb0=\w+\.txt')
                v = v or vb; t = {k: p for k in ('Diffuse', 'LightMap', 'NormalMap') if (p := pick(k + r'\.(dds|jpg|png)'))}
                if c['name'] == 'Face' and 'Diffuse' in t and s.face is None: h = next((x[2] for x in tx if x[0] == 'Diffuse' and len(x) > 2), None); s.face = dict(hash=h, files=[t['Diffuse']]) if h else None
                if ib: F = np.fromstring(open(ib, encoding='ascii', errors='ignore').read().split('UINT', 1)[1], sep=' ', dtype=int); g.append(dict(name=part, first=int(first), F=F[:len(F) // 3 * 3].reshape(-1, 3)[:, ::-1], tex=t, gimi=True))
            if not g or not v: continue
            d = read_vertices(v); n = len(d['P'])
            if c['name'] == 'Face' or 'I' not in d:
                if c['name'] == 'Face': s.face_mesh = dict(P=d['P'].astype('f8') * FX, UV=d['UV'].astype('f8'), F=np.concatenate([x['F'] for x in g]))
                continue
            W = d.get('W'); W = np.c_[W, 1 - W.sum(1)] if W is not None and W.shape[1] < 4 else W if W is not None else np.eye(4, dtype='f4')[np.zeros(n, int)]; D = np.zeros((n, int(d['I'].max()) + 1), 'f4'); np.add.at(D, (np.arange(n)[:, None], d['I']), W)
            s.base.append(dict(name=c['name'] or 'Mesh', n=n, stride=int(d['stride']) - 72 if int(d['stride']) > 72 else 12, hash=dict(position=c['position'], blend=c['blend'], texcoord=c['texcoord'], vlr=c['draw'], ib=c['ib']), P=d['P'].astype('f8') * FX, N=d['N'].astype('f8') * FX, T=d['T'] if 'T' in d else None, UV=d['UV'].astype('f8'), C=(d['C'] * 255).round().astype('u1'), D=D, image=sorted(g, key=lambda x: x['first'])))
        if not s.base: raise ModError(f'The original files of {s.name} contain no character mesh.')


def find(example, genshin='', folder=FOLDER, log=print):
    """(original character of an example mod or None, found by hash?). A shared mesh or weight hash is proof; the name is only a hint."""
    L = index(folder)
    if not L: return None, False
    hs = {b['hash'][k] for b in (example.base if example else []) for k in ('blend', 'ib', 'position', 'texcoord') if b['hash'].get(k)}; best = max(L, key=lambda x: sum(c[k] in hs for c in x[2] if c['name'] != 'Face' for k in ('blend', 'ib', 'position', 'texcoord'))); sure = any(c[k] in hs for c in best[2] if c['name'] != 'Face' for k in ('blend', 'ib', 'position', 'texcoord'))
    if not sure:
        q = re.sub(r'[^a-z]', '', genshin.lower()); same = [x for x in L if q and re.sub(r'[^a-z]', '', x[0].split('/')[-1].lower()) == q] or [x for x in L if len(q) > 3 and q in re.sub(r'[^a-z]', '', x[0].lower())]
        if not same: return None, False
        best = min(same, key=lambda x: len(x[0]))
    try: return Original(best[1], log), sure
    except (ModError, OSError, ValueError) as e: log(f'The original files of {best[0]} could not be read: {e}'); return None, False


if __name__ == '__main__':
    L = listing(); want = sys.argv[1:] or ['list']
    if want == ['list']: print(*[f'{k}: {len(v)} files, {sum(s for _, s, _ in v) / 1e6:.1f} MB' for k, v in sorted(L.items())], f'{len(L)} characters, {sum(s for v in L.values() for _, s, _ in v) / 1e6:.0f} MB', sep='\n')
    else:
        with ThreadPoolExecutor(6) as ex: print(f'{sum(ex.map(lambda n: fetch(n, L[n]), L if want == ["all"] else want)) / 1e6:.0f} MB downloaded')
