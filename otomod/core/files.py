"""Input files that the usual readers refuse: uncompressed DDS textures and Draco-compressed GLB models."""
import hashlib, os, re, struct, subprocess, tempfile, threading
import numpy as np
from PIL import Image
from .base import ModError

UNCOMPRESSED = {28: 'RGBA', 29: 'RGBA', 87: 'BGRA', 91: 'BGRA', 88: 'BGRX', 93: 'BGRX'}   # DXGI formats, 8 bits per channel


def open_image(path):
    """like Image.open, plus the uncompressed DDS formats that Pillow does not know"""
    try: return Image.open(path)
    except NotImplementedError:
        b = open(path, 'rb').read(); layout = UNCOMPRESSED.get(struct.unpack_from('<I', b, 128)[0]) if b[84:88] == b'DX10' else None
        if layout is None: raise ModError(f'{os.path.basename(path)} uses a texture format OtoMod cannot read. Save it again as BC7.')
        h, w = struct.unpack_from('<II', b, 12); return Image.frombytes('RGBA' if layout[3] == 'A' else 'RGB', (w, h), b[148:148 + w * h * 4], 'raw', layout)


def plain_glb(path, blender):
    """path of an uncompressed copy of a Draco model, made once with Blender and kept beside the previews"""
    from .writer import HERE
    s = os.stat(path); d = os.path.join(os.path.dirname(HERE), 'work', 'uncompressed'); os.makedirs(d, exist_ok=True); o = os.path.join(d, hashlib.md5(f'{os.path.abspath(path)}|{s.st_size}|{s.st_mtime_ns}'.encode()).hexdigest() + '.glb')
    if os.path.isfile(o): return o
    if not blender: raise ModError('This GLB is Draco-compressed and Blender is needed to open it. Enter the location of blender.exe on the Inputs page.')
    r = subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', os.path.join(HERE, 'bl_plain.py'), '--', path, o], capture_output=True, text=True, errors='replace', creationflags=0x08000000)
    if r.returncode or not os.path.isfile(o): raise ModError('Blender could not open this compressed GLB: ' + (r.stderr or r.stdout)[-300:])
    return o


IMAGES = ('.png', '.tga', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.dds'); COLOR = r'(?i)(?<![a-z])(albd|albedo|alb|diffuse|diff|basecolou?r|base|colou?r|col|bc|d|tex|main)(?![a-z])'; NOT_COLOR = r'(?i)(?<![a-z])(nrml?|normal|nml|msk\d*|mask\d*|rough\w*|metal\w*|orm|ao|spec\w*|height|emi\w*)(?![a-z])'


def _texture_list(text, folder):
    """lines "material = file", or "material = file + file with transparency on top" -> {material: path}"""
    o = {}
    for l in text.splitlines():
        l = l.split('#')[0]
        if '=' not in l: continue
        m, fs = (x.strip() for x in l.split('=', 1)); im = None
        for f in fs.split('+'):
            q = os.path.join(folder, f.strip())
            if not os.path.isfile(q): raise ModError(f'Texture not found for the material "{m}": {f.strip()}')
            a = open_image(q).convert('RGBA'); im = a.convert('RGB') if im is None else Image.composite(a.convert('RGB').resize(im.size), im, a.getchannel('A').resize(im.size))
        o[m] = im
    return o


def _guess_textures(materials, files):
    """color image whose name shares a word with the material"""
    words = lambda x: {w for w in re.findall(r'[a-z]{3,}', x.lower())}; free = [f for f in files if not re.search(NOT_COLOR, os.path.basename(f).replace('_', ' '))]; free = [f for f in free if re.search(COLOR, os.path.basename(f).replace('_', ' '))] or free; o = {}
    for m in materials:
        best = max(free, key=lambda f: len(words(m) & words(os.path.splitext(os.path.basename(f))[0])), default=None)
        if best and words(m) & words(os.path.splitext(os.path.basename(best))[0]): o[m] = best
        elif len(free) == 1: o[m] = free[0]
    return o


def imported_glb(path, blender, log=print):
    """path of a .glb made from an .fbx, or from a .zip that holds an .fbx and its textures; made once and kept beside the previews.
    "<model>.textures.txt" next to the model, or textures.txt beside the .fbx, says which image belongs to which material when the file does not"""
    import json, zipfile
    from .writer import HERE
    if not blender: raise ModError('Blender is needed to open an .fbx model. Enter the location of blender.exe on the Inputs page.')
    side = os.path.splitext(path)[0] + '.textures.txt'; s = os.stat(path); extra = open(side, encoding='utf-8-sig').read() if os.path.isfile(side) else ''
    d = os.path.join(os.path.dirname(HERE), 'work', 'imported', hashlib.md5(f'2|{os.path.abspath(path)}|{s.st_size}|{s.st_mtime_ns}|{extra}'.encode()).hexdigest()); o = os.path.join(d, 'model.glb'); part = os.path.join(d, f'model.{os.getpid()}-{threading.get_ident()}.part.glb')
    if os.path.isfile(o): return o
    os.makedirs(d, exist_ok=True); fbx = path; root = os.path.dirname(os.path.abspath(path))
    if path.lower().endswith('.zip'):
        root = os.path.join(d, 'files')
        with zipfile.ZipFile(path) as z:
            for i in z.infolist():
                t = os.path.abspath(os.path.join(root, i.filename))
                if t.startswith(os.path.abspath(root) + os.sep) and not i.is_dir() and i.filename.lower().endswith(IMAGES + ('.fbx', '.txt')): z.extract(i, root)
        found = [os.path.join(a, f) for a, _, fs in os.walk(root) for f in fs if f.lower().endswith('.fbx')]
        if not found: raise ModError('This .zip holds no .fbx model.')
        fbx = max(found, key=os.path.getsize)
    files = []
    for a, ds, fs in os.walk(root):
        if a.count(os.sep) - root.count(os.sep) > 2: ds[:] = []
        files += [os.path.join(a, f) for f in fs if f.lower().endswith(IMAGES)]
    here = next((q for q in (os.path.join(os.path.dirname(fbx), 'textures.txt'),) if os.path.isfile(q)), None); text = extra or (open(here, encoding='utf-8-sig').read() if here else ''); by_name = {os.path.basename(f): f for f in files}
    text = '\n'.join(l.split('=', 1)[0] + '=' + '+'.join(by_name.get(os.path.basename(f.strip()), f) for f in l.split('=', 1)[1].split('+')) if '=' in l and not l.startswith('#') else l for l in text.splitlines())
    given = _texture_list(text, root); table = {}
    for k, (m, im) in enumerate(given.items()): q = os.path.join(d, f'texture_{k}.png'); im.save(q, compress_level=1); table[m] = q
    def run():
        j = os.path.join(d, f'textures.{os.getpid()}-{threading.get_ident()}.json'); json.dump(table, open(j, 'w', encoding='utf-8')); r = subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', os.path.join(HERE, 'bl_import.py'), '--', fbx, part, j], capture_output=True, text=True, encoding='utf-8', errors='replace', creationflags=0x08000000)
        if r.returncode or not os.path.isfile(part): raise ModError('Blender could not open this .fbx: ' + (r.stderr or r.stdout)[-300:])
        return [json.loads(l[9:]) for l in r.stdout.splitlines() if l.startswith('MATERIAL ')]
    bare = [m for m, has, set_ in run() if not has and not set_]
    if bare:
        guess = _guess_textures(bare, files)
        if guess:
            for m, f in guess.items(): q = os.path.join(d, f'guess_{len(table)}.png'); open_image(f).convert('RGB').save(q, compress_level=1); table[m] = q; log(f'Texture matched by name: {m} = {os.path.basename(f)}')
            run()
        rest = [m for m in bare if m not in guess]
        if rest: log('No texture found for: ' + ', '.join(rest) + f'. Write lines like "{rest[0]} = image.png" into {os.path.basename(side)} next to the model.')
    try: os.replace(part, o)
    except PermissionError:   # another OtoMod window has just finished the same model and is reading it
        if not os.path.isfile(o): raise
        os.remove(part)
    log('The .fbx model was converted for OtoMod'); return o   # a cancelled import leaves no half-finished model behind


def read_text(path):
    """text of an .ini in UTF-8, UTF-16 or an older Chinese, Japanese, Korean or Russian encoding; the right one is where the named files exist"""
    b = open(path, 'rb').read()
    if b[:2] in (b'\xff\xfe', b'\xfe\xff'): return b.decode('utf-16', 'ignore')
    try: return b.decode('utf-8-sig')
    except UnicodeDecodeError: pass
    best = b.decode('utf-8', 'ignore'); most = 0; d = os.path.dirname(os.path.abspath(path))
    for e in ('gb18030', 'cp932', 'cp949', 'big5', 'cp1251', 'cp1252'):
        try: t = b.decode(e)
        except UnicodeDecodeError: continue
        n = sum(not x.isascii() and os.path.isfile(os.path.join(d, x.strip())) for x in re.findall(r'(?mi)^\s*filename\s*=\s*(.+)$', t))
        if n > most: best, most = t, n
    return best
