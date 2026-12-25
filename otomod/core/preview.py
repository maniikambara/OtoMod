"""Preview renders through Blender: final result, source model and pose test."""
import json, os, subprocess, uuid
from PIL import Image
from .base import *
from .writer import HERE


def render(items, angles, output, tmp, blender, size=(560, 760), fields=4, bg=(.55, .66, .78)):
    t = uuid.uuid4().hex[:8]; sp = []; K = np.zeros((0, 3))
    for i, it in enumerate(items):
        if not len(it['F']): continue
        f = os.path.join(tmp, f'{t}_{i}.npz'); np.savez(f, P=it['P'], F=it['F'], UV=it['UV'], N=it.get('N', K), G=K, ao=it.get('ao', np.zeros(0)), width=it.get('width', np.zeros(0))); sp.append(dict(npz=f, name=str(i), color=list(it.get('color', (.8, .8, .8))), **{k: it[k] for k in ('png', 'shade', 'two_sided', 'outline') if k in it}))
    js = os.path.join(tmp, t + '.json'); json.dump(dict(items=sp, views=angles, size=size, cull=True, bg=bg, aa=8, out=os.path.join(tmp, t)), open(js, 'w')); r = subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1', '-P', os.path.join(HERE, 'bl_toon.py'), '--', js], capture_output=True, text=True, errors='replace', creationflags=0x08000000)
    if r.returncode: raise ModError('Blender failed to render: ' + (r.stderr or r.stdout)[-500:])
    ims = [Image.open(os.path.join(tmp, f'{t}_{k}.png')).convert('RGB') for k in range(len(angles))]; b = -(-len(ims) // fields); S = Image.new('RGB', (size[0] * min(fields, len(ims)), size[1] * b)); [S.paste(im, (k % fields * size[0], k // fields * size[1])) for k, im in enumerate(ims)]; S.save(output)
    for f in os.listdir(tmp):
        if f.startswith(t): os.remove(os.path.join(tmp, f))


def rotate(v, d): return axis_rotation(A(v, float), np.radians(d))


def axis_rotation(v, a): v = unit(v); K = A([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def run_pose(R, sg=1):
    """bone matrices for a run pose: thighs 45 degrees forward and 28 back, arms swinging"""
    T = R.T; X, Zs = [1, 0, 0], [0, 0, 1]; n = R.nm; M = np.tile(np.eye(3), (n, 1, 1)); B = np.zeros((n, 3))
    def chain(tl, joint, put):
        R0, t0 = np.eye(3), np.zeros(3)
        for v, p, pt in zip(tl, joint, put):
            q = np.eye(3)
            for ax, d in pt: q = rotate(ax, d) @ q
            R1 = R0 @ q; t0 = R0 @ p + t0 - R1 @ p; R0 = R1
            for k in v: M[k], B[k] = R1, t0
    for sd, s in (('L', 1), ('R', -1)):
        m = A([s, 1, 1.]); mj = s == sg; v = lambda a: [R.v[a, sd]] if (a, sd) in R.v else []; jr = [q for t in R.fingers[sd].values() for q in t]; bt = R.v['helper', sd]; bs = [k for k in bt if abs(R.c[k][0]) < T['elbow'][0]]; bb = [k for k in bt if k not in bs]
        chain([v('thigh'), v('calf'), v('foot') + v('toe')], [T['hip'] * m, T['knee'] * m, T['leg'] * m], [[(X, -45 if mj else 28)], [(X, 40 if mj else 50)], [(X, 5)]])
        chain([v('upper_arm') + bs, v('forearm') + bb, v('hand') + jr], [T['shoulder'] * m, T['elbow'] * m, T['hand'] * m], [[(X, 30 if mj else -35), (Zs, -22 * s)], [(X, -50)], []])
    return M, B
