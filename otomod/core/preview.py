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


def pose(R, limbs, head=()):
    """bone matrices of a pose. limbs: {part: [(axis, degrees), ...]} for thigh, calf, foot, upper_arm, forearm and hand, or {(part, side): ...}; degrees around z are mirrored for the right side. head: turns of neck and head"""
    T = R.T; n = R.nm; M = np.tile(np.eye(3), (n, 1, 1)); B = np.zeros((n, 3))
    def chain(tl, joint, put):
        R0, t0 = np.eye(3), np.zeros(3)
        for v, p, pt in zip(tl, joint, put):
            q = np.eye(3)
            for ax, d in pt: q = rotate(ax, d) @ q
            R1 = R0 @ q; t0 = R0 @ p + t0 - R1 @ p; R0 = R1
            for k in v: M[k], B[k] = R1, t0
    for sd, s in (('L', 1), ('R', -1)):
        m = A([s, 1, 1.]); v = lambda a: [R.v[a, sd]] if (a, sd) in R.v else []; jr = [q for t in R.fingers[sd].values() for q in t]; bt = R.v['helper', sd]; bs = [k for k in bt if abs(R.c[k][0]) < T['elbow'][0]]; bb = [k for k in bt if k not in bs]
        turn = lambda a: [({'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1]}[ax], d * (1 if ax == 'x' else s)) for ax, d in limbs.get((a, sd), limbs.get(a, ()))]
        chain([v('thigh'), v('calf'), v('foot') + v('toe')], [T['hip'] * m, T['knee'] * m, T['leg'] * m], [turn('thigh'), turn('calf'), turn('foot')])
        chain([v('upper_arm') + bs, v('forearm') + bb, v('hand') + jr], [T['shoulder'] * m, T['elbow'] * m, T['hand'] * m], [turn('upper_arm'), turn('forearm'), turn('hand')])
    if head:   # a covered neck has no bone of its own: then only the head turns, not the chest
        own = int(R.v['neck', '']) != int(R.v['chest', '']); h = [({'x': [1, 0, 0], 'y': [0, 1, 0], 'z': [0, 0, 1]}[ax], d / (1 + own)) for ax, d in head]; chain([[R.v['neck', '']], [R.v['head', '']]][1 - own:], [T['neck'], T['head']][1 - own:], [h, h][1 - own:])
        for i in getattr(R, 'head_chains', []): M[i], B[i] = M[R.v['head', '']], B[R.v['head', '']]   # hair bones hang from the head
    return M, B


def run_pose(R, sg=1):
    """a run: thighs 45 degrees forward and 28 back, arms swinging"""
    o = {'foot': [('x', 5)], 'forearm': [('x', -50)]}
    for sd, s in (('L', 1), ('R', -1)): mj = s == sg; o.update({('thigh', sd): [('x', -45 if mj else 28)], ('calf', sd): [('x', 40 if mj else 50)], ('upper_arm', sd): [('x', 30 if mj else -35), ('z', -22)]})
    return pose(R, o)


def test_poses(R):
    """poses in which faults show: both strides of a run, arms raised, sitting, looking aside"""
    return {'running': run_pose(R, 1), 'running, other leg': run_pose(R, -1), 'arms raised': pose(R, {'upper_arm': [('z', 75)], 'forearm': [('x', -25)]}), 'sitting': pose(R, {'thigh': [('x', -80)], 'calf': [('x', 80)]}), 'looking aside': pose(R, {}, [('y', 45), ('x', 12)])}


def move(P, i, w, M, B):
    """points moved by their bones"""
    o = np.zeros_like(P, float)
    for k in range(i.shape[1]): o += w[:, k, None] * (np.einsum('nab,nb->na', M[i[:, k]], P) + B[i[:, k]])
    return o
