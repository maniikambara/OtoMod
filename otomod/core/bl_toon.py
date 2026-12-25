"""Game-style render: two-step shading, normal map, metal sheen from the LightMap, outline from an inverted hull."""
import bpy, sys, json, numpy as np, math
from mathutils import Vector
S = json.load(open(sys.argv[sys.argv.index('--') + 1]))
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc = bpy.context.scene; sc.render.engine = 'BLENDER_EEVEE'; sc.eevee.taa_render_samples = S.get('aa', 16)
sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (*[c ** 2.2 for c in S['bg']], 1)
conv = lambda P: np.c_[P[:, 0], -P[:, 2], P[:, 1]]
LT = Vector(S.get('ray_light', (-.45, -.75, .55))).normalized()
def img(p, tint):
    i = bpy.data.images.load(p, check_existing=True); i.colorspace_settings.name = 'sRGB' if tint else 'Non-Color'; i.alpha_mode = 'CHANNEL_PACKED'; return i
def make_material(it):
    m = bpy.data.materials.new(it['name']); m.use_nodes = True; m.use_backface_culling = S['cull'] and not it.get('two_sided'); nt = m.node_tree; N = nt.nodes; N.clear(); L = nt.links
    def nd(t, **k):
        n = N.new(t); [setattr(n, a, b) for a, b in k.items()]; return n
    def mt(op, *a):
        n = nd('ShaderNodeMath', operation=op)
        for q, v in enumerate(a):
            if isinstance(v, (int, float)): n.inputs[q].default_value = v
            else: L.new(v, n.inputs[q])
        return n.outputs[0]
    def vm(op, a, b):
        n = nd('ShaderNodeVectorMath', operation=op)
        for q, v in enumerate((a, b)):
            if isinstance(v, (tuple, list, Vector)): n.inputs[q].default_value = v
            else: L.new(v, n.inputs[q])
        return n
    if it.get('png'): t = nd('ShaderNodeTexImage'); t.image = img(it['png'], True); col = t.outputs[0]
    else: t = nd('ShaderNodeRGB'); t.outputs[0].default_value = (*[c ** 2.2 for c in it['color']], 1); col = t.outputs[0]
    g = nd('ShaderNodeNewGeometry'); nr = g.outputs['Normal']
    if it.get('npng'):
        q = nd('ShaderNodeTexImage'); q.image = img(it['npng'], False); a = nd('ShaderNodeNormalMap'); a.inputs[0].default_value = it.get('normal_strength', 1.0); L.new(q.outputs[0], a.inputs[1]); nr = a.outputs[0]
    d = vm('DOT_PRODUCT', nr, LT).outputs['Value']; h = mt('ADD', mt('MULTIPLY', d, .5), .5); ao = 1.0
    if it.get('lpng'):
        q = nd('ShaderNodeTexImage'); q.image = img(it['lpng'], False); sp = nd('ShaderNodeSeparateColor'); L.new(q.outputs[0], sp.inputs[0]); lr, lg, lb = sp.outputs; h = mt('ADD', h, mt('MULTIPLY', mt('SUBTRACT', lg, .5), .55))
    vc = nd('ShaderNodeVertexColor', layer_name='ao'); sv = nd('ShaderNodeSeparateColor'); L.new(vc.outputs[0], sv.inputs[0]); h = mt('ADD', h, mt('MULTIPLY', mt('SUBTRACT', sv.outputs[0], 1.0), .5))
    k = nd('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); L.new(h, k.inputs[0]); k.inputs[1].default_value = .47; k.inputs[2].default_value = .53
    sh = it.get('shade', (.72, .70, .84)); mx = nd('ShaderNodeMix', data_type='RGBA'); L.new(k.outputs[0], mx.inputs[0]); mx.inputs[6].default_value = (*sh, 1); mx.inputs[7].default_value = (1, 1, 1, 1)
    ml = nd('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); ml.inputs[0].default_value = 1; L.new(col, ml.inputs[6]); L.new(mx.outputs[2], ml.inputs[7]); output = ml.outputs[2]
    if it.get('lpng'):
        H = vm('NORMALIZE', vm('ADD', g.outputs['Incoming'], LT).outputs[0], (0, 0, 0)).outputs[0]; s = mt('POWER', mt('MAXIMUM', vm('DOT_PRODUCT', nr, H).outputs['Value'], 0.0), 14.0); s = mt('MULTIPLY', mt('MULTIPLY', s, lb), mt('GREATER_THAN', lr, .55)); a = nd('ShaderNodeMix', data_type='RGBA', blend_type='ADD'); a.inputs[0].default_value = 1; c2 = nd('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY'); c2.inputs[0].default_value = 1; L.new(col, c2.inputs[6]); L.new(s, c2.inputs[7]); L.new(output, a.inputs[6]); L.new(c2.outputs[2], a.inputs[7]); output = a.outputs[2]
    e = nd('ShaderNodeEmission'); L.new(output, e.inputs[0]); o = nd('ShaderNodeOutputMaterial')
    if it.get('cutout'): tr = nd('ShaderNodeBsdfTransparent'); mm = nd('ShaderNodeMixShader'); L.new(mt('GREATER_THAN', t.outputs[1], .5), mm.inputs[0]); L.new(tr.outputs[0], mm.inputs[1]); L.new(e.outputs[0], mm.inputs[2]); L.new(mm.outputs[0], o.inputs[0])
    else: L.new(e.outputs[0], o.inputs[0])
    return m
def outline(it):
    m = bpy.data.materials.new('g' + it['name']); m.use_nodes = True; m.use_backface_culling = True; nt = m.node_tree; N = nt.nodes; N.clear(); L = nt.links; o = N.new('ShaderNodeOutputMaterial'); e = N.new('ShaderNodeEmission'); L.new(e.outputs[0], o.inputs[0]); mu = N.new('ShaderNodeMix'); mu.data_type = 'RGBA'; mu.blend_type = 'MULTIPLY'; mu.inputs[0].default_value = 1; mu.inputs[7].default_value = (*it.get('dark', (.10, .09, .13)), 1)
    if it.get('png'): t = N.new('ShaderNodeTexImage'); t.image = img(it['png'], True); L.new(t.outputs[0], mu.inputs[6])
    else: mu.inputs[6].default_value = (*[c ** 2.2 for c in it['color']], 1)
    L.new(mu.outputs[2], e.inputs[0]); return m
for it in S['items']:
    d = np.load(it['npz']); F = d['F']
    if len(F) == 0: continue
    u, inv = np.unique(F, return_inverse=True); F = inv.reshape(-1, 3); P = conv(d['P'][u]); U = d['UV'][u].copy(); U[:, 1] = 1 - U[:, 1]; NN = conv(d['N'][u]) if len(d['N']) else None; ao = d['ao'][u] if len(d['ao']) else np.ones(len(u)); lb = d['width'][u] if len(d['width']) else np.full(len(u), it.get('outline', .5))
    def mesh(P, F, mat, NN):
        m = bpy.data.meshes.new(it['name']); m.from_pydata(P.tolist(), [], F.tolist()); uv = m.uv_layers.new(); uv.data.foreach_set('uv', U[F.ravel()].astype('f4').ravel()); m.polygons.foreach_set('use_smooth', [True] * len(F)); ca = m.color_attributes.new('ao', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.c_[ao, ao, ao, np.ones(len(ao))].astype('f4').ravel())
        if NN is not None: m.normals_split_custom_set_from_vertices(NN.tolist())
        m.materials.append(mat); sc.collection.objects.link(bpy.data.objects.new(it['name'], m)); return m
    m = mesh(P, F, make_material(it), NN)
    if S.get('outline', 1) and lb.max() > 0:
        G = conv(d['G'][u]) if len(d['G']) else NN if NN is not None else np.array([v.normal[:] for v in m.vertices]); mesh(P + G * (lb * S.get('outline_scale', .0016))[:, None], F[:, ::-1], outline(it), None)
cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.clip_end = 100; sc.render.resolution_x, sc.render.resolution_y = S['size']; W, H = S['size']
for k, (nm, tg, az, el, h) in enumerate(S['views']):
    a, e = math.radians(az), math.radians(el); T = Vector((tg[0], -tg[2], tg[1])); dr = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))); D = 10
    if S.get('persp'): cam.data.type = 'PERSP'; cam.data.angle = math.radians(35); D = h / 2 / math.tan(math.radians(17.5)) * (1 if W >= H else 1); cam.data.sensor_fit = 'VERTICAL'
    else: cam.data.type = 'ORTHO'; cam.data.ortho_scale = h * max(1, W / H) if W >= H else h
    cam.location = T + dr * D; cam.rotation_euler = (-dr).to_track_quat('-Z', 'Y').to_euler(); cam.data.clip_start = .01
    sc.render.filepath = f"{S['out']}_{k}.png"; bpy.ops.render.render(write_still=True)
