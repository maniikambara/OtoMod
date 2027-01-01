"""Blender: turn an .fbx into the .glb that OtoMod reads (arguments after --: input, output, textures.json {material: image}). Skeletons split over several armatures are joined."""
import bpy, json, sys
i, o, t = sys.argv[sys.argv.index('--') + 1:]
textures = json.load(open(t, encoding='utf-8'))
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath=i, use_anim=False, ignore_leaf_bones=True)
arms = sorted((x for x in bpy.data.objects if x.type == 'ARMATURE'), key=lambda x: -len(x.data.bones))
if len(arms) > 1:   # a head or hair file with its own copy of the neck: join it and drop the copied bones
    main = arms[0]; known = {b.name for b in main.data.bones}; copies = []
    for k, a in enumerate(arms[1:]):
        for b in [b for b in a.data.bones if b.name in known]:
            n = b.name; b.name = f'copy{k}__{n}'; copies.append((b.name, n))   # the vertex groups are renamed with the bone
    bpy.ops.object.select_all(action='DESELECT')
    for a in arms: a.select_set(True)
    bpy.context.view_layer.objects.active = main; bpy.ops.object.join(); bpy.ops.object.mode_set(mode='EDIT'); e = main.data.edit_bones
    for c, n in copies:
        for q in e[c].children: q.use_connect = False; q.parent = e[n]
        e.remove(e[c])
    bpy.ops.object.mode_set(mode='OBJECT')
    for x in bpy.data.objects:
        if x.type != 'MESH': continue
        for c, n in copies:
            g = x.vertex_groups.get(c)
            if g is None: continue
            if n in x.vertex_groups:
                h = x.vertex_groups[n]
                for v in x.data.vertices:
                    for w in v.groups:
                        if w.group == g.index: h.add([v.index], w.weight, 'ADD')
                x.vertex_groups.remove(g)
            else: g.name = n
        for m in x.modifiers:
            if m.type == 'ARMATURE': m.object = main
        if x.parent is None or x.parent.type == 'ARMATURE': k = x.matrix_world.copy(); x.parent = main; x.matrix_world = k
for m in bpy.data.materials:
    has = next((n for n in (m.node_tree.nodes if m.node_tree else ()) if n.type == 'TEX_IMAGE' and n.image and n.image.has_data), None); f = textures.get(m.name)
    print('MATERIAL', json.dumps([m.name, bool(has), bool(f)]))
    if not f: continue
    m.use_nodes = True; k = m.node_tree; k.nodes.clear(); out = k.nodes.new('ShaderNodeOutputMaterial'); s = k.nodes.new('ShaderNodeBsdfPrincipled'); p = k.nodes.new('ShaderNodeTexImage'); p.image = bpy.data.images.load(f); k.links.new(p.outputs['Color'], s.inputs['Base Color']); k.links.new(s.outputs[0], out.inputs[0])
bpy.ops.export_scene.gltf(filepath=o, export_format='GLB', export_animations=False, export_morph=False, export_vertex_color='NONE', export_normals=True, export_image_format='AUTO', export_def_bones=False)
