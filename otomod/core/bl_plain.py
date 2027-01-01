"""Blender: write an uncompressed copy of a Draco-compressed GLB (arguments after --: input, output)."""
import bpy, sys
i, o = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=i, merge_vertices=False, bone_heuristic='BLENDER')
bpy.ops.export_scene.gltf(filepath=o, export_format='GLB', export_draco_mesh_compression_enable=False, export_animations=False, export_morph=False, export_vertex_color='NONE', export_normals=True, export_image_format='AUTO', export_def_bones=False)
