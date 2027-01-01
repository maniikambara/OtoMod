# OtoMod

OtoMod turns a rigged `.glb` or `.fbx` character model into a Genshin Impact character mod for XXMI/GIMI. You give it the model and one existing mod for the character you want to replace. It fits the body, transfers bone weights, converts the textures and writes a finished mod zip.

It runs on your own computer and never uploads your files.

## What it does

- Recognises the model's bones and the character's skeleton, then fits the outfit, hair, hands and shoes to the character's body.
- Lets hair swing with the character's own hair bones, and tails with the character's tail, coat tails or skirt, where those bones exist.
- Uses the example mod's mesh first. When you have downloaded the original character files, they fill in what the example lacks, such as missing bones or hashes. The skin's shadow material and the iris position also come from them, so the neck and eyes fit the game's own face.
- Creates Diffuse and LightMap textures between 1088 and 2048 px, gives the character the model's own skin color, and moves eye makeup and face marks to the character's face.
- Tries the finished mesh in five poses (both strides of a run, raised arms, sitting, looking aside) and repairs weights where the mesh tears. The log gives the result as numbers.
- Orders triangles for faster drawing.
- Writes the `.ini` and a README, packs the zip, and opens it again to check the files, hashes, weights, mesh and texture formats.
- Shows previews: full body, head and a running pose.

The character's face shape is never changed. Only its texture is.

## Requirements

- Windows
- [Python](https://www.python.org/downloads/) with the libraries in `requirements.txt`
- [Blender](https://www.blender.org/download/), used for shading and previews
- [XXMI Launcher](https://github.com/SpectrumQT/XXMI-Launcher) with GIMI, to use the finished mod in game

Tested on Windows 11 with Python 3.14 and Blender 5.3. Other versions may work but were not tested.

## Install

1. Download or clone this repository.
2. In its folder, run:

   ```
   python -m pip install -r requirements.txt
   ```

3. Optional, for sharper textures: download [RealESRGAN_x4plus_anime_6B.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth) and put it in `otomod/weights`. Without it, small textures are enlarged by plain resizing. An NVIDIA card with the CUDA version of PyTorch makes this step faster.

4. Recommended: download the original files of the character you want to replace. In the `otomod` folder, run:

   ```
   python -m core.originals Sucrose
   ```

   Use `list` to see all names, or `all` to download everything (2.4 GB). The files come from [GI-Model-Importer-Assets](https://github.com/SilentNightSound/GI-Model-Importer-Assets) and are kept in `otomod/originals`. Some new characters are not in that collection.

## Use

1. Double-click `OtoMod.bat`.
2. **Inputs**: choose the model (`.glb`, `.fbx`, or a `.zip` with an `.fbx`) and the folder of the example mod, then enter the character names and the game the model comes from.
3. **Preview** shows the model and the example mod side by side. Drag to turn both, scroll to zoom, drag with the right button to move.
4. Press **Inspect model**. On **Model parts**, set weapons, effects and pets to "Do not use", and the face to "Face (texture only)".
5. Press **Build mod**. The zip is saved in the output folder.
6. Extract it into your GIMI Mods folder and press F10 in game. If something looks off, change a value under **Adjustments** and build again.

Always check the result in game. OtoMod cannot run the game, and its previews only approximate the game's shading.

Keyboard: Tab moves between controls, Enter or Space presses them, arrow keys move sliders, Home resets a slider, Ctrl+O opens a project and Ctrl+S saves it.

### What the inputs need

- **Model**: a `.glb` or `.fbx` with bones and weights, and with textures or plain material colors. Bip001, ValveBiped, Mixamo, VRM and common Blender bone names are recognised. Names of bones, meshes, materials and textures may be in English, Indonesian, Japanese (including MMD), Korean, Chinese or Russian. Draco-compressed files work too.
- An `.fbx` model, or a `.zip` with an `.fbx` and its textures, is converted through Blender the first time it is opened. If the file does not say which image belongs to which material, OtoMod matches them by name and lists the materials it could not match. Then write `<model name>.textures.txt` next to the model, one line per material: `common.0 = cloth_albedo.png`. Two images joined with `+` are laid over each other: `eye = white.png + iris.png`.
- Skeletons whose bones carry only numbers are recognised by where the bones stand.
- **Example mod**: a GIMI mod that replaces the whole body of the same character, with its `.ini`, `.buf`, `.ib` and texture files. The hashes come from it, so use one made for the outfit you want to replace. If it has no readable mesh and the original files are downloaded, those are used instead. Type the character's name in full so OtoMod can find them.

## If the result is not right

| What you see | What to change |
|---|---|
| The game face pokes through the hair | Raise Head and hair size |
| The skirt cuts into the thighs | Lower Cloth sway |
| The log reports stretched edges | Look at the running picture. Lower Cloth sway or Hair motion if the stretch shows |
| Hair or a tail moves too much, or cuts into the body | Lower Hair motion or Tail motion |
| White cloth glares | Lower White brightness |
| Colors too bright | Lower Overall brightness |
| Shadows look hard or cartoonish | Raise Soft shading, lower Outline thickness |
| Body skin differs from the face | Set Skin color, or raise Skin color range |
| Cloth turns skin colored | Lower Skin color range |
| The body is far too short or tall | Choose the Body type yourself |
| The model's weapon is attached | Set that part to "Do not use" |

## Not supported

- Other forms of a character, such as skill transformations
- Weapons, sprites, character wings and in-game toggle keys
- Parts whose coordinates are broken in the model file. OtoMod skips them and says so in the process log.
- Eye makeup, when the layout of a face texture is not recognised

## Without the window

From the `otomod` folder:

```
python -m core.engine projects/name.json build
```

Use `inspect` instead of `build` to only check a model. The project file is the one saved with Ctrl+S.

## Folders

- `otomod/gui.py`: the window
- `otomod/core/`: the engine
- `otomod/projects/`: your saved projects
- `otomod/work/`: previews, and backups of zips you built before
- `otomod/weights/`: the optional upscaler file
- `otomod/originals/`: the optional original character files

## Permissions and credits

No models, textures, game files or mods are included. Use only models and example mods you are allowed to use. The finished mod contains hashes, and often the neck and iris mesh and bone weights, from the example mod, so ask its author before you share the result, and credit both authors.

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang and others: the optional upscaler
- [GIMI](https://github.com/SilentNightSound/GI-Model-Importer) and [GI-Model-Importer-Assets](https://github.com/SilentNightSound/GI-Model-Importer-Assets) by SilentNightSound, and [XXMI](https://github.com/SpectrumQT/XXMI-Launcher) by SpectrumQT: the mod format, original character files and loader

OtoMod is an unofficial fan project. It is not affiliated with or endorsed by HoYoverse or any other game company.

## License

Copyright (C) 2026 the OtoMod author

OtoMod is free software under the [GNU General Public License v3.0](LICENSE). You may use, change and share it. If you share it or a changed version, you must share the source code under the same license. It comes without any warranty.

The license covers OtoMod's code only. It gives no rights to game characters, models, textures or example mods.
