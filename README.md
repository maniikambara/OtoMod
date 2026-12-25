# OtoMod

OtoMod turns a rigged `.glb` character model into a Genshin Impact character mod for XXMI/GIMI. You give it the model and one existing mod for the character you want to replace. It fits the body, transfers bone weights, converts the textures and writes a finished mod zip.

It runs on your own computer and sends nothing to a server.

## What it does

- Recognises the model's bones and the character's skeleton, then fits the outfit, hair, hands and shoes to the character's body.
- Maps tails, skirts and long hair to the character's own physics bones where they exist.
- Creates Diffuse and LightMap textures between 1088 and 2048 px, matches the skin color, and moves eye makeup and face marks to the character's face.
- Orders triangles for faster drawing.
- Writes the `.ini` and a README, packs the zip, and opens it again to check that every file is there.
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

## Use

1. Double-click `OtoMod.bat`.
2. **Inputs**: choose the `.glb` model and the folder of the example mod, then enter the character names and the game the model comes from.
3. **Preview** shows the model and the example mod side by side. Drag to turn both, scroll to zoom, drag with the right button to move.
4. Press **Inspect model**. On **Model parts**, set weapons, effects and pets to "Do not use", and the face to "Face (texture only)".
5. Press **Build mod**. The zip is saved in the output folder.
6. Extract it into your GIMI Mods folder and press F10 in game. If something looks off, change a value under **Adjustments** and build again.

Always check the result in game. OtoMod cannot run the game, and its previews only approximate the game's shading.

Keyboard: Tab moves between controls, Enter or Space presses them, arrow keys move sliders, Home resets a slider, Ctrl+O opens a project and Ctrl+S saves it.

### What the inputs need

- **Model**: a `.glb` with bones, weights and textures. Bip001, ValveBiped, Mixamo, VRM and common Blender bone names are recognised.
- **Example mod**: a GIMI mod that replaces the whole body of the same character, with its `.ini`, `.buf`, `.ib` and texture files. All hashes come from it, so use one made for the outfit you want to replace.

## If the result is not right

| What you see | What to change |
|---|---|
| The game face pokes through the hair | Raise Head and hair size |
| The skirt cuts into the thighs | Lower Cloth sway |
| White cloth glares | Lower White brightness |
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

## Permissions and credits

No models, textures, game files or mods are included. Use only models and example mods you are allowed to use. The finished mod contains hashes, and often the neck and iris mesh and bone weights, from the example mod, so ask its author before you share the result, and credit both authors.

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang and others: the optional upscaler
- [GIMI](https://github.com/SilentNightSound/GI-Model-Importer) by SilentNightSound, and [XXMI](https://github.com/SpectrumQT/XXMI-Launcher) by SpectrumQT: the mod format and loader

OtoMod is an unofficial fan project. It is not affiliated with or endorsed by HoYoverse or any other game company.

## License

Copyright (C) 2026 the OtoMod author

OtoMod is free software under the [GNU General Public License v3.0](LICENSE). You may use, change and share it. If you share it or a changed version, you must share the source code under the same license. It comes without any warranty.

The license covers OtoMod's code only. It gives no rights to game characters, models, textures or example mods.
