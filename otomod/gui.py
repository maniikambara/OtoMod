"""OtoMod: builds Genshin character mods (XXMI/GIMI) from a .glb or .fbx model and one example mod, entirely on this computer."""
import glob, json, os, queue, re, subprocess, sys, threading, time, traceback
from tkinter import colorchooser, filedialog, messagebox

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import customtkinter as ctk
from PIL import Image

BACKGROUND, PANEL, TRACK = ('#f3f2ee', '#1d1f21'), ('#ffffff', '#27292c'), ('#d9d6cd', '#3a3d41')
TEXT, MUTED = ('#23241f', '#eceae4'), ('#5f6058', '#a9aaa4')
ACCENT, ACCENT_HOVER, ON_ACCENT = ('#9c3a22', '#e0805f'), ('#7f2d19', '#ea967a'), ('#ffffff', '#241712')
FIELD_BORDER, SELECTED, FOCUS = ('#85827a', '#84888e'), ('#e9b9a6', '#8a4632'), ('#23241f', '#f4f2ec')   # field border is at least 3:1 against the page; then the selected tab and the focus ring
CONTROL, CONTROL_HOVER = ('#e6e3db', '#383b3f'), ('#d8d4c9', '#454950')
VIEWS = {'model': 'Source model', 'example': 'Example mod'}
PROJECTS, WORK = os.path.join(HERE, 'projects'), os.path.join(HERE, 'work')
KINDS = {'body': 'Body and outfit', 'hair': 'Hair', 'accessory': 'Head accessory (rigid)', 'neck': 'Neck', 'face': 'Face (texture only)', 'skip': 'Do not use'}
BODY_TYPES = ('Automatic', 'Small female', 'Medium female', 'Tall female', 'Medium male', 'Tall male')
ORIGINS = ('Honor of Kings', 'Arena of Valor', 'Zenless Zone Zero', 'Honkai: Star Rail', 'Honkai Impact 3rd', 'Wuthering Waves')
TABS = ('Full body', 'Head', 'Run test', 'Process log')
# key, label, minimum, maximum, default, hint
SLIDERS = {
    'Shape': [('head', 'Head and hair size', .85, 1.15, 1, 'Raise it if the game face pokes through the hair.'), ('width', 'Torso width', .85, 1.15, 1, ''), ('arm', 'Arm thickness', .8, 1.2, 1, ''), ('leg', 'Leg thickness', .8, 1.2, 1, ''), ('shoe', 'Shoe size', .8, 1.2, 1, ''), ('heel', 'Heel height', .8, 1.3, 1, 'The soles stay on the ground.'), ('outline', 'Outline thickness', 0, 1.5, .9, '')],
    'Motion': [('hang', 'Hanging sleeves and hair', 0, 1, 1, 'Long sleeves and hair hang down naturally. 0 keeps the pose of the model.'), ('cloth_sway', 'Cloth sway', 0, .6, .25, 'Lower it if the skirt cuts into the thighs.'), ('hair_motion', 'Hair motion', 0, 1, .8, "Free hair swings with the character's own hair bones. 0 fixes it to the head."), ('tail_motion', 'Tail motion', 0, 1, .7, "A tail swings with the character's coat tails or skirt.")],
    'Texture': [('folds', 'Fold contrast', 0, 1.5, .8, ''), ('shadow', 'Corner shading', 0, 1, .55, ''), ('saturation', 'Color saturation', .7, 1.4, 1.05, ''), ('bloom', 'White brightness', .2, 1, .55, 'Lower it if whites glare in game.'), ('skin', 'Skin color range', .4, 2, 1, 'Raise it if some skin is not matched. Lower it if cloth changes too.'), ('hair_shine', 'Hair shine', 0, 1, .28, ''), ('makeup', 'Eye makeup and face marks', 0, 1.2, .9, ''), ('glint', 'White eye highlights', 0, 1, 1, 'Set to 0 to remove the white shapes from the irises.'), ('tone', 'Overall brightness', .7, 1.1, 1, 'Lower it for darker colors.'), ('soft', 'Soft shading', 0, 1, 0, 'Raise it for painted gradients instead of hard cartoon shadows.')]}


def ui_font(n, bold=False): return ctk.CTkFont('Segoe UI', n, 'bold' if bold else 'normal')


class App(ctk.CTk):
    def __init__(s):
        super().__init__(fg_color=BACKGROUND); s.title('OtoMod'); s._fit_window(); s.queue_out = queue.Queue(); s.job = None; s.cancelled = False; s.result = None; s.info = None; s.kind = []; s.previews = {}; s.proceed = False; s.skin = None; s.inspected_inputs = None; s.job_stage = ''; s.loaded = {}
        s.grid_columnconfigure(1, weight=1); s.grid_rowconfigure(0, weight=1); s._build_sidebar(); s.content = ctk.CTkFrame(s, fg_color='transparent'); s.content.grid(row=0, column=1, sticky='nsew', padx=24, pady=(20, 8)); s.content.grid_columnconfigure(0, weight=1); s.content.grid_rowconfigure(0, weight=1)
        s.pages = {'materials': s._build_materials(), 'preview': s._build_preview(), 'parts': s._parts(), 'adjust': s._build_adjust(), 'result': s._build_results()}; s._build_bottom_bar(); s.show('materials'); s.after(80, s._poll); s.protocol('WM_DELETE_WINDOW', s._close); s.after(200, s._check_tools)
        s.bind('<Control-s>', lambda e: s.save_project(True)); s.bind('<Control-o>', lambda e: s.load_project())

    def _fit_window(s):
        """keep the window on screen, centred, above the taskbar"""
        k = ctk.ScalingTracker.get_window_scaling(s); W, H = s.winfo_screenwidth(), s.winfo_screenheight(); w, h = min(1180, int(W / k) - 40), min(780, int(H / k) - 110); s.geometry(f'{w}x{h}+{int((W - w * k) / 2)}+{max(0, int((H - (h + 80) * k) / 2))}'); s.minsize(min(980, w), min(600, h))

    # ---------- shell
    def button(s, p, t, f, main=False, **k):
        return s._keyable(ctk.CTkButton(p, text=t, command=f, height=k.pop('height', 36), corner_radius=6, font=ui_font(13, main), fg_color=ACCENT if main else CONTROL, hover_color=ACCENT_HOVER if main else CONTROL_HOVER, text_color=ON_ACCENT if main else TEXT, text_color_disabled=MUTED, **k))

    def _keyable(s, b):
        """CustomTkinter buttons do not take focus; this makes them reachable with Tab and pressable with Enter or Space"""
        c = b._canvas; c.configure(takefocus=1); b.configure(cursor='hand2'); c.bind('<FocusIn>', lambda e: (b.configure(border_width=2, border_color=FOCUS), s._reveal(b)), add='+'); c.bind('<FocusOut>', lambda e: b.configure(border_width=0), add='+')
        for t in ('<Return>', '<space>'): c.bind(t, lambda e: b.invoke(), add='+')
        return b

    def focus_ring(s, p, make, keys, surface=BACKGROUND):
        """wrap a slider, menu, switch or tab bar in a focus ring; keys maps key presses to actions"""
        f = ctk.CTkFrame(p, fg_color='transparent', border_width=2, border_color=surface, corner_radius=5); f.grid_columnconfigure(0, weight=1); w = make(f); w.grid(row=0, column=0, sticky='ew', padx=3, pady=3); c = getattr(w, '_canvas', None) or w; c.configure(takefocus=1); f.content = w
        c.bind('<FocusIn>', lambda e: (f.configure(border_color=FOCUS), s._reveal(f)), add='+'); c.bind('<FocusOut>', lambda e: f.configure(border_color=surface), add='+')
        for t, action in keys.items(): c.bind(t, lambda e, action=action: (action(w), 'break')[1], add='+')
        return f

    def _reveal(s, w):
        """scroll the page so the focused control is visible"""
        p = w
        while p is not None and not hasattr(p, '_parent_canvas'): p = getattr(p, 'master', None)
        if p is None: return
        k = p._parent_canvas; a, t, H = w.winfo_rooty() - k.winfo_rooty(), w.winfo_height(), k.winfo_height(); content = max(p.winfo_height(), 1)
        if a < 0 or a + t > H: k.yview_moveto(max(0, (k.canvasy(0) + a - H / 3) / content))

    def label(s, p, t='', n=13, bold=False, redup=False, **k): return ctk.CTkLabel(p, text=t, font=ui_font(n, bold), text_color=MUTED if redup else TEXT, anchor=k.pop('anchor', 'w'), justify='left', **k)

    def _build_sidebar(s):
        f = ctk.CTkFrame(s, fg_color=PANEL, corner_radius=0, width=200); f.grid(row=0, column=0, rowspan=2, sticky='ns'); f.grid_propagate(False); f.grid_columnconfigure(0, weight=1); f.grid_rowconfigure(7, weight=1); s.label(f, 'OtoMod', 20, True).grid(row=0, column=0, sticky='w', padx=20, pady=(22, 18)); s.nav = {}
        for i, (k, t) in enumerate((('materials', 'Inputs'), ('preview', 'Preview'), ('parts', 'Model parts'), ('adjust', 'Adjustments'), ('result', 'Result'))):
            b = ctk.CTkButton(f, text=t, command=lambda k=k: s.show(k), anchor='w', height=38, corner_radius=6, font=ui_font(14), fg_color='transparent', hover_color=CONTROL, text_color=TEXT); s._keyable(b); b.grid(row=i + 1, column=0, sticky='ew', padx=10, pady=2); s.nav[k] = b
        s.button(f, 'Open project', s.load_project).grid(row=8, column=0, sticky='ew', padx=14, pady=4); s.button(f, 'Save project', lambda: s.save_project(True)).grid(row=9, column=0, sticky='ew', padx=14, pady=(4, 18))

    def _build_bottom_bar(s):
        f = ctk.CTkFrame(s, fg_color=PANEL, corner_radius=0, height=76); f.grid(row=1, column=1, sticky='ew'); f.grid_columnconfigure(0, weight=1); s.status = s.label(f, 'Fill in the inputs, then press Build mod.', 13, wraplength=470); s.status.grid(row=0, column=0, sticky='ew', padx=24, pady=(14, 2)); s.bar = ctk.CTkProgressBar(f, height=6, corner_radius=3, fg_color=TRACK, progress_color=ACCENT); s.bar.set(0); s.bar.grid(row=1, column=0, sticky='ew', padx=24, pady=(2, 16))
        s.b_cancel = s.button(f, 'Cancel', s.cancel_job, width=100); s.b_cancel.grid(row=0, column=1, rowspan=2, padx=4); s.b_inspect = s.button(f, 'Inspect model', lambda: s.start_job('inspect'), width=130); s.b_inspect.grid(row=0, column=2, rowspan=2, padx=4); s.b_build = s.button(f, 'Build mod', lambda: s.start_job('build'), True, width=130); s.b_build.grid(row=0, column=3, rowspan=2, padx=(4, 24)); s.b_cancel.configure(state='disabled')

    def show(s, k):
        for n, h in s.pages.items(): h.grid(row=0, column=0, sticky='nsew') if n == k else h.grid_forget()
        for n, b in s.nav.items(): b.configure(fg_color=CONTROL if n == k else 'transparent', font=ui_font(14, n == k))
        s.current = k; s.after(60, s._redraw); k == 'preview' and s._load_views()

    def _heading(s, h, t, d=''):
        s.label(h, t, 20, True).grid(row=0, column=0, columnspan=4, sticky='w')
        if d: s.label(h, d, 13, redup=True, wraplength=820).grid(row=1, column=0, columnspan=4, sticky='w', pady=(2, 14))

    # ---------- inputs page
    def _build_materials(s):
        h = ctk.CTkScrollableFrame(s.content, fg_color='transparent'); h.grid_columnconfigure(1, weight=1); s._heading(h, 'Inputs', 'The source model must be a .glb, or an .fbx (also inside a .zip), with bones and textures. The example mod is any GIMI mod folder for the Genshin character you are replacing; its hashes and bone weights are read from there.'); s.v = {}; s.fields = {}
        def add_row(r, k, t, choose=None, content='', score=None, helper=''):
            s.label(h, t, 13).grid(row=r, column=0, sticky='nw', pady=(10, 0), padx=(0, 18)); v = ctk.StringVar(value=content); s.v[k] = v; g = dict(height=36, corner_radius=6, border_width=1, border_color=FIELD_BORDER, fg_color=PANEL, text_color=TEXT, font=ui_font(13)); w = ctk.CTkComboBox(h, variable=v, values=list(score), button_color=CONTROL, button_hover_color=CONTROL_HOVER, dropdown_font=ui_font(13), **g) if score else ctk.CTkEntry(h, textvariable=v, **g); w.grid(row=r, column=1, sticky='ew', pady=(6, 0))
            if choose: s.button(h, 'Browse', choose, width=80).grid(row=r, column=2, padx=(8, 4), pady=(6, 0))
            b = s.label(h, helper, 12, redup=True, wraplength=640); helper and b.grid(row=r + 1, column=1, columnspan=2, sticky='w'); s.fields[k] = (w, b, helper, r + 1); v.trace_add('write', lambda *_: s._mark_field(k))
        add_row(2, 'model', 'Source model (.glb, .fbx, .zip)', lambda: s._browse('model')); add_row(4, 'example', 'Example mod folder', lambda: s._browse('example')); add_row(6, 'genshin', 'Genshin character', helper='The character being replaced, for example Kirara.'); add_row(8, 'mod', 'Mod character', helper='The character in the source model, for example Nekomiya.'); add_row(10, 'origin', "Model's game", content=ORIGINS[0], score=ORIGINS, helper='Used in the README title and copyright section.')
        add_row(12, 'output', 'Output folder', lambda: s._browse('output'), os.path.join(ROOT, 'output')); add_row(14, 'version', 'Version', content='V1'); add_row(16, 'changes', 'Change notes', helper='Written to the README. Separate items with semicolons.'); add_row(18, 'example_credit', 'Example mod author', helper='Name for the credits section. Optional.'); add_row(20, 'blender', 'Blender location', lambda: s._browse('blender')); return h

    def _mark_field(s, k, message=''):
        """flag a wrong field right below it; call without a message to clear the flag"""
        w, b, helper, r = s.fields[k]; w.configure(border_color=ACCENT if message else FIELD_BORDER, border_width=2 if message else 1); b.configure(text=message or helper, text_color=ACCENT if message else MUTED); b.grid(row=r, column=1, columnspan=2, sticky='w') if message or helper else b.grid_forget()

    def _browse(s, k):
        a = s.v[k].get(); d = os.path.dirname(a) if a else os.path.join(ROOT, dict(model='model', example='char').get(k, ''))
        if k == 'model': f = filedialog.askopenfilename(initialdir=d, filetypes=[('Model', '*.glb *.fbx *.zip')])
        elif k == 'blender': f = filedialog.askopenfilename(filetypes=[('blender.exe', 'blender.exe')])
        else: f = filedialog.askdirectory(initialdir=d)
        if f: s.v[k].set(os.path.normpath(f)); k == 'model' and not s.v['mod'].get() and s.v['mod'].set(re.sub(r'[_\W]+', ' ', os.path.splitext(os.path.basename(f))[0]).strip().title())

    # ---------- preview page
    def _build_preview(s):
        h = ctk.CTkFrame(s.content, fg_color='transparent'); h.grid_columnconfigure((0, 1), weight=1, uniform='view'); h.grid_rowconfigure(3, weight=1); s._heading(h, 'Preview', 'Drag to turn both characters, scroll to zoom, drag with the right button to move. On the keyboard: arrow keys turn, plus and minus zoom, Home resets.'); s.view = {}; s.camera = dict(turn=0., tilt=0., zoom=1., shift=[0., 0.]); s._still = None
        for i, (k, t) in enumerate(VIEWS.items()):
            gap = (0, 7) if i == 0 else (7, 0); s.label(h, t, 15, True).grid(row=2, column=i, sticky='w', padx=gap, pady=(0, 6))
            f = s.focus_ring(h, lambda f: ctk.CTkLabel(f, text='', font=ui_font(13), text_color=MUTED, fg_color=PANEL, corner_radius=8, wraplength=300), {'<Left>': lambda w: s._turn(-15), '<Right>': lambda w: s._turn(15), '<Up>': lambda w: s._turn(0, -10), '<Down>': lambda w: s._turn(0, 10), '<plus>': lambda w: s._zoom(1.2), '<equal>': lambda w: s._zoom(1.2), '<KP_Add>': lambda w: s._zoom(1.2), '<minus>': lambda w: s._zoom(1 / 1.2), '<KP_Subtract>': lambda w: s._zoom(1 / 1.2), '<Home>': lambda w: s._reset_view()}); f.grid(row=3, column=i, sticky='nsew', padx=gap); f.grid_rowconfigure(0, weight=1); w = f.content; w.grid(sticky='nsew'); w.configure(cursor='fleur')
            c = s.label(h, '', 12, redup=True, wraplength=380); c.grid(row=4, column=i, sticky='nw', padx=gap, pady=(6, 0)); s.view[k] = dict(widget=w, caption=c, scene=None, loaded=None, process=None)
            w.bind('<ButtonPress>', s._grab_view); w.bind('<B1-Motion>', lambda e: s._drag_view(e)); w.bind('<B3-Motion>', lambda e: s._drag_view(e, True)); w.bind('<MouseWheel>', lambda e: s._zoom(1.15 ** (e.delta / 120)))
        f = ctk.CTkFrame(h, fg_color='transparent'); f.grid(row=5, column=0, columnspan=2, sticky='w', pady=(10, 4)); [s.button(f, t, lambda d=d: s._face_view(d), width=80).pack(side='left', padx=(0, 8)) for t, d in (('Front', 0), ('Side', 90), ('Back', 180))]; s.button(f, 'Reset view', s._reset_view, width=100).pack(side='left'); return h

    def _load_views(s):
        """read each input in its own process; an input that has not changed is not read again"""
        for k, v in s.view.items():
            f = s.v[k].get().strip(); ready = os.path.isfile(f) if k == 'model' else os.path.isdir(f)
            if not ready: v['process'] and v['process'].kill(); v.update(scene=None, loaded=None, process=None); v['caption'].configure(text=''); s._view_text(k, {'model': 'Choose a source model on the Inputs page.', 'example': 'Choose an example mod folder on the Inputs page.'}[k]); continue
            from core.viewer import cache_file
            folder = os.path.join(WORK, 'previews'); os.makedirs(folder, exist_ok=True); c = cache_file(k, f, folder)
            if v['loaded'] == c: continue
            v['process'] and v['process'].kill(); v.update(scene=None, loaded=c, process=None); v['caption'].configure(text=''); s._view_text(k, f'Reading the {VIEWS[k].lower()}. Large files take about ten seconds.')
            if not os.path.isfile(c):
                py = os.path.join(os.path.dirname(sys.executable), 'python.exe'); py = py if os.path.isfile(py) else sys.executable; v['process'] = subprocess.Popen([py, '-X', 'utf8', '-m', 'core.viewer', k, f, c], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8', errors='replace', creationflags=0x08000000)
            s.after(60, lambda k=k, c=c: s._wait_view(k, c))

    def _wait_view(s, k, c):
        v = s.view[k]; p = v['process']
        if v['loaded'] != c: return
        if p and p.poll() is None: s.after(150, lambda: s._wait_view(k, c)); return
        v['process'] = None
        if p and p.returncode: v['loaded'] = None; s._view_text(k, (p.stdout.read().strip().splitlines() or ['This file could not be read.'])[-1]); return
        try:
            from core.viewer import Scene, njit
            if njit is None: raise RuntimeError('The preview needs the numba package: pip install numba')
            v['scene'] = Scene(c); v['caption'].configure(text=v['scene'].title + ('. The face is part of the game, so it is not in the mod.' if k == 'example' else '')); s._trim_views(); s._draw_view(k)
        except Exception as e: v['loaded'] = None; s._view_text(k, f'The preview could not be shown: {e}')

    def _trim_views(s, keep=12):
        """keep only the newest preview files"""
        f = sorted(glob.glob(os.path.join(glob.escape(os.path.join(WORK, 'previews')), '*.npz')), key=os.path.getmtime, reverse=True); shown = {v['loaded'] for v in s.view.values()}
        for x in f[keep:]:
            try: x in shown or os.remove(x)
            except OSError: pass

    def _view_text(s, k, t): s.view[k]['widget'].configure(image=None, text=t)

    def _draw_view(s, k, smooth=True):
        v = s.view[k]; w = v['widget']; q = s._scaling(); W, H = int(w.winfo_width() - 12 * q), int(w.winfo_height() - 12 * q)
        if v['scene'] is None or W < 50 or H < 50: return
        c = s.camera; bg = PANEL[ctk.get_appearance_mode() == 'Dark']; im = v['scene'].render(W, H, c['turn'], c['tilt'], c['zoom'], c['shift'], [int(bg[i:i + 2], 16) for i in (1, 3, 5)], smooth); p = ctk.CTkImage(im, size=(W / q, H / q)); w.configure(image=p, text=''); w.photo = p

    def _move_view(s):
        """a quick picture while moving, a smooth one when it stops"""
        if s._still: s.after_cancel(s._still)
        [s._draw_view(k, False) for k in VIEWS]; s._still = s.after(180, s._settle_view)

    def _settle_view(s): s._still = None; s.current == 'preview' and [s._draw_view(k) for k in VIEWS]

    def _grab_view(s, e): s._mouse = (e.x_root, e.y_root); e.widget.focus_set()

    def _drag_view(s, e, move=False):
        x, y = e.x_root - s._mouse[0], e.y_root - s._mouse[1]; s._mouse = (e.x_root, e.y_root); c = s.camera; h = max(200, s.view['model']['widget'].winfo_height())
        if move: c['shift'][0] += x / h / c['zoom']; c['shift'][1] -= y / h / c['zoom']; s._move_view()
        else: s._turn(x * .5, y * .4)

    def _turn(s, a, b=0): c = s.camera; c['turn'] = (c['turn'] + a) % 360; c['tilt'] = min(85, max(-85, c['tilt'] + b)); s._move_view()

    def _zoom(s, f): s.camera['zoom'] = min(15, max(.5, s.camera['zoom'] * f)); s._move_view()

    def _face_view(s, d): s.camera.update(turn=float(d), tilt=0.); s._move_view()

    def _reset_view(s): s.camera.update(turn=0., tilt=0., zoom=1., shift=[0., 0.]); s._move_view()

    # ---------- parts page
    def _parts(s):
        h = ctk.CTkFrame(s.content, fg_color='transparent'); h.grid_columnconfigure(0, weight=3); h.grid_columnconfigure(1, weight=2); h.grid_rowconfigure(2, weight=1); s._heading(h, 'Model parts', 'The kind of each part is guessed from its bones and name. Change it if it is wrong, for example set an attached weapon to "Do not use".')
        s.source_view = ctk.CTkLabel(h, text='Press Inspect model to see the list of parts.', font=ui_font(13), text_color=MUTED, fg_color=PANEL, corner_radius=8); s.source_view.grid(row=2, column=0, sticky='nsew', padx=(0, 14)); k = ctk.CTkFrame(h, fg_color='transparent'); k.grid(row=2, column=1, sticky='nsew'); k.grid_columnconfigure(0, weight=1); k.grid_rowconfigure(5, weight=1); s.bones_text = s.label(k, '', 12, redup=True, wraplength=340); s.bones_text.grid(row=0, column=0, sticky='w')
        s.v['body_type'] = ctk.StringVar(value='Automatic'); s.label(k, 'Body type', 13).grid(row=1, column=0, sticky='w', pady=(8, 2)); s._option_menu(k, s.v['body_type'], BODY_TYPES).grid(row=2, column=0, sticky='ew'); s.v['face'] = ctk.StringVar(value='Automatic'); s.label(k, 'Base face texture', 13).grid(row=3, column=0, sticky='w', pady=(8, 2)); s.face_menu = s._option_menu(k, s.v['face'], ['Automatic']); s.face_menu.grid(row=4, column=0, sticky='ew'); s.part_list = ctk.CTkScrollableFrame(k, fg_color=PANEL, corner_radius=8); s.part_list.grid(row=5, column=0, sticky='nsew', pady=(12, 0)); s.part_list.grid_columnconfigure(0, weight=1); return h

    def _option_menu(s, p, v, content, surface=BACKGROUND):
        choose = lambda w: w._open_dropdown_menu(); return s.focus_ring(p, lambda f: ctk.CTkOptionMenu(f, variable=v, values=list(content), height=34, corner_radius=6, fg_color=CONTROL, button_color=CONTROL_HOVER, button_hover_color=CONTROL_HOVER, text_color=TEXT, font=ui_font(13), dropdown_font=ui_font(13), dynamic_resizing=False), {'<Return>': choose, '<space>': choose, '<Down>': choose}, surface)

    def _fill_parts(s, r, kind=None):
        s.info = r; [w.destroy() for w in s.part_list.winfo_children()]; s.kind = []; s.bones_text.configure(text=f'Detected body type: {r["body_type"]}. Example mod components: {", ".join(r["components"])}.'); s.face = {os.path.basename(f): f for f in r['face']}; s.face_menu.content.configure(values=['Automatic', *s.face]); s.v['face'].get() in s.face or s.v['face'].set('Automatic')
        for i, b in enumerate(r['parts']):
            v = ctk.StringVar(value=KINDS[(kind or [x['kind'] for x in r['parts']])[i]]); s.kind.append(v); s.label(s.part_list, b['name'][:44], 13, wraplength=300).grid(row=3 * i, column=0, sticky='w', padx=8, pady=(10, 0)); s.label(s.part_list, f'{b["triangles"]:,} triangles', 12, redup=True).grid(row=3 * i + 1, column=0, sticky='w', padx=8); s._option_menu(s.part_list, v, KINDS.values(), PANEL).grid(row=3 * i + 2, column=0, sticky='ew', padx=8, pady=(2, 4))
        s.inspected_inputs = s._fingerprint(); s._load_preview('source', r['preview'])

    def _fingerprint(s):
        f = s.v['model'].get(); return f, s.v['example'].get(), (os.path.getmtime(f), os.path.getsize(f)) if os.path.isfile(f) else None

    # ---------- adjustments page
    def _build_adjust(s):
        h = ctk.CTkScrollableFrame(s.content, fg_color='transparent'); h.grid_columnconfigure(1, weight=1); s._heading(h, 'Adjustments', 'The defaults come from earlier mods. Leave them for the first build, then change them after seeing the result in game. On the keyboard, arrow keys move a slider and Home resets it.'); s.g = {}; r = 2
        for group, content in SLIDERS.items():
            s.label(h, group, 15, True).grid(row=r, column=0, sticky='w', pady=(14, 4)); r += 1
            for k, t, a, b, d, helper in content:
                v = ctk.DoubleVar(value=d); s.g[k] = v; s.label(h, t, 13).grid(row=r, column=0, sticky='w', padx=(0, 18), pady=5); nudge = lambda n, a=a, b=b, v=v: lambda w: v.set(round(min(b, max(a, v.get() + n)), 2)); s.focus_ring(h, lambda f, a=a, b=b, v=v: ctk.CTkSlider(f, from_=a, to=b, variable=v, number_of_steps=round((b - a) * 100), height=18, fg_color=TRACK, progress_color=ACCENT, button_color=ACCENT, button_hover_color=ACCENT_HOVER), {'<Left>': nudge(-.01), '<Right>': nudge(.01), '<Prior>': nudge(.1), '<Next>': nudge(-.1), '<Home>': lambda w, d=d, v=v: v.set(d)}).grid(row=r, column=1, sticky='ew'); n = s.label(h, '', 13, width=52, anchor='e'); n.grid(row=r, column=2, padx=8); f = lambda *_, v=v, n=n: n.configure(text=f'{v.get() * 100:.0f}%'); v.trace_add('write', f); f(); s.label(h, helper, 12, redup=True, width=290).grid(row=r, column=3, sticky='w'); r += 1
        s.v_metal = ctk.BooleanVar(value=True); s.focus_ring(h, lambda f: ctk.CTkSwitch(f, text='Give gold colors a metallic sheen', variable=s.v_metal, font=ui_font(13), text_color=TEXT, progress_color=ACCENT, fg_color=FIELD_BORDER), {'<space>': lambda w: w.toggle(), '<Return>': lambda w: w.toggle()}).grid(row=r, column=0, columnspan=2, sticky='w', pady=(12, 4)); r += 1; f = ctk.CTkFrame(h, fg_color='transparent'); f.grid(row=r, column=0, columnspan=4, sticky='w', pady=(10, 20)); s.b_skin = s.button(f, 'Skin color: automatic', s._pick_skin, width=190); s.b_skin.pack(side='left'); s.button(f, 'Reset to defaults', s._reset_defaults, width=160).pack(side='left', padx=10); return h

    def _pick_skin(s):
        c = colorchooser.askcolor(s.skin and '#%02x%02x%02x' % tuple(s.skin), title='Skin color')[0]; s._set_skin([int(x) for x in c] if c else None)

    def _set_skin(s, c): s.skin = c; s.b_skin.configure(text='Skin color: ' + ('#%02x%02x%02x' % tuple(c) if c else 'automatic'))

    def _reset_defaults(s): [s.g[k].set(d) for i in SLIDERS.values() for k, _, _, _, d, _ in i]; s.v_metal.set(True); s._set_skin(None)

    # ---------- result page
    def _build_results(s):
        h = ctk.CTkFrame(s.content, fg_color='transparent'); h.grid_columnconfigure(0, weight=1); h.grid_rowconfigure(2, weight=1); s._heading(h, 'Result'); s.b_tabs = s.focus_ring(h, lambda f: ctk.CTkSegmentedButton(f, values=list(TABS), command=lambda _: s._redraw(), font=ui_font(13), fg_color=CONTROL, unselected_color=CONTROL, unselected_hover_color=CONTROL_HOVER, selected_color=SELECTED, selected_hover_color=SELECTED, text_color=TEXT), {'<Left>': lambda w: s._cycle_tab(-1), '<Right>': lambda w: s._cycle_tab(1)}); s.tab_bar = s.b_tabs.content; s.tab_bar.set(TABS[0]); s.b_tabs.grid(row=1, column=0, sticky='w', pady=(10, 10))
        s.result_view = ctk.CTkLabel(h, text='No result yet. Press Build mod.', font=ui_font(13), text_color=MUTED, fg_color=PANEL, corner_radius=8); s.result_view.grid(row=2, column=0, sticky='nsew'); s.log = ctk.CTkTextbox(h, font=ctk.CTkFont('Consolas', 13), fg_color=PANEL, text_color=TEXT, corner_radius=8, wrap='word', state='disabled'); s.result_text = s.label(h, '', 13, wraplength=860); s.result_text.grid(row=3, column=0, sticky='w', pady=(10, 0)); f = ctk.CTkFrame(h, fg_color='transparent'); f.grid(row=4, column=0, sticky='w', pady=(8, 4)); s.b_folder = s.button(f, 'Open output folder', s._open_folder, width=150); s.b_folder.pack(side='left'); s.b_folder.configure(state='disabled'); return h

    def _cycle_tab(s, n): s.tab_bar.set(TABS[(TABS.index(s.tab_bar.get()) + n) % len(TABS)]); s._redraw()

    def _open_folder(s):
        if s.result and os.path.isfile(s.result['zip']): subprocess.Popen(['explorer', '/select,', os.path.normpath(s.result['zip'])])

    def _load_preview(s, k, f):
        try: s.previews[k] = Image.open(f).convert('RGB'); s.previews[k].load()
        except OSError: s.previews.pop(k, None)
        s._redraw()

    def _redraw(s):
        """fit the preview image to the window"""
        def fit(w, k):
            im = s.previews.get(k); W, H = (w.winfo_width() / s._scaling() - 16, w.winfo_height() / s._scaling() - 16)
            if im is None: w.configure(image=None); return
            if W < 50 or H < 50: return
            f = min(W / im.width, H / im.height); c = ctk.CTkImage(im, size=(int(im.width * f), int(im.height * f))); w.configure(image=c, text=''); w.photo = c
        if s.current == 'parts': fit(s.source_view, 'source')
        if s.current == 'preview': [s._draw_view(k) for k in VIEWS]
        if s.current == 'result':
            p = s.tab_bar.get()
            if p == 'Process log': s.result_view.grid_forget(); s.log.grid(row=2, column=0, sticky='nsew')
            else: s.log.grid_forget(); s.result_view.grid(row=2, column=0, sticky='nsew'); s.update_idletasks(); fit(s.result_view, p)

    def _scaling(s): return ctk.ScalingTracker.get_window_scaling(s)

    # ---------- project
    def collect_project(s):
        from core.engine import safe_name
        p = {k: s.v[k].get().strip() for k in ('model', 'example', 'genshin', 'mod', 'origin', 'output', 'version', 'example_credit', 'blender')}; same = bool(s.loaded) and all(s.loaded.get(k) == p[k] for k in ('mod', 'genshin')); p['name'] = s.loaded.get('name') if same and s.loaded.get('name') else safe_name(p);   # an opened project keeps its own name
        p['changes'] = [x.strip() for x in s.v['changes'].get().split(';') if x.strip()]; p['body_type'] = '' if s.v['body_type'].get() == 'Automatic' else s.v['body_type'].get(); p['work'] = os.path.join(WORK, p['name']); p['settings'] = {k: round(v.get(), 3) for k, v in s.g.items()} | {'metal': s.v_metal.get()}
        if same: p |= {k: s.loaded[k] for k in ('features', 'history') if k in s.loaded}   # README text that has no field in the GUI
        if same: p['settings'] = {k: v for k, v in s.loaded.get('settings', {}).items() if k not in s.g and k not in ('metal', 'skin_color', *(['base_face'] if s.info or s.loaded.get('example') != p['example'] else []))} | p['settings']   # settings without a slider
        if s.skin: p['settings']['skin_color'] = s.skin
        w = s.v['face'].get()
        if s.info and w in s.face:
            old = s.loaded.get('settings', {}).get('base_face', '') if same else ''; p['settings']['base_face'] = old if os.path.basename(old) == w and os.path.isfile(old) and not os.path.isfile(s.face[w]) else s.face[w]   # the example folder was moved since the parts were listed
        if s.info and s.inspected_inputs == s._fingerprint(): p['kind'] = [next(k for k, t in KINDS.items() if t == v.get()) for v in s.kind]; p['info'] = s.info
        return p

    def _validate(s, p):
        """flag every field that needs fixing; returns a summary for the bottom bar, or None when ready"""
        e = {}; [s._mark_field(k) for k in s.fields]; latin = lambda x: re.search(r'[A-Za-z0-9]', x)
        if not p['model']: e['model'] = 'Choose a .glb or .fbx model, or a .zip with an .fbx and its textures.'
        elif not p['model'].lower().endswith(('.glb', '.fbx', '.zip')) or not os.path.isfile(p['model']): e['model'] = 'This model file was not found. Press Browse to locate it.'
        if not p['example']: e['example'] = 'Choose an example mod folder.'
        elif not os.path.isdir(p['example']): e['example'] = 'This folder was not found. Press Browse to locate it.'
        elif not glob.glob(os.path.join(glob.escape(p['example']), '**', '*.ini'), recursive=True): e['example'] = 'This folder has no .ini file, so it is not a GIMI mod.'
        if not latin(p['genshin']): e['genshin'] = "Enter the Genshin character's name in Latin letters."
        if not latin(p['mod']): e['mod'] = "Enter the mod character's name in Latin letters."
        if p['blender'] and not os.path.isfile(p['blender']): e['blender'] = 'blender.exe was not found at this location.'
        if not e: return None
        [s._mark_field(k, t) for k, t in e.items()]; s.show('materials'); w = s.fields[next(iter(e))][0]; w._entry.focus_set(); s._reveal(w); return f'{len(e)} fields need fixing.' if len(e) > 1 else next(iter(e.values()))

    def save_project(s, ask=False):
        p = s.collect_project(); e = s._validate(p)
        if e: ask and s._set_status(e, True); return None
        os.makedirs(PROJECTS, exist_ok=True); f = os.path.join(PROJECTS, p['name'] + '.json'); json.dump(p, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); ask and s._set_status(f'Project saved: {os.path.basename(f)}'); return f

    def load_project(s, f=None):
        if s.job: return s._set_status('Wait for the job to finish or cancel it first.', True)
        f = f or filedialog.askopenfilename(initialdir=PROJECTS, filetypes=[('OtoMod project', '*.json')])
        if not f: return
        try: p = json.load(open(f, encoding='utf-8'))
        except (OSError, ValueError): return s._set_status('The project file could not be read.', True)
        s.loaded = p; [s.v[k].set(p[k]) for k in ('model', 'example', 'genshin', 'mod', 'origin', 'output', 'version', 'example_credit', 'blender') if p.get(k)]; s.v['changes'].set('; '.join(p.get('changes', []))); s.v['body_type'].set(p.get('body_type') or 'Automatic'); s._reset_defaults(); a = p.get('settings', {}); [v.set(a[k]) for k, v in s.g.items() if k in a]; s.v_metal.set(a.get('metal', True)); s._set_skin(a.get('skin_color')); s.info = None; s.kind = []; [w.destroy() for w in s.part_list.winfo_children()]; s.previews.pop('source', None)
        if p.get('info'): s.v['face'].set(os.path.basename(a.get('base_face', 'Automatic'))); s._fill_parts(p['info'], p.get('kind'))
        s._set_status(f'Project opened: {os.path.basename(f)}'); s.show('materials')

    # ---------- jobs
    def _check_tools(s):
        from core.engine import find_blender
        b = s.v['blender'].get() or find_blender() or ''; s.v['blender'].set(b)
        if not b: s._set_status('Blender was not found. Install it or enter its location on the Inputs page.', True)

    def _set_status(s, t, wrong=False): s.status.configure(text=t, text_color=ACCENT if wrong else TEXT)

    def _append_log(s, t): s.log.configure(state='normal'); s.log.insert('end', t + '\n'); s.log.see('end'); s.log.configure(state='disabled')

    def start_job(s, stage):
        if s.job: return
        p = s.collect_project(); e = s._validate(p)
        if e: return s._set_status(e, True)
        z = os.path.join(p['output'] or os.path.join(ROOT, 'output'), p['name'] + '.zip')
        if stage == 'build' and os.path.isfile(z) and not messagebox.askyesno('Replace the old result?', f'{os.path.basename(z)} is already in the output folder.\n\nRebuild and replace it? The old zip is first copied to\n{os.path.join(p["work"], "backups")}', parent=s): return
        f = s.save_project(); s.cancelled = False; s.job_stage = stage; s.log.configure(state='normal'); s.log.delete('1.0', 'end'); s.log.configure(state='disabled')
        if stage == 'build': s.result = None; s.b_folder.configure(state='disabled'); s.result_text.configure(text=''); [s.previews.pop(k, None) for k in ('Full body', 'Head', 'Run test')]; s.result_view.configure(image=None, text='Building.'); s.tab_bar.set('Process log'); s.show('result')
        if stage == 'inspect': s.previews.pop('source', None); s.source_view.configure(image=None, text='Inspecting the model.'); s.show('parts')
        s._set_busy(True); s.started = time.time(); s.step = 'Starting'; s.bar.set(0); py = os.path.join(os.path.dirname(sys.executable), 'python.exe'); py = py if os.path.isfile(py) else sys.executable
        s.job = subprocess.Popen([py, '-X', 'utf8', '-m', 'core.engine', f, stage], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', creationflags=0x08000000); threading.Thread(target=s._read, args=(s.job,), daemon=True).start()

    def _read(s, pr):
        for b in pr.stdout: s.queue_out.put(b.rstrip('\n'))
        s.queue_out.put(('end', pr.wait()))

    def _poll(s):
        try:
            while True:
                b = s.queue_out.get_nowait()
                if isinstance(b, tuple): s._finished(b[1]); continue
                try: j = json.loads(b); j['j']
                except (ValueError, KeyError, TypeError): b.strip() and s._append_log(b); continue
                if j['j'] == 'progress': s.bar.set(j['f']); s.step = j['t']; s._append_log('> ' + j['t'])
                elif j['j'] == 'log': s._append_log('  ' + j['t'])
                elif j['j'] == 'error': s.error = j['t']; s._append_log('FAILED: ' + j['t'] + ('\n' + j['details'] if j.get('details') else ''))
                elif j['j'] == 'result': s._receive(j)
        except queue.Empty: pass
        except Exception: s._append_log(traceback.format_exc())
        if s.job and not s.cancelled: d = int(time.time() - s.started); s._set_status(f'{s.step} ({d // 60}:{d % 60:02d})')
        s.after(80, s._poll)

    def _receive(s, r):
        if s.job_stage == 'inspect': s._fill_parts(r); s.show('parts'); return
        s.result = r
        if not r['preview']: s.result_view.configure(text='The mod is ready, but its pictures could not be rendered. See Process log.')
        [s._load_preview(k, f) for k, f in zip(('Full body', 'Head', 'Run test'), r['preview'])]; i = r['info']; s.result_text.configure(text=f'{os.path.normpath(r["zip"])}\n{str(i["MB"]).replace(".", ",")} MB, {i["files"]} files, zip contents verified. Press F10 in game after extracting. You still need to check the look in game yourself.'); s.b_folder.configure(state='normal'); s.tab_bar.set('Full body'); s.show('result')

    def _finished(s, exit_code):
        s.job = None; s._set_busy(False)
        if s.cancelled: s.bar.set(0); s._set_status('Cancelled. The old result was not changed.')
        elif exit_code: s.bar.set(0); s._set_status(getattr(s, 'error', None) or 'The job stopped. See Process log.', True); s.tab_bar.set('Process log'); s.show('result')
        else: s.bar.set(1); s._set_status('The mod is ready.' if s.job_stage == 'build' else "Inspection done. Check each part's kind, then press Build mod.")
        if (s.cancelled or exit_code) and s.job_stage == 'inspect' and 'source' not in s.previews: s.source_view.configure(text='Inspection did not finish. Press Inspect model to try again.')
        if (s.cancelled or exit_code) and s.job_stage == 'build': s.result_view.configure(text='No result yet. Press Build mod.')
        s.error = None

    def _set_busy(s, y): s.b_build.configure(fg_color=CONTROL if y else ACCENT); [b.configure(state='disabled' if y else 'normal') for b in (s.b_inspect, s.b_build)]; s.b_cancel.configure(state='normal' if y else 'disabled')

    def cancel_job(s):
        """stop the worker process and the Blender it started"""
        if s.job: s.cancelled = True; subprocess.run(['taskkill', '/F', '/T', '/PID', str(s.job.pid)], capture_output=True, creationflags=0x08000000)

    def _close(s):
        if s.job and not messagebox.askyesno('Close OtoMod?', 'A mod is being built. Stop it and close?', parent=s): return
        s.cancel_job(); [v['process'] and v['process'].kill() for v in s.view.values()]; s.destroy()


if __name__ == '__main__':
    os.makedirs(WORK, exist_ok=True); ctk.set_appearance_mode('system'); a = App(); len(sys.argv) > 1 and os.path.isfile(sys.argv[1]) and a.after(300, lambda: a.load_project(sys.argv[1])); a._resize_timer = None
    def on_resize(e):
        if e.widget is a: a._resize_timer and a.after_cancel(a._resize_timer); a._resize_timer = a.after(150, a._redraw)
    a.bind('<Configure>', on_resize); a.mainloop()
