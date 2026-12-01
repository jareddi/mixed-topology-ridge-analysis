import json
import os
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.widgets import Button
from emd_viewer import *

for key in mpl.rcParams:
    if key.startswith('keymap.'):
        mpl.rcParams[key] = []


def _object_type(obj):
    try:
        return int(obj.get("type"))
    except (TypeError, ValueError):
        return None


def mark_best_object_in_jsons(json_paths, current_json_path, selected_index):
    """Mark one frame as best for an object/type and clear competing marks.

    Every object receives a backward-compatible ``best`` field. Among entries
    matching the selected persistent object ID and current Type II/III value,
    only the selected entry in ``current_json_path`` retains that type value.
    """
    current_json_path = Path(current_json_path)
    json_paths = [Path(path) for path in json_paths]
    if current_json_path not in json_paths:
        json_paths.append(current_json_path)

    with current_json_path.open('r') as f:
        current_data = json.load(f)
    current_objects = current_data.get('objects', [])
    if selected_index is None or not 0 <= int(selected_index) < len(current_objects):
        raise IndexError("No valid object is selected in the current frame.")

    selected_index = int(selected_index)
    selected = current_objects[selected_index]
    target_id = str(selected.get('id', '')).strip()
    target_type = _object_type(selected)
    if not target_id:
        raise ValueError("Assign an object ID before marking a best frame.")
    if target_type not in {2, 3}:
        raise ValueError("Only Type II and Type III objects can be marked best.")

    matched_count = 0
    changed_files = 0
    current_objects_after = None
    current_resolved = current_json_path.resolve()
    for json_path in sorted(set(json_paths), key=str):
        if not json_path.exists():
            continue
        with json_path.open('r') as f:
            data = json.load(f)

        objects = data.get('objects', [])
        changed = False
        is_current_file = json_path.resolve() == current_resolved
        for obj_index, obj in enumerate(objects):
            if 'best' not in obj:
                obj['best'] = None
                changed = True

            same_object_type = (
                str(obj.get('id', '')).strip() == target_id
                and _object_type(obj) == target_type
            )
            if not same_object_type:
                continue

            matched_count += 1
            desired = target_type if is_current_file and obj_index == selected_index else None
            if obj.get('best') != desired:
                obj['best'] = desired
                changed = True

        if changed:
            temp_path = json_path.with_suffix(json_path.suffix + '.tmp')
            with temp_path.open('w') as f:
                json.dump(data, f, indent=2)
            os.replace(temp_path, json_path)
            changed_files += 1
        if is_current_file:
            current_objects_after = objects

    return {
        'object_id': target_id,
        'bubble_type': target_type,
        'matched_entries': matched_count,
        'changed_files': changed_files,
        'current_objects': current_objects_after,
    }


class Annotator:
    def __init__(self, paths, i=0, plot='mag', n_tiles=4, figsize=(10,10), **kwargs):
        self.idx = i
        self.paths = paths
        self.path = paths[i]
        self.file_name = os.path.splitext(os.path.basename(self.path))[0]
        
        self.img = None
        self.plot_type = plot
        self.colors = np.empty([])
        self.shape = 0, 0
        self.H, self.W = 0, 0
        self.tile_h = 0
        self.tile_w = 0
        self.n_tiles = n_tiles   # split into 4x4 (change as needed)
        self.tile_i = 0
        self.tile_j = 0

        self.metadata = {}
        self.objects = []
        self.selected_idx = None
        self.show_annotations = True

        self.id_typing_mode = False  # new flag
        self.id_buffer = ""          # new buffer for manual ID

        self.load_kwargs = kwargs
        self.load_data()

        self.fig, self.ax = plt.subplots(figsize = figsize)
        self.legend_ax = self.fig.add_axes([0.92, 0.1, 0.08, 0.8])  # narrow axes for legend
        self.legend_ax.axis('off')
        self.legend = None
        self.suptitle_obj = None
        plt.subplots_adjust(bottom=0.18)

        # --- layout parameters ---
        w = 0.15   # button width
        h = 0.06   # button height
        gap = 0.02

        # center horizontally
        total_width_top = 5*w + 4*gap
        x0_top = (1 - total_width_top) / 2

        total_width_bot = 5*w + 4*gap
        x0_bot = (1 - total_width_bot) / 2

        y_top = 0.08
        y_bot = 0.01

        # --- Top row: navigation ---
        self.ax_prev     = self.fig.add_axes([x0_top + 0*(w+gap), y_top, w, h])
        self.ax_next     = self.fig.add_axes([x0_top + 1*(w+gap), y_top, w, h])
        self.ax_plot     = self.fig.add_axes([x0_top + 2*(w+gap), y_top, w, h])
        self.ax_prev_img = self.fig.add_axes([x0_top + 3*(w+gap), y_top, w, h])
        self.ax_next_img = self.fig.add_axes([x0_top + 4*(w+gap), y_top, w, h])

        # --- Bottom row: actions ---
        self.ax_mark_best = self.fig.add_axes([x0_bot + 0*(w+gap), y_bot, w, h])
        self.ax_delete = self.fig.add_axes([x0_bot + 1*(w+gap), y_bot, w, h])
        self.ax_toggle = self.fig.add_axes([x0_bot + 2*(w+gap), y_bot, w, h])
        self.ax_save   = self.fig.add_axes([x0_bot + 3*(w+gap), y_bot, w, h])
        self.ax_done   = self.fig.add_axes([x0_bot + 4*(w+gap), y_bot, w, h])

        self.btn_mark_best = Button(self.ax_mark_best, 'Mark Best')
        self.btn_save = Button(self.ax_save, 'Save')
        self.btn_delete = Button(self.ax_delete, 'Delete')
        self.btn_done = Button(self.ax_done, 'Done')
        self.btn_prev = Button(self.ax_prev, 'Prev Tile')
        self.btn_next = Button(self.ax_next, 'Next Tile')
        self.btn_prev_img = Button(self.ax_prev_img, "Prev Img")
        self.btn_next_img = Button(self.ax_next_img, "Next Img")
        self.btn_toggle = Button(self.ax_toggle, "Hide")
        self.btn_plot   = Button(self.ax_plot, "Plot: " + self.plot_type.capitalize())

        self.btn_mark_best.on_clicked(self.mark_best)
        self.btn_save.on_clicked(self.save)
        self.btn_delete.on_clicked(self.delete_selected)
        self.btn_done.on_clicked(self.finish)
        self.btn_next.on_clicked(self.next_tile)
        self.btn_prev.on_clicked(self.prev_tile)
        self.btn_prev_img.on_clicked(self.prev_image)
        self.btn_next_img.on_clicked(self.next_image)
        self.btn_toggle.on_clicked(self.toggle_annotations)
        self.btn_plot.on_clicked(self.toggle_plot)

        # Events
        self.fig.canvas.mpl_connect('button_press_event', self.onclick)
        self.fig.canvas.mpl_connect('key_press_event', self.onkey)

        self.draw()
        plt.show()

    # ---------- IO ----------
    def load_emd(self, path):
        return process_img(path, **self.load_kwargs)

    def load_emd_metadata(self, path):
        metadata = get_metadata(path)
        return {
            'shape': list(self.shape),
            'pixelsize': [
                float(metadata['BinaryResult']['PixelSize']['width']),
                float(metadata['BinaryResult']['PixelSize']['height']),
            ],
            'obj': float(metadata['Optics']['ObjectiveLensIntensity']),
            'alpha': float(np.rad2deg(float(metadata['Stage']['AlphaTilt']))),
            'beta': float(np.rad2deg(float(metadata['Stage']['BetaTilt']))),
        }

    def load_data(self):
        self.img = None

        # Load image if it has been saved, otherwise, process data and generate image 
        b_clip = self.load_kwargs.get("b_clip", 2)
        if self.plot_type == 'mag':
            npy_to_check = './data/mag/'+self.file_name+' mag.npy'
            if os.path.exists(npy_to_check):
                B = np.load(npy_to_check)
                Bx = lp.clip_data(B[..., 0], b_clip)
                By = lp.clip_data(B[..., 1], b_clip)
            else:
                self.img = self.load_emd(self.path)
                Bx, By = self.img['sitie'].Bx, self.img['sitie'].By
                B = np.stack((Bx, By), axis=-1)
                np.save(npy_to_check, B)
            self.colors = lp.cielab_rgba((lp.clip_data(Bx, b_clip)+1j*lp.clip_data(By, b_clip)))
            
        else:
            npy_to_check = './data/phase/'+self.file_name+'.npy'
            if os.path.exists(npy_to_check):
                self.colors = np.load(npy_to_check)
            else:
                self.img = self.load_emd(self.path)
                self.colors = self.img['sitie'].data
                np.save(npy_to_check, self.colors)

        # update image state
        self.shape = self.colors.shape[:2]
        self.H, self.W = self.shape
        self.tile_h = self.H // self.n_tiles
        self.tile_w = self.W // self.n_tiles
        emd_metadata = self.load_emd_metadata(self.path)

        # Load objects and metadata for this image if it has been saved
        if os.path.exists('./data/json/'+self.file_name+'.json'):
            with open('./data/json/'+self.file_name+'.json', 'r') as f:
                loaded = json.load(f)
                self.objects = loaded['objects']
                self.metadata = {**loaded.get('metadata', {}), **emd_metadata}
        else:
            self.objects = []
            self.metadata = emd_metadata

        for obj in self.objects:
            obj.setdefault('best', None)

        self.selected_idx = None

    def save(self, event=None):
        self.metadata = {**self.metadata, **self.load_emd_metadata(self.path)}
        with open('./data/json/'+self.file_name+'.json', 'w') as f:
            saved = {
                'objects': self.objects,
                'metadata': self.metadata
            }
            json.dump(saved, f, indent=2)
        print("Saved!")

    def finish(self, event=None):
        self.save()
        plt.close(self.fig)

    # ---------- Helpers ----------
    def find_nearest(self, x, y, threshold=20):
        if len(self.objects) == 0:
            return None

        coords = np.array([[o["x"], o["y"]] for o in self.objects])
        dists = np.hypot(coords[:, 0] - x, coords[:, 1] - y)

        idx = np.argmin(dists)
        return idx if dists[idx] < threshold else None

    def create_object(self, x, y):
        return {
            "id": "",
            "x": float(x),
            "y": float(y),
            "row": int(round(self.shape[0] - y)),
            "col": int(round(x)),
            "r": 20.0,      # default radius
            "type": 1,      # default type
            "best": None
        }

    def mark_best(self, event=None):
        if self.selected_idx is None:
            print("Select an object before marking a best frame.")
            return

        selected = self.objects[self.selected_idx]
        if not str(selected.get('id', '')).strip():
            print("Assign an object ID before marking a best frame.")
            return
        if _object_type(selected) not in {2, 3}:
            print("Only Type II and Type III objects can be marked best.")
            return

        self.save()
        json_dir = Path('./data/json')
        current_json_path = json_dir / f'{self.file_name}.json'
        try:
            report = mark_best_object_in_jsons(
                json_dir.glob('*.json'),
                current_json_path,
                self.selected_idx,
            )
        except (OSError, ValueError, IndexError, json.JSONDecodeError) as exc:
            print(f"Could not mark best: {exc}")
            return

        if report['current_objects'] is not None:
            self.objects = report['current_objects']
        print(
            f"Marked object {report['object_id']} Type {report['bubble_type']} as best; "
            f"cleared {max(report['matched_entries'] - 1, 0)} competing frame(s)."
        )
        self.draw(update_annotations_only=True)
    
    def toggle_plot(self, event=None):
        self.save()

        # swap between 'mag' and 'sitie'
        self.plot_type = 'sitie' if getattr(self, 'plot_type', 'mag') == 'mag' else 'mag'
        self.btn_plot.label.set_text("Plot: " + self.plot_type.capitalize())

        # force reload of colors
        self.load_data()
        self.draw()
    
    def next_tile(self, event=None):
        self.tile_j += 1
        if self.tile_j >= self.n_tiles:
            self.tile_j = 0
            self.tile_i += 1
            if self.tile_i >= self.n_tiles:
                self.tile_i = 0
        self.draw()

    def prev_tile(self, event=None):
        self.tile_j -= 1
        if self.tile_j < 0:
            self.tile_j = self.n_tiles - 1
            self.tile_i -= 1
            if self.tile_i < 0:
                self.tile_i = self.n_tiles - 1
        self.draw()

    def next_image(self, event=None):
        self.save()  # auto-save before switching

        self.idx += 1
        if self.idx >= len(self.paths):
            self.idx = len(self.paths) - 1

        # update path indexing
        self.path = self.paths[self.idx]
        self.file_name = os.path.splitext(os.path.basename(self.path))[0]

        self.load_data()
        self.draw()

    def prev_image(self, event=None):
        self.save()

        self.idx -= 1
        if self.idx < 0:
            self.idx = 0

        # update path indexing
        self.path = self.paths[self.idx]
        self.file_name = os.path.splitext(os.path.basename(self.path))[0]

        self.load_data()
        self.draw()

    def get_tile_bounds(self):
        x0 = self.tile_j * self.tile_w
        x1 = (self.tile_j + 1) * self.tile_w
        y0 = self.tile_i * self.tile_h
        y1 = (self.tile_i + 1) * self.tile_h
        return x0, x1, y0, y1
    
    def in_current_tile(self, obj):
        x0, x1, y0, y1 = self.get_tile_bounds()
        return x0 <= obj["x"] < x1 and y0 <= obj["y"] < y1

    # ---------- Interaction ----------
    def onclick(self, event):
        if event.inaxes != self.ax:
            return
        
        x = event.xdata
        y = event.ydata

        idx = self.find_nearest(x, y)

        if idx is not None:
            # --- toggle selection ---
            if idx == self.selected_idx:
                self.selected_idx = None  # unselect
            else:
                self.selected_idx = idx   # select new
        else:
            obj = self.create_object(x, y)
            self.objects.append(obj)
            self.selected_idx = len(self.objects) - 1

        self.draw(update_annotations_only=True)

    def onkey(self, event):
        # ---------- REQUIRE NO SELECTED OBJECT ----------
        # ---------- Prev/Next Image/Tile ----------
        if event.key == ',':
            self.prev_image()
            return
        elif event.key == '.':
            self.next_image()
            return
        elif event.key == '[':
            self.prev_tile()
            return
        elif event.key == ']':
            self.next_tile()
            return

        if self.selected_idx is None:
            # Currently ignore presses if no object is selected.
            return
        
        # ---------- SELECTED OBJECT REQUIRED BELOW ----------
        obj = self.objects[self.selected_idx]

        # ---------- REQUIRES SPECIAL RETURN BEHAVIOR ----------
        #         
        # ---------- ID typing mode ----------
        if self.id_typing_mode:
            if event.key == 'enter':
                # Commit buffer as ID and exit typing mode
                if obj.get("id") != self.id_buffer:
                    obj["best"] = None
                obj["id"] = self.id_buffer
                print(f"Assigned ID '{self.id_buffer}' to selected object.")
                self.id_buffer = ""
                self.id_typing_mode = False
            elif event.key == 'backspace':
                # Remove last character from buffer
                self.id_buffer = self.id_buffer[:-1]
            elif len(event.key) == 1:
                # Add any single character to buffer
                self.id_buffer += event.key
            # Update the figure to show the buffer visually
            if self.id_buffer:
                self.ax.set_title(f"Typing ID: {self.id_buffer}", fontsize=14, color='magenta')
            self.draw(update_annotations_only=True)
            return  # ignore other shortcuts while typing
        
        # ---------- Start ID typing ----------
        if event.key == 'enter':
            self.id_typing_mode = True # captures any input for ID typing mode
            self.id_buffer = ""
            self.ax.set_title(f"Typing ID: {self.id_buffer}", fontsize=14, color='magenta')
            self.draw(update_annotations_only=True)
            return
        
        # ---------- Deselect object ----------
        if event.key == 'escape':
            self.selected_idx = None
            obj = None
            self.draw(update_annotations_only=True)
            return

        # ---------- Delete object ----------
        if event.key in ['delete', 'backspace']:
            self.delete_selected()
            return
        
        # ---------- DOES NOT REQUIRE SPECIAL RETURN BEHAVIOR ----------

        # ---------- Set type ----------
        if event.key in ['1', '2', '3']:
            new_type = int(event.key)
            if _object_type(obj) != new_type:
                obj["best"] = None
            obj["type"] = new_type

        # ---------- Resize label with - and + ----------
        elif event.key in ['=','+']:
            obj["r"] += 2

        elif event.key in ['-','_','minus']:
            obj["r"] -= 2
            obj["r"] = max(1, obj["r"])

        # --- Move selected object with arrow keys ---
        step = 1  # pixels per keypress (adjust as needed)
        moved = False
        if event.key == 'right':
            obj["x"] += step
            moved = True
        elif event.key == 'left':
            obj["x"] -= step
            moved = True
        elif event.key == 'up':
            obj["y"] += step
            moved = True
        elif event.key == 'down':
            obj["y"] -= step
            moved = True
        # Faster movement with shift
        elif event.key == 'shift+right':
            obj["x"] += 5*step
            moved = True
        elif event.key == 'shift+left':
            obj["x"] -= 5*step
            moved = True
        elif event.key == 'shift+up':
            obj["y"] += 5*step
            moved = True
        elif event.key == 'shift+down':
            obj["y"] -= 5*step
            moved = True
        # Fastest movement with ctrl
        elif event.key == 'ctrl+right':
            obj["x"] += 10*step
            moved = True
        elif event.key == 'ctrl+left':
            obj["x"] -= 10*step
            moved = True
        elif event.key == 'ctrl+up':
            obj["y"] += 10*step
            moved = True
        elif event.key == 'ctrl+down':
            obj["y"] -= 10*step
            moved = True

        if moved:
            # keep object inside image bounds
            obj["x"] = np.clip(obj["x"], 0, self.W-1)
            obj["y"] = np.clip(obj["y"], 0, self.H-1)

            # update row/col if you rely on them
            obj["row"] = int(round(self.shape[0] - obj["y"]))
            obj["col"] = int(round(obj["x"]))

        # redraw only annotations
        self.draw(update_annotations_only=True)

    def delete_selected(self, event=None):
        if self.selected_idx is not None:
            self.objects.pop(self.selected_idx)
            self.selected_idx = None
            self.draw(update_annotations_only=True)

    # ---------- Drawing ----------
    def toggle_annotations(self, event=None):
        self.show_annotations = not self.show_annotations
        label = "Hide" if self.show_annotations else "Show"
        self.btn_toggle.label.set_text(label)

        # only redraw annotation overlays, not image
        self.draw(update_annotations_only=True)

    def clear_annotations(self):
        # remove all Circle/Text patches added as annotations
        for child in list(self.ax.patches) + list(self.ax.texts):
            child.remove()

    def draw_annotations(self):
        if not self.show_annotations:
            return

        x0, x1, y0, y1 = self.get_tile_bounds()

        # --- Draw all objects in this tile ---
        for i, obj in enumerate(self.objects):
            # only draw objects in this tile
            if not (x0 <= obj["x"] < x1 and y0 <= obj["y"] < y1):
                continue

            # color and linewidth
            if i == self.selected_idx:
                color = 'cyan'
                lw = 3
            else:
                color = ['r', 'g', 'b'][obj["type"] - 1]
                lw = 2

            # circle
            circ = Circle((obj["x"], obj["y"]), obj["r"],
                        edgecolor=color, fill=False, linewidth=lw)
            self.ax.add_patch(circ)

            # show ID outside circle
            if "id" in obj and obj["id"]:
                # offset label slightly outside the circle
                label_x = obj["x"] + obj["r"] + 1
                label_y = obj["y"] + obj["r"] + 1
                label = str(obj["id"])
                if obj.get("best") in {2, 3}:
                    numeral = {2: "II", 3: "III"}[int(obj["best"])]
                    label += f" [best {numeral}]"
                self.ax.text(label_x, label_y, label,
                            color=color, fontsize=12, weight='bold')
        
        # Add legend
        if self.legend is None:
            types = ['1', '2', '3']
            colors = ['r', 'g', 'b']
            handles = [plt.Line2D([], [], marker='o', color='w', markerfacecolor=c, markersize=8, linestyle='', label=f'Type {t}') for t, c in zip(types, colors)]
            self.legend_ax.legend(handles=handles, loc='center', fontsize=10, handletextpad=0.2)
            pos = self.legend_ax.get_position()
            self.legend_ax.set_position([pos.x0, pos.y0, pos.width * 0.6, pos.height])
            self.legend = True  # mark as created

    def draw(self, update_annotations_only=False):
        if not update_annotations_only:
            # redraw image tile
            self.ax.clear()
            x0, x1, y0, y1 = self.get_tile_bounds()
            tile = self.colors[y0:y1, x0:x1]
            self.ax.imshow(tile, origin='lower', extent=[x0, x1, y0, y1])

        # redraw annotations
        self.clear_annotations()
        self.draw_annotations()

        # update title
        title_text = f"{os.path.basename(self.paths[self.idx])} | Tile ({self.tile_i}, {self.tile_j}) | {self.idx+1}/{len(self.paths)}"
        if self.suptitle_obj is None:
            self.suptitle_obj = self.fig.suptitle(title_text)
        else:
            self.suptitle_obj.set_text(title_text)

        self.fig.canvas.draw_idle()
