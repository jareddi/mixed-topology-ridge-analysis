from magind_analysis import *
from matplotlib.widgets import TextBox, Button
import math
import scipy.ndimage as ndi
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import depth_first_order
from skimage import measure

def load_data_from_file(fname):
    B_path = './data/mag/'+fname+' mag.npy'
    json_path = './data/json/'+fname+'.json'
    B = np.load(B_path)  # (n,n,2)
    with open(json_path, "r") as f:
        data = json.load(f)

    return B, data

def adjust_helicity_and_angle(helicity, angle):
    """
    Handle helicity discontinuities by finding the main ridge segment and
    optimizing angle shift to maximize the helicity moment.
    
    Parameters
    ----------
    helicity : ndarray
        Helicity values [-π, π]
    angle : ndarray
        Angle values from centroid [-π, π]
    
    Returns
    -------
    helicity_adj : ndarray
        Adjusted helicity with secondary segments shifted ±2π
    angle_adj : ndarray
        Adjusted angle in [-π, π] optimized for helicity alignment
    """
    helicity_adj = np.array(helicity, dtype=float)
    angle_adj = np.array(angle, dtype=float)
    
    n = len(helicity)
    if n < 2:
        return helicity_adj, angle_adj
    
    # Find all discontinuities (jumps > π in helicity)
    diffs = np.diff(helicity)
    jump_indices = np.where(np.abs(diffs) > np.pi)[0]
    
    if len(jump_indices) == 0:
        # No discontinuity detected
        return helicity_adj, angle_adj
    
    # Break into segments between discontinuities
    segments = []
    segment_starts = np.concatenate(([0], jump_indices + 1))
    segment_ends = np.concatenate((jump_indices + 1, [n]))
    
    for start, end in zip(segment_starts, segment_ends):
        if end > n:
            # Wrap around case
            indices = np.concatenate((np.arange(start, n), np.arange(0, end - n)))
        else:
            indices = np.arange(start, end)
        segments.append(indices)
    
    # Find longest segment that crosses helicity = 0
    main_segment_idx = -1
    main_segment_len = 0
    for i, seg_indices in enumerate(segments):
        h_seg = helicity[seg_indices]
        # Check if segment crosses zero
        if np.min(h_seg) < 0 < np.max(h_seg):
            if len(seg_indices) > main_segment_len:
                main_segment_idx = i
                main_segment_len = len(seg_indices)
    
    # If no segment crosses zero, use longest segment
    if main_segment_idx == -1:
        main_segment_idx = np.argmax([len(seg) for seg in segments])
    
    main_segment = segments[main_segment_idx]
    h_main = helicity[main_segment]
    a_main = angle[main_segment]
    
    # Calculate best angle shift to align with helicity zero-crossing in main segment
    # Goal: align the angle's zero-crossing with the helicity's zero-crossing
    # Find where helicity crosses zero (ONLY within main segment to avoid false zeros)
    
    h_main_diffs = np.diff(h_main)
    a_main_diffs = np.diff(a_main)
    
    # Handle circular angle differences across ±π boundary
    a_main_diffs = np.arctan2(np.sin(a_main_diffs), np.cos(a_main_diffs))
    
    # Find where helicity crosses zero (sign change) WITHIN the main segment
    zero_crossing_idx = None
    for i in range(len(h_main)-1):
        if h_main[i] * h_main[i+1] < 0:  # Sign change indicates zero crossing
            zero_crossing_idx = i
            break  # Use first zero-crossing in main segment
    
    if zero_crossing_idx is not None:
        # Linear interpolation to find angle at helicity zero-crossing
        h_before = h_main[zero_crossing_idx]
        h_after = h_main[zero_crossing_idx + 1]
        a_before = a_main[zero_crossing_idx]
        a_after = a_main[zero_crossing_idx + 1]
        
        # Fraction of the way from before to after
        t = -h_before / (h_after - h_before)
        
        # Interpolate angle, handling circular nature
        angle_diff = np.arctan2(np.sin(a_after - a_before), np.cos(a_after - a_before))
        a_at_crossing = a_before + t * angle_diff
        
        best_shift = -a_at_crossing
        print(f"DEBUG: Zero-crossing at main_segment index {zero_crossing_idx}, interpolated angle={np.degrees(a_at_crossing):.2f}°, best_shift={np.degrees(best_shift):.2f}°")
    else:
        # No zero-crossing in main segment, use mean angle instead
        best_shift = -np.mean(a_main)
        print(f"DEBUG: No zero-crossing in main segment, using mean angle={np.degrees(np.mean(a_main)):.2f}°, best_shift={np.degrees(best_shift):.2f}°")
    
    # Step 5: Shift all angle values (NOT helicity yet)
    angle_adj = angle + best_shift
    print(f"DEBUG: Applied shift to angles (unnormalized), angle_adj range: [{np.degrees(np.min(angle_adj)):.2f}°, {np.degrees(np.max(angle_adj)):.2f}°]")
    
    # Step 6: Normalize angles back to [-π, π]
    angle_adj = np.arctan2(np.sin(angle_adj), np.cos(angle_adj))
    print(f"DEBUG: After normalization, angle_adj range: [{np.degrees(np.min(angle_adj)):.2f}°, {np.degrees(np.max(angle_adj)):.2f}°]")
    
    # Step 7: NOW (and only now) determine slope using SHIFTED, NORMALIZED angles and shift helicity
    # Determine the slope of the main segment using LINEAR REGRESSION in shifted angle space
    # This captures the true trend across all main segment points, not just endpoints
    a_main_adj = angle_adj[main_segment]  # Get the shifted, normalized angles for main segment
    h_main_full = helicity[main_segment]  # Full helicity array for main segment
    
    # Compute slope via linear regression: slope = cov(h,a) / var(a)
    a_mean = np.mean(a_main_adj)
    h_mean = np.mean(h_main_full)
    cov_ah = np.mean((a_main_adj - a_mean) * (h_main_full - h_mean))
    var_a = np.mean((a_main_adj - a_mean) ** 2)
    
    if var_a > 1e-12:
        main_slope = cov_ah / var_a
    else:
        main_slope = 0
    
    print(f"DEBUG: Main segment slope (linear regression in shifted angle space) = {main_slope:.4f}")
    
    # Step 7: Shift helicity in non-main segments based on normalized angle-helicity correspondence
    helicity_adj = np.array(helicity, dtype=float)
    
    # Create mask for points NOT in the main segment
    main_segment_mask = np.zeros(n, dtype=bool)
    main_segment_mask[main_segment] = True
    
    if np.any(~main_segment_mask):
        # For each non-main segment, check angle-helicity correspondence POINT BY POINT
        # using SHIFTED, NORMALIZED angles. Some points may need different shifts than others.
        for seg_indices in segments:
            if not np.any(main_segment_mask[seg_indices]):  # This is a non-main segment
                
                print(f"DEBUG: Non-main segment: {len(seg_indices)} points, slope={main_slope:.4f}")
                
                # Check each point individually for sign correspondence in shifted angle space
                for i, idx in enumerate(seg_indices):
                    a = angle_adj[idx]  # SHIFTED, NORMALIZED angle for this point
                    h = helicity_adj[idx]  # Helicity for this point
                    
                    # Determine expected helicity sign based on main_slope and shifted angle
                    # In shifted angle space, the slope defines: Δh/Δa = main_slope
                    # So if slope < 0: a > 0 → h < 0, and a < 0 → h > 0
                    # If slope > 0: a > 0 → h > 0, and a < 0 → h < 0
                    if main_slope < 0:
                        expected_h_positive = (a < 0)  # helicity should be > 0 if angle < 0
                    else:
                        expected_h_positive = (a > 0)  # helicity should be > 0 if angle > 0
                    
                    actual_h_positive = (h > 0)
                    
                    # If expectation doesn't match reality, shift by ±2π
                    if expected_h_positive != actual_h_positive:
                        if expected_h_positive:  # expect positive but have negative
                            helicity_adj[idx] += 2*np.pi
                            print(f"DEBUG:   Point {i}: a={np.degrees(a):.2f}°, h={h:.4f} → h+2π={helicity_adj[idx]:.4f}")
                        else:  # expect negative but have positive
                            helicity_adj[idx] -= 2*np.pi
                            print(f"DEBUG:   Point {i}: a={np.degrees(a):.2f}°, h={h:.4f} → h-2π={helicity_adj[idx]:.4f}")
    
    # Return adjusted helicity and angle
    return helicity_adj, angle_adj

def get_boundary_contour(mask):
    """
    Extract and order the boundary contour from a binary mask by tracing the edge.
    Uses measure.find_contours to properly handle complex shapes (e.g., C-shaped contours).
    
    Parameters
    ----------
    mask : ndarray
        Binary mask (True where ridge is present)
    
    Returns
    -------
    contour : ndarray
        Ordered (y, x) coordinates tracing the mask boundary, starting from max distance
    """
    # Fill any interior holes to create a solid region
    filled = ndi.binary_fill_holes(mask)
    
    # Use find_contours to trace the boundary (more robust than angle-sorting)
    # find_contours returns list of contours; we want the longest one
    contours = measure.find_contours(filled.astype(float), 0.5)
    
    if len(contours) == 0:
        return np.array([], dtype=float)
    
    # Take the longest contour (main boundary, not internal artifacts)
    contour = max(contours, key=len)
    contour = np.asarray(contour, dtype=float)
    
    # Calculate centroid for distance metric
    center_y = np.mean(contour[:, 0])
    center_x = np.mean(contour[:, 1])
    
    # Start from point of maximum distance from center for consistency
    distances = np.sqrt((contour[:, 0] - center_y)**2 + (contour[:, 1] - center_x)**2)
    start_idx = np.argmax(distances)
    contour = np.concatenate((contour[start_idx:], contour[:start_idx]), axis=0)
    
    return contour


def path_enclosed_area(points, pixel_size):
    """Area enclosed by ordered (x, y) contour points in physical units."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 3:
        return np.nan
    px, py = pixel_size
    x = points[:, 0] * float(px)
    y = points[:, 1] * float(py)
    if not np.allclose(points[0, :2], points[-1, :2], atol=2.0):
        x = np.r_[x, x[0]]
        y = np.r_[y, y[0]]
    return float(abs(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))

def compute_width_along_normal(x, y, normal_pix, Bmag_sel, object_mask, pixel_size,
                               max_steps=200, step_size=0.5, threshold=0.5):
    """
    Compute local domain wall width along contour normal based on Bmag profile.

    Parameters
    ----------
    x, y : float
        Contour point in pixel coordinates.
    normal_pix : ndarray[2]
        Unit vector of normal in pixel space pointing outward.
    Bmag_sel : 2D array
        Magnetic magnitude (m_perp) map for the selection region.
    object_mask : 2D bool array
        Mask of the object to limit sampling within the structure.
    pixel_size : tuple
        Physical pixel size in x and y (px, py).
    max_steps : int
        Maximum number of steps along normal.
    step_size : float
        Step size in pixels.
    threshold : float
        Fraction of peak Bmag to define wall edge (0.5 = FWHM).

    Returns
    -------
    width_phys : float
        Estimated wall width in physical units along normal.
    """
    px, py = pixel_size

    # sample Bmag at contour point
    B0 = ndi.map_coordinates(Bmag_sel, [[y], [x]], order=1, mode='nearest')[0]
    if B0 < 1e-12:
        return 0.0  # trivial case

    widths = []
    for direction in [-1, 1]:  # inward, outward
        dist = 0.0
        for step in range(1, max_steps + 1):
            xp = x + direction * normal_pix[0] * step * step_size
            yp = y + direction * normal_pix[1] * step * step_size
            xi = int(round(xp))
            yi = int(round(yp))

            # stop if outside bounds
            if yi < 0 or yi >= Bmag_sel.shape[0] or xi < 0 or xi >= Bmag_sel.shape[1]:
                break

            # interpolate Bmag at subpixel location using unfiltered profile
            B_val = ndi.map_coordinates(Bmag_sel, [[yp], [xp]], order=1, mode='nearest')[0]

            # stop if below half-peak threshold
            if B_val < B0 * threshold:
                break
            dist = step * step_size

        widths.append(dist)

    # convert pixel distance along normal to physical distance
    normal_phys = np.array([normal_pix[0]*px, normal_pix[1]*py])
    normal_len = np.linalg.norm(normal_phys)
    width_phys = sum(widths) * normal_len

    # avoid degenerate width==0 by fallback to one physical pixel
    if width_phys <= 1e-12:
        width_phys = min(px, py)

    return width_phys

class RidgeEditor:
    def __init__(self, paths, i=0, obj_idx=0, figsize=(8, 8), **kwargs):
        # Kwargs
        self.kwargs = kwargs
        
        # Data loading parameters
        self.idx = i
        self.paths = paths
        self.path = paths[i]
        self.file_name = os.path.splitext(os.path.basename(self.path))[0]

        # Data
        self.Bx, self.By = np.array([]), np.array([])
        self.bx, self.by = np.array([]), np.array([])
        self.Bmag, self.colors = np.array([]), np.array([])
        self.bmag = np.array([])
        self.json = None
        self.load_data()
        self.clip_data()

        # Shape
        self.shape = self.Bx.shape

        # Object selection
        self.obj_idx = obj_idx
        self.r = self.json["objects"][self.obj_idx]["r"]  # adjustable r
        self.sel = None
        self.sel_mask = np.zeros(self.shape)
        self.select_object()
        self.sel_shape = self.Bx[self.sel].shape

        # Painting mode
        self.mode = 'contour'  # 'contour' or 'pixel'

        # Data masks
        self.ridge_mask = np.zeros(self.sel_shape, dtype=bool)   # detector output
        self.paint_mask = np.zeros(self.sel_shape, dtype=bool)   # pixels forced ON
        self.erase_mask = np.zeros(self.sel_shape, dtype=bool)   # pixels forced OFF
        self.mask = np.zeros(self.sel_shape, dtype=bool)         # final combined mask
        self.contour_mask = np.zeros(self.sel_shape, dtype=int) - 1  # contour ids, -1 none

        # Bmag filtering parameters
        self.Bpeak, self.Bmu, self.Bsigma = 0, 0, 0
        self.Bmin, self.Bmax = 0, 0
        self.compute_noise()
        self.dBmin, self.dBmax = 0, 0.2
        self.noise_mask = np.ones(self.sel_shape, dtype=bool)
        self.update_noise_mask()

        # Ridge detection
        self.det = None
        self.find_ridges()
        self.extract_ridge_mask()
        self.combine_masks()

        # Plotting
        self.fig, self.ax = plt.subplots(1,1, figsize = figsize)
        plt.subplots_adjust(bottom=0.20)
        self.build_figure()
        self._update_title()

    # --- GUI Construction ---
    def build_figure(self):
        bg = self.colors[self.sel].copy()
        bg[~self.noise_mask] = [0, 0, 0, 255]  # set noise pixels to black, keep alpha=1
        # Always visible background with noise mask applied
        self.im_bg = self.ax.imshow(bg, origin="lower", extent=[0, self.sel_shape[1], 0, self.sel_shape[0]], zorder=0)
        # Combined overlay for masks and ridges (RGBA)
        self.ridge_display = self.ridge_mask & ~self.erase_mask
        self.overlay = np.zeros((*self.sel_shape, 4), dtype=float)
        self.overlay[self.mask, :3] = [1, 0, 0]  # red for mask
        self.overlay[self.mask, 3] = 0.8
        self.overlay[self.ridge_display, :3] = [1, 0, 0]  # red for ridge
        self.overlay[self.ridge_display, 3] = 0.4
        self.im_overlay = self.ax.imshow(self.overlay, origin="lower", extent=[0, self.sel_shape[1], 0, self.sel_shape[0]], zorder=1)

        # Ensure square pixels
        self.ax.set_aspect('equal')

        # --- Text box sizes ---
        box_width = 0.06
        box_height = 0.04
        spacing = 0.02
        
        # Track which text box is active
        self.text_box_active = None

        # --- Row 1 (top): dBmin, dBmax, b_clip, r ---
        y1 = 0.11
        x = 0.30
        ax_dBmin = plt.axes([x, y1, box_width, box_height])
        self.dBmin_box = TextBox(ax_dBmin, "", initial=str(self.dBmin))
        ax_dBmin.set_title("dBmin", fontsize=8)

        x += box_width + spacing
        ax_dBmax = plt.axes([x, y1, box_width, box_height])
        self.dBmax_box = TextBox(ax_dBmax, "", initial=str(self.dBmax))
        ax_dBmax.set_title("dBmax", fontsize=8)

        x += box_width + spacing
        ax_bclip = plt.axes([x, y1, box_width, box_height])
        self.bclip_box = TextBox(ax_bclip, "", initial=str(self.kwargs.get("b_clip", 2)))
        ax_bclip.set_title("b_clip", fontsize=8)

        x += box_width + spacing
        ax_r = plt.axes([x, y1, box_width, box_height])
        self.r_box = TextBox(ax_r, "", initial=str(self.r))
        ax_r.set_title("r", fontsize=8)

        # --- Row 2 (bottom): widths, low, high, min_len ---
        y2 = 0.03
        x = 0.30
        ax_widths = plt.axes([x, y2, box_width, box_height])
        self.widths_box = TextBox(ax_widths, "", initial=str(self.kwargs.get("line_widths", [5])))
        ax_widths.set_title("Widths", fontsize=8)

        x += box_width + spacing
        ax_low = plt.axes([x, y2, box_width, box_height])
        self.low_box = TextBox(ax_low, "", initial=str(self.kwargs.get("low_contrast", 140)))
        ax_low.set_title("Low", fontsize=8)

        x += box_width + spacing
        ax_high = plt.axes([x, y2, box_width, box_height])
        self.high_box = TextBox(ax_high, "", initial=str(self.kwargs.get("high_contrast", 240)))
        ax_high.set_title("High", fontsize=8)

        x += box_width + spacing
        ax_lmin = plt.axes([x, y2, box_width, box_height])
        self.lmin_box = TextBox(ax_lmin, "", initial=str(self.kwargs.get("min_len", 10)))
        ax_lmin.set_title("MinLen", fontsize=8)

        # --- Hook updates: ENTER triggers updates. Also track focus. ---
        def make_submission_handler(name, original_handler):
            def handler(text):
                self.text_box_active = None
                return original_handler(text)
            def on_begin_typing():
                self.text_box_active = name
            return handler, on_begin_typing
        
        h_dBmin, b_dBmin = make_submission_handler('dBmin', lambda t: (setattr(self, "dBmin", float(t)), self.update_bg()))
        h_dBmax, b_dBmax = make_submission_handler('dBmax', lambda t: (setattr(self, "dBmax", float(t)), self.update_bg()))
        h_bclip, b_bclip = make_submission_handler('bclip', lambda t: (self.kwargs.update({"b_clip": float(t)}), self.update_bg()))
        h_r, b_r = make_submission_handler('r', lambda t: (setattr(self, "r", float(t)), self.update_selection()))
        h_widths, b_widths = make_submission_handler('widths', lambda t: self.kwargs.update({"line_widths": self._parse_widths(t)}))
        h_low, b_low = make_submission_handler('low', lambda t: self.kwargs.update({"low_contrast": int(t)}))
        h_high, b_high = make_submission_handler('high', lambda t: self.kwargs.update({"high_contrast": int(t)}))
        h_lmin, b_lmin = make_submission_handler('lmin', lambda t: self.kwargs.update({"min_len": int(t)}))
        
        self.dBmin_box.on_submit(h_dBmin)
        self.dBmax_box.on_submit(h_dBmax)
        self.bclip_box.on_submit(h_bclip)
        self.r_box.on_submit(h_r)
        self.widths_box.on_submit(h_widths)
        self.low_box.on_submit(h_low)
        self.high_box.on_submit(h_high)
        self.lmin_box.on_submit(h_lmin)

        # Left-side 2x2 nav buttons
        nav_button_width = 0.12
        nav_button_height = 0.04
        nav_x1, nav_x2 = 0.02, 0.14
        nav_y1, nav_y2 = 0.12, 0.06

        ax_prev_obj = plt.axes([nav_x1, nav_y1, nav_button_width, nav_button_height])
        self.prev_obj_button = Button(ax_prev_obj, "Prev Obj")
        self.prev_obj_button.on_clicked(self.prev_object)

        ax_next_obj = plt.axes([nav_x2, nav_y1, nav_button_width, nav_button_height])
        self.next_obj_button = Button(ax_next_obj, "Next Obj")
        self.next_obj_button.on_clicked(self.next_object)

        ax_prev_img = plt.axes([nav_x1, nav_y2, nav_button_width, nav_button_height])
        self.prev_img_button = Button(ax_prev_img, "Prev Img")
        self.prev_img_button.on_clicked(self.prev_image)

        ax_next_img = plt.axes([nav_x2, nav_y2, nav_button_width, nav_button_height])
        self.next_img_button = Button(ax_next_img, "Next Img")
        self.next_img_button.on_clicked(self.next_image)

        # Right-side 2x2 action buttons
        action_button_width = 0.12
        action_button_height = 0.04
        action_x1, action_x2 = 0.70, 0.82
        action_y1, action_y2 = 0.12, 0.06

        ax_mode = plt.axes([action_x1, action_y1, action_button_width, action_button_height])
        self.mode_button = Button(ax_mode, self.mode.title())
        self.mode_button.on_clicked(self.toggle_mode)

        ax_reset = plt.axes([action_x2, action_y1, action_button_width, action_button_height])
        self.reset_button = Button(ax_reset, "Reset")
        self.reset_button.on_clicked(self.reset_paint_erase)

        ax_find = plt.axes([action_x1, action_y2, action_button_width, action_button_height])
        self.find_button = Button(ax_find, "Find Ridges")
        self.find_button.on_clicked(self.update_ridges)

        ax_save = plt.axes([action_x2, action_y2, action_button_width, action_button_height])
        self.save_button = Button(ax_save, "Save")
        self.save_button.on_clicked(self.save_mask)

        # --- Mouse interaction ---
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)

    def _update_title(self):
        """Update the plot title with current file and object indices and id."""
        n_files = len(self.paths)
        n_objs = len(self.json['objects']) if self.json and 'objects' in self.json else 0
        
        # Get current obj_id if available
        obj_id_str = ""
        if self.json is not None and "objects" in self.json and self.obj_idx < len(self.json['objects']):
            obj_id = self.json['objects'][self.obj_idx].get('id')
            if obj_id is not None:
                obj_id_str = f" (id: {obj_id})"
        
        title = f"File: {self.idx}/{n_files - 1} | Object: {self.obj_idx}/{n_objs - 1}{obj_id_str}"
        self.ax.set_title(title, fontsize=10)
        self.fig.canvas.draw_idle()

    # --- Data Loading ---
    def load_data(self):
        B, self.json = load_data_from_file(self.file_name)
        self.Bx, self.By = B[..., 0], B[..., 1]
        self.Bmag = np.sqrt(self.Bx**2 + self.By**2)

        # metadata pixel scale in physical units (dy, dx)
        metadata = self.json.get("metadata", {}) if isinstance(self.json, dict) else {}
        px = 1.0
        py = 1.0
        if "pixelsize" in metadata:
            ps = metadata.get("pixelsize")
            if isinstance(ps, (list, tuple, np.ndarray)) and len(ps) >= 2:
                py, px = float(ps[0]), float(ps[1])
            elif isinstance(ps, (int, float)):
                py = px = float(ps)

        self.pixel_size = (px, py)
        self.pixel_area = float(px * py)

    # --- Data Processing ---
    def clip_data(self):
        b_clip = self.kwargs.get("b_clip", 2)
        self.bx, self.by = self.Bx / self.Bmag, self.By / self.Bmag
        self.bmag = lp.clip_data(self.Bmag, b_clip)
        self.colors = lp.cielab_rgba(self.bmag*(self.bx+1j*self.by))
    
    def select_object(self):
        if self.json is None:
            raise ValueError("No JSON data loaded. Please load data first.")
        
        self.n_obj = len(self.json["objects"])
        
        # If obj_idx is 0 (default), find first object with id "A" or lowest alphabetical id
        if self.obj_idx == 0 and self.n_obj > 0:
            ids = [obj.get('id') for obj in self.json["objects"]]
            if None not in ids:
                sorted_indices = sorted(range(len(ids)), key=lambda i: ids[i])
                self.obj_idx = sorted_indices[0]
        
        # Clamp to valid range
        if self.obj_idx >= self.n_obj:
            self.obj_idx = self.n_obj - 1
        if self.obj_idx < 0:
            self.obj_idx = 0
        self.current_obj = self.json["objects"][self.obj_idx]

        x, y = self.current_obj["x"], self.current_obj["y"]
        r = self.r  # use adjustable r
        x0, x1 = int(x-r), int(x+r)
        y0, y1 = int(y-r), int(y+r)

        self.sel = (slice(y0, y1), slice(x0, x1))

    def compute_noise(self):
        rice_fit = self.kwargs.get("rice_fit", 1.1)
        if self.Bmag is None:
            raise ValueError("No image loaded. Please load an image first.")
        
        # --- compute background ---
        centers, _, _, residual, _ = fit_rice_to_peak(self.Bmag, rice_fit, plot=False)
        self.Bpeak = centers[np.argmax(residual)]
        self.Bmu, self.Bsigma = residual_std(centers, residual, mu=self.Bpeak)

        self.Bmin, self.Bmax = self.Bpeak - 2*self.Bsigma, self.Bpeak + 2*self.Bsigma

    def update_noise_mask(self):
        data = self.Bmag[self.sel]
        self.noise_mask = ((data > (self.Bmin-self.dBmin)) & (data < (self.Bmax+self.dBmax)))

    # --- Ridge Detection ---
    def find_ridges(self):
        widths = self.kwargs.get("line_widths", [5])
        low = self.kwargs.get("low_contrast", 100)
        high = self.kwargs.get("high_contrast", 200)
        lmin = self.kwargs.get("min_len", 0)

        det = RidgeDetector(line_widths=widths,  # Line widths to detect
                    low_contrast=low,  # Lower bound of intensity contrast, decrease this value if ridges are missed out
                    high_contrast=high,  # Higher bound of intensity contrast, decrease this value if ridges are missed out
                    min_len=lmin, # Ignore ridges shorter than this length
                    max_len=0, # Ignore ridges longer than this length, set to 0 for no limit
                    dark_line=False, # Set to True if detecting black ridges in white background, False otherwise
                    estimate_width=False, # Estimate width for each detected ridge point
                    extend_line=True, # Tend to preserve ridges near junctions if set to True
                    correct_pos=False,  # Correct ridge positions with asymmetric widths if set to True
                    )
        
        img = self.Bmag[self.sel]*self.noise_mask
        img = (255 * (img - img.min()) / (img.max() - img.min())).astype(np.uint8)
        det.detect_lines(img)
        
        self.det = det

    def extract_ridge_mask(self):
        self.contour_mask[:] = -1
        self.ridge_mask[:] = False
        for idx, contour in enumerate(self.det.contours):
            cols = contour.col
            rows = contour.row

            # Convert to integer pixel indices
            xi = np.round(cols).astype(int)
            yi = np.round(rows).astype(int)

            # Clip to bounds (important!)
            valid = (
                (yi >= 0) & (yi < self.sel_shape[0]) &
                (xi >= 0) & (xi < self.sel_shape[1])
            )

            self.ridge_mask[yi[valid], xi[valid]] = True

        # Assign contour_mask based on connected components of non-erased ridges
        # Use 8-connectivity so diagonally adjacent pixels are in the same contour.
        structure = np.array([[1,1,1],[1,1,1],[1,1,1]], dtype=int)
        components, num = ndi.label(self.ridge_mask & ~self.erase_mask, structure=structure)
        self.contour_mask = components - 1  # 0 -> -1 (background), 1+ -> 0+

    def combine_masks(self):
        self.mask = ((self.ridge_mask | self.paint_mask) & ~self.erase_mask)

    # --- Event Handlers ---
    def update_selection(self):
        # Re-select object with new r
        self.select_object()
        self.sel_shape = self.Bx[self.sel].shape
        
        # Recreate masks with new shape
        self.ridge_mask = np.zeros(self.sel_shape, dtype=bool)
        self.paint_mask = np.zeros(self.sel_shape, dtype=bool)
        self.erase_mask = np.zeros(self.sel_shape, dtype=bool)
        self.mask = np.zeros(self.sel_shape, dtype=bool)
        self.noise_mask = np.ones(self.sel_shape, dtype=bool)
        
        # Re-clip data
        self.clip_data()
        
        # Re-compute noise
        self.compute_noise()
        self.update_noise_mask()
        
        # Re-find ridges
        self.find_ridges()
        self.extract_ridge_mask()
        self.combine_masks()
        
        # Update background
        bg = self.colors[self.sel].copy()
        bg[~self.noise_mask] = [0, 0, 0, 255]
        self.im_bg.set_data(bg)
        self.im_bg.set_extent([0, self.sel_shape[1], 0, self.sel_shape[0]])
        
        # Update overlay
        self.ridge_display = self.ridge_mask & ~self.erase_mask
        self.overlay = np.zeros((*self.sel_shape, 4), dtype=float)
        self.overlay[self.mask, :3] = [1, 0, 0]
        self.overlay[self.mask, 3] = 0.8
        self.overlay[self.ridge_display, :3] = [1, 0, 0]
        self.overlay[self.ridge_display, 3] = 0.4
        self.im_overlay.set_data(self.overlay)
        self.im_overlay.set_extent([0, self.sel_shape[1], 0, self.sel_shape[0]])
        
        # Update axes limits to match new data shape
        self.ax.set_xlim(0, self.sel_shape[1])
        self.ax.set_ylim(0, self.sel_shape[0])
        self.ax.set_aspect('equal')
        
        self.fig.canvas.draw_idle()

    def update_bg(self):
        """Update background when clipping parameters (dBmin, dBmax, b_clip) change."""
        # Re-clip data with new parameters
        self.clip_data()
        
        # Update noise mask (uses dBmin and dBmax)
        self.update_noise_mask()
        
        # Update background image with new colors
        bg = self.colors[self.sel].copy()
        bg[~self.noise_mask] = [0, 0, 0, 255]
        self.im_bg.set_data(bg)
        
        self.fig.canvas.draw_idle()

    def update_fg(self, pixel=None):
        if pixel is not None:
            # Update only the specified pixel
            y, x = pixel
            self.ridge_display[y, x] = self.ridge_mask[y, x] and not self.erase_mask[y, x]
            self.overlay[y, x] = [0, 0, 0, 0]  # clear
            if self.mask[y, x]:
                self.overlay[y, x] = [1, 0, 0, 0.8]
            elif self.ridge_display[y, x]:
                self.overlay[y, x] = [1, 0, 0, 0.4]
        else:
            # Full update
            self.ridge_display[:] = self.ridge_mask & ~self.erase_mask
            self.overlay[...] = 0
            self.overlay[self.mask] = [1, 0, 0, 0.8]
            self.overlay[self.ridge_display] = [1, 0, 0, 0.4]

        self.im_overlay.set_data(self.overlay)
        self.fig.canvas.draw_idle()

    def update_ridges(self, event=None):
        self.ridge_mask[:] = False  # clear previous ridge mask
        self.find_ridges()
        self.extract_ridge_mask()
        self.combine_masks()

        self.update_fg()
        
        # Ensure axes bounds match current selection (prevent display resets)
        self.ax.set_xlim(0, self.sel_shape[1])
        self.ax.set_ylim(0, self.sel_shape[0])
        self.ax.set_aspect('equal')
        
        self._update_title()  # Ensure title reflects current state, don't reset obj_idx

    def on_click(self, event):
        # Ignore clicks outside the image axis
        if event.inaxes != self.ax:
            return

        # Ignore invalid coordinates
        if event.xdata is None or event.ydata is None:
            return
        
        x = math.floor(event.xdata)
        y = math.floor(event.ydata)

        self.paint(x, y)

        self.update_fg(pixel=(y, x))

    def paint(self, x, y):
        h, w = self.sel_shape

        if not (0 <= x < w and 0 <= y < h):
            return  # ignore clicks outside the image

        # Region of clicked pixel
        in_ridge = self.ridge_mask[y, x]
        in_paint = self.paint_mask[y, x]
        in_erase = self.erase_mask[y, x]

        if self.mode == 'contour':
            if in_ridge:
                # Toggle entire contour erasure
                contour_id = self.contour_mask[y, x]
                if contour_id != -1:
                    contour_pixels = self.contour_mask == contour_id
                    # Toggle: if any pixel in contour is erased, unerase all; else erase all
                    if np.any(self.erase_mask[contour_pixels]):
                        self.erase_mask[contour_pixels] = False
                    else:
                        self.erase_mask[contour_pixels] = True
                    self.combine_masks()  # update mask before updating display
                    self.update_fg()  # full update since contour changed
            # In contour mode, ignore non-ridge clicks
        elif self.mode == 'pixel':
            if in_ridge:
                # Only affect erase_mask
                self.erase_mask[y, x] = not in_erase
            else:
                # Only affect paint_mask
                self.paint_mask[y, x] = not in_paint
            self.combine_masks()  # update mask before updating display
            self.extract_ridge_mask()  # update contour_mask for splitting
            self.update_fg(pixel=(y, x))

        # Update combined mask for display/export
        self.combine_masks()

    # --- Utility Methods ---
    def _analyze_contour(self, final_mask):
        """
        Analyze a single closed-loop ridge mask, returning ordered contour,
        normals, widths, and helicity using physical pixel scaling.
        """
        # --- select primary connected component ---
        labels = measure.label(final_mask)
        if labels.max() == 0:
            return None

        cy, cx = np.array(self.sel_shape) // 2
        primary_label = labels[cy, cx] if labels[cy, cx] != 0 else np.argmax(np.bincount(labels.flat)[1:]) + 1
        object_mask = (labels == primary_label)

        props = measure.regionprops(object_mask.astype(np.uint8))
        if len(props) == 0:
            return None
        p = props[0]

        # centroid and area
        centroid_y, centroid_x = p.centroid
        center_of_mass = (centroid_x, centroid_y)
        mask_area = float(p.area) * self.pixel_area
        area = mask_area
        eccentricity = p.eccentricity

        # --- get ordered contour from boundary of filled mask ---
        contour = get_boundary_contour(object_mask)
        if contour.shape[0] == 0:
            return None

        # ensure contour starts at maximum Bmag location for consistent cycle alignment
        Bmag_sel = self.Bmag[self.sel]
        vals = ndi.map_coordinates(Bmag_sel, [contour[:,0], contour[:,1]], order=1, mode='nearest')
        max_idx = int(np.nanargmax(vals)) if len(vals) > 0 else 0
        if max_idx != 0:
            contour = np.concatenate((contour[max_idx:], contour[:max_idx]), axis=0)

        contour_points = []
        bmag_vals = []
        bx_vals = []
        by_vals = []
        normal_x = []
        normal_y = []
        helicity_vals = []
        widths = []

        Bx_sel = self.Bx[self.sel]
        By_sel = self.By[self.sel]
        Bmag_sel = self.Bmag[self.sel]
        px, py = self.pixel_size

        # determine winding (CCW positive, CW negative) in physical units
        x_phys = contour[:,1] * px
        y_phys = contour[:,0] * py
        signed_area = 0.5 * np.sum(x_phys[:-1]*y_phys[1:] - x_phys[1:]*y_phys[:-1])
        is_ccw = signed_area > 0

        for i in range(len(contour)):
            y, x = contour[i]
            # nearest pixel indices
            yi, xi = int(round(y)), int(round(x))
            if yi < 0 or yi >= self.sel_shape[0] or xi < 0 or xi >= self.sel_shape[1]:
                continue

            # tangent in physical coordinates
            y_prev, x_prev = contour[i - 1]
            y_next, x_next = contour[(i + 1) % len(contour)]
            dx = (x_next - x_prev) * px
            dy = (y_next - y_prev) * py
            tangent = np.array([dx, dy])
            nt = np.linalg.norm(tangent)
            if nt < 1e-12:
                continue
            tangent /= nt

            # normal (orthogonal, outward)
            normal = np.array([-tangent[1], tangent[0]])
            radial = np.array([(x - centroid_x)*px, (y - centroid_y)*py])
            nr = np.linalg.norm(radial)
            if nr > 1e-12 and np.dot(normal, radial/nr) < 0:
                normal = -normal

            # sample B field at subpixel location
            Bx_val = ndi.map_coordinates(Bx_sel, [[y],[x]], order=1, mode='nearest')[0]
            By_val = ndi.map_coordinates(By_sel, [[y],[x]], order=1, mode='nearest')[0]
            Bmag_val = ndi.map_coordinates(Bmag_sel, [[y],[x]], order=1, mode='nearest')[0]

            if np.hypot(Bx_val, By_val) > 0:
                ang_B = np.arctan2(By_val, Bx_val)
                ang_n = np.arctan2(normal[1], normal[0])
                helicity = np.arctan2(np.sin(ang_B - ang_n), np.cos(ang_B - ang_n))
            else:
                helicity = np.nan

            # width along pixel-space normal
            dx_pix = x_next - x_prev
            dy_pix = y_next - y_prev
            tangent_pix = np.array([dx_pix, dy_pix])
            tangent_pix /= np.linalg.norm(tangent_pix)
            normal_pix = np.array([-tangent_pix[1], tangent_pix[0]])
            if np.dot(normal_pix, np.array([x - centroid_x, y - centroid_y])) < 0:
                normal_pix = -normal_pix

            # compute width along normal
            width = compute_width_along_normal(x, y, normal_pix, self.Bmag[self.sel], object_mask, (px, py))

            contour_points.append((x,y))
            bmag_vals.append(float(Bmag_val))
            bx_vals.append(float(Bx_val))
            by_vals.append(float(By_val))
            normal_x.append(float(normal[0]))
            normal_y.append(float(normal[1]))
            helicity_vals.append(float(helicity))
            widths.append(float(width))

        # extract bubble type and id from JSON
        bubble_type = None
        obj_id = None
        if self.json is not None and "objects" in self.json:
            obj_list = self.json["objects"]
            if self.obj_idx < len(obj_list):
                if "type" in obj_list[self.obj_idx]:
                    bubble_type = int(obj_list[self.obj_idx]["type"])
                if "id" in obj_list[self.obj_idx]:
                    obj_id = str(obj_list[self.obj_idx]["id"])

        # compute mean and std dev for perpoint values
        helicity_arr = np.array(helicity_vals, dtype=float)
        width_arr = np.array(widths, dtype=float)
        bmag_arr = np.array(bmag_vals, dtype=float)
        bx_arr = np.array(bx_vals, dtype=float)
        by_arr = np.array(by_vals, dtype=float)
        
        helicity_mean = float(np.nanmean(helicity_arr))
        helicity_std = float(np.nanstd(helicity_arr))
        width_mean = float(np.nanmean(width_arr))
        width_std = float(np.nanstd(width_arr))
        bmag_mean = float(np.nanmean(bmag_arr))
        bmag_std = float(np.nanstd(bmag_arr))
        bx_mean = float(np.nanmean(bx_arr))
        bx_std = float(np.nanstd(bx_arr))
        by_mean = float(np.nanmean(by_arr))
        by_std = float(np.nanstd(by_arr))

        # compute radius and angle arrays from centroid
        cx, cy = center_of_mass
        contour_arr = np.array(contour_points, dtype=float)
        enclosed_area = path_enclosed_area(contour_arr, (px, py))
        if np.isfinite(enclosed_area) and enclosed_area > 0:
            area = enclosed_area
        dx = contour_arr[:, 0] - cx
        dy = contour_arr[:, 1] - cy
        radius = np.linalg.norm(np.column_stack((dx, dy)), axis=1)
        angle = np.arctan2(dy, dx)
        
        # Save original versions before adjustment
        angle_original = np.array(angle, dtype=float)
        helicity_original = np.array(helicity_arr, dtype=float)
        
        # Adjust helicity and angle based on discontinuities
        # This adjusts angle directly rather than rolling
        helicity_arr, angle = adjust_helicity_and_angle(helicity_arr, angle)
        
        radius_mean = float(np.nanmean(radius))
        radius_std = float(np.nanstd(radius))

        analysis = {
            'center_of_mass': center_of_mass,
            'area': float(area),
            'mask_area': float(mask_area),
            'area_definition': 'contour_enclosed',
            'pixel_size': (px, py),
            'eccentricity': float(eccentricity),
            'contour_points': np.array(contour_points, dtype=float),
            'bmag': bmag_arr,
            'bx': bx_arr,
            'by': by_arr,
            'normal_x': np.array(normal_x, dtype=float),
            'normal_y': np.array(normal_y, dtype=float),
            'helicity': helicity_arr,
            'helicity_original': helicity_original,
            'angle': angle,
            'angle_original': angle_original,
            'width': width_arr,
            'helicity_mean': helicity_mean,
            'helicity_std': helicity_std,
            'width_mean': width_mean,
            'width_std': width_std,
            'bmag_mean': bmag_mean,
            'bmag_std': bmag_std,
            'bx_mean': bx_mean,
            'bx_std': bx_std,
            'by_mean': by_mean,
            'by_std': by_std,
            'radius': radius,
            'radius_mean': radius_mean,
            'radius_std': radius_std,
            'mask_shape': self.sel_shape,
            'bubble_type': bubble_type,
            'obj_id': obj_id
        }

        return analysis

    def save_mask(self, event=None):
        full_mask = np.zeros_like(self.Bmag, dtype=np.uint8)
        full_mask[self.sel] = self.mask

        out_path = f"./ridges/{self.file_name}_obj{self.obj_idx}_ridge_mask.npy"
        np.save(out_path, full_mask)

        analysis = self._analyze_contour(self.mask)
        if analysis is not None:
            analysis_path = f"./ridges/{self.file_name}_obj{self.obj_idx}_ridge_analysis.npz"
            np.savez(analysis_path, **analysis)
            print(f"Saved mask to {out_path} and analysis to {analysis_path}")
        else:
            print(f"Saved mask to {out_path} (no contour analysis available)")

    def toggle_mode(self, event=None):
        self.mode = 'pixel' if self.mode == 'contour' else 'contour'
        self.mode_button.label.set_text(self.mode.title())

    def on_key_press(self, event):
        # Ignore keyboard shortcuts if typing in a text widget
        if hasattr(self, 'text_box_active'):
            # Get all textbox axes
            textbox_axes = [
                self.dBmin_box.ax, self.dBmax_box.ax, self.bclip_box.ax, self.r_box.ax,
                self.widths_box.ax, self.low_box.ax, self.high_box.ax, self.lmin_box.ax
            ]
            # Check if event came from a textbox axis
            if event.inaxes in textbox_axes:
                return
        
        if event.key == '[':
            self.prev_object()
            return
        if event.key == ']':
            self.next_object()
            return
        if event.key == ',':
            self.prev_image()
            return
        if event.key == '.':
            self.next_image()
            return

    def prev_object(self, event=None):
        """Navigate to previous object by alphabetical obj_id, searching across images if needed."""
        if self.json is None or 'objects' not in self.json:
            return
        
        # Get current obj_id
        current_obj_id = self.json['objects'][self.obj_idx].get('id') if self.obj_idx < len(self.json['objects']) else None
        
        # Get all unique obj_ids across all images, sorted
        all_ids = set()
        for path in self.paths:
            file_name = os.path.splitext(os.path.basename(path))[0]
            try:
                _, json_data = load_data_from_file(file_name)
                if "objects" in json_data:
                    for obj in json_data['objects']:
                        obj_id = obj.get('id')
                        if obj_id is not None:
                            all_ids.add(obj_id)
            except:
                pass
        
        all_ids = sorted(all_ids)
        if not all_ids:
            return
        
        # Find current position
        if current_obj_id not in all_ids:
            target_id = all_ids[-1]  # Default to last if current not found
        else:
            current_idx = all_ids.index(current_obj_id)
            target_idx = (current_idx - 1) % len(all_ids)
            target_id = all_ids[target_idx]
        
        # Search for target_id in current image first
        objs = self.json['objects']
        for idx, obj in enumerate(objs):
            if obj.get('id') == target_id:
                self.obj_idx = idx
                self.r = self.json['objects'][self.obj_idx]['r']
                self.update_selection()
                self._update_title()
                return
        
        # Not in current image, search backwards through images
        for search_idx in range(self.idx - 1, -1, -1):
            search_path = self.paths[search_idx]
            search_file_name = os.path.splitext(os.path.basename(search_path))[0]
            try:
                _, search_json = load_data_from_file(search_file_name)
                if "objects" in search_json:
                    for idx, obj in enumerate(search_json['objects']):
                        if obj.get('id') == target_id:
                            # Found it, jump to this image and object
                            self.idx = search_idx
                            self.path = self.paths[self.idx]
                            self.file_name = search_file_name
                            self.load_data()
                            self.clip_data()
                            self.shape = self.Bx.shape
                            self.obj_idx = idx
                            self.r = self.json['objects'][self.obj_idx]['r']
                            self.update_selection()
                            self._update_title()
                            return
            except:
                pass

    def next_object(self, event=None):
        """Navigate to next object by alphabetical obj_id, searching across images if needed."""
        if self.json is None or 'objects' not in self.json:
            return
        
        # Get current obj_id
        current_obj_id = self.json['objects'][self.obj_idx].get('id') if self.obj_idx < len(self.json['objects']) else None
        
        # Get all unique obj_ids across all images, sorted
        all_ids = set()
        for path in self.paths:
            file_name = os.path.splitext(os.path.basename(path))[0]
            try:
                _, json_data = load_data_from_file(file_name)
                if "objects" in json_data:
                    for obj in json_data['objects']:
                        obj_id = obj.get('id')
                        if obj_id is not None:
                            all_ids.add(obj_id)
            except:
                pass
        
        all_ids = sorted(all_ids)
        if not all_ids:
            return
        
        # Find current position
        if current_obj_id not in all_ids:
            target_id = all_ids[0]  # Default to first if current not found
        else:
            current_idx = all_ids.index(current_obj_id)
            target_idx = (current_idx + 1) % len(all_ids)
            target_id = all_ids[target_idx]
        
        # Search for target_id in current image first
        objs = self.json['objects']
        for idx, obj in enumerate(objs):
            if obj.get('id') == target_id:
                self.obj_idx = idx
                self.r = self.json['objects'][self.obj_idx]['r']
                self.update_selection()
                self._update_title()
                return
        
        # Not in current image, search forwards through images
        for search_idx in range(self.idx + 1, len(self.paths)):
            search_path = self.paths[search_idx]
            search_file_name = os.path.splitext(os.path.basename(search_path))[0]
            try:
                _, search_json = load_data_from_file(search_file_name)
                if "objects" in search_json:
                    for idx, obj in enumerate(search_json['objects']):
                        if obj.get('id') == target_id:
                            # Found it, jump to this image and object
                            self.idx = search_idx
                            self.path = self.paths[self.idx]
                            self.file_name = search_file_name
                            self.load_data()
                            self.clip_data()
                            self.shape = self.Bx.shape
                            self.obj_idx = idx
                            self.r = self.json['objects'][self.obj_idx]['r']
                            self.update_selection()
                            self._update_title()
                            return
            except:
                pass

    def prev_image(self, event=None):
        if self.idx <= 0:
            return
        
        # Store current obj_id before changing images
        current_obj_id = None
        if self.json is not None and "objects" in self.json and self.obj_idx < len(self.json['objects']):
            current_obj_id = self.json['objects'][self.obj_idx].get('id')
        
        # Only proceed if next image has matching obj_id
        if current_obj_id is None:
            return
        
        test_idx = self.idx - 1
        if test_idx < 0:
            return
        
        test_path = self.paths[test_idx]
        test_file_name = os.path.splitext(os.path.basename(test_path))[0]
        test_B, test_json = load_data_from_file(test_file_name)
        
        # Check if matching obj_id exists in new image
        obj_idx_in_new = None
        if "objects" in test_json:
            for idx, obj in enumerate(test_json['objects']):
                if obj.get('id') == current_obj_id:
                    obj_idx_in_new = idx
                    break
        
        if obj_idx_in_new is None:
            return  # Don't navigate if matching obj_id doesn't exist
        
        # Navigate to previous image
        self.idx -= 1
        self.path = self.paths[self.idx]
        self.file_name = os.path.splitext(os.path.basename(self.path))[0]
        self.load_data()
        self.clip_data()
        self.shape = self.Bx.shape
        self.obj_idx = obj_idx_in_new
        self.r = self.json['objects'][self.obj_idx]['r']
        self.update_selection()
        self._update_title()

    def next_image(self, event=None):
        if self.idx >= len(self.paths) - 1:
            return
        
        # Store current obj_id before changing images
        current_obj_id = None
        if self.json is not None and "objects" in self.json and self.obj_idx < len(self.json['objects']):
            current_obj_id = self.json['objects'][self.obj_idx].get('id')
        
        # Only proceed if next image has matching obj_id
        if current_obj_id is None:
            return
        
        test_idx = self.idx + 1
        if test_idx >= len(self.paths):
            return
        
        test_path = self.paths[test_idx]
        test_file_name = os.path.splitext(os.path.basename(test_path))[0]
        test_B, test_json = load_data_from_file(test_file_name)
        
        # Check if matching obj_id exists in new image
        obj_idx_in_new = None
        if "objects" in test_json:
            for idx, obj in enumerate(test_json['objects']):
                if obj.get('id') == current_obj_id:
                    obj_idx_in_new = idx
                    break
        
        if obj_idx_in_new is None:
            return  # Don't navigate if matching obj_id doesn't exist
        
        # Navigate to next image
        self.idx += 1
        self.path = self.paths[self.idx]
        self.file_name = os.path.splitext(os.path.basename(self.path))[0]
        self.load_data()
        self.clip_data()
        self.shape = self.Bx.shape
        self.obj_idx = obj_idx_in_new
        self.r = self.json['objects'][self.obj_idx]['r']
        self.update_selection()
        self._update_title()

    def reset_paint_erase(self, event=None):
        # clear the temporary masks
        self.paint_mask[:] = False
        self.erase_mask[:] = False
        
        # recombine masks
        self.combine_masks()
        
        # update the overlays
        self.update_fg()

    def _parse_widths(self, text):
        try:
            text = text.strip()

            # Case 1: "[3,5,7]"
            if text.startswith("[") and text.endswith("]"):
                return [int(x) for x in text[1:-1].split(",") if x.strip()]

            # Case 2: "3,5,7"
            elif "," in text:
                return [int(x.strip()) for x in text.split(",")]

            # Case 3: "5"
            else:
                return [int(text)]

        except Exception:
            print(f"Invalid widths input: '{text}', keeping previous value")
            return self.kwargs.get("line_widths", [5])
