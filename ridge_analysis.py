import os
import json
import re
from collections.abc import Mapping
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

PI = np.pi
TWO_PI = 2 * np.pi

PRB_SINGLE_COLUMN_IN = 3.37
PRB_DOUBLE_COLUMN_IN = 7.0
DEFAULT_FIGURE_DPI = 600
PRB_COLORS = {
    1: "#3B6EA8",  # muted blue
    2: "#D55E00",  # vermillion/orange
    3: "#009E73",  # blue-green
    None: "#666666",
}
TYPE_ROMAN_NUMERALS = {
    1: "I",
    2: "II",
    3: "III",
}

UNIT_LABELS = {
    "area": "nm$^2$",
    "radius": "nm",
    "radius_mean": "nm",
    "radius_std": "nm",
    "width": "nm",
    "width_mean": "nm",
    "width_std": "nm",
    "positive_chirality_length": "nm",
    "negative_chirality_length": "nm",
    "bmag": "T",
    "bmag_mean": "T",
    "bmag_std": "T",
    "bx": "T",
    "bx_mean": "T",
    "bx_std": "T",
    "by": "T",
    "by_mean": "T",
    "by_std": "T",
    "helicity": "rad",
    "helicity_original": "rad",
    "helicity_original_mean": "rad",
    "helicity_original_std": "rad",
    "helicity_mean": "rad",
    "helicity_std": "rad",
    "angle": "rad",
    "angle_original": "rad",
    "eccentricity": "",
}

PROPERTY_LABELS = {
    "area": "Projected area",
    "eccentricity": "Eccentricity",
    "radius": "Radial distance",
    "radius_mean": "Mean radial distance",
    "radius_std": "Radial distance SD",
    "width": "Ridge width",
    "width_mean": "Mean ridge width",
    "width_std": "Ridge width SD",
    "bmag": r"$|B_{\mathrm{ind.}}|$",
    "bmag_mean": r"Mean $|B_{\mathrm{ind.}}|$",
    "bmag_std": r"$|B_{\mathrm{ind.}}|$ SD",
    "bx": r"$B_x$",
    "bx_mean": r"Mean $B_x$",
    "bx_std": r"$B_x$ SD",
    "by": r"$B_y$",
    "by_mean": r"Mean $B_y$",
    "by_std": r"$B_y$ SD",
    "helicity": "Helicity",
    "helicity_original": "Raw helicity",
    "helicity_mean": "Mean helicity",
    "helicity_std": "Helicity SD",
    "helicity_original_mean": "Raw mean helicity",
    "helicity_original_std": "Raw helicity SD",
    "positive_chirality_length": "Positive chirality arc length",
    "negative_chirality_length": "Negative chirality arc length",
    "angle": r"Contour angle $\theta$",
    "angle_original": r"Raw contour angle $\theta$",
    "normal_x": r"Normal vector $x$ component",
    "normal_y": r"Normal vector $y$ component",
}

PER_POINT_PROPERTIES = {
    "helicity",
    "helicity_original",
    "bmag",
    "bx",
    "by",
    "width",
    "radius",
    "normal_x",
    "normal_y",
    "angle",
    "angle_original",
}

PROPERTY_HISTOGRAM_ORDER = (
    # Morphology and geometry first.
    "area",
    "eccentricity",
    "radius",
    "radius_mean",
    "radius_std",
    "width",
    "width_mean",
    "width_std",
    # Magnetic field and helicity/chirality later.
    "bmag",
    "bmag_mean",
    "bmag_std",
    "bx",
    "bx_mean",
    "bx_std",
    "by",
    "by_mean",
    "by_std",
    "helicity",
    "helicity_original",
    "helicity_mean",
    "helicity_std",
    "helicity_original_mean",
    "helicity_original_std",
)

PROPERTY_AXIS_GROUPS = (
    ("bx", "by"),
)

PROPERTY_HISTOGRAM_QUANTILE_LIMITS = {
    # Per-point width can have long tails when the local Bmag half-height
    # threshold is weak; keep the overview histogram readable.
    "width": (1, 95),
}

HISTOGRAM_METADATA_PROPERTIES = {
    "best",
    "simulation_source",
    "simulation_domain_id",
    "simulation_frame",
    "simulation_frame_index",
    "simulation_mask_kind",
    "simulation_projection",
    "simulation_type",
    "simulation_tags",
    "simulation_is_stripe",
    "simulation_ridge_detection",
    "simulation_ridge_path_closed",
    "simulation_close_attempted",
    "simulation_close_succeeded",
    "simulation_detected_ridge_points",
    "simulation_angular_bmag_points",
    "simulation_closed_loop_attempted",
    "simulation_closed_loop_succeeded",
    "simulation_ellipse_center",
    "simulation_ellipse_axes",
    "simulation_ellipse_angle",
    "simulation_ellipse_eccentricity",
    "simulation_ellipse_method",
    "simulation_induction_shift",
    "simulation_periodic_roll",
    "simulation_search_mask_pixels",
    "simulation_dw_outer_radius_pixels",
    "simulation_dw_outer_expansion_pixels",
    "projected_dw_mask_pixels",
    "ridge_path_closed",
    "mask_area",
    "area_raw",
    "area_enclosed",
    "area_definition",
}

DEFAULT_HISTOGRAM_EXCLUDE_PROPERTIES = {
    "best",
    "center_of_mass",
    "pixel_size",
    "contour_points",
    "normal_x",
    "normal_y",
    "angle_original",
    "bx",
    "bx_std",
    "by",
    "by_std",
    "bx_mean",
    "by_mean",
    "bmag_mean",
    "bmag_std",
    "mask_shape",
    "bubble_type",
    "obj_id",
    "angle",
    "helicity_original",
    "helicity_original_mean",
    "helicity_original_std",
    "helicity_std",
    "helicity_mean",
    "helicity_segment",
    "positive_chirality_length",
    "negative_chirality_length",
    "projected_dw_area",
    "width_mean",
    "width_std",
    "radius_mean",
    "radius_std",
} | HISTOGRAM_METADATA_PROPERTIES

COMPARISON_HISTOGRAM_EXCLUDE_PROPERTIES = {
    "width",
    "width_mean",
    "width_std",
    "helicity",
    "helicity_original",
    "helicity_mean",
    "helicity_std",
    "helicity_original_mean",
    "helicity_original_std",
}

NONNEGATIVE_PROPERTIES = {
    "area",
    "projected_dw_area",
    "mask_area",
    "radius",
    "radius_mean",
    "radius_std",
    "width",
    "width_mean",
    "width_std",
    "positive_chirality_length",
    "negative_chirality_length",
    "bmag",
    "bmag_mean",
    "bmag_std",
}


def apply_prb_style():
    """Set compact Matplotlib defaults suitable for APS/PRB figure drafts."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.dpi": DEFAULT_FIGURE_DPI,
        "savefig.dpi": DEFAULT_FIGURE_DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _figsize(width="single", height=None, nrows=1, ncols=1):
    if isinstance(width, (int, float)):
        fig_width = float(width)
    elif width == "double":
        fig_width = PRB_DOUBLE_COLUMN_IN
    else:
        fig_width = PRB_SINGLE_COLUMN_IN
    if height is None:
        height = max(1.45 * nrows, 2.25)
        if ncols > 1:
            height = max(height, 2.4)
    return fig_width, height


def _type_color(bubble_type):
    return PRB_COLORS.get(bubble_type, "#666666")


def _type_roman(bubble_type):
    try:
        return TYPE_ROMAN_NUMERALS.get(int(bubble_type), str(bubble_type))
    except (TypeError, ValueError):
        return str(bubble_type)


def _type_label(bubble_type, prefix="Type"):
    if bubble_type is None:
        return f"{prefix} ?" if prefix else "?"
    value = _type_roman(bubble_type)
    return f"{prefix} {value}" if prefix else value


def _normalize_bubble_type_filter(bubble_type=(2, 3), exclude_type1=None):
    """Normalize bubble_type selection to a set of ints, or None for all types."""
    if bubble_type is None:
        selected = None
    elif isinstance(bubble_type, (int, np.integer)):
        selected = {int(bubble_type)}
    else:
        selected = {int(t) for t in bubble_type}

    if exclude_type1:
        if selected is None:
            selected = {2, 3}
        else:
            selected = set(selected)
            selected.discard(1)
    return selected


def _bubble_type_matches(bubble_type, selected_types):
    if selected_types is None:
        return True
    return bubble_type in selected_types


def _apply_legacy_helicity_plot_kwargs(kwargs, *, scatter, average, bubble_type):
    """Accept old flag names while keeping the public plotting API compact."""
    kwargs = dict(kwargs)
    if "exclude_type1" in kwargs:
        bubble_type = _normalize_bubble_type_filter(
            bubble_type,
            exclude_type1=kwargs.pop("exclude_type1"),
        )
    if "scatter_only" in kwargs:
        # Previous behavior used scatter_only=True to suppress connecting lines.
        # Raw ridges are now scatter-only whenever scatter=True.
        scatter = True if kwargs.pop("scatter_only") else scatter
    if "plot_average" in kwargs:
        average = bool(kwargs.pop("plot_average"))
    kwargs.pop("line_alpha", None)
    kwargs.pop("line_width", None)
    kwargs.pop("experimental_linestyle", None)
    kwargs.pop("simulation_linestyle", None)
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected plotting option(s): {unknown}")
    return scatter, average, bubble_type


def _metric_label(name):
    unit = UNIT_LABELS.get(name, "")
    pretty = PROPERTY_LABELS.get(name, name.replace("_", " ").title())
    return f"{pretty} ({unit})" if unit else pretty


def _property_title(name):
    return PROPERTY_LABELS.get(name, name.replace("_", " ").title())


def _order_properties_for_histograms(properties):
    preferred = {name: i for i, name in enumerate(PROPERTY_HISTOGRAM_ORDER)}
    return sorted(properties, key=lambda prop: (preferred.get(prop, len(preferred)), prop))


def _histogram_xlim(values, property_name=None):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return (0, 1)

    if property_name in PROPERTY_HISTOGRAM_QUANTILE_LIMITS and finite.size > 10:
        qlo, qhi = PROPERTY_HISTOGRAM_QUANTILE_LIMITS[property_name]
        xmin, xmax = np.nanpercentile(finite, [qlo, qhi])
        xmin, xmax = float(xmin), float(xmax)
    else:
        xmin, xmax = float(np.nanmin(finite)), float(np.nanmax(finite))

    margin = (xmax - xmin) * 0.05 if xmax > xmin else 0.5
    if property_name in NONNEGATIVE_PROPERTIES:
        xmin = max(0.0, xmin - margin)
        return (xmin, xmax + margin)
    return (xmin - margin, xmax + margin)


def _histogram_bin_edges(xlim, bins):
    if np.ndim(bins) == 0:
        return np.linspace(xlim[0], xlim[1], int(bins) + 1)
    return bins


def _property_axis_group(property_name):
    for group in PROPERTY_AXIS_GROUPS:
        if property_name in group:
            return group
    return (property_name,)


def _scale_values(values, property_name, data=None):
    values = np.asarray(values, dtype=float)
    if property_name == "area":
        return values * 1e18
    if property_name in {
        "width",
        "width_mean",
        "width_std",
        "positive_chirality_length",
        "negative_chirality_length",
    }:
        return values * 1e9
    if property_name in {"radius", "radius_mean", "radius_std"} and data is not None:
        pixel_size = np.asarray(data.get("pixel_size", [1.0]), dtype=float).ravel()
        px = float(pixel_size[0]) if pixel_size.size else 1.0
        return values * px * 1e9
    return values


def _histogram_values(data, property_name):
    values = _scale_values(np.asarray(data[property_name]).ravel(), property_name, data)
    if property_name in {"helicity", "helicity_original"}:
        values = _wrap_to_pi(values)
    return values


def _wrap_to_pi(values):
    values = np.asarray(values, dtype=float)
    return np.arctan2(np.sin(values), np.cos(values))


def _induction_magnitude_limits(
    Bmag,
    *,
    region="image",
    zoom_bounds=None,
    percentiles=None,
    vmin=None,
    vmax=None,
):
    """Choose magnitude limits from a full image or zoomed window."""
    values = np.asarray(Bmag, dtype=float)
    if region in {"zoom", "visible", "domain"} and zoom_bounds is not None:
        xmin, xmax, ymin, ymax = zoom_bounds
        x0 = max(int(np.floor(xmin + 0.5)), 0)
        x1 = min(int(np.ceil(xmax + 0.5)), values.shape[1])
        y0 = max(int(np.floor(ymin + 0.5)), 0)
        y1 = min(int(np.ceil(ymax + 0.5)), values.shape[0])
        if x1 > x0 and y1 > y0:
            values = values[y0:y1, x0:x1]
    elif region != "image":
        raise ValueError("cbar_region must be 'image', 'zoom', 'visible', or 'domain'.")

    finite = values[np.isfinite(values)]
    if finite.size:
        if percentiles is not None:
            low, high = percentiles
            cmin, cmax = np.nanpercentile(finite, [low, high])
        else:
            cmin = np.nanmin(finite)
            cmax = np.nanmax(finite)
        if vmin is None:
            vmin = float(cmin)
        if vmax is None:
            vmax = float(cmax)
    return vmin, vmax


def _real_space_unit_scale(unit):
    unit = str(unit)
    scales = {
        "m": 1.0,
        "um": 1e6,
        "micron": 1e6,
        "microns": 1e6,
        "µm": 1e6,
        "nm": 1e9,
        "pm": 1e12,
    }
    if unit not in scales:
        raise ValueError("real_space_unit must be one of 'm', 'um', 'µm', 'nm', or 'pm'.")
    return scales[unit]


def _real_space_unit_label(unit):
    if unit in {"um", "micron", "microns", "µm"}:
        return r"$\mu$m"
    return str(unit)


def _normalize_pixel_size(pixel_size=None, default=(1.0, 1.0)):
    if pixel_size is None:
        pixel_size = default
    values = np.asarray(pixel_size, dtype=float).ravel()
    if values.size == 0:
        values = np.asarray(default, dtype=float).ravel()
    px = float(values[0])
    py = float(values[1] if values.size > 1 else values[0])
    return px, py


def _pixel_size_from_analysis_data(data, default=(1.0, 1.0)):
    if data is not None and "pixel_size" in data:
        return _normalize_pixel_size(data["pixel_size"], default=default)
    return _normalize_pixel_size(default)


def _pixel_size_from_json(json_data, default=(1.0, 1.0)):
    if isinstance(json_data, dict):
        metadata = json_data.get("metadata", {})
        if isinstance(metadata, dict) and "pixelsize" in metadata:
            ps = np.asarray(metadata["pixelsize"], dtype=float).ravel()
            if ps.size >= 2:
                return float(ps[1]), float(ps[0])
            if ps.size == 1:
                return float(ps[0]), float(ps[0])
    return _normalize_pixel_size(default)


def _display_geometry(
    image_shape,
    bounds=None,
    *,
    pixel_size=(1.0, 1.0),
    real_space=True,
    real_space_unit="nm",
    origin="lower",
):
    """Return imshow extent, axis limits, and point transform for a zoomed panel."""
    if origin not in {"lower", "upper"}:
        raise ValueError("origin must be 'lower' or 'upper'.")
    nrows, ncols = tuple(np.asarray(image_shape, dtype=int).ravel()[:2])
    if bounds is None:
        bounds = (-0.5, ncols - 0.5, -0.5, nrows - 0.5)
    xmin, xmax, ymin, ymax = bounds

    if not real_space:
        def _transform_points_px(points):
            points = np.asarray(points, dtype=float)
            if points.size == 0:
                return points.reshape((-1, 2)) if points.ndim == 1 else points.copy()
            transformed = points.copy()
            transformed[:, 0] = points[:, 0] - xmin
            transformed[:, 1] = points[:, 1] - ymin
            return transformed

        if origin == "lower":
            y_extent = (-0.5 - ymin, nrows - 0.5 - ymin)
            ylim = (0.0, ymax - ymin)
        else:
            y_extent = (nrows - 0.5 - ymin, -0.5 - ymin)
            ylim = (ymax - ymin, 0.0)
        return {
            "extent": [
                -0.5 - xmin,
                ncols - 0.5 - xmin,
                y_extent[0],
                y_extent[1],
            ],
            "xlim": (0.0, xmax - xmin),
            "ylim": ylim,
            "unit_label": "px",
            "transform_points": _transform_points_px,
        }

    px, py = _normalize_pixel_size(pixel_size)
    unit_scale = _real_space_unit_scale(real_space_unit)
    sx = px * unit_scale
    sy = py * unit_scale

    def _transform_points(points):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return points.reshape((-1, 2)) if points.ndim == 1 else points.copy()
        transformed = points.copy()
        transformed[:, 0] = (points[:, 0] - xmin) * sx
        transformed[:, 1] = (points[:, 1] - ymin) * sy
        return transformed

    if origin == "lower":
        y_extent = [(-0.5 - ymin) * sy, (nrows - 0.5 - ymin) * sy]
        ylim = (0.0, (ymax - ymin) * sy)
    else:
        y_extent = [(nrows - 0.5 - ymin) * sy, (-0.5 - ymin) * sy]
        ylim = ((ymax - ymin) * sy, 0.0)

    return {
        "extent": [
            (-0.5 - xmin) * sx,
            (ncols - 0.5 - xmin) * sx,
            y_extent[0],
            y_extent[1],
        ],
        "xlim": (0.0, (xmax - xmin) * sx),
        "ylim": ylim,
        "unit_label": _real_space_unit_label(real_space_unit),
        "transform_points": _transform_points,
    }


def _cielab_induction_rgba(
    Bx,
    By,
    *,
    vmin=0.0,
    vmax=None,
    brightness="amplitude",
    alpha="uniform",
    shift=0.0,
    flip_y=False,
):
    """Render Bx/By as CIELAB-like vector color inspired by SPLEEM/cielab.py."""
    Bx = np.asarray(Bx, dtype=float)
    By = np.asarray(By, dtype=float)
    if Bx.shape != By.shape:
        raise ValueError("Bx and By must have the same shape.")
    if flip_y:
        By = -By

    complex_field = Bx + 1j * By
    amp = np.abs(complex_field)
    finite = np.isfinite(Bx) & np.isfinite(By) & np.isfinite(amp)
    if vmax is None:
        finite_amp = amp[finite]
        vmax = float(np.nanmax(finite_amp)) if finite_amp.size else 1.0
    if vmin is None:
        vmin = 0.0
    vmax = float(vmax)
    vmin = float(vmin)
    denom = vmax - vmin
    if not np.isfinite(denom) or denom <= 0:
        denom = max(abs(vmax), 1.0)

    amp_norm = np.clip((amp - vmin) / denom, 0.0, 1.0)
    amp_norm[~finite] = 0.0

    vals = {
        "uniform": lambda a: np.ones_like(a),
        "amplitude": lambda a: a,
        "intensity": lambda a: a**2,
    }
    if brightness not in vals:
        raise ValueError("brightness must be 'uniform', 'amplitude', or 'intensity'.")
    if alpha not in vals:
        raise ValueError("alpha must be 'uniform', 'amplitude', or 'intensity'.")

    hue = (np.angle(complex_field) + np.pi - shift) / 2
    pi6 = np.pi / 6

    def _sin2(array, offset):
        return np.sin(array - offset) ** 2

    r = _sin2(hue, 0.15 * pi6) + 0.35 * _sin2(hue, 3.15 * pi6)
    b = _sin2(hue, 4.25 * pi6)
    g = 0.6 * _sin2(hue, 2 * pi6) + 0.065 * _sin2(hue, 5.05 * pi6) + 0.445 * b + 0.33 * r
    bvalue = vals[brightness](amp_norm)
    avalue = vals[alpha](amp_norm)

    rgba = np.zeros(Bx.shape + (4,), dtype=float)
    rgba[..., 0] = np.clip(r * bvalue, 0, 1)
    rgba[..., 1] = np.clip(g * bvalue, 0, 1)
    rgba[..., 2] = np.clip(b * bvalue, 0, 1)
    rgba[..., 3] = np.clip(avalue, 0, 1)
    rgba[~finite, 3] = 0.0
    return rgba


def _add_induction_colorwheel(
    ax,
    *,
    res=128,
    scale=0.22,
    align_x="right",
    align_y="bottom",
    brightness="amplitude",
    alpha="uniform",
    shift=0.0,
    flip_y=False,
):
    """Add an induction direction/magnitude CIELAB color wheel."""
    grid = np.linspace(-1, 1, int(res))
    x, y = np.meshgrid(grid, grid)
    outside = x**2 + y**2 > 1
    rgba = _cielab_induction_rgba(
        x,
        y,
        vmin=0,
        vmax=1,
        brightness=brightness,
        alpha=alpha,
        shift=shift,
        flip_y=flip_y,
    )
    rgba[outside, :] = 0.0

    try:
        ax.figure.canvas.draw()
        bbox = ax.get_window_extent(ax.figure.canvas.get_renderer())
        width_px = max(float(bbox.width), 1.0)
        height_px = max(float(bbox.height), 1.0)
    except Exception:
        width_px = height_px = 1.0
    side_px = float(scale) * min(width_px, height_px)
    width_frac = side_px / width_px
    height_frac = side_px / height_px

    if align_x == "right":
        left, right = 1.0 - width_frac, 1.0
    elif align_x == "left":
        left, right = 0.0, width_frac
    else:
        raise ValueError("colorwheel_align_x must be 'left' or 'right'.")

    if align_y == "bottom":
        bottom, top = 0.0, height_frac
    elif align_y == "top":
        bottom, top = 1.0 - height_frac, 1.0
    else:
        raise ValueError("colorwheel_align_y must be 'top' or 'bottom'.")

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    aspect = ax.get_aspect()
    ax.imshow(
        rgba,
        origin="lower",
        extent=[left, right, bottom, top],
        transform=ax.transAxes,
        clip_on=False,
        zorder=10,
        aspect="equal",
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect(aspect)


def _is_closed_point_path(points, max_gap=2.0):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 3:
        return False
    return np.linalg.norm(points[0, :2] - points[-1, :2]) <= max_gap


def _rasterized_closed_path_area(points, pixel_size, pad=3):
    """Estimate enclosed area by filling a rasterized closed path."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
        return np.nan
    xy_float = points[:, :2]
    if not np.all(np.isfinite(xy_float)):
        return np.nan

    pixel_size = np.asarray(pixel_size, dtype=float).ravel()
    px = float(pixel_size[0]) if pixel_size.size >= 1 else 1.0
    py = float(pixel_size[1]) if pixel_size.size >= 2 else px
    if not np.isfinite(px) or not np.isfinite(py) or px <= 0 or py <= 0:
        return np.nan

    xy = np.rint(xy_float).astype(int)
    if np.linalg.norm(xy[0] - xy[-1]) > 0:
        xy = np.vstack([xy, xy[0]])

    xy_min = xy.min(axis=0) - int(pad)
    shifted = xy - xy_min
    xy_max = shifted.max(axis=0) + int(pad) + 1
    if np.any(xy_max <= 0):
        return np.nan

    boundary = np.zeros((int(xy_max[1]) + 1, int(xy_max[0]) + 1), dtype=bool)
    for (x0, y0), (x1, y1) in zip(shifted[:-1], shifted[1:]):
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        if steps <= 0:
            continue
        xs = np.rint(np.linspace(x0, x1, steps)).astype(int)
        ys = np.rint(np.linspace(y0, y1, steps)).astype(int)
        valid = (
            (xs >= 0)
            & (xs < boundary.shape[1])
            & (ys >= 0)
            & (ys < boundary.shape[0])
        )
        boundary[ys[valid], xs[valid]] = True

    if not np.any(boundary):
        return np.nan
    filled = ndi.binary_fill_holes(boundary)
    return float(np.count_nonzero(filled) * px * py)


def _path_enclosed_area(points, pixel_size):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 3:
        return np.nan
    pixel_size = np.asarray(pixel_size, dtype=float).ravel()
    px = float(pixel_size[0]) if pixel_size.size >= 1 else 1.0
    py = float(pixel_size[1]) if pixel_size.size >= 2 else px
    x = points[:, 0] * px
    y = points[:, 1] * py
    if not np.allclose(points[0, :2], points[-1, :2], atol=2.0):
        x = np.r_[x, x[0]]
        y = np.r_[y, y[0]]
    shoelace_area = float(abs(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))

    # A few ridge paths are visually closed but self-cross or double back.
    # Shoelace area is algebraic, so those loops can cancel to nearly zero.
    raster_area = _rasterized_closed_path_area(points, pixel_size)
    if np.isfinite(raster_area) and raster_area > 0:
        if not np.isfinite(shoelace_area) or shoelace_area <= 0:
            return raster_area
        if raster_area > 1.25 * shoelace_area:
            return raster_area
    return shoelace_area


def _path_eccentricity(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[0] < 3:
        return np.nan
    xy = points[:, :2]
    xy = xy[np.all(np.isfinite(xy), axis=1)]
    if xy.shape[0] < 3:
        return np.nan
    cov = np.cov(xy.T)
    eigvals = np.sort(np.linalg.eigvalsh(cov))
    if eigvals[-1] <= 0:
        return 0.0
    return float(np.sqrt(max(0.0, 1.0 - eigvals[0] / eigvals[-1])))


def _contour_step_lengths(contour_points, pixel_size):
    contour = np.asarray(contour_points, dtype=float)
    if contour.ndim != 2 or contour.shape[0] == 0 or contour.shape[1] < 2:
        return np.array([], dtype=float)

    pixel_size = np.asarray(pixel_size, dtype=float).ravel()
    px = float(pixel_size[0]) if pixel_size.size >= 1 else 1.0
    py = float(pixel_size[1]) if pixel_size.size >= 2 else px

    next_points = np.roll(contour[:, :2], -1, axis=0)
    dxy = next_points - contour[:, :2]
    return np.hypot(dxy[:, 0] * px, dxy[:, 1] * py)


def _chirality_lengths(contour_points, helicity, pixel_size):
    lengths = _contour_step_lengths(contour_points, pixel_size)
    helicity = np.asarray(helicity, dtype=float).ravel()
    n = min(len(lengths), len(helicity))
    if n == 0:
        return np.nan, np.nan

    lengths = lengths[:n]
    helicity = helicity[:n]
    finite = np.isfinite(lengths) & np.isfinite(helicity)
    positive = float(np.sum(lengths[finite & (helicity > 0)]))
    negative = float(np.sum(lengths[finite & (helicity < 0)]))
    return positive, negative


def _add_derived_ridge_properties(data):
    if (
        "positive_chirality_length" not in data
        or "negative_chirality_length" not in data
    ) and {"contour_points", "helicity", "pixel_size"}.issubset(data):
        positive, negative = _chirality_lengths(
            data["contour_points"],
            data["helicity"],
            data["pixel_size"],
        )
        data.setdefault("positive_chirality_length", np.asarray(positive))
        data.setdefault("negative_chirality_length", np.asarray(negative))
    return data


def _unwrap_contiguous(values, discont=np.pi):
    """Unwrap finite runs while preserving NaN gaps."""
    values = np.asarray(values, dtype=float)
    out = values.copy()
    finite = np.isfinite(values)
    start = None
    for i, ok in enumerate(finite):
        if ok and start is None:
            start = i
        if start is not None and (not ok or i == len(values) - 1):
            stop = i if not ok else i + 1
            if stop - start > 1:
                out[start:stop] = np.unwrap(values[start:stop], discont=discont)
            start = None
    return out


def _segments_from_breaks(n, breaks):
    """Return slice objects for segments split after each break index."""
    breaks = sorted({int(b) for b in breaks if 0 <= int(b) < n - 1})
    start = 0
    segments = []
    for break_idx in breaks:
        stop = break_idx + 1
        if stop > start:
            segments.append(slice(start, stop))
        start = stop
    if start < n:
        segments.append(slice(start, n))
    return segments


def _breaks_from_nan(values):
    finite = np.isfinite(values)
    return np.where(~(finite[:-1] & finite[1:]))[0].tolist()


def _longest_finite_segment(segments, *arrays):
    best = segments[0] if segments else slice(0, 0)
    best_len = -1
    for seg in segments:
        mask = np.ones(seg.stop - seg.start, dtype=bool)
        for arr in arrays:
            mask &= np.isfinite(arr[seg])
        count = int(mask.sum())
        if count > best_len:
            best = seg
            best_len = count
    return best


def _center_helicity_branch(helicity, branch_step=np.pi, max_shift=4):
    """Shift helicity by k*pi so the curve sits on the centered branch."""
    helicity = np.asarray(helicity, dtype=float)
    finite = np.isfinite(helicity)
    if not np.any(finite):
        return helicity.copy(), 0.0

    best = helicity.copy()
    best_shift = 0.0
    best_score = np.inf
    for k in range(-max_shift, max_shift + 1):
        shift = k * branch_step
        candidate = helicity + shift
        vals = candidate[finite]
        # Prefer the branch whose helicity values are concentrated around 0.
        score = np.nanmedian(np.abs(vals)) + 0.15 * abs(np.nanmean(vals))
        if score < best_score:
            best = candidate
            best_shift = shift
            best_score = score
    return best, best_shift


def _paired_opposite_jump_count(helicity, jump_threshold=0.75 * np.pi):
    """Count adjacent large jumps with opposite signs, a branch spike signature."""
    helicity = np.asarray(helicity, dtype=float)
    dh = np.diff(helicity)
    jumps = np.where(np.isfinite(dh) & (np.abs(dh) > jump_threshold))[0]
    count = 0
    for left, right in zip(jumps[:-1], jumps[1:]):
        if np.sign(dh[left]) != np.sign(dh[right]):
            count += 1
    return count


def _longest_true_run(mask):
    best = 0
    current = 0
    for ok in np.asarray(mask, dtype=bool):
        current = current + 1 if ok else 0
        best = max(best, current)
    return best


def _smooth_by_angle(angle, values, window=5):
    """Return values sorted by angle with a short median smooth."""
    order = np.argsort(angle)
    x = angle[order]
    y = values[order]
    if len(y) >= window:
        y = ndi.median_filter(y, size=window, mode="nearest")
    return x, y


def _monotonicity_score(angle, helicity, breaks=None, tolerance=0.35):
    """Return a robust fraction of upward helicity steps in each angle segment."""
    if breaks is None:
        breaks = []
    angle = np.asarray(angle, dtype=float)
    helicity = np.asarray(helicity, dtype=float)
    bad = 0
    total = 0
    for seg in _segments_from_breaks(len(angle), breaks):
        x = angle[seg]
        y = helicity[seg]
        finite = np.isfinite(x) & np.isfinite(y)
        x = x[finite]
        y = y[finite]
        if len(x) < 4:
            continue
        x, y = _smooth_by_angle(x, y, window=5)
        dy = np.diff(y)
        dx = np.diff(x)
        valid = dx > 0
        if np.any(valid):
            significant = valid & (np.abs(dy) > tolerance)
            bad += int(np.sum(dy[significant] > 0))
            total += int(np.sum(significant))
    return bad / total if total else 0.0


def _helicity_reversal_metrics(angle, helicity, breaks=None, tolerance=0.18, window=7):
    """Measure larger-scale upward excursions in an expected decreasing curve."""
    if breaks is None:
        breaks = []
    angle = np.asarray(angle, dtype=float)
    helicity = np.asarray(helicity, dtype=float)
    best = {
        "upward_excursion": 0.0,
        "downward_excursion": 0.0,
        "variation_ratio": 0.0,
        "reversal_count": 0,
    }

    for seg in _segments_from_breaks(len(angle), breaks):
        x = angle[seg]
        y = helicity[seg]
        finite = np.isfinite(x) & np.isfinite(y)
        x = x[finite]
        y = y[finite]
        if len(x) < max(8, window):
            continue

        x, y = _smooth_by_angle(x, y, window=window)
        dy = np.diff(y)
        significant = dy[np.abs(dy) > tolerance]
        if significant.size == 0:
            continue

        upward = float(np.sum(significant[significant > 0]))
        downward = float(-np.sum(significant[significant < 0]))
        net = float(abs(y[-1] - y[0]))
        total_variation = float(np.sum(np.abs(significant)))
        variation_ratio = total_variation / max(net, 1e-6)
        signs = np.sign(significant)
        signs = signs[signs != 0]
        reversal_count = int(np.sum(signs[1:] * signs[:-1] < 0)) if len(signs) > 1 else 0

        if upward > best["upward_excursion"]:
            best = {
                "upward_excursion": upward,
                "downward_excursion": downward,
                "variation_ratio": variation_ratio,
                "reversal_count": reversal_count,
            }

    return best


def _repair_shift_undo_artifacts(
    helicity,
    *,
    branch_step=np.pi,
    jump_threshold=0.75 * np.pi,
    max_jump_multiple=1.6,
):
    """Repair local branch shifts that later undo themselves."""
    helicity = np.asarray(helicity, dtype=float).copy()
    if len(helicity) < 4:
        return helicity, []

    repairs = []
    changed = True
    while changed:
        changed = False
        dh = np.diff(helicity)
        jump_indices = np.where(np.isfinite(dh) & (np.abs(dh) > jump_threshold))[0]
        if len(jump_indices) < 2:
            break

        for left, right in zip(jump_indices[:-1], jump_indices[1:]):
            jump_left = dh[left]
            jump_right = dh[right]
            if np.sign(jump_left) == np.sign(jump_right):
                continue

            multiple = int(np.round(jump_left / branch_step))
            if multiple == 0 or abs(multiple) > max_jump_multiple:
                continue

            start = int(left + 1)
            stop = int(right + 1)
            if stop - start < 1:
                continue

            shift = -multiple * branch_step
            before = np.nanmedian(np.abs(helicity))
            candidate = helicity.copy()
            candidate[start:stop] += shift
            after = np.nanmedian(np.abs(candidate))
            new_dh = np.diff(candidate)
            old_jump_count = int(np.sum(np.isfinite(dh) & (np.abs(dh) > jump_threshold)))
            new_jump_count = int(np.sum(np.isfinite(new_dh) & (np.abs(new_dh) > jump_threshold)))
            old_paired_count = _paired_opposite_jump_count(helicity, jump_threshold)
            new_paired_count = _paired_opposite_jump_count(candidate, jump_threshold)

            if (
                new_jump_count < old_jump_count
                or new_paired_count < old_paired_count
                or after <= before + 0.05
            ):
                helicity = candidate
                repairs.append({
                    "start": start,
                    "stop": stop,
                    "shift": float(shift),
                    "left_jump": float(jump_left),
                    "right_jump": float(jump_right),
                })
                changed = True
                break

    return helicity, repairs


def helicity_outlier_score(helicity, angle, breaks=None):
    """Score residual helicity curves that violate expected monotonic structure."""
    if breaks is None:
        breaks = []
    angle = np.asarray(angle, dtype=float)
    helicity = np.asarray(helicity, dtype=float)
    finite = np.isfinite(angle) & np.isfinite(helicity)
    if not np.any(finite):
        return {
            "is_outlier": True,
            "monotonicity": np.nan,
            "range": np.nan,
            "max_abs": np.nan,
            "n_breaks": len(breaks),
            "high_quadrant_count": 0,
            "high_quadrant_run": 0,
        }

    mono = _monotonicity_score(angle, helicity, breaks)
    reversal = _helicity_reversal_metrics(angle, helicity, breaks)
    h_range = float(np.nanmax(helicity[finite]) - np.nanmin(helicity[finite]))
    max_abs = float(np.nanmax(np.abs(helicity[finite])))
    paired_jumps = _paired_opposite_jump_count(helicity)
    high_quadrant = finite & (angle > 0) & (angle < np.pi / 4) & (helicity > np.pi / 2)
    high_quadrant_count = int(np.sum(high_quadrant))
    high_quadrant_run = int(_longest_true_run(high_quadrant))
    high_quadrant_plateau = high_quadrant_count >= 8 and high_quadrant_run >= 8
    sustained_bounce = (
        mono > 0.28
        and reversal["upward_excursion"] > 0.70 * np.pi
        and reversal["variation_ratio"] > 1.35
        and reversal["reversal_count"] >= 8
    )
    dense_reversal_bounce = (
        reversal["upward_excursion"] > 0.80 * np.pi
        and reversal["variation_ratio"] > 1.70
        and reversal["reversal_count"] >= 18
    )
    is_outlier = (
        mono > 0.38
        or sustained_bounce
        or dense_reversal_bounce
        or high_quadrant_plateau
        or h_range > 2.85 * np.pi
        or max_abs > 2.25 * np.pi
        or len(breaks) > 8
    )
    return {
        "is_outlier": bool(is_outlier),
        "monotonicity": float(mono),
        "range": h_range,
        "max_abs": max_abs,
        "n_breaks": int(len(breaks)),
        "paired_jumps": int(paired_jumps),
        "upward_excursion": float(reversal["upward_excursion"]),
        "downward_excursion": float(reversal["downward_excursion"]),
        "variation_ratio": float(reversal["variation_ratio"]),
        "reversal_count": int(reversal["reversal_count"]),
        "sustained_bounce": bool(sustained_bounce),
        "dense_reversal_bounce": bool(dense_reversal_bounce),
        "high_quadrant_count": high_quadrant_count,
        "high_quadrant_run": high_quadrant_run,
        "high_quadrant_plateau": bool(high_quadrant_plateau),
    }


def _segment_level_crossings(angle, values, segments, levels=(0.0,), atol=1e-9):
    crossings = []
    levels = tuple(float(level) for level in levels)
    for seg in segments:
        idx = np.arange(seg.start, seg.stop)
        a = angle[seg]
        y = values[seg]
        finite = np.isfinite(a) & np.isfinite(y)
        idx, a, y = idx[finite], a[finite], y[finite]
        if len(a) == 0:
            continue

        for level in levels:
            centered = y - level
            exact = np.where(np.isclose(centered, 0.0, atol=atol))[0]
            for i in exact:
                crossings.append((len(a), float(a[i]), int(idx[i]), level))

            if len(a) < 2:
                continue
            crossing = np.where(centered[:-1] * centered[1:] < 0)[0]
            for i in crossing:
                denom = y[i + 1] - y[i]
                frac = 0.0 if abs(denom) < 1e-12 else (level - y[i]) / denom
                crossings.append((len(a), float(a[i] + frac * (a[i + 1] - a[i])), int(idx[i]), level))
    return crossings


def _segment_zero_crossings(angle, helicity, segments):
    return _segment_level_crossings(angle, helicity, segments, levels=(0.0,))


def _break_midpoint_reference(angle, helicity, breaks):
    candidates = []
    n = len(angle)
    for break_idx in breaks:
        i = int(break_idx)
        if i < 0 or i >= n - 1:
            continue
        a0, a1 = angle[i], angle[i + 1]
        h0, h1 = helicity[i], helicity[i + 1]
        if not np.all(np.isfinite([a0, a1, h0, h1])):
            continue
        h_mid = 0.5 * (h0 + h1)
        a_mid = 0.5 * (a0 + a1)
        candidates.append((abs(h_mid), float(a_mid), i))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _angle_reference_for_alignment(angle, helicity, segments, breaks=None):
    """Choose the contour angle that should become theta=0."""
    if breaks is None:
        breaks = []

    crossings = _segment_zero_crossings(angle, helicity, segments)
    if crossings:
        # Prefer zero crossings supported by the longest continuous segment.
        crossings.sort(key=lambda item: (-item[0], abs(item[1])))
        return crossings[0][1]

    # If a physical jump splits the zero crossing, center theta at that jump.
    jump_ref = _break_midpoint_reference(angle, helicity, breaks)
    if jump_ref is not None:
        return jump_ref

    finite = np.isfinite(angle) & np.isfinite(helicity)
    if np.any(finite):
        idx = np.nanargmin(np.abs(helicity[finite]))
        return float(angle[finite][idx])
    return 0.0


def clean_helicity_angle(
    helicity,
    angle,
    *,
    align=True,
    center_helicity=True,
    repair_branch_artifacts=True,
    wrap_angle=True,
    helicity_branch_step=np.pi,
    helicity_wrap_threshold=1.5 * np.pi,
    bloch_jump_threshold=0.75 * np.pi,
    angle_wrap_threshold=np.pi,
    return_breaks=False,
):
    """Clean helicity-vs-angle curves while preserving Bloch-line jumps.

    The arrays must be in traced-contour order. Artificial +/-pi branch-cut
    jumps in both angle and helicity are removed before plotting. Large
    remaining helicity jumps are treated as physical Bloch-line discontinuities
    and returned as segment breaks.
    """
    angle = np.asarray(angle, dtype=float).ravel()
    helicity = np.asarray(helicity, dtype=float).ravel()
    if angle.shape != helicity.shape:
        raise ValueError("angle and helicity must have the same shape")
    if len(angle) < 2:
        if return_breaks:
            return helicity.copy(), angle.copy(), []
        return helicity.copy(), angle.copy()

    angle_unwrapped = _unwrap_contiguous(angle, discont=angle_wrap_threshold)
    helicity_clean = _unwrap_contiguous(helicity, discont=helicity_wrap_threshold)
    if center_helicity:
        helicity_clean, _ = _center_helicity_branch(
            helicity_clean, branch_step=helicity_branch_step
        )
    if repair_branch_artifacts:
        helicity_clean, _ = _repair_shift_undo_artifacts(
            helicity_clean,
            branch_step=helicity_branch_step,
            jump_threshold=bloch_jump_threshold,
        )

    breaks = _breaks_from_nan(angle_unwrapped) + _breaks_from_nan(helicity_clean)
    dh = np.diff(helicity_clean)
    breaks.extend(np.where(np.isfinite(dh) & (np.abs(dh) > bloch_jump_threshold))[0].tolist())

    base_segments = _segments_from_breaks(len(angle), breaks)
    if align:
        ref = _angle_reference_for_alignment(angle_unwrapped, helicity_clean, base_segments, breaks)
        angle_clean = angle_unwrapped - ref
        if wrap_angle:
            angle_clean = _wrap_to_pi(angle_clean)
    else:
        angle_clean = angle_unwrapped

    if wrap_angle:
        da = np.diff(angle_clean)
        breaks.extend(np.where(np.isfinite(da) & (np.abs(da) > angle_wrap_threshold))[0].tolist())
    helicity_clean = _wrap_to_pi(helicity_clean)
    breaks = sorted(set(breaks))

    if return_breaks:
        return helicity_clean, angle_clean, breaks
    return helicity_clean, angle_clean


def adjust_helicity_and_angle(helicity, angle):
    """Compatibility wrapper used by the batch analysis pipeline."""
    return clean_helicity_angle(helicity, angle, return_breaks=False)


def _set_pi_ticks(ax, axis="x", values=None):
    ticks = np.array([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    labels = [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    if values is not None and np.any(np.isfinite(values)):
        vmin, vmax = np.nanmin(values), np.nanmax(values)
        if vmin < -np.pi or vmax > np.pi:
            candidates = np.arange(np.floor(vmin / (np.pi / 2)), np.ceil(vmax / (np.pi / 2)) + 1)
            ticks = candidates * (np.pi / 2)
            labels = []
            for c in candidates:
                if c == 0:
                    labels.append("0")
                elif c == 1:
                    labels.append(r"$\pi/2$")
                elif c == -1:
                    labels.append(r"$-\pi/2$")
                elif c % 2 == 0:
                    labels.append(rf"${int(c/2)}\pi$")
                else:
                    labels.append(rf"${int(c)}\pi/2$")
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)


def _format_axis(
    ax,
    xlabel=None,
    ylabel=None,
    angle_x=False,
    helicity_y=False,
    y_values=None,
    x_values=None,
    wrap_angle=True,
):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if angle_x:
        _set_pi_ticks(ax, "x", x_values if not wrap_angle else None)
        if wrap_angle:
            ax.set_xlim(-np.pi, np.pi)
    if helicity_y:
        _set_pi_ticks(ax, "y", y_values)
    ax.grid(True, axis="y", color="#DDDDDD", linewidth=0.45)
    ax.grid(False, axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _add_helicity_reference_curves(
    ax,
    *,
    wrap_angle=True,
    alpha=0.6,
    linewidth=1.0,
):
    """Draw ideal Bloch, Neel, and uniform-domain helicity profiles."""
    xmin, xmax = (-np.pi, np.pi) if wrap_angle else ax.get_xlim()
    angle = np.linspace(xmin, xmax, 401)
    common = {
        "alpha": float(alpha),
        "linewidth": float(linewidth),
        "zorder": 2.5,
    }
    handles = [
        ax.plot(
            angle, np.full_like(angle, np.pi / 2),
            color="#0072B2", linestyle="--", label="CW Bloch", **common,
        )[0],
        ax.plot(
            angle, np.full_like(angle, -np.pi / 2),
            color="#C43C39", linestyle="--", label="CCW Bloch", **common,
        )[0],
        ax.plot(
            angle, np.full_like(angle, np.pi),
            color="#7B4AB5", linestyle="--", label="Inward Néel", **common,
        )[0],
    ]
    ax.plot(
        angle, np.full_like(angle, -np.pi),
        color="#7B4AB5", linestyle="--", label="_nolegend_", **common,
    )
    handles.extend(
        [
            ax.plot(
                angle, np.zeros_like(angle),
                color="#D6A900", linestyle="--",
                label="Outward Néel", **common,
            )[0],
            ax.plot(
                angle, -angle,
                color="#4A4A4A", linestyle="--",
                label="Uniform Domain", **common,
            )[0],
        ]
    )
    return [handles[2], handles[0], handles[3], handles[1], handles[4]]


def _plot_segmented_curve(
    ax,
    angle,
    values,
    *,
    color="#3B6EA8",
    metric_name=None,
    label=None,
    alpha=0.9,
    point_alpha=None,
    line_alpha=None,
    marker="o",
    marker_size=9,
    line_width=0.9,
    line_style="-",
    wrap_angle=True,
    draw_points=True,
    draw_lines=True,
):
    angle = np.asarray(angle, dtype=float).ravel()
    values = np.asarray(values, dtype=float).ravel()
    if metric_name in {"helicity", "helicity_original"}:
        values, angle, breaks = clean_helicity_angle(
            values, angle, wrap_angle=wrap_angle, return_breaks=True
        )
    else:
        angle = _unwrap_contiguous(angle)
        if wrap_angle:
            angle = _wrap_to_pi(angle)
        breaks = _breaks_from_nan(angle) + _breaks_from_nan(values)
        if wrap_angle:
            da = np.diff(angle)
            breaks.extend(np.where(np.isfinite(da) & (np.abs(da) > np.pi))[0].tolist())
        breaks = sorted(set(breaks))

    finite = np.isfinite(angle) & np.isfinite(values)
    if point_alpha is None:
        point_alpha = alpha
    if line_alpha is None:
        line_alpha = alpha
    if draw_points:
        ax.scatter(angle[finite], values[finite], color=color, marker=marker, s=marker_size, alpha=point_alpha, zorder=3, linewidths=0, label=label)
    if draw_lines:
        for seg in _segments_from_breaks(len(angle), breaks):
            seg_mask = finite[seg]
            if int(seg_mask.sum()) < 2:
                continue
            x_seg = angle[seg][seg_mask]
            y_seg = values[seg][seg_mask]
            ax.plot(x_seg, y_seg, color=color, linestyle=line_style, linewidth=line_width, alpha=line_alpha, zorder=2)
    return angle, values, breaks


def _helicity_quadrant_average_mask(angle, helicity, radius=np.pi / 8, mode="opposite"):
    """Mask helicity points to the expected angle-helicity quadrants.

    The default ``opposite`` mode keeps quadrants II/IV in helicity-vs-angle
    space, plus a small circle around the origin where quadrant assignment is
    intentionally ambiguous.
    """
    angle = np.asarray(angle, dtype=float).ravel()
    helicity = np.asarray(helicity, dtype=float).ravel()
    finite = np.isfinite(angle) & np.isfinite(helicity)
    origin_circle = (angle**2 + helicity**2) <= float(radius) ** 2
    if mode == "opposite":
        quadrant = angle * helicity <= 0
    elif mode == "same":
        quadrant = angle * helicity >= 0
    else:
        raise ValueError("average_quadrant_mode must be 'opposite' or 'same'.")
    return finite & (quadrant | origin_circle)


def _binned_average_curves(curves, bins=72, xlim=None, circular_y=False, min_count=2, error=None):
    """Average curves on a shared angle grid with equal weight per curve."""
    if not curves:
        return np.array([]), np.array([]), np.array([]), np.array([], dtype=int)

    finite_x = []
    for angle, values in curves:
        angle = np.asarray(angle, dtype=float).ravel()
        values = np.asarray(values, dtype=float).ravel()
        finite = np.isfinite(angle) & np.isfinite(values)
        if np.any(finite):
            finite_x.append(angle[finite])
    if not finite_x:
        return np.array([]), np.array([]), np.array([]), np.array([], dtype=int)

    if xlim is None:
        all_x = np.concatenate(finite_x)
        xlim = (float(np.nanmin(all_x)), float(np.nanmax(all_x)))
    edges = np.linspace(float(xlim[0]), float(xlim[1]), int(bins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    per_curve = np.full((len(curves), len(centers)), np.nan, dtype=float)

    def _mean(vals):
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return np.nan
        if circular_y:
            return float(np.arctan2(np.nanmean(np.sin(vals)), np.nanmean(np.cos(vals))))
        return float(np.nanmean(vals))

    def _error(vals, mean):
        if error is None:
            return np.nan
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size < 2:
            return np.nan
        if circular_y:
            diff = np.arctan2(np.sin(vals - mean), np.cos(vals - mean))
            spread = float(np.nanstd(diff, ddof=1))
        else:
            spread = float(np.nanstd(vals, ddof=1))
        if error == "std":
            return spread
        if error == "sem":
            return spread / np.sqrt(vals.size)
        if error in {"ci95", "95ci"}:
            return 1.96 * spread / np.sqrt(vals.size)
        raise ValueError("average_error must be None, 'std', 'sem', or 'ci95'.")

    for curve_idx, (angle, values) in enumerate(curves):
        angle = np.asarray(angle, dtype=float).ravel()
        values = np.asarray(values, dtype=float).ravel()
        finite = np.isfinite(angle) & np.isfinite(values)
        angle = angle[finite]
        values = values[finite]
        if angle.size == 0:
            continue
        bin_idx = np.digitize(angle, edges) - 1
        bin_idx[angle == edges[-1]] = len(centers) - 1
        valid = (bin_idx >= 0) & (bin_idx < len(centers))
        for idx in np.unique(bin_idx[valid]):
            per_curve[curve_idx, idx] = _mean(values[valid & (bin_idx == idx)])

    counts = np.sum(np.isfinite(per_curve), axis=0)
    mean_values = np.full(len(centers), np.nan, dtype=float)
    error_values = np.full(len(centers), np.nan, dtype=float)
    for idx in np.where(counts >= int(min_count))[0]:
        mean_values[idx] = _mean(per_curve[:, idx])
        error_values[idx] = _error(per_curve[:, idx], mean_values[idx])

    valid_mean = np.isfinite(mean_values)
    return (
        centers[valid_mean],
        mean_values[valid_mean],
        error_values[valid_mean],
        counts[valid_mean].astype(int),
    )


def _finish_figure(fig, save_path=None, dpi=DEFAULT_FIGURE_DPI):
    fig.set_dpi(dpi)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig


def _add_helicity_definition_inset(
    ax,
    *,
    simulation_npz_paths=None,
    simulation_npz_path=None,
    ovf_dir="auto",
    induction_by_frame=None,
    magnetization_scale=1.0,
    coordinate_mode="analysis",
    zoom_margin=18,
    induction_kwargs=None,
    bounds=(0.035, 0.075, 0.25, 0.36),
    point_angle=None,
    facecolor="white",
    facealpha=0.86,
):
    """Add a compact data-backed schematic defining wall helicity."""
    from matplotlib.patches import Arc, FancyArrowPatch
    import matplotlib.patheffects as pe

    inset = ax.inset_axes(bounds)
    inset.set_xlim(0, 1)
    inset.set_ylim(0, 1)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_facecolor(facecolor)
    inset.patch.set_alpha(facealpha)
    for spine in inset.spines.values():
        spine.set_linewidth(0.45)
        spine.set_edgecolor("#555555")
        spine.set_alpha(0.65)

    def _outlined_text(text_artist, linewidth=1.5, foreground="black"):
        text_artist.set_path_effects([pe.Stroke(linewidth=linewidth, foreground=foreground), pe.Normal()])
        return text_artist

    def _nearest_angle_index(angles, target, finite):
        delta = np.abs(np.arctan2(np.sin(angles - target), np.cos(angles - target)))
        delta[~finite] = np.inf
        if not np.any(np.isfinite(delta)):
            return None
        return int(np.nanargmin(delta))

    def _draw_contour_angle_guides(center, theta0_point, selected_point, zorder=6):
        center = np.asarray(center, dtype=float)
        theta0_point = np.asarray(theta0_point, dtype=float)
        selected_point = np.asarray(selected_point, dtype=float)
        radial0 = theta0_point - center
        radial_selected = selected_point - center
        radius0 = np.linalg.norm(radial0)
        radius_selected = np.linalg.norm(radial_selected)
        if (
            not np.all(np.isfinite([*center, *theta0_point, *selected_point]))
            or radius0 <= 1e-12
            or radius_selected <= 1e-12
        ):
            return

        for endpoint in (theta0_point, selected_point):
            guide = FancyArrowPatch(
                center,
                endpoint,
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=1.35,
                color="white",
                alpha=0.92,
                shrinkA=0,
                shrinkB=0,
                zorder=zorder,
            )
            guide.set_path_effects([pe.Stroke(linewidth=2.6, foreground="black"), pe.Normal()])
            inset.add_patch(guide)

        start_angle = np.rad2deg(np.arctan2(radial0[1], radial0[0]))
        selected_angle = np.rad2deg(np.arctan2(radial_selected[1], radial_selected[0]))
        difference = ((selected_angle - start_angle + 180.0) % 360.0) - 180.0
        end_angle = start_angle + difference
        theta1, theta2 = (
            (start_angle, end_angle)
            if start_angle < end_angle
            else (end_angle, start_angle)
        )
        arc_radius = 0.30 * min(radius0, radius_selected)
        theta_arc = Arc(
            center,
            2 * arc_radius,
            2 * arc_radius,
            angle=0,
            theta1=theta1,
            theta2=theta2,
            color="white",
            linewidth=1.5,
            zorder=zorder - 1,
        )
        theta_arc.set_path_effects([pe.Stroke(linewidth=2.8, foreground="black"), pe.Normal()])
        inset.add_patch(theta_arc)

        mid_angle = np.deg2rad(start_angle + 0.5 * difference)
        theta_pos = center - 0.95 * arc_radius * np.array(
            [np.cos(mid_angle), np.sin(mid_angle)]
        )
        _outlined_text(
            inset.text(
                theta_pos[0],
                theta_pos[1],
                r"$\theta$",
                color="white",
                fontsize=12,
                ha="center",
                va="center",
                zorder=zorder + 2,
            ),
            linewidth=1.4,
        )

    def _point_angle_targets():
        if point_angle is None:
            return (np.pi / 2, -np.pi / 2)
        if np.isscalar(point_angle):
            return (float(point_angle),)
        return tuple(float(angle) for angle in point_angle)

    def _contour_center(data, contour, coordinate_mode="analysis"):
        center = np.asarray(
            data.get("center_of_mass", np.nanmean(contour, axis=0)),
            dtype=float,
        ).ravel()[:2]
        if center.size < 2 or not np.all(np.isfinite(center)):
            center = np.nanmean(contour, axis=0)
        if coordinate_mode == "physical":
            center = center[[1, 0]]
        return center

    def _selection_angles(data, contour, coordinate_mode="analysis"):
        saved_angles = np.asarray(data.get("angle", []), dtype=float).ravel()
        if saved_angles.size >= len(contour):
            return saved_angles[:len(contour)]
        center = _contour_center(data, contour, coordinate_mode=coordinate_mode)
        return np.arctan2(contour[:, 1] - center[1], contour[:, 0] - center[0])

    def _candidate_indices_from_angles(angles, finite):
        candidate_indices = []
        for target in _point_angle_targets():
            delta = np.abs(np.arctan2(np.sin(angles - target), np.cos(angles - target)))
            delta[~finite] = np.inf
            if np.any(np.isfinite(delta)):
                candidate_indices.append(int(np.nanargmin(delta)))
        if not candidate_indices and np.any(finite):
            finite_indices = np.flatnonzero(finite)
            candidate_indices = [int(finite_indices[len(finite_indices) // 2])]
        return candidate_indices

    def _draw_full_induction_inset(npz_path):
        if npz_path is None:
            return False
        try:
            import simulation_ridge_analysis as sra

            panel = sra.simulation_ridge_induction_panel(
                npz_path,
                ovf_dir=ovf_dir,
                induction_by_frame=induction_by_frame,
                coordinate_mode=coordinate_mode,
                zoom_margin=zoom_margin,
                magnetization_scale=magnetization_scale,
                **({} if induction_kwargs is None else dict(induction_kwargs)),
            )
            _draw_induction_panel(
                inset,
                panel,
                induction_mode="vector",
                vector_brightness="amplitude",
                vector_alpha="uniform",
                show_contours=True,
                show_quiver=False,
                show_axis_ticks=False,
                show_axis_labels=False,
                contour_color="white",
                contour_linewidth=1.15,
                real_space=True,
                real_space_unit="nm",
                image_origin="lower",
            )

            data = panel.get("ridge_data", load_ridge_analysis(npz_path))
            contour = np.asarray(panel["contour"], dtype=float)
            n = contour.shape[0]
            if n < 3:
                return True
            normal = np.column_stack((
                np.asarray(data.get("normal_x", []), dtype=float).ravel(),
                np.asarray(data.get("normal_y", []), dtype=float).ravel(),
            ))
            induction = np.column_stack((
                np.asarray(data.get("bx", []), dtype=float).ravel(),
                np.asarray(data.get("by", []), dtype=float).ravel(),
            ))
            n_arr = min(n, len(normal), len(induction))
            contour = contour[:n_arr]
            normal = normal[:n_arr]
            induction = induction[:n_arr]
            if coordinate_mode == "physical":
                normal = normal[:, [1, 0]]
                induction = induction[:, [1, 0]]

            angles = _selection_angles(data, contour, coordinate_mode=coordinate_mode)
            finite = (
                np.isfinite(angles)
                & np.all(np.isfinite(contour), axis=1)
                & np.all(np.isfinite(normal), axis=1)
                & np.all(np.isfinite(induction), axis=1)
            )
            if not np.any(finite):
                return True

            display = _display_geometry(
                panel["Bmag"].shape,
                panel["bounds"],
                pixel_size=panel.get("pixel_size", (1.0, 1.0)),
                real_space=True,
                real_space_unit="nm",
                origin="lower",
            )
            contour_display = display["transform_points"](contour)
            xlim = tuple(float(v) for v in inset.get_xlim())
            ylim = tuple(float(v) for v in inset.get_ylim())
            xlo, xhi = min(xlim), max(xlim)
            ylo, yhi = min(ylim), max(ylim)
            span = min(abs(xhi - xlo), abs(yhi - ylo))
            arrow_len = 0.24 * span
            label_gap = 0.045 * span

            def _unit(vec, fallback):
                vec = np.asarray(vec, dtype=float)
                norm = np.linalg.norm(vec)
                if not np.isfinite(norm) or norm <= 1e-12:
                    return np.asarray(fallback, dtype=float)
                return vec / norm

            candidate_indices = _candidate_indices_from_angles(angles, finite)
            if not candidate_indices:
                return True

            def _candidate_score(idx):
                origin = contour_display[idx]
                n_vec = _unit(normal[idx], [0.0, 1.0])
                label_pos = origin + (arrow_len + label_gap) * n_vec
                margin = min(
                    label_pos[0] - xlo,
                    xhi - label_pos[0],
                    label_pos[1] - ylo,
                    yhi - label_pos[1],
                )
                return margin

            point_idx = max(dict.fromkeys(candidate_indices), key=_candidate_score)
            origin = contour_display[point_idx]
            n_vec = _unit(normal[point_idx], [0.0, 1.0])
            b_vec = _unit(induction[point_idx], [1.0, 0.0])

            theta0_idx = _nearest_angle_index(angles, 0.0, finite)
            center_point = _contour_center(
                data,
                contour,
                coordinate_mode=coordinate_mode,
            )
            center_display = display["transform_points"]([center_point])[0]
            if theta0_idx is not None:
                _draw_contour_angle_guides(
                    center_display,
                    contour_display[theta0_idx],
                    origin,
                    zorder=5,
                )

            def _ray_room(point, vec):
                eps = 1e-12
                candidates = []
                if vec[0] > eps:
                    candidates.append((xhi - point[0]) / vec[0])
                elif vec[0] < -eps:
                    candidates.append((xlo - point[0]) / vec[0])
                if vec[1] > eps:
                    candidates.append((yhi - point[1]) / vec[1])
                elif vec[1] < -eps:
                    candidates.append((ylo - point[1]) / vec[1])
                candidates = [value for value in candidates if np.isfinite(value) and value > 0]
                return min(candidates) if candidates else np.inf

            normal_room = _ray_room(origin, n_vec)
            if np.isfinite(normal_room) and normal_room > 0:
                desired_total = arrow_len + label_gap
                if desired_total > 0.90 * normal_room:
                    total = 0.86 * normal_room
                    arrow_len = max(0.08 * span, 0.78 * total)
                    label_gap = max(0.016 * span, total - arrow_len)
                    if arrow_len + label_gap > 0.92 * normal_room:
                        arrow_len = 0.76 * normal_room
                        label_gap = 0.12 * normal_room
            n_end = origin + arrow_len * n_vec
            b_end = origin + arrow_len * b_vec

            def _arrow(end, color, zorder=9):
                patch = FancyArrowPatch(
                    origin,
                    end,
                    arrowstyle="-|>",
                    mutation_scale=16,
                    linewidth=2.2,
                    color=color,
                    shrinkA=0,
                    shrinkB=0,
                    zorder=zorder,
                )
                patch.set_path_effects([pe.Stroke(linewidth=3.7, foreground="black"), pe.Normal()])
                inset.add_patch(patch)
                return patch

            _arrow(n_end, "white", zorder=10)
            _arrow(b_end, "#b21f1f", zorder=11)
            _outlined_text(
                inset.text(
                    *(n_end + label_gap * n_vec),
                    r"$\hat{n}$",
                    color="white",
                    fontsize=10,
                    ha="center",
                    va="center",
                    zorder=14,
                )
            )
            _outlined_text(
                inset.text(
                    *(b_end + label_gap * b_vec),
                    r"$B_{\mathrm{ind.}}$",
                    color="#b21f1f",
                    fontsize=9.8,
                    ha="center",
                    va="center",
                    zorder=14,
                ),
                linewidth=1.4,
                foreground="white",
            )

            n_angle = np.rad2deg(np.arctan2(n_vec[1], n_vec[0]))
            b_angle = np.rad2deg(np.arctan2(b_vec[1], b_vec[0]))
            diff = ((b_angle - n_angle + 180.0) % 360.0) - 180.0
            theta_start = n_angle
            theta_end = n_angle + diff
            theta1, theta2 = (theta_start, theta_end) if theta_start < theta_end else (theta_end, theta_start)
            arc_radius = 0.58 * arrow_len
            arc = Arc(
                origin,
                2 * arc_radius,
                2 * arc_radius,
                angle=0,
                theta1=theta1,
                theta2=theta2,
                color="white",
                linewidth=2.2,
                zorder=9,
            )
            arc.set_path_effects([pe.Stroke(linewidth=3.8, foreground="black"), pe.Normal()])
            inset.add_patch(arc)
            mid_angle = np.deg2rad(0.5 * (theta_start + theta_end))
            gamma_pos = origin + 1.42 * arc_radius * np.array([np.cos(mid_angle), np.sin(mid_angle)])
            _outlined_text(
                inset.text(
                    gamma_pos[0],
                    gamma_pos[1],
                    r"$\gamma$",
                    color="white",
                    fontsize=12,
                    ha="center",
                    va="center",
                    zorder=14,
                )
            )
            return True
        except Exception:
            return False

    if simulation_npz_path is not None and _draw_full_induction_inset(simulation_npz_path):
        return inset

    def _candidate_paths(paths):
        if paths is None:
            return []
        if isinstance(paths, (str, os.PathLike)):
            return [paths]
        return list(paths)

    candidate_paths = []
    for path in [simulation_npz_path] + _candidate_paths(simulation_npz_paths):
        if path is None:
            continue
        if str(path) not in {str(existing) for existing in candidate_paths}:
            candidate_paths.append(path)

    selected = None
    for path in candidate_paths:
        try:
            data = load_ridge_analysis(path)
        except Exception:
            continue
        required = {"contour_points", "bx", "by", "bmag", "normal_x", "normal_y"}
        if not required.issubset(data):
            continue
        contour = np.asarray(data["contour_points"], dtype=float)
        bx = np.asarray(data["bx"], dtype=float).ravel()
        by = np.asarray(data["by"], dtype=float).ravel()
        bmag = np.asarray(data["bmag"], dtype=float).ravel()
        normal_x = np.asarray(data["normal_x"], dtype=float).ravel()
        normal_y = np.asarray(data["normal_y"], dtype=float).ravel()
        n = min(len(contour), len(bx), len(by), len(bmag), len(normal_x), len(normal_y))
        if contour.ndim != 2 or n < 12:
            continue
        finite = (
            np.isfinite(contour[:n, 0])
            & np.isfinite(contour[:n, 1])
            & np.isfinite(bx[:n])
            & np.isfinite(by[:n])
            & np.isfinite(bmag[:n])
            & np.isfinite(normal_x[:n])
            & np.isfinite(normal_y[:n])
        )
        if finite.sum() < 12:
            continue
        score = finite.sum()
        if simulation_npz_path is not None and str(path) == str(simulation_npz_path):
            score += 100000
        btype = data.get("bubble_type")
        if btype is not None and int(btype) == 3:
            score += 10000
        if selected is None or score > selected[0]:
            selected = (score, data, n, finite)

    if selected is None:
        inset.text(
            0.5,
            0.5,
            r"$\gamma=\angle(B_{\mathrm{ind.}},\hat{n})$",
            ha="center",
            va="center",
            fontsize=8,
            color="#222222",
        )
        return inset

    _, data, n, finite = selected
    contour = np.asarray(data["contour_points"], dtype=float)[:n, :2]
    bx = np.asarray(data["bx"], dtype=float).ravel()[:n]
    by = np.asarray(data["by"], dtype=float).ravel()[:n]
    bmag = np.asarray(data["bmag"], dtype=float).ravel()[:n]
    normal = np.column_stack((
        np.asarray(data["normal_x"], dtype=float).ravel()[:n],
        np.asarray(data["normal_y"], dtype=float).ravel()[:n],
    ))
    angles = _selection_angles(data, contour)[:n]

    contour = contour[finite]
    bx = bx[finite]
    by = by[finite]
    bmag = bmag[finite]
    normal = normal[finite]
    angles = angles[finite]

    contour_span = max(np.ptp(contour[:, 0]), np.ptp(contour[:, 1]), 1.0)
    margin = max(20.0, 0.70 * contour_span)
    xmin = float(np.nanmin(contour[:, 0]) - margin)
    xmax = float(np.nanmax(contour[:, 0]) + margin)
    ymin = float(np.nanmin(contour[:, 1]) - margin)
    ymax = float(np.nanmax(contour[:, 1]) + margin)
    local = contour - np.array([xmin, ymin], dtype=float)
    width = max(int(np.ceil(xmax - xmin)) + 1, 8)
    height = max(int(np.ceil(ymax - ymin)) + 1, 8)
    seed = np.zeros((height, width), dtype=bool)
    seed_index = np.full((height, width), -1, dtype=int)
    cols = np.clip(np.rint(local[:, 0]).astype(int), 0, width - 1)
    rows = np.clip(np.rint(local[:, 1]).astype(int), 0, height - 1)
    for idx, (row, col) in enumerate(zip(rows, cols)):
        seed[row, col] = True
        seed_index[row, col] = idx

    distances, nearest = ndi.distance_transform_edt(~seed, return_indices=True)
    nearest_idx = seed_index[nearest[0], nearest[1]]
    bx_img = np.full((height, width), np.nan, dtype=float)
    by_img = np.full((height, width), np.nan, dtype=float)
    valid_nearest = nearest_idx >= 0
    bx_img[valid_nearest] = bx[nearest_idx[valid_nearest]]
    by_img[valid_nearest] = by[nearest_idx[valid_nearest]]
    rgba = _cielab_induction_rgba(
        bx_img,
        by_img,
        vmin=0.0,
        vmax=float(np.nanpercentile(bmag[np.isfinite(bmag)], 98)) if np.any(np.isfinite(bmag)) else None,
        brightness="amplitude",
        alpha="uniform",
    )
    inset.imshow(
        rgba,
        origin="lower",
        extent=(0, width, 0, height),
        interpolation="nearest",
        zorder=1,
    )
    inset.plot(local[:, 0], local[:, 1], color="white", linewidth=1.45, alpha=0.95, zorder=3)

    usable = (
        np.isfinite(angles)
        & np.all(np.isfinite(local), axis=1)
        & np.all(np.isfinite(normal), axis=1)
        & np.isfinite(bx)
        & np.isfinite(by)
    )

    def _unit(vec, fallback):
        vec = np.asarray(vec, dtype=float)
        norm = np.linalg.norm(vec)
        if not np.isfinite(norm) or norm <= 1e-12:
            return np.asarray(fallback, dtype=float)
        return vec / norm

    candidate_indices = _candidate_indices_from_angles(angles, usable)
    if not candidate_indices:
        candidate_indices = [len(local) // 2]

    arrow_len = 0.30 * min(width, height)
    label_gap = 0.06 * min(width, height)

    def _candidate_score(idx):
        origin_i = local[idx]
        normal_i = _unit(normal[idx], [0.0, 1.0])
        label_pos = origin_i + (arrow_len + label_gap) * normal_i
        return min(
            label_pos[0],
            width - label_pos[0],
            label_pos[1],
            height - label_pos[1],
        )

    point_idx = max(dict.fromkeys(candidate_indices), key=_candidate_score)
    origin = local[point_idx]
    normal_vec = normal[point_idx]
    induction_vec = np.array([bx[point_idx], by[point_idx]], dtype=float)
    normal_vec = _unit(normal_vec, [0.0, 1.0])
    induction_vec = _unit(induction_vec, [1.0, 0.0])

    theta0_idx = _nearest_angle_index(angles, 0.0, usable)
    center_point = _contour_center(data, contour)
    center_local = center_point - np.array([xmin, ymin], dtype=float)
    if theta0_idx is not None:
        _draw_contour_angle_guides(
            center_local,
            local[theta0_idx],
            origin,
            zorder=5,
        )

    def _draw_arrow(vec, color, label, label_color=None):
        end = origin + arrow_len * vec
        patch = FancyArrowPatch(
            origin,
            end,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=2.2,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=8,
        )
        patch.set_path_effects([pe.Stroke(linewidth=3.7, foreground="black"), pe.Normal()])
        inset.add_patch(patch)
        text = inset.text(
            *(end + label_gap * vec),
            label,
            fontsize=10,
            color=label_color or color,
            ha="center",
            va="center",
            zorder=12,
        )
        text_outline = "white" if (label_color or color) != "white" else "black"
        _outlined_text(text, linewidth=1.5, foreground=text_outline)

    _draw_arrow(normal_vec, "white", r"$\hat{n}$")
    _draw_arrow(induction_vec, "#b21f1f", r"$B_{\mathrm{ind.}}$")

    normal_angle = np.rad2deg(np.arctan2(normal_vec[1], normal_vec[0]))
    induction_angle = np.rad2deg(np.arctan2(induction_vec[1], induction_vec[0]))
    diff = ((induction_angle - normal_angle + 180.0) % 360.0) - 180.0
    theta_start = normal_angle
    theta_end = normal_angle + diff
    theta1, theta2 = (theta_start, theta_end) if theta_start < theta_end else (theta_end, theta_start)
    arc_radius = 0.17 * min(width, height)
    arc = Arc(
        origin,
        2 * arc_radius,
        2 * arc_radius,
        angle=0,
        theta1=theta1,
        theta2=theta2,
        color="white",
        linewidth=2.2,
        zorder=7,
    )
    arc.set_path_effects([pe.Stroke(linewidth=3.8, foreground="black"), pe.Normal()])
    inset.add_patch(arc)
    mid_angle = np.deg2rad(0.5 * (theta_start + theta_end))
    gamma_pos = origin + 1.45 * arc_radius * np.array([np.cos(mid_angle), np.sin(mid_angle)])
    _outlined_text(
        inset.text(
            gamma_pos[0],
            gamma_pos[1],
            r"$\gamma$",
            fontsize=12,
            color="white",
            ha="center",
            va="center",
            zorder=12,
        )
    )

    inset.set_xlim(0, width)
    inset.set_ylim(0, height)
    return inset

def _experimental_json_object_for_ridge(npz_path, json_folder="./data/json", cache=None):
    """Return the live JSON object corresponding to an experimental ridge."""
    stem = Path(npz_path).stem
    suffix = "_ridge_analysis"
    if stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    if "_obj" not in stem:
        return None
    basename, obj_text = stem.rsplit("_obj", 1)
    try:
        obj_index = int(obj_text)
    except ValueError:
        return None

    json_path = Path(json_folder) / f"{basename}.json"
    cache_key = str(json_path.resolve())
    if cache is not None and cache_key in cache:
        json_data = cache[cache_key]
    else:
        if not json_path.exists():
            json_data = None
        else:
            try:
                with json_path.open("r") as handle:
                    json_data = json.load(handle)
            except (OSError, json.JSONDecodeError):
                json_data = None
        if cache is not None:
            cache[cache_key] = json_data
    if not isinstance(json_data, dict):
        return None
    objects = json_data.get("objects", [])
    if not 0 <= obj_index < len(objects):
        return None
    return objects[obj_index]


def load_ridge_analysis(npz_path, json_folder="./data/json"):
    """Load ridge analysis NPZ file and return as dictionary."""
    data = np.load(npz_path, allow_pickle=True)
    loaded = {key: data[key] for key in data.files}

    if "simulation_domain_id" not in loaded:
        json_obj = _experimental_json_object_for_ridge(
            npz_path,
            json_folder=json_folder,
        )
        saved_id = _ridge_scalar(loaded, ("obj_id", "object_id"), default=None)
        if (
            json_obj is not None
            and (saved_id is None or str(json_obj.get("id", "")) == str(saved_id))
        ):
            if json_obj.get("id") is not None:
                loaded["obj_id"] = np.asarray(str(json_obj["id"]))
            try:
                loaded["bubble_type"] = np.asarray(int(json_obj.get("type")))
            except (TypeError, ValueError):
                pass
            loaded["best"] = np.asarray(json_obj.get("best"), dtype=object)

    if {"area", "contour_points", "pixel_size"}.issubset(loaded):
        enclosed_area = _path_enclosed_area(
            loaded["contour_points"],
            loaded["pixel_size"],
        )
        if np.isfinite(enclosed_area) and enclosed_area > 0:
            loaded.setdefault("area_raw", np.asarray(loaded["area"]))
            loaded.setdefault("mask_area", np.asarray(loaded["area"]))
            loaded["area_enclosed"] = np.asarray(enclosed_area)
            loaded["area"] = np.asarray(enclosed_area)
            loaded["area_definition"] = np.asarray("contour_enclosed")

    return _add_derived_ridge_properties(loaded)


def refresh_experimental_ridge_metadata(
    npz_paths=None,
    ridge_dir="ridges",
    json_folder="./data/json",
    pattern="*_ridge_analysis.npz",
    dry_run=False,
    verbose=True,
):
    """Refresh stored experimental ridge type/ID labels from frame JSONs.

    Ridge arrays are otherwise preserved exactly. Changed archives are written
    to a temporary NPZ in the same directory and atomically replace the stale
    file only after the new archive has been completed.
    """
    if npz_paths is None:
        npz_paths = Path(ridge_dir).glob(pattern)
    paths = sorted((Path(path) for path in npz_paths), key=str)
    json_cache = {}
    report = {
        "checked": 0,
        "updated": [],
        "unchanged": [],
        "skipped_simulation": [],
        "missing_json_object": [],
        "id_mismatch": [],
        "invalid_json_type": [],
        "dry_run": bool(dry_run),
    }

    for path in paths:
        report["checked"] += 1
        with np.load(path, allow_pickle=True) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if "simulation_domain_id" in arrays:
            report["skipped_simulation"].append(path)
            continue

        json_obj = _experimental_json_object_for_ridge(
            path,
            json_folder=json_folder,
            cache=json_cache,
        )
        if json_obj is None:
            report["missing_json_object"].append(path)
            continue

        saved_id = _ridge_scalar(arrays, ("obj_id", "object_id"), default=None)
        json_id = json_obj.get("id")
        if saved_id is not None and json_id is not None and str(saved_id) != str(json_id):
            report["id_mismatch"].append(
                {"path": path, "stored": str(saved_id), "json": str(json_id)}
            )
            continue
        try:
            json_type = int(json_obj.get("type"))
        except (TypeError, ValueError):
            report["invalid_json_type"].append(path)
            continue

        saved_type = _ridge_scalar(arrays, ("bubble_type",), default=None)
        changes = {}
        try:
            saved_type_int = int(saved_type) if saved_type is not None else None
        except (TypeError, ValueError):
            saved_type_int = None
        if saved_type_int != json_type:
            changes["bubble_type"] = {"stored": saved_type_int, "json": json_type}
            arrays["bubble_type"] = np.asarray(json_type)
        if json_id is not None and (saved_id is None or str(saved_id) != str(json_id)):
            changes["obj_id"] = {"stored": saved_id, "json": str(json_id)}
            arrays["obj_id"] = np.asarray(str(json_id))

        if not changes:
            report["unchanged"].append(path)
            continue
        report["updated"].append({"path": path, "changes": changes})
        if dry_run:
            continue

        temp_path = path.with_name(f".{path.name}.metadata-refresh.tmp.npz")
        try:
            np.savez(temp_path, **arrays)
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    if verbose:
        action = "would update" if dry_run else "updated"
        print(
            f"Ridge metadata refresh: checked {report['checked']}, "
            f"{action} {len(report['updated'])}, unchanged {len(report['unchanged'])}."
        )
        for item in report["updated"]:
            details = ", ".join(
                f"{key}: {values['stored']} -> {values['json']}"
                for key, values in item["changes"].items()
            )
            print(f"  {item['path']}: {details}")
        if report["missing_json_object"]:
            print(f"  Missing JSON object: {len(report['missing_json_object'])}")
        if report["id_mismatch"]:
            print(f"  ID mismatch (not changed): {len(report['id_mismatch'])}")
    return report


def ridge_bubble_type(npz_path, default=None):
    """Return the integer bubble type saved in one ridge-analysis NPZ."""
    data = load_ridge_analysis(npz_path)
    btype = data.get("bubble_type", default)
    if btype is None:
        return default
    arr = np.asarray(btype)
    if arr.size == 0:
        return default
    value = arr.ravel()[0]
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def group_ridge_paths_by_type(
    npz_paths,
    types=(1, 2, 3),
    include_unknown=True,
    sort_paths=True,
):
    """Group ridge-analysis NPZ paths into ``{type: [paths...]}``.

    Unknown, missing, or non-selected types are stored under the ``None`` key
    when ``include_unknown=True``.
    """
    paths = [Path(p) for p in npz_paths]
    if sort_paths:
        paths = sorted(paths)

    grouped = {int(t): [] for t in types}
    unknown = []
    for path in paths:
        btype = ridge_bubble_type(path, default=None)
        if btype in grouped:
            grouped[btype].append(path)
        else:
            unknown.append(path)

    if include_unknown:
        grouped[None] = unknown
    return grouped


def group_experiment_simulation_ridge_paths(
    exp_paths=None,
    sim_paths=None,
    exp_dir="ridges",
    sim_dir="simulation",
    pattern="*_ridge_analysis.npz",
    types=(1, 2, 3),
    include_unknown=True,
    sort_paths=True,
    one_per_object_type=False,
    object_type_selection="best",
    json_folder="./data/json",
    simulation_h5_path=None,
    simulation_include_never_type3=True,
    simulation_rotation_threshold_deg=170.0,
    simulation_stability_threshold_deg=2.0,
    simulation_stability_window=4,
    simulation_type2_transition_offset=4,
    print_missing=True,
    return_report=False,
):
    """Group experimental and simulation ridges, optionally one per object/type.

    With ``one_per_object_type=True`` and ``object_type_selection="best"``,
    experimental paths come from live JSON ``best`` annotations. Simulation
    paths are matched exactly to the domain/type/frame selections returned by
    ``simulation_ridge_analysis.select_best_simulation_domain_frames``.
    """
    if exp_paths is None:
        exp_paths = Path(exp_dir).glob(pattern)
    if sim_paths is None:
        sim_paths = Path(sim_dir).glob(pattern)
    exp_paths = [Path(path) for path in exp_paths]
    sim_paths = [Path(path) for path in sim_paths]

    report = {"experiment": {}, "simulation": {}}
    if one_per_object_type:
        selection = str(object_type_selection).lower()
        if selection == "best":
            available_by_name = {path.name: path for path in exp_paths}
            selected_exp = []
            missing_exp = []
            for json_path in sorted(Path(json_folder).glob("*.json")):
                try:
                    with json_path.open("r") as handle:
                        payload = json.load(handle)
                except (OSError, json.JSONDecodeError):
                    continue
                objects = payload.get("objects", []) if isinstance(payload, dict) else []
                for object_index, obj in enumerate(objects):
                    if not isinstance(obj, dict):
                        continue
                    try:
                        bubble_type = int(obj.get("type"))
                        best_type = int(obj.get("best"))
                    except (TypeError, ValueError):
                        continue
                    if best_type != bubble_type or bubble_type not in types:
                        continue
                    expected_name = f"{json_path.stem}_obj{object_index}_ridge_analysis.npz"
                    path = available_by_name.get(expected_name)
                    if path is None:
                        missing_exp.append(
                            {
                                "path": Path(exp_dir) / expected_name,
                                "object_id": obj.get("id"),
                                "bubble_type": bubble_type,
                            }
                        )
                    else:
                        selected_exp.append(path)
            exp_paths = sorted(set(selected_exp), key=str)
            report["experiment"] = {
                "selected": exp_paths,
                "missing": missing_exp,
            }
            if print_missing and missing_exp:
                print("Missing best experimental ridge files; please generate:")
                for item in missing_exp:
                    print(
                        f"  {item['path']} (object {item['object_id']}, "
                        f"{_type_label(item['bubble_type'])})"
                    )

            if simulation_h5_path is None and sim_paths:
                metadata = _ridge_selection_metadata(sim_paths[0])
                simulation_h5_path = _ridge_scalar(metadata, ("simulation_source",))
            if simulation_h5_path is None:
                raise ValueError(
                    "simulation_h5_path is required for simulation best-frame selection "
                    "when it cannot be inferred from a supplied simulation ridge NPZ."
                )

            import simulation_ridge_analysis as simulation_analysis

            simulation_selection = simulation_analysis.select_best_simulation_domain_frames(
                simulation_h5_path,
                rotation_threshold_deg=simulation_rotation_threshold_deg,
                stability_threshold_deg=simulation_stability_threshold_deg,
                stability_window=simulation_stability_window,
                type2_transition_offset=simulation_type2_transition_offset,
                include_never_type3=simulation_include_never_type3,
                print_selection=False,
            )
            available_sim = {}
            for path in sim_paths:
                filename_match = re.search(
                    r"_domain_(\d+)_frame_(\d+)_ridge_analysis\.npz$",
                    path.name,
                )
                if filename_match:
                    domain_id, frame = filename_match.groups()
                else:
                    metadata = _ridge_selection_metadata(path)
                    domain_id = _ridge_scalar(metadata, ("simulation_domain_id",))
                    frame = _ridge_scalar(metadata, ("simulation_frame", "frame"))
                try:
                    available_sim[(int(domain_id), int(frame))] = path
                except (TypeError, ValueError):
                    continue

            selected_sim = []
            missing_sim = []
            for item in simulation_selection["selections"]:
                key = (int(item["domain_id"]), int(item["frame"]))
                path = available_sim.get(key)
                if path is None:
                    missing_sim.append(item)
                else:
                    selected_sim.append(path)
            sim_paths = sorted(set(selected_sim), key=str)
            report["simulation"] = {
                "selected": sim_paths,
                "missing": missing_sim,
                "selection": simulation_selection,
            }
            if print_missing and missing_sim:
                print("Missing selected simulation ridge files; please generate:")
                for item in missing_sim:
                    print(
                        f"  domain {item['domain_id']}, {_type_label(item['bubble_type'])}, "
                        f"absolute frame {item['frame']}"
                    )
        else:
            exp_paths = select_one_ridge_per_object_type(
                exp_paths,
                selection=selection,
                json_folder=json_folder,
            )
            sim_paths = select_one_ridge_per_object_type(
                sim_paths,
                selection=selection,
                json_folder=json_folder,
            )

    grouped = {
        "experiment": group_ridge_paths_by_type(
            exp_paths,
            types=types,
            include_unknown=include_unknown,
            sort_paths=sort_paths,
        ),
        "simulation": group_ridge_paths_by_type(
            sim_paths,
            types=types,
            include_unknown=include_unknown,
            sort_paths=sort_paths,
        ),
    }
    if return_report:
        return grouped, report
    return grouped


def _ridge_scalar(data, keys, default=None):
    """Return the first scalar value stored under the first available key."""
    for key in keys:
        if key not in data:
            continue
        values = np.asarray(data[key]).ravel()
        if values.size == 0:
            continue
        value = values[0]
        if isinstance(value, np.generic):
            value = value.item()
        if value is not None:
            return value
    return default


def ridge_object_id(npz_path, data=None, default=None):
    """Return the persistent experimental or simulation object identifier."""
    if data is None:
        data = load_ridge_analysis(npz_path)
    value = _ridge_scalar(
        data,
        ("simulation_domain_id", "obj_id", "object_id", "domain_id"),
        default=default,
    )
    if value is None:
        return default
    return str(value)


def _ridge_occurrence_sort_key(npz_path, data=None):
    """Sort repeated ridge observations in acquisition/simulation-frame order."""
    if data is None:
        data = load_ridge_analysis(npz_path)
    frame = _ridge_scalar(data, ("simulation_frame_index", "simulation_frame", "frame"))
    try:
        if frame is not None and np.isfinite(float(frame)):
            return (0, float(frame), 0, str(npz_path))
    except (TypeError, ValueError):
        pass

    stem = Path(npz_path).stem
    lead_match = re.match(r"^(\d+)", stem)
    lead = float(lead_match.group(1)) if lead_match else np.inf
    basename = stem.split("_obj", 1)[0]
    suffix_match = re.search(r"\s(\d{4})$", basename)
    suffix = int(suffix_match.group(1)) if suffix_match else 0
    return (1, lead, suffix, stem)


def _ridge_selection_metadata(npz_path):
    """Load only the small metadata fields needed for object/frame selection."""
    keys = {
        "bubble_type",
        "simulation_type",
        "simulation_domain_id",
        "simulation_source",
        "obj_id",
        "object_id",
        "domain_id",
        "simulation_frame_index",
        "simulation_frame",
        "frame",
    }
    with np.load(npz_path, allow_pickle=True) as archive:
        return {key: archive[key] for key in keys if key in archive.files}


def select_one_ridge_per_object_type(
    npz_paths,
    selection="middle",
    random_state=None,
    json_folder="./data/json",
    return_report=False,
):
    """Select one ridge observation for each persistent object and bubble type.

    Files without a persistent object ID are retained individually rather than
    being accidentally combined. ``selection`` may be ``"middle"`` (default),
    ``"first"``, ``"last"``, ``"random"``, or ``"best"``. ``"best"`` reads
    the current experimental frame JSONs. Use
    ``group_experiment_simulation_ridge_paths`` for simulation best-frame
    selection.
    """
    selection = str(selection).lower()
    if selection not in {"middle", "first", "last", "random", "best"}:
        raise ValueError(
            "selection must be 'middle', 'first', 'last', 'random', or 'best'."
        )

    paths = [Path(path) for path in npz_paths]
    grouped = {}
    json_cache = {}
    unknown_counter = 0
    for path in paths:
        data = _ridge_selection_metadata(path)
        json_obj = None
        if (
            selection == "best"
            and _ridge_scalar(data, ("simulation_domain_id",)) is None
        ):
            json_obj = _experimental_json_object_for_ridge(
                path,
                json_folder=json_folder,
                cache=json_cache,
            )
            saved_object_id = ridge_object_id(path, data=data, default=None)
            if (
                json_obj is not None
                and saved_object_id is not None
                and str(json_obj.get("id", "")) != saved_object_id
            ):
                json_obj = None
        btype = _ridge_scalar(data, ("bubble_type", "simulation_type"))
        if json_obj is not None:
            btype = json_obj.get("type", btype)
        try:
            btype = int(btype) if btype is not None else None
        except (TypeError, ValueError):
            btype = None
        simulation_domain_id = _ridge_scalar(data, ("simulation_domain_id",))
        if simulation_domain_id is not None:
            simulation_source = str(_ridge_scalar(data, ("simulation_source",), ""))
            object_key = (
                "simulation",
                simulation_source,
                str(simulation_domain_id),
            )
        else:
            object_id = ridge_object_id(path, data=data, default=None)
            object_key = None if object_id is None else ("object", object_id)
        if object_key is None:
            object_key = ("unknown", unknown_counter, str(path))
            unknown_counter += 1
        sort_key = _ridge_occurrence_sort_key(path, data=data)
        best_value = json_obj.get("best") if json_obj is not None else None
        is_best = False
        try:
            is_best = best_value is not None and int(best_value) == btype
        except (TypeError, ValueError):
            pass
        grouped.setdefault((object_key, btype), []).append((path, sort_key, is_best))

    rng = np.random.default_rng(random_state)
    selected = []
    group_sizes = {}
    missing_best_groups = []
    multiple_best_groups = []
    for group_key, observations in grouped.items():
        observations = sorted(
            observations,
            key=lambda item: item[1],
        )
        if selection == "best":
            best_observations = [item for item in observations if item[2]]
            if not best_observations:
                missing_best_groups.append(group_key)
                group_sizes[group_key] = len(observations)
                continue
            if len(best_observations) > 1:
                multiple_best_groups.append(group_key)
            selected_item = best_observations[(len(best_observations) - 1) // 2]
        elif selection == "first":
            selected_item = observations[0]
        elif selection == "last":
            selected_item = observations[-1]
        elif selection == "random":
            selected_item = observations[int(rng.integers(len(observations)))]
        else:
            selected_item = observations[(len(observations) - 1) // 2]
        selected.append(selected_item[0])
        group_sizes[group_key] = len(observations)

    selected = sorted(selected, key=str)
    report = {
        "input_count": len(paths),
        "selected_count": len(selected),
        "removed_count": len(paths) - len(selected),
        "selection": selection,
        "group_sizes": group_sizes,
        "missing_best_groups": missing_best_groups,
        "multiple_best_groups": multiple_best_groups,
    }
    if return_report:
        return selected, report
    return selected


def print_type_population_statistics(
    npz_paths,
    properties=("area", "eccentricity", "radius", "bmag"),
    type_pair=(2, 3),
    summary_func=np.nanmedian,
    n_boot=10000,
    n_perm=10000,
    random_state=0,
    include_multivariate=True,
    alternative="two-sided",
    print_results=True,
    one_per_object_type=False,
    object_type_selection="middle",
    object_type_json_folder="./data/json",
):
    """Print and return bubble-level tests for whether two type populations differ.

    By default, each ridge-analysis file contributes one value per property.
    Set ``one_per_object_type=True`` to retain one representative frame for
    each persistent object and bubble type. Per-point quantities such as radius
    and |B_ind.| are reduced with ``summary_func``.

    Parameters
    ----------
    npz_paths : sequence of path-like
        Ridge-analysis NPZ paths.
    properties : sequence of str, optional
        Ridge properties to test. Values use the same unit scaling and helicity
        wrapping as histogram plots via ``_histogram_values``.
    type_pair : tuple, optional
        Two bubble types to compare. The reported median difference and Cliff's
        delta are ``type_pair[1] - type_pair[0]``.
    summary_func : callable, optional
        Function used to reduce per-point properties for each bubble.
    n_boot, n_perm : int, optional
        Bootstrap resamples for median-difference confidence intervals and
        permutations for the multivariate energy-distance test.
    random_state : int, optional
        Seed for reproducible bootstrap and permutation results.
    include_multivariate : bool, optional
        If True, run an energy-distance permutation test on complete cases for
        all listed properties after z-scoring.
    alternative : {"two-sided", "less", "greater"}, optional
        Alternative hypothesis passed to ``scipy.stats.mannwhitneyu``.
    print_results : bool, optional
        If True, print a compact summary table.
    one_per_object_type : bool, optional
        If True, retain one frame for each ``(object ID, bubble type)`` group.
        The default False preserves the existing one-file-per-observation
        behavior.
    object_type_selection : {"middle", "first", "last", "random", "best"}, optional
        Representative-frame selection rule when ``one_per_object_type=True``.
        ``"best"`` uses the live ``best`` flags in the experimental JSONs and
        omits object/type groups whose marked frame has no supplied ridge NPZ.
    object_type_json_folder : path-like, optional
        Folder containing frame JSON files used by ``object_type_selection="best"``.

    Returns
    -------
    dict
        Results with per-property values/statistics and optional multivariate
        permutation-test output.
    """
    from scipy import stats as scipy_stats
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(random_state)
    properties = tuple(properties)
    type_a, type_b = (int(type_pair[0]), int(type_pair[1]))
    type_labels = {type_a: _type_label(type_a), type_b: _type_label(type_b)}
    input_paths = [Path(path) for path in npz_paths]
    selection_report = None
    if one_per_object_type:
        npz_paths, selection_report = select_one_ridge_per_object_type(
            input_paths,
            selection=object_type_selection,
            random_state=random_state,
            json_folder=object_type_json_folder,
            return_report=True,
        )
    else:
        npz_paths = input_paths

    def _finite(values):
        values = np.asarray(values, dtype=float).ravel()
        return values[np.isfinite(values)]

    def _bubble_type_from_data(data):
        btype = data.get("bubble_type")
        if btype is None:
            return None
        arr = np.asarray(btype).ravel()
        if arr.size == 0:
            return None
        try:
            return int(arr[0])
        except (TypeError, ValueError):
            return None

    def _bubble_property_value(data, prop_name):
        if prop_name not in data:
            return np.nan
        values = _finite(_histogram_values(data, prop_name))
        if values.size == 0:
            return np.nan
        return float(summary_func(values))

    def _cliffs_delta(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.size == 0 or y.size == 0:
            return np.nan
        diffs = x[:, None] - y[None, :]
        return float((np.sum(diffs > 0) - np.sum(diffs < 0)) / diffs.size)

    def _bootstrap_median_diff_ci(x, y, ci=95):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if n_boot is None or int(n_boot) <= 0:
            return (np.nan, np.nan)
        diffs = np.empty(int(n_boot), dtype=float)
        for i in range(int(n_boot)):
            xb = rng.choice(x, size=x.size, replace=True)
            yb = rng.choice(y, size=y.size, replace=True)
            diffs[i] = np.nanmedian(yb) - np.nanmedian(xb)
        lo = (100 - ci) / 2
        hi = 100 - lo
        return tuple(float(v) for v in np.nanpercentile(diffs, [lo, hi]))

    def _benjamini_hochberg(pvals):
        pvals = np.asarray(pvals, dtype=float)
        qvals = np.full_like(pvals, np.nan, dtype=float)
        valid_indices = np.where(np.isfinite(pvals))[0]
        if valid_indices.size == 0:
            return qvals
        valid_p = pvals[valid_indices]
        order = np.argsort(valid_p)
        ranked = valid_p[order] * valid_p.size / np.arange(1, valid_p.size + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        ranked = np.minimum(ranked, 1.0)
        qvals[valid_indices[order]] = ranked
        return qvals

    def _energy_statistic(x, y):
        return float(2 * np.mean(cdist(x, y)) - np.mean(cdist(x, x)) - np.mean(cdist(y, y)))

    def _fmt(value, width=10):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return f"{str(value):>{width}}"
        if not np.isfinite(value):
            return f"{'nan':>{width}}"
        if value == 0:
            text = "0"
        elif abs(value) >= 1e4 or abs(value) < 1e-3:
            text = f"{value:.3e}"
        else:
            text = f"{value:.4g}"
        return f"{text:>{width}}"

    values = {type_a: {prop: [] for prop in properties}, type_b: {prop: [] for prop in properties}}
    bubble_records = []

    for path in npz_paths:
        data = load_ridge_analysis(path)
        btype = _bubble_type_from_data(data)
        if btype not in values:
            continue
        record = {"path": Path(path), "bubble_type": btype, "properties": {}}
        for prop in properties:
            value = _bubble_property_value(data, prop)
            record["properties"][prop] = value
            if np.isfinite(value):
                values[btype][prop].append(value)
        bubble_records.append(record)

    rows = []
    pvals = []
    for prop in properties:
        x = np.asarray(values[type_a][prop], dtype=float)
        y = np.asarray(values[type_b][prop], dtype=float)
        row = {
            "property": prop,
            "label": _metric_label(prop),
            "n": {type_a: int(x.size), type_b: int(y.size)},
            "median": {type_a: np.nan, type_b: np.nan},
            "median_difference": np.nan,
            "median_difference_ci95": (np.nan, np.nan),
            "mannwhitney_u": np.nan,
            "p_value": np.nan,
            "q_value": np.nan,
            "cliffs_delta": np.nan,
            "values": {type_a: x, type_b: y},
        }

        if x.size:
            row["median"][type_a] = float(np.nanmedian(x))
        if y.size:
            row["median"][type_b] = float(np.nanmedian(y))

        if x.size >= 2 and y.size >= 2:
            u_stat, p_value = scipy_stats.mannwhitneyu(x, y, alternative=alternative)
            row["mannwhitney_u"] = float(u_stat)
            row["p_value"] = float(p_value)
            row["median_difference"] = float(np.nanmedian(y) - np.nanmedian(x))
            row["median_difference_ci95"] = _bootstrap_median_diff_ci(x, y)
            row["cliffs_delta"] = _cliffs_delta(y, x)

        rows.append(row)
        pvals.append(row["p_value"])

    qvals = _benjamini_hochberg(pvals)
    for row, q_value in zip(rows, qvals):
        row["q_value"] = float(q_value) if np.isfinite(q_value) else np.nan

    multivariate = None
    if include_multivariate:
        feature_rows = []
        feature_labels = []
        feature_paths = []
        for record in bubble_records:
            feature = np.asarray([record["properties"][prop] for prop in properties], dtype=float)
            if np.all(np.isfinite(feature)):
                feature_rows.append(feature)
                feature_labels.append(record["bubble_type"])
                feature_paths.append(record["path"])

        feature_rows = np.asarray(feature_rows, dtype=float)
        feature_labels = np.asarray(feature_labels, dtype=int)
        if (
            feature_rows.ndim == 2
            and np.sum(feature_labels == type_a) >= 2
            and np.sum(feature_labels == type_b) >= 2
        ):
            std = np.nanstd(feature_rows, axis=0, ddof=1)
            keep = np.isfinite(std) & (std > 0)
            kept_properties = [prop for prop, ok in zip(properties, keep) if ok]
            if np.any(keep):
                x_features = feature_rows[:, keep]
                x_features = (x_features - np.nanmean(x_features, axis=0)) / std[keep]
                observed = _energy_statistic(
                    x_features[feature_labels == type_a],
                    x_features[feature_labels == type_b],
                )
                perm_stats = np.empty(int(n_perm), dtype=float) if n_perm and int(n_perm) > 0 else np.array([])
                for i in range(perm_stats.size):
                    shuffled = rng.permutation(feature_labels)
                    perm_stats[i] = _energy_statistic(
                        x_features[shuffled == type_a],
                        x_features[shuffled == type_b],
                    )
                p_perm = (
                    (1 + np.sum(perm_stats >= observed)) / (perm_stats.size + 1)
                    if perm_stats.size
                    else np.nan
                )
                multivariate = {
                    "test": "energy_distance_permutation",
                    "properties": kept_properties,
                    "dropped_constant_properties": [
                        prop for prop, ok in zip(properties, keep) if not ok
                    ],
                    "n": {
                        type_a: int(np.sum(feature_labels == type_a)),
                        type_b: int(np.sum(feature_labels == type_b)),
                    },
                    "energy_statistic": float(observed),
                    "p_value": float(p_perm) if np.isfinite(p_perm) else np.nan,
                    "n_permutations": int(perm_stats.size),
                    "paths": feature_paths,
                }
            else:
                multivariate = {
                    "test": "energy_distance_permutation",
                    "error": "All complete-case features are constant.",
                }
        else:
            multivariate = {
                "test": "energy_distance_permutation",
                "error": "Not enough complete cases for both types.",
            }

    result = {
        "type_pair": (type_a, type_b),
        "properties": rows,
        "values": values,
        "bubble_records": bubble_records,
        "multivariate": multivariate,
        "notes": {
            "sampling_unit": (
                "one representative frame per object and bubble type"
                if one_per_object_type
                else "ridge file"
            ),
            "one_per_object_type": bool(one_per_object_type),
            "object_type_selection": object_type_selection,
            "selection_report": selection_report,
            "median_difference": f"{type_labels[type_b]} - {type_labels[type_a]}",
            "cliffs_delta": (
                f"positive means {type_labels[type_b]} tends larger than "
                f"{type_labels[type_a]}"
            ),
            "p_value_adjustment": "Benjamini-Hochberg FDR across listed properties",
        },
    }

    if print_results:
        print(f"{type_labels[type_a]} vs {type_labels[type_b]} bubble-level population tests")
        if one_per_object_type:
            print(
                "One representative frame per object and bubble type "
                f"({object_type_selection}: {selection_report['selected_count']} of "
                f"{selection_report['input_count']} ridge files retained); per-point "
                f"properties use {getattr(summary_func, '__name__', 'summary_func')}."
            )
            if selection_report.get("missing_best_groups"):
                print(
                    "  Best-marked ridge unavailable for "
                    f"{len(selection_report['missing_best_groups'])} object/type group(s); "
                    "those groups were omitted."
                )
            if selection_report.get("multiple_best_groups"):
                print(
                    "  Multiple best-marked ridges found for "
                    f"{len(selection_report['multiple_best_groups'])} object/type group(s)."
                )
        else:
            print(
                "Each ridge file contributes one value per property; per-point properties "
                f"use {getattr(summary_func, '__name__', 'summary_func')}."
            )
        print(f"Median difference and Cliff's delta are {type_labels[type_b]} - {type_labels[type_a]}.")
        print("-" * 132)
        print(
            f"{'property':<24} "
            f"{'n ' + type_labels[type_a]:>8} "
            f"{'n ' + type_labels[type_b]:>9} "
            f"{'med ' + type_labels[type_a]:>12} "
            f"{'med ' + type_labels[type_b]:>12} "
            f"{'delta med':>12} "
            f"{'95% CI':>25} "
            f"{'Cliff d':>9} "
            f"{'U':>10} "
            f"{'p':>10} "
            f"{'q':>10}"
        )
        print("-" * 132)
        for row in rows:
            ci_lo, ci_hi = row["median_difference_ci95"]
            ci_text = f"[{_fmt(ci_lo, 9).strip()}, {_fmt(ci_hi, 9).strip()}]"
            print(
                f"{row['label']:<24.24} "
                f"{row['n'][type_a]:>8} "
                f"{row['n'][type_b]:>9} "
                f"{_fmt(row['median'][type_a], 12)} "
                f"{_fmt(row['median'][type_b], 12)} "
                f"{_fmt(row['median_difference'], 12)} "
                f"{ci_text:>25} "
                f"{_fmt(row['cliffs_delta'], 9)} "
                f"{_fmt(row['mannwhitney_u'], 10)} "
                f"{_fmt(row['p_value'], 10)} "
                f"{_fmt(row['q_value'], 10)}"
            )
        print("-" * 132)
        print("q values are Benjamini-Hochberg FDR-adjusted across the listed properties.")

        if multivariate is not None:
            print("\nMultivariate permutation test")
            print("-" * 132)
            if "error" in multivariate:
                print(multivariate["error"])
            else:
                print("Test: energy distance on z-scored complete-case bubble features")
                print(f"Features: {', '.join(multivariate['properties'])}")
                if multivariate["dropped_constant_properties"]:
                    dropped = ", ".join(multivariate["dropped_constant_properties"])
                    print(f"Dropped constant features: {dropped}")
                print(
                    f"n {type_labels[type_a]} = {multivariate['n'][type_a]}, "
                    f"n {type_labels[type_b]} = {multivariate['n'][type_b]}"
                )
                print(f"Energy statistic: {_fmt(multivariate['energy_statistic']).strip()}")
                print(
                    f"Permutation p: {_fmt(multivariate['p_value']).strip()} "
                    f"({multivariate['n_permutations']} permutations)"
                )

    return result


def plot_contour_metrics(data, metrics=None, use_original=False, width="double", save_path=None,
                         wrap_angle=True):
    """Plot multiple metrics for a single contour against its angle position.
    
    Parameters
    ----------
    data : dict
        Analysis dictionary with array fields
    metrics : list, optional
        List of metric names to plot (default: ['bmag', 'bx', 'by', 'helicity', 'width'])
    use_original : bool, optional
        If True, use original (unadjusted) angle and helicity data. Default: False (use modified)
    """
    if metrics is None:
        metrics = ['bmag', 'bx', 'by', 'helicity', 'width']

    apply_prb_style()
    n = len(metrics)
    fig, axes = plt.subplots(
        n,
        1,
        figsize=_figsize(width, height=max(1.15 * n, 2.5), nrows=n),
        sharex=True,
    )
    if n == 1:
        axes = [axes]

    # Get the angle array from data (use_original affects angle)
    angle_key = 'angle_original' if use_original else 'angle'
    if angle_key not in data:
        raise KeyError(f"'{angle_key}' field not found in analysis data")
    
    angle = data[angle_key]

    btype = int(data.get('bubble_type')) if data.get('bubble_type') is not None else None
    color = _type_color(btype)

    for ax, metric_name in zip(axes, metrics):
        # use_original only affects helicity, other metrics always use current version
        if metric_name == 'helicity':
            metric_key = 'helicity_original' if use_original else 'helicity'
        else:
            metric_key = metric_name
        
        if metric_key not in data:
            ax.text(0.5, 0.5, f"{_property_title(metric_key)} not found", ha='center', va='center')
            ax.set_title(f"{_property_title(metric_key)} not available")
            continue

        y = _scale_values(data[metric_key], metric_key, data)
        x_plot, y_plot, _ = _plot_segmented_curve(
            ax,
            angle,
            y,
            color=color,
            metric_name=metric_key,
            marker_size=8,
            line_width=0.8,
            wrap_angle=wrap_angle,
        )
        _format_axis(
            ax,
            ylabel=_metric_label(metric_name),
            helicity_y=metric_name == 'helicity',
            y_values=y_plot if metric_name == 'helicity' else None,
        )

    _format_axis(
        axes[-1],
        xlabel=r"Contour angle $\theta$ (rad)",
        angle_x=True,
        x_values=x_plot,
        wrap_angle=wrap_angle,
    )
    return _finish_figure(fig, save_path)

def compare_multiple_ridges(npz_paths, metric='helicity', labels=None, bubble_type=(2, 3),
                            use_original=False, width="double", save_path=None,
                            wrap_angle=True, flag_outliers=True, filter_outliers=True,
                            scatter=True, average=False, average_bins=72,
                            average_min_count=2, point_alpha=0.55,
                            average_linewidth=2.1, average_alpha=0.95,
                            average_linestyle="-", average_error=None,
                            average_error_every=1, average_error_capsize=1.5,
                            average_filter_quadrant=True,
                            average_quadrant_radius=np.pi / 8,
                            average_quadrant_mode="opposite",
                            helicity_references=True,
                            reference_alpha=0.6,
                            reference_linewidth=1.0,
                            legend_loc="upper right",
                            **legacy_kwargs):
    """Compare the same metric across multiple ridge analysis NPZ files as scatter plot with angle on x-axis.
    
    Parameters
    ----------
    npz_paths : list
        Paths to NPZ files
    metric : str
        Metric name to plot on y-axis (bmag, helicity, width, radius, etc.)
    labels : list, optional
        Labels for each path (not used in scatter plot)
    bubble_type : int, sequence of int, or None, optional
        Bubble types to plot. Defaults to (2, 3). Pass None to include all
        available types.
    use_original : bool, optional
        If True, use original (unadjusted) angle and helicity data. Default: False (use modified)
    scatter : bool, optional
        If True, plot individual ridge data points.
    average : bool, optional
        If True, plot a binned average curve for each bubble type.
    point_alpha : float, optional
        Alpha for individual scatter points.
    average_bins : int, optional
        Number of contour-angle bins used for the average curve.
    average_min_count : int, optional
        Minimum number of ridges contributing to a bin before plotting the
        average for that bin.
    average_error : {None, "sem", "std", "ci95"}, optional
        If set, plot binned uncertainty around the average curve.
    average_error_every : int, optional
        Plot every nth error bar to reduce clutter.
    average_filter_quadrant : bool, optional
        For helicity averages, keep only points in the expected angle-helicity
        quadrants, while preserving points within average_quadrant_radius of
        the origin.
    average_quadrant_radius : float, optional
        Radius of the origin-centered exclusion circle in angle-helicity space.
    average_quadrant_mode : {"opposite", "same"}, optional
        ``"opposite"`` keeps angle/helicity points with opposite signs.
    helicity_references : bool, optional
        Draw ideal Bloch, Neel, and uniform-domain reference profiles.
    """
    if isinstance(npz_paths, (str, os.PathLike)):
        npz_paths = [npz_paths]
    scatter, average, bubble_type = _apply_legacy_helicity_plot_kwargs(
        legacy_kwargs,
        scatter=scatter,
        average=average,
        bubble_type=bubble_type,
    )
    selected_types = _normalize_bubble_type_filter(bubble_type)

    apply_prb_style()
    fig, ax = plt.subplots(figsize=_figsize(width, height=2.7))
    metric_key = 'helicity_original' if (use_original and metric == 'helicity') else metric
    
    # Store data by type to draw lines per ridge
    type_data = {}  # {bubble_type: [(angle_array, y_array, data_dict, path), ...]}
    
    for path in npz_paths:
        data = load_ridge_analysis(path)
        data_type = int(data.get('bubble_type')) if data.get('bubble_type') is not None else None
        if not _bubble_type_matches(data_type, selected_types):
            continue
        
        angle_key = 'angle_original' if use_original else 'angle'
        if metric_key not in data:
            raise KeyError(f"Metric '{metric_key}' not found in {path}")
        if angle_key not in data:
            raise KeyError(f"'{angle_key}' not found in {path}")
        
        angle = data[angle_key]
        y = _scale_values(data[metric_key], metric_key, data)
        ridg_type = data_type
        
        if ridg_type not in type_data:
            type_data[ridg_type] = []
        type_data[ridg_type].append((angle, y, data, path))
    
    x_values = []
    y_values = []
    filtered_outliers = []
    average_curves = {}

    # Plot each type with its own color
    for t in sorted(type_data.keys()):
        if t is None:
            continue
        color = _type_color(t)
        
        # Plot each ridge's data
        for angle, y, _, path in type_data[t]:
            score = None
            if (flag_outliers or filter_outliers) and metric == 'helicity':
                y_clean, x_clean, breaks_clean = clean_helicity_angle(
                    y,
                    angle,
                    wrap_angle=wrap_angle,
                    return_breaks=True,
                )
                score = helicity_outlier_score(y_clean, x_clean, breaks_clean)
                if score["is_outlier"] and filter_outliers:
                    filtered_outliers.append((path, t, score))
                    continue

            x_plot, y_plot, breaks = _plot_segmented_curve(
                ax,
                angle,
                y,
                color=color,
                metric_name=metric_key,
                alpha=point_alpha,
                point_alpha=point_alpha,
                marker_size=7,
                line_width=0.75,
                wrap_angle=wrap_angle,
                draw_points=scatter,
                draw_lines=False,
            )
            if scatter and (flag_outliers or filter_outliers) and metric == 'helicity':
                if score["is_outlier"]:
                    _plot_segmented_curve(
                        ax,
                        angle,
                        y,
                        color="#333333",
                        metric_name=metric_key,
                        alpha=0.7,
                        marker_size=9,
                        line_width=0.8,
                        wrap_angle=wrap_angle,
                        draw_points=True,
                        draw_lines=False,
                    )
            x_values.extend(np.asarray(x_plot, dtype=float).ravel())
            y_values.extend(np.asarray(y_plot, dtype=float).ravel())
            if average:
                avg_x = np.asarray(x_plot, dtype=float).ravel()
                avg_y = np.asarray(y_plot, dtype=float).ravel()
                if average_filter_quadrant and metric_key in {"helicity", "helicity_original"}:
                    keep_average = _helicity_quadrant_average_mask(
                        avg_x,
                        avg_y,
                        radius=average_quadrant_radius,
                        mode=average_quadrant_mode,
                    )
                    avg_x = avg_x[keep_average]
                    avg_y = avg_y[keep_average]
                average_curves.setdefault(t, []).append((avg_x, avg_y))

    if filtered_outliers:
        print(
            f"Filtered {len(filtered_outliers)} helicity outlier(s). "
            "Use filter_outliers=False to plot them."
        )
        for path, t, score in filtered_outliers[:5]:
            print(
                f"  {Path(path).name} ({_type_label(t)}): "
                f"monotonicity={score['monotonicity']:.3g}, "
                f"reversal_count={score['reversal_count']}, "
                f"sustained_bounce={score['sustained_bounce']}"
            )
    
    if average:
        circular_average = metric_key in {"helicity", "helicity_original"}
        average_xlim = (-np.pi, np.pi) if wrap_angle else None
        for t in sorted(average_curves.keys()):
            if t is None:
                continue
            avg_x, avg_y, avg_err, counts = _binned_average_curves(
                average_curves[t],
                bins=average_bins,
                xlim=average_xlim,
                circular_y=circular_average,
                min_count=average_min_count,
                error=average_error,
            )
            if avg_x.size == 0:
                continue
            avg_color = _type_color(t)
            ax.plot(
                avg_x,
                avg_y,
                color=avg_color,
                linestyle=average_linestyle,
                linewidth=average_linewidth,
                alpha=average_alpha,
                zorder=5,
                label=f"{_type_label(t)} mean",
            )
            if average_error is not None:
                err_finite = np.isfinite(avg_err)
                if np.any(err_finite):
                    step = max(int(average_error_every), 1)
                    err_idx = np.where(err_finite)[0][::step]
                    ax.errorbar(
                        avg_x[err_idx],
                        avg_y[err_idx],
                        yerr=avg_err[err_idx],
                        fmt="none",
                        ecolor=avg_color,
                        elinewidth=0.75,
                        capsize=average_error_capsize,
                        alpha=0.65 * average_alpha,
                        zorder=4,
                    )
            x_values.extend(avg_x.tolist())
            y_values.extend(avg_y.tolist())

    legend_handles = []
    if scatter:
        for t in sorted(type_data.keys()):
            if t is None:
                continue
            legend_handles.append(
                plt.Line2D(
                    [0], [0],
                    color=_type_color(t),
                    marker='o',
                    linestyle='none',
                    markersize=4,
                    label=_type_label(t),
                )
            )
    if average:
        avg_handles, avg_labels = ax.get_legend_handles_labels()
        seen = {handle.get_label() for handle in legend_handles}
        for handle, label in zip(avg_handles, avg_labels):
            if label not in seen:
                legend_handles.append(handle)
                seen.add(label)

    if helicity_references and metric_key in {"helicity", "helicity_original"}:
        legend_handles.extend(
            _add_helicity_reference_curves(
                ax,
                wrap_angle=wrap_angle,
                alpha=reference_alpha,
                linewidth=reference_linewidth,
            )
        )
    
    _format_axis(
        ax,
        xlabel=r"Contour angle $\theta$ (rad)",
        ylabel=(
            r"Average Helicity/$\gamma$ Profile (rad)"
            if metric in {"helicity", "helicity_original"} else _metric_label(metric)
        ),
        angle_x=True,
        helicity_y=metric == 'helicity',
        y_values=np.asarray(y_values) if metric == 'helicity' and y_values else None,
        x_values=np.asarray(x_values) if x_values else None,
        wrap_angle=wrap_angle,
    )
    if legend_handles:
        ax.legend(handles=legend_handles, loc=legend_loc, frameon=False, handlelength=1.4)
    return _finish_figure(fig, save_path)


def compare_experimental_simulation_ridges(
    experimental_npz_paths,
    simulation_npz_paths,
    metric='helicity',
    bubble_type=(2, 3),
    use_original=False,
    width="double",
    save_path=None,
    ax=None,
    finish=True,
    wrap_angle=True,
    flag_outliers=True,
    filter_outliers=True,
    scatter=True,
    average=True,
    point_alpha=0.35,
    marker_size=7,
    experimental_label="LTEM",
    simulation_label="Sim.",
    experimental_marker="o",
    simulation_marker="s",
    average_bins=72,
    average_min_count=2,
    average_linewidth=2.2,
    average_alpha=0.98,
    experimental_average_linestyle="-",
    simulation_average_linestyle="--",
    experimental_average_colors=None,
    simulation_average_colors=None,
    average_error=None,
    average_error_every=1,
    average_error_capsize=1.5,
    average_error_linewidth=0.75,
    average_error_alpha=0.65,
    average_filter_quadrant=True,
    average_quadrant_radius=np.pi / 8,
    average_quadrant_mode="opposite",
    helicity_references=True,
    reference_alpha=0.6,
    reference_linewidth=1.0,
    legend_loc="upper right",
    **legacy_kwargs,
):
    """Plot experimental and simulated ridge helicity/metric curves together.

    Bubble type is encoded by color. Dataset is encoded by marker for raw
    scatter points and linestyle for average curves. Pass type-to-color mappings
    through ``experimental_average_colors`` and ``simulation_average_colors``
    to give the two datasets distinct shades while preserving type families.
    Binned averages and
    optional error bars are computed separately for each dataset/type pair after
    applying the same outlier and quadrant filters used for the plotted points.
    Ideal helicity reference profiles are shown by default for helicity metrics.
    """
    def _as_path_list(paths):
        if isinstance(paths, (str, os.PathLike)):
            return [paths]
        return list(paths)

    def _sorted_types(types):
        return sorted(types, key=lambda value: (value is None, value if value is not None else 9999))

    def _average_color(colors, bubble_type):
        if colors is None:
            return _type_color(bubble_type)
        if not isinstance(colors, Mapping):
            raise TypeError("average color arguments must be type-to-color mappings")
        return colors.get(bubble_type, _type_color(bubble_type))

    scatter, average, bubble_type = _apply_legacy_helicity_plot_kwargs(
        legacy_kwargs,
        scatter=scatter,
        average=average,
        bubble_type=bubble_type,
    )
    selected_types = _normalize_bubble_type_filter(bubble_type)

    experimental_npz_paths = _as_path_list(experimental_npz_paths)
    simulation_npz_paths = _as_path_list(simulation_npz_paths)
    metric_key = 'helicity_original' if (use_original and metric == 'helicity') else metric
    angle_key = 'angle_original' if use_original else 'angle'

    datasets = (
        {
            "label": experimental_label,
            "paths": experimental_npz_paths,
            "marker": experimental_marker,
            "average_linestyle": experimental_average_linestyle,
            "average_colors": experimental_average_colors,
        },
        {
            "label": simulation_label,
            "paths": simulation_npz_paths,
            "marker": simulation_marker,
            "average_linestyle": simulation_average_linestyle,
            "average_colors": simulation_average_colors,
        },
    )

    dataset_type_data = {}
    for spec in datasets:
        label = spec["label"]
        dataset_type_data[label] = {}
        for path in spec["paths"]:
            data = load_ridge_analysis(path)
            data_type = int(data.get('bubble_type')) if data.get('bubble_type') is not None else None
            if not _bubble_type_matches(data_type, selected_types):
                continue
            if metric_key not in data:
                raise KeyError(f"Metric '{metric_key}' not found in {path}")
            if angle_key not in data:
                raise KeyError(f"'{angle_key}' not found in {path}")

            angle = data[angle_key]
            y = _scale_values(data[metric_key], metric_key, data)
            dataset_type_data[label].setdefault(data_type, []).append((angle, y, data, path))

    if not any(dataset_type_data[label] for label in dataset_type_data):
        raise ValueError("No ridges remain after filtering.")

    apply_prb_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=_figsize(width, height=2.9))
    else:
        fig = ax.figure

    x_values = []
    y_values = []
    average_curves = {}
    filtered_outliers = []

    for spec in datasets:
        label = spec["label"]
        for t in _sorted_types(dataset_type_data[label].keys()):
            if t is None:
                continue
            color = _type_color(t)
            for angle, y, _, path in dataset_type_data[label][t]:
                score = None
                if (flag_outliers or filter_outliers) and metric == 'helicity':
                    y_clean, x_clean, breaks_clean = clean_helicity_angle(
                        y,
                        angle,
                        wrap_angle=wrap_angle,
                        return_breaks=True,
                    )
                    score = helicity_outlier_score(y_clean, x_clean, breaks_clean)
                    if score["is_outlier"] and filter_outliers:
                        filtered_outliers.append((label, path, t, score))
                        continue

                x_plot, y_plot, _ = _plot_segmented_curve(
                    ax,
                    angle,
                    y,
                    color=color,
                    metric_name=metric_key,
                    alpha=point_alpha,
                    point_alpha=point_alpha,
                    marker=spec["marker"],
                    marker_size=marker_size,
                    wrap_angle=wrap_angle,
                    draw_points=scatter,
                    draw_lines=False,
                )
                if scatter and (flag_outliers or filter_outliers) and metric == 'helicity':
                    if score["is_outlier"]:
                        _plot_segmented_curve(
                            ax,
                            angle,
                            y,
                            color="#333333",
                            metric_name=metric_key,
                            alpha=0.7,
                            marker=spec["marker"],
                            marker_size=9,
                            wrap_angle=wrap_angle,
                            draw_points=True,
                            draw_lines=False,
                        )

                x_values.extend(np.asarray(x_plot, dtype=float).ravel())
                y_values.extend(np.asarray(y_plot, dtype=float).ravel())
                if average:
                    avg_x = np.asarray(x_plot, dtype=float).ravel()
                    avg_y = np.asarray(y_plot, dtype=float).ravel()
                    if average_filter_quadrant and metric_key in {"helicity", "helicity_original"}:
                        keep_average = _helicity_quadrant_average_mask(
                            avg_x,
                            avg_y,
                            radius=average_quadrant_radius,
                            mode=average_quadrant_mode,
                        )
                        avg_x = avg_x[keep_average]
                        avg_y = avg_y[keep_average]
                    average_curves.setdefault((label, t, spec["average_linestyle"]), []).append((avg_x, avg_y))

    if filtered_outliers:
        print(
            f"Filtered {len(filtered_outliers)} helicity outlier(s). "
            "Use filter_outliers=False to plot them."
        )
        for label, path, t, score in filtered_outliers[:8]:
            print(
                f"  {label}: {Path(path).name} ({_type_label(t)}): "
                f"monotonicity={score['monotonicity']:.3g}, "
                f"reversal_count={score['reversal_count']}, "
                f"sustained_bounce={score['sustained_bounce']}"
            )

    if average:
        circular_average = metric_key in {"helicity", "helicity_original"}
        average_xlim = (-np.pi, np.pi) if wrap_angle else None
        average_colors_by_label = {
            spec["label"]: spec["average_colors"] for spec in datasets
        }
        for label, t, linestyle in sorted(average_curves.keys(), key=lambda item: (item[0], item[1])):
            avg_x, avg_y, avg_err, counts = _binned_average_curves(
                average_curves[(label, t, linestyle)],
                bins=average_bins,
                xlim=average_xlim,
                circular_y=circular_average,
                min_count=average_min_count,
                error=average_error,
            )
            if avg_x.size == 0:
                continue
            avg_color = _average_color(average_colors_by_label[label], t)
            ax.plot(
                avg_x,
                avg_y,
                color=avg_color,
                linestyle=linestyle,
                linewidth=average_linewidth,
                alpha=average_alpha,
                zorder=6,
                label=f"{label} {_type_label(t)}",
            )
            if average_error is not None:
                err_finite = np.isfinite(avg_err)
                if np.any(err_finite):
                    step = max(int(average_error_every), 1)
                    err_idx = np.where(err_finite)[0][::step]
                    ax.errorbar(
                        avg_x[err_idx],
                        avg_y[err_idx],
                        yerr=avg_err[err_idx],
                        fmt="none",
                        ecolor=avg_color,
                        elinewidth=average_error_linewidth,
                        capsize=average_error_capsize,
                        alpha=average_error_alpha * average_alpha,
                        zorder=5,
                    )
            x_values.extend(avg_x.tolist())
            y_values.extend(avg_y.tolist())

    type_set = set()
    for label in dataset_type_data:
        type_set.update(t for t in dataset_type_data[label] if t is not None)

    legend_handles = []
    if scatter:
        for t in _sorted_types(type_set):
            legend_handles.append(
                plt.Line2D(
                    [0], [0],
                    color=_type_color(t),
                    marker='o',
                    linestyle='none',
                    markersize=4,
                    label=_type_label(t),
                )
            )
        for spec in datasets:
            legend_handles.append(
                plt.Line2D(
                    [0], [0],
                    color="#333333",
                    marker=spec["marker"],
                    linestyle='none',
                    markersize=4,
                    label=spec["label"],
                )
            )

    if average:
        avg_handles, avg_labels = ax.get_legend_handles_labels()
        seen = {handle.get_label() for handle in legend_handles}
        for handle, label in zip(avg_handles, avg_labels):
            if label not in seen:
                legend_handles.append(handle)
                seen.add(label)

    if helicity_references and metric_key in {"helicity", "helicity_original"}:
        legend_handles.extend(
            _add_helicity_reference_curves(
                ax,
                wrap_angle=wrap_angle,
                alpha=reference_alpha,
                linewidth=reference_linewidth,
            )
        )

    _format_axis(
        ax,
        xlabel=r"Contour angle $\theta$ (rad)",
        ylabel=(
            r"Average Helicity/$\gamma$ Profile (rad)"
            if metric in {"helicity", "helicity_original"} else _metric_label(metric)
        ),
        angle_x=True,
        helicity_y=metric == 'helicity',
        y_values=np.asarray(y_values) if metric == 'helicity' and y_values else None,
        x_values=np.asarray(x_values) if x_values else None,
        wrap_angle=wrap_angle,
    )
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc=legend_loc,
            frameon=True,
            facecolor="white",
            framealpha=0.85,
            edgecolor="none",
            handlelength=1.6,
        )
    if finish:
        return _finish_figure(fig, save_path)
    if save_path is not None:
        fig.savefig(save_path, dpi=DEFAULT_FIGURE_DPI)
    return fig


def compare_simulation_experimental_ridges(simulation_npz_paths, experimental_npz_paths, **kwargs):
    """Alias with simulation paths first."""
    return compare_experimental_simulation_ridges(
        experimental_npz_paths,
        simulation_npz_paths,
        **kwargs,
    )


def plot_helicity_curves(npz_paths, bubble_type=(2, 3), use_original=True,
                         width="double", save_path=None, wrap_angle=False,
                         flag_outliers=False, filter_outliers=True,
                         scatter=True, average=False, average_bins=72,
                         average_min_count=2, point_alpha=0.55,
                         average_linewidth=2.1, average_alpha=0.95,
                         average_linestyle="-", average_error=None,
                         average_error_every=1, average_error_capsize=1.5,
                         average_filter_quadrant=True,
                         average_quadrant_radius=np.pi / 8,
                         average_quadrant_mode="opposite",
                         **legacy_kwargs):
    """PRB-formatted helicity-vs-angle comparison with outlier filtering."""
    return compare_multiple_ridges(
        npz_paths,
        metric='helicity',
        bubble_type=bubble_type,
        use_original=use_original,
        width=width,
        save_path=save_path,
        wrap_angle=wrap_angle,
        flag_outliers=flag_outliers,
        filter_outliers=filter_outliers,
        scatter=scatter,
        average=average,
        average_bins=average_bins,
        average_min_count=average_min_count,
        point_alpha=point_alpha,
        average_linewidth=average_linewidth,
        average_alpha=average_alpha,
        average_linestyle=average_linestyle,
        average_error=average_error,
        average_error_every=average_error_every,
        average_error_capsize=average_error_capsize,
        average_filter_quadrant=average_filter_quadrant,
        average_quadrant_radius=average_quadrant_radius,
        average_quadrant_mode=average_quadrant_mode,
        **legacy_kwargs,
    )

def plot_contour_geometry(npz_path, width="single", save_path=None):
    """Plot the geometry of a single contour (x, y coordinates).
    
    Parameters
    ----------
    npz_path : str
        Path to NPZ file
    """
    data = load_ridge_analysis(npz_path)
    
    if 'contour_points' not in data:
        raise KeyError("'contour_points' not found in analysis data")
    
    contour = data['contour_points']
    center = data.get('center_of_mass', (0, 0))
    
    apply_prb_style()
    fig_width, _ = _figsize(width)
    fig, ax = plt.subplots(figsize=(fig_width, fig_width))
    
    # Plot contour
    color = _type_color(int(data.get('bubble_type')) if data.get('bubble_type') is not None else None)
    ax.plot(contour[:, 0], contour[:, 1], color=color, linewidth=0.9, alpha=0.9, label='Contour')
    ax.scatter(contour[:, 0], contour[:, 1], color=color, s=5, alpha=0.45, linewidths=0)
    
    # Plot center
    ax.scatter(*center, color='#222222', s=28, marker='x', linewidth=0.9, label='Center')
    
    # Plot radius lines if available
    if 'radius' in data:
        radius = data['radius']
        max_radius = np.max(radius)
        # Draw a few radius lines
        n_lines = min(8, len(contour))
        indices = np.linspace(0, len(contour)-1, n_lines, dtype=int)
        for idx in indices:
            x, y = contour[idx]
            ax.plot([center[0], x], [center[1], y], color='#777777', linestyle='--', alpha=0.45, linewidth=0.6)
    
    ax.set_aspect('equal')
    ax.set_xlabel('x (px)')
    ax.set_ylabel('y (px)')
    ax.legend(loc='best', frameon=False, handlelength=1.4)
    ax.grid(True, color="#E3E3E3", linewidth=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _finish_figure(fig, save_path)


def _experimental_basename_obj_idx(npz_path):
    stem = Path(npz_path).stem
    suffix = "_ridge_analysis"
    if stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    if "_obj" not in stem:
        return stem, None
    basename, obj_text = stem.rsplit("_obj", 1)
    try:
        obj_idx = int(obj_text)
    except ValueError:
        obj_idx = None
    return basename, obj_idx


def _experimental_basename_from_mag_path(mag_path):
    stem = Path(mag_path).stem
    suffix = " mag"
    if stem.endswith(suffix):
        stem = stem[:-len(suffix)]
    return stem


def _load_experimental_json(json_path=None, json_folder="./data/json", basename=None):
    if json_path is None:
        if json_folder is None or basename is None:
            return None
        json_path = Path(json_folder) / f"{basename}.json"
    json_path = Path(json_path)
    if not json_path.exists():
        return None
    with open(json_path, "r") as f:
        return json.load(f)


def _load_experimental_induction(mag_path=None, mag_folder="./data/mag", basename=None, Bx=None, By=None, Bmag=None):
    if Bx is not None and By is not None:
        Bx = np.asarray(Bx, dtype=float)
        By = np.asarray(By, dtype=float)
        if Bmag is None:
            Bmag = np.hypot(Bx, By)
        else:
            Bmag = np.asarray(Bmag, dtype=float)
        return Bx, By, Bmag

    if Bmag is not None:
        Bmag = np.asarray(Bmag, dtype=float)
        return None, None, Bmag

    if mag_path is None:
        if mag_folder is None or basename is None:
            raise ValueError("Provide Bmag, Bx/By, mag_path, or mag_folder+basename.")
        mag_path = Path(mag_folder) / f"{basename} mag.npy"
    B = np.load(mag_path)
    if B.ndim == 3 and B.shape[-1] >= 2:
        Bx = np.asarray(B[..., 0], dtype=float)
        By = np.asarray(B[..., 1], dtype=float)
        return Bx, By, np.hypot(Bx, By)
    if B.ndim == 2:
        Bmag = np.asarray(B, dtype=float)
        return None, None, Bmag
    raise ValueError(f"Could not interpret magnetic data shape {B.shape}.")


def _load_experimental_bmag(mag_path=None, mag_folder="./data/mag", basename=None, Bx=None, By=None, Bmag=None):
    _, _, Bmag = _load_experimental_induction(
        mag_path=mag_path,
        mag_folder=mag_folder,
        basename=basename,
        Bx=Bx,
        By=By,
        Bmag=Bmag,
    )
    return Bmag


def _json_time_sort_key(path):
    stem = Path(path).stem
    lead = None
    match = re.match(r"^(\d+)", stem)
    if match:
        lead = int(match.group(1))
    suffix_match = re.search(r"\s(\d{4})$", stem)
    suffix = int(suffix_match.group(1)) if suffix_match else 0
    return (lead if lead is not None else np.inf, suffix, stem)


def _object_id_from_json_object(obj):
    if isinstance(obj, dict):
        if "id" not in obj:
            raise KeyError("JSON object dictionary does not contain an 'id' field.")
        return obj["id"]
    return obj


def _index_range_has_negative_bound(index_range):
    if index_range is None:
        return False
    if np.ndim(index_range) == 0:
        values = [index_range]
    else:
        values = list(index_range)
    for value in values[:2]:
        if value is not None and int(value) < 0:
            return True
    return False


def _index_range_parts(index_range, *, default_start=None, default_stop=None, default_stride=1):
    if index_range is None:
        return default_start, default_stop, int(default_stride)
    if np.ndim(index_range) == 0:
        values = [index_range]
    else:
        values = list(index_range)
    if len(values) == 1:
        start = values[0]
        stop = values[0]
        stride = default_stride
    elif len(values) == 2:
        start, stop = values
        stride = default_stride
    elif len(values) == 3:
        start, stop, stride = values
    else:
        raise ValueError("index ranges must be (start, stop) or (start, stop, stride).")
    if stride is None:
        stride = default_stride
    stride = abs(int(stride))
    if stride < 1:
        raise ValueError("index range stride must be a nonzero integer.")
    return start, stop, stride


def _index_in_range(index, start, stop, stride=1):
    index = int(index)
    if start is not None and index < int(start):
        return False
    if stop is not None and index > int(stop):
        return False
    stride = abs(int(stride))
    if stride <= 1:
        return True
    anchor = 0 if start is None else int(start)
    return (index - anchor) % stride == 0


def _index_values_list(index_values):
    if index_values is None:
        return None
    if np.ndim(index_values) == 0:
        values = [index_values]
    else:
        values = list(index_values)
    return [int(value) for value in values]


def find_json_object_occurrences(
    obj,
    json_folder="./data/json",
    object_key="id",
    case_sensitive=True,
    index_range=None,
    index_values=None,
    image_index_range=None,
    image_index_values=None,
    time_range=None,
    frame_range=None,
    include_missing_image_indices=False,
    default_missing_type=2,
):
    """Find every JSON file containing an object with the same object id.

    Parameters
    ----------
    obj : str or dict
        Object id, or an object dictionary from one of the JSON files.
    index_range : tuple, optional
        Inclusive range in sorted matching-object order.
        If either bound is negative, the range is interpreted as a global image
        index window relative to the object's first real occurrence. For
        example, ``index_range=(-5, 3)`` means five image frames before first
        appearance through three image frames after first appearance.
        A third value may be supplied as an inclusive stride, e.g.
        ``index_range=(-1, 3, 2)`` selects offsets ``-1, 1, 3``.
    index_values : sequence, optional
        Explicit indices in the same coordinate system as ``index_range``.
        When missing-image records are enabled, values are interpreted as
        image-index offsets from the object's first real occurrence.
    image_index_range : tuple, optional
        Inclusive range in sorted JSON/image-file order. A third value may be
        supplied as an inclusive stride.
    image_index_values : sequence, optional
        Explicit absolute indices in sorted JSON/image-file order.
    time_range : tuple, optional
        Inclusive range for the leading image number, e.g. ``(1100, 1108)``.
    frame_range : tuple, optional
        Backward-compatible alias for ``image_index_range``.
    include_missing_image_indices : bool, optional
        If true, frames selected by ``image_index_range``/``frame_range`` are
        retained even when the object is absent. Missing frames are centered
        using the nearest real occurrence, with frames before first appearance
        using the first occurrence.
    default_missing_type : int, optional
        Bubble type assigned to synthetic missing-frame records.
    """
    if image_index_range is None and frame_range is not None:
        image_index_range = frame_range

    target = _object_id_from_json_object(obj)
    target_cmp = str(target) if case_sensitive else str(target).lower()
    json_paths = sorted(Path(json_folder).glob("*.json"), key=_json_time_sort_key)
    selected_frames = []
    occurrence_records = []
    image_start, image_stop, image_stride = _index_range_parts(image_index_range)
    explicit_image_indices = None
    image_index_values = _index_values_list(image_index_values)
    if image_index_values is not None:
        explicit_image_indices = set(image_index_values)

    for image_index, json_path in enumerate(json_paths):
        frame_key, frame_suffix, _ = _json_time_sort_key(json_path)
        in_image_range = True
        if image_index_range is not None:
            in_image_range = _index_in_range(
                image_index,
                image_start,
                image_stop,
                image_stride,
            )
        if explicit_image_indices is not None and int(image_index) not in explicit_image_indices:
            in_image_range = False
        in_time_range = True
        if time_range is not None and np.isfinite(frame_key):
            lo, hi = time_range
            if lo is not None and frame_key < lo:
                in_time_range = False
            if hi is not None and frame_key > hi:
                in_time_range = False

        json_data = _load_experimental_json(json_path=json_path)
        if json_data is None:
            continue
        frame_record = {
            "basename": json_path.stem,
            "json_path": json_path,
            "json_data": json_data,
            "image_index": image_index,
            "time": frame_key if np.isfinite(frame_key) else None,
            "time_suffix": frame_suffix,
            "frame": image_index,
            "frame_time": frame_key if np.isfinite(frame_key) else None,
            "pixel_size": _pixel_size_from_json(json_data),
        }
        matched_record = None
        for obj_idx, candidate in enumerate(json_data.get("objects", [])):
            value = candidate.get(object_key)
            value_cmp = str(value) if case_sensitive else str(value).lower()
            if value_cmp != target_cmp:
                continue
            matched_record = {
                **frame_record,
                "object": candidate,
                "object_index": obj_idx,
                "object_present": True,
            }
            occurrence_records.append(matched_record)
            break
        if in_image_range and in_time_range:
            selected_frames.append({
                **frame_record,
                "matched_record": matched_record,
            })

    for occurrence_index, record in enumerate(occurrence_records):
        record["occurrence_index"] = occurrence_index

    first_image_index = int(occurrence_records[0]["image_index"]) if occurrence_records else None
    index_values = _index_values_list(index_values)
    occurrence_index_values = None
    if index_values is not None:
        if not occurrence_records:
            return []
        use_image_offsets = include_missing_image_indices or any(value < 0 for value in index_values)
        if use_image_offsets:
            explicit_image_indices = {
                first_image_index + int(value)
                for value in index_values
                if first_image_index + int(value) >= 0
            }
            image_index_range = (
                min(explicit_image_indices),
                max(explicit_image_indices),
                1,
            ) if explicit_image_indices else None
            index_range = None
            selected_frames = [
                frame
                for frame in selected_frames
                if int(frame["image_index"]) in explicit_image_indices
            ]
        else:
            occurrence_index_values = set(index_values)
            index_range = None

    if _index_range_has_negative_bound(index_range):
        if not occurrence_records:
            return []
        start, stop, stride = _index_range_parts(index_range)
        image_start = None if start is None else max(0, first_image_index + int(start))
        image_stop = None if stop is None else first_image_index + int(stop)
        image_stride = stride
        image_index_range = (image_start, image_stop, image_stride)
        index_range = None
        selected_frames = [
            frame
            for frame in selected_frames
            if _index_in_range(
                frame["image_index"],
                image_start,
                image_stop,
                image_stride,
            )
        ]

    if (
        include_missing_image_indices
        and (image_index_range is not None or explicit_image_indices is not None)
        and index_range is None
    ):
        if not occurrence_records:
            return []

        def _nearest_occurrence(image_index):
            before_or_at = [
                record for record in occurrence_records
                if int(record["image_index"]) <= int(image_index)
            ]
            if before_or_at:
                return before_or_at[-1]
            return occurrence_records[0]

        records = []
        missing_index = 0
        pre_object_index = 0
        for display_index, frame_record in enumerate(selected_frames):
            matched_record = frame_record.pop("matched_record")
            if matched_record is not None:
                record = dict(matched_record)
            else:
                fallback = _nearest_occurrence(frame_record["image_index"])
                fallback_object = dict(fallback["object"])
                if default_missing_type is not None:
                    fallback_object["type"] = default_missing_type
                is_pre_object = int(frame_record["image_index"]) < first_image_index
                record = {
                    **frame_record,
                    "object": fallback_object,
                    "object_index": None,
                    "object_present": False,
                    "pre_object": is_pre_object,
                    "missing_index": missing_index,
                    "pre_object_index": pre_object_index if is_pre_object else None,
                    "occurrence_index": None,
                    "source_object_image_index": fallback["image_index"],
                    "source_occurrence_index": fallback.get("occurrence_index"),
                }
                missing_index += 1
                if is_pre_object:
                    pre_object_index += 1
            record["display_index"] = display_index
            record["relative_image_index"] = int(record["image_index"]) - first_image_index
            records.append(record)
        return records

    records = [
        dict(record)
        for record in occurrence_records
        if any(
            selected["matched_record"] is record
            for selected in selected_frames
        )
    ]

    if occurrence_index_values is not None:
        records = [
            record
            for record in records
            if int(record["occurrence_index"]) in occurrence_index_values
        ]

    if index_range is not None:
        start, stop, stride = _index_range_parts(index_range)
        start = 0 if start is None else int(start)
        stop = len(records) - 1 if stop is None else int(stop)
        records = [
            record
            for record in records
            if _index_in_range(record["occurrence_index"], start, stop, stride)
        ]
    if first_image_index is not None:
        for record in records:
            record["relative_image_index"] = int(record["image_index"]) - first_image_index
    return records


def _time_evolution_image_path(basename, image_folder=None, image_kind="phase"):
    kind = str(image_kind).lower()
    if image_folder is None:
        image_folder = "./data/mag" if _is_time_evolution_magnetic_kind(kind) else "./data/phase"
    image_folder = Path(image_folder)
    if _is_time_evolution_magnetic_kind(kind):
        return image_folder / f"{basename} mag.npy"
    return image_folder / f"{basename}.npy"


def _is_time_evolution_vector_kind(image_kind):
    return str(image_kind).lower() in {
        "vector",
        "vectors",
        "cielab",
        "induction_vector",
        "induction_vectors",
        "inplane_induction",
        "angle_magnitude",
        "orientation_magnitude",
    }


def _is_time_evolution_magnetic_kind(image_kind):
    return _is_time_evolution_vector_kind(image_kind) or str(image_kind).lower() in {
        "mag",
        "bmag",
        "induction",
        "magnitude",
        "|b|",
    }


def _load_time_evolution_image(path, image_kind="phase"):
    image = np.load(path)
    kind = str(image_kind).lower()
    if image.ndim == 3 and image.shape[-1] >= 2 and _is_time_evolution_magnetic_kind(kind):
        return np.hypot(np.asarray(image[..., 0], dtype=float), np.asarray(image[..., 1], dtype=float))
    if image.ndim == 3 and image.shape[0] == 2 and _is_time_evolution_magnetic_kind(kind):
        return np.hypot(np.asarray(image[0], dtype=float), np.asarray(image[1], dtype=float))
    if image.ndim == 3:
        return np.asarray(image[..., 0], dtype=float)
    return np.asarray(image, dtype=float)


def _load_time_evolution_panel_data(basename, image_folder=None, image_kind="phase"):
    image_path = _time_evolution_image_path(basename, image_folder, image_kind)
    if _is_time_evolution_vector_kind(image_kind):
        Bx, By, Bmag = _load_experimental_induction(mag_path=image_path)
        if Bx is None or By is None:
            raise ValueError(f"Vector induction plotting requires Bx/By in {image_path}.")
        return {
            "path": image_path,
            "image": Bmag,
            "Bx": Bx,
            "By": By,
            "Bmag": Bmag,
        }

    image = _load_time_evolution_image(image_path, image_kind=image_kind)
    return {
        "path": image_path,
        "image": image,
        "Bx": None,
        "By": None,
        "Bmag": image if _is_time_evolution_magnetic_kind(image_kind) else None,
    }


def _object_center_xy(obj):
    if "x" in obj and "y" in obj:
        return float(obj["x"]), float(obj["y"])
    if "col" in obj and "row" in obj:
        return float(obj["col"]), float(obj["row"])
    raise KeyError("Object must contain x/y or col/row coordinates.")


def _record_shift_from_mapping(record, shifts):
    key_candidates = []
    for name in (
        "image_index",
        "relative_image_index",
        "display_index",
        "missing_index",
        "pre_object_index",
    ):
        value = record.get(name)
        if value is None:
            continue
        try:
            value_int = int(value)
        except (TypeError, ValueError):
            continue
        key_candidates.extend([
            (name, value_int),
            f"{name}:{value_int}",
            value_int,
            str(value_int),
        ])
    for key in key_candidates:
        if key in shifts:
            return shifts[key]
    return None


def _pre_object_shift_for_record(record, pre_object_center_shift):
    if record.get("object_present") is not False or pre_object_center_shift is None:
        return None
    if isinstance(pre_object_center_shift, Mapping):
        return _record_shift_from_mapping(record, pre_object_center_shift)

    shift = np.asarray(pre_object_center_shift, dtype=float)
    if shift.ndim == 0:
        return np.array([float(shift), float(shift)], dtype=float)
    if shift.ndim == 1:
        if shift.size == 1:
            return np.array([float(shift[0]), float(shift[0])], dtype=float)
        return np.asarray(shift[:2], dtype=float)
    if shift.ndim >= 2 and shift.shape[-1] >= 2:
        row_index = record.get("pre_object_index")
        if row_index is None:
            row_index = record.get("missing_index", 0)
        row_index = int(np.clip(int(row_index), 0, shift.shape[0] - 1))
        return np.asarray(shift[row_index, :2], dtype=float)
    return None


def _time_evolution_record_center_xy(record, pre_object_center_shift=None):
    center = np.asarray(_object_center_xy(record["object"]), dtype=float)
    shift = _pre_object_shift_for_record(record, pre_object_center_shift)
    if shift is not None:
        center += np.asarray(shift, dtype=float).ravel()[:2]
    return float(center[0]), float(center[1])


def _basename_objective_value(record):
    basename = record.get("basename")
    if basename is None and record.get("json_path") is not None:
        basename = Path(record["json_path"]).stem
    match = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)", str(basename or ""))
    if not match:
        return None
    value = float(match.group(1))
    if np.isclose(value, round(value)):
        return int(round(value))
    return value


def _objective_lens_value(record, source="metadata"):
    source = str(source).lower()
    if source in {"basename", "filename", "file", "name", "auto"}:
        value = _basename_objective_value(record)
        if value is not None:
            return value
    if source in {"metadata", "json", "meta", "basename", "filename", "file", "name", "auto"}:
        metadata = record.get("json_data", {}).get("metadata", {})
        if isinstance(metadata, dict) and metadata.get("obj") is not None:
            return metadata.get("obj")
    if source in {"none", "off", ""}:
        return None
    return None


def _format_objective_lens_value(
    value,
    source="metadata",
    objective_format=".1f",
    objective_as_percent="auto",
):
    if value is None:
        return None
    source = str(source).lower()
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return str(value)
    if source in {"basename", "filename", "file", "name"} and np.isclose(value_float, round(value_float)):
        return str(int(round(value_float)))
    if objective_as_percent == "auto":
        objective_as_percent = source in {"metadata", "json", "meta", "auto"} and abs(value_float) <= 1.5
    if objective_as_percent:
        return f"{100.0 * value_float:{objective_format}}%"
    return f"{value_float:{objective_format}}"


def _objective_field_mT(value, *, source="metadata", objective_as_percent="auto",
                        mT_per_percent=30.0):
    """Convert fractional objective metadata or a percentage to signed mT.

    The default user calibration is 5% = 150 mT (30 mT per percentage point).
    This converts the applied field label, not the induction image intensity.
    """
    factor = float(mT_per_percent)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("mT_per_percent must be finite and positive")
    if value is None:
        return None
    percent_string = isinstance(value, str) and value.strip().endswith("%")
    try:
        numeric = float(value.strip().rstrip("%") if isinstance(value, str) else value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(numeric):
        return None
    fractional = objective_as_percent
    if fractional == "auto":
        fractional = str(source).lower() in {"metadata", "json", "meta", "auto"} and abs(numeric) <= 1.5
    if fractional and not percent_string:
        numeric *= 100.0
    return numeric * factor


def _simulation_frame_field_mT(frame, *, start_mT=200.0, sweep_mT=100.0,
                               n_frames=400):
    """Convert a saved simulation frame to external field in millitesla.

    The dw_collapse_0K schedule is 200 + (100 / 400) * frame mT.
    """
    if frame is None:
        return None
    start = float(start_mT)
    sweep = float(sweep_mT)
    count = int(n_frames)
    if not np.isfinite(start) or not np.isfinite(sweep):
        raise ValueError("simulation field start and sweep must be finite")
    if count <= 0:
        raise ValueError("simulation_field_n_frames must be positive")
    try:
        value = float(np.asarray(frame).item())
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return -(start + (sweep / count) * value)


def _object_panel_title(
    record,
    objective_label="Obj.",
    objective_unit="",
    objective_format=".1f",
    objective_source="metadata",
    objective_as_percent="auto",
    default_bubble_type=None,
    missing_object_label="Stripe",
    objective_in_mT=False,
    objective_mT_per_percent=30.0,
):
    parts = []
    obj_strength = _objective_lens_value(record, source=objective_source)
    if obj_strength is not None:
        if objective_in_mT or objective_unit == "mT":
            field = _objective_field_mT(
                obj_strength, source=objective_source,
                objective_as_percent=objective_as_percent,
                mT_per_percent=objective_mT_per_percent,
            )
            if field is not None:
                parts.append(f"{field:{objective_format}} mT")
        else:
            value_text = _format_objective_lens_value(
                obj_strength, source=objective_source,
                objective_format=objective_format,
                objective_as_percent=objective_as_percent,
            )
            suffix = ""
            if objective_unit and not (str(value_text).endswith("%") and objective_unit == "%"):
                suffix = f" {objective_unit}"
            parts.append(f"{objective_label} {value_text}{suffix}")
    if record.get("object_present") is False and missing_object_label:
        parts.append(str(missing_object_label))
    else:
        bubble_type = record.get("object", {}).get("type")
        if bubble_type is None:
            bubble_type = default_bubble_type
        if bubble_type is not None:
            parts.append(_type_label(bubble_type))
    if not parts:
        parts.append(record.get("basename", ""))
    return " | ".join(parts)


def _time_evolution_clim_values(panel, image_kind):
    if _is_time_evolution_vector_kind(image_kind):
        values = panel.get("Bmag")
    else:
        values = panel.get("image")
    return _values_in_bounds(values, panel["bounds"])


def _nice_scalebar_length(span, target_fraction=0.22):
    span = float(span)
    if not np.isfinite(span) or span <= 0:
        return None
    target = span * float(target_fraction)
    if target <= 0:
        return None

    exponent = int(np.floor(np.log10(target)))
    candidates = []
    for exp in range(exponent - 2, exponent + 3):
        for base in (1.0, 2.0, 2.5, 5.0, 10.0):
            value = base * (10.0 ** exp)
            if value > 0:
                candidates.append(value)
    below = [value for value in candidates if value <= target]
    if below:
        return max(below)
    return min(candidates, key=lambda value: abs(value - target))


def _add_panel_scalebar(
    ax,
    *,
    length=None,
    unit_label="nm",
    color="white",
    loc="lower left",
    pad_fraction=0.06,
    text_pad_fraction=0.025,
    linewidth=2.0,
    fontsize=7,
    outline=True,
):
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    xmin, xmax = sorted(xlim)
    ymin, ymax = sorted(ylim)
    width = xmax - xmin
    height = ymax - ymin
    if width <= 0 or height <= 0:
        return None
    if length is None:
        length = _nice_scalebar_length(width)
    if length is None or not np.isfinite(length) or length <= 0:
        return None
    length = min(float(length), 0.8 * width)

    pad_x = width * float(pad_fraction)
    pad_y = height * float(pad_fraction)
    text_pad = height * float(text_pad_fraction)
    loc = str(loc).lower()
    x0 = xmax - pad_x - length if "right" in loc else xmin + pad_x
    if "upper" in loc:
        y0 = ymax - pad_y
        text_y = y0 - text_pad
        va = "top"
    else:
        y0 = ymin + pad_y
        text_y = y0 + text_pad
        va = "bottom"

    line, = ax.plot(
        [x0, x0 + length],
        [y0, y0],
        color=color,
        linewidth=linewidth,
        solid_capstyle="butt",
        zorder=30,
    )
    text = ax.text(
        x0 + 0.5 * length,
        text_y,
        f"{length:g} {unit_label}",
        color=color,
        ha="center",
        va=va,
        fontsize=fontsize,
        zorder=31,
    )
    if outline:
        import matplotlib.patheffects as pe

        stroke = [pe.Stroke(linewidth=linewidth + 1.4, foreground="black"), pe.Normal()]
        line.set_path_effects(stroke)
        text.set_path_effects([pe.Stroke(linewidth=2.0, foreground="black"), pe.Normal()])
    return line, text


def _add_bounds_rectangle(
    ax,
    bounds,
    display,
    *,
    edgecolor="white",
    linewidth=1.0,
    linestyle="-",
    alpha=0.95,
    zorder=25,
):
    from matplotlib.patches import Rectangle

    xmin, xmax, ymin, ymax = np.asarray(bounds, dtype=float).ravel()[:4]
    corners = display["transform_points"]([
        [xmin, ymin],
        [xmax, ymax],
    ])
    x0, y0 = np.nanmin(corners, axis=0)
    x1, y1 = np.nanmax(corners, axis=0)
    rect = Rectangle(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        fill=False,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(rect)
    return rect


def _subplot_label_text(index):
    index = int(index)
    if index < 0:
        raise ValueError("subplot label index must be non-negative")
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("a") + remainder) + letters
    return f"({letters})"


def _add_subplot_label(
    ax,
    index,
    *,
    x=0.03,
    y=0.95,
    color="white",
    fontsize=8,
    fontweight="bold",
    facecolor="black",
    alpha=0.48,
    pad=0.18,
    zorder=50,
):
    return ax.text(
        x,
        y,
        _subplot_label_text(index),
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=color,
        fontsize=fontsize,
        fontweight=fontweight,
        zorder=zorder,
        bbox={
            "boxstyle": f"square,pad={pad}",
            "facecolor": facecolor,
            "edgecolor": "none",
            "alpha": alpha,
        },
    )


def _draw_time_evolution_panel(
    ax,
    panel,
    *,
    image_kind="phase",
    cmap=None,
    vmin=None,
    vmax=None,
    real_space=True,
    real_space_unit="nm",
    image_origin="lower",
    vector_brightness="amplitude",
    vector_alpha="uniform",
    vector_shift=0.0,
    vector_flip_y=False,
    show_quiver=True,
    quiver_count=13,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_style=None,
    quiver_constant_length=False,
    quiver_length_zero=0.0,
    quiver_length_saturation=None,
    quiver_alpha_saturation=None,
    quiver_alpha_zero=0.0,
    quiver_focus_bounds=None,
    quiver_focus_length_zero=None,
    quiver_focus_length_saturation=None,
    quiver_focus_alpha_range=None,
    quiver_focus_alpha_saturation=None,
    quiver_focus_alpha_zero=None,
    show_marker=False,
    marker_color="cyan",
    marker_size=18,
    show_circle=False,
    circle_color="cyan",
    circle_linewidth=0.8,
    show_axis_ticks=False,
    show_axis_labels=False,
    axis_ticks=None,
):
    image = panel["image"]
    bounds = panel["bounds"]
    display = _display_geometry(
        image.shape,
        bounds,
        pixel_size=panel["pixel_size"],
        real_space=real_space,
        real_space_unit=real_space_unit,
        origin=image_origin,
    )

    if _is_time_evolution_vector_kind(image_kind):
        rgba = _cielab_induction_rgba(
            panel["Bx"],
            panel["By"],
            vmin=0.0 if vmin is None else vmin,
            vmax=vmax,
            brightness=vector_brightness,
            alpha=vector_alpha,
            shift=vector_shift,
            flip_y=vector_flip_y,
        )
        ax.imshow(rgba, origin=image_origin, extent=display["extent"])
        if show_quiver:
            _draw_induction_quiver(
                ax,
                panel["Bx"],
                panel["By"],
                panel["Bmag"],
                bounds,
                display,
                vmin=0.0 if vmin is None else vmin,
                vmax=vmax,
                vector_flip_y=vector_flip_y,
                count=quiver_count,
                color=quiver_color,
                alpha_range=quiver_alpha_range,
                length_fraction=quiver_length_fraction,
                width=quiver_width,
                style=quiver_style,
                constant_length=quiver_constant_length,
                length_zero=quiver_length_zero,
                length_saturation=quiver_length_saturation,
                alpha_saturation=quiver_alpha_saturation,
                alpha_zero=quiver_alpha_zero,
                focus_bounds=quiver_focus_bounds,
                focus_length_zero=quiver_focus_length_zero,
                focus_length_saturation=quiver_focus_length_saturation,
                focus_alpha_range=quiver_focus_alpha_range,
                focus_alpha_saturation=quiver_focus_alpha_saturation,
                focus_alpha_zero=quiver_focus_alpha_zero,
            )
    else:
        if cmap is None:
            cmap = "magma" if _is_time_evolution_magnetic_kind(image_kind) else "gray"
        ax.imshow(
            image,
            origin=image_origin,
            extent=display["extent"],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

    ax.set_xlim(*display["xlim"])
    ax.set_ylim(*display["ylim"])
    ax.set_aspect("equal")

    center_xy = display["transform_points"]([panel["center"]])[0]
    if show_marker:
        ax.scatter(center_xy[0], center_xy[1], s=marker_size, marker="+", color=marker_color, linewidths=0.8)
    if show_circle:
        from matplotlib.patches import Ellipse

        radius = float(panel["record"]["object"].get("r", 20.0))
        if real_space:
            px, py = _normalize_pixel_size(panel["pixel_size"])
            scale = _real_space_unit_scale(real_space_unit)
            width_display = 2.0 * radius * px * scale
            height_display = 2.0 * radius * py * scale
        else:
            width_display = height_display = 2.0 * radius
        ax.add_patch(Ellipse(
            center_xy,
            width_display,
            height_display,
            fill=False,
            edgecolor=circle_color,
            linewidth=circle_linewidth,
        ))

    if show_axis_ticks and axis_ticks is not None:
        ax.set_xticks(axis_ticks)
        ax.set_yticks(axis_ticks)
    elif not show_axis_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    if show_axis_labels:
        unit_label = _real_space_unit_label(real_space_unit) if real_space else "px"
        ax.set_xlabel(f"x ({unit_label})")
        ax.set_ylabel(f"y ({unit_label})")
    return display


def plot_json_object_time_evolution(
    obj,
    json_folder="./data/json",
    image_folder=None,
    image_kind="phase",
    frame_range=None,
    index_range=None,
    index_values=None,
    image_index_range=None,
    image_index_values=None,
    time_range=None,
    occurrence_range=None,
    max_frames=None,
    step=1,
    crop_half_width=None,
    fov_size=None,
    panel_center=None,
    real_space=True,
    real_space_unit="nm",
    image_origin="lower",
    ncols=5,
    width="double",
    figsize=None,
    dpi=DEFAULT_FIGURE_DPI,
    cmap=None,
    clim_percentiles=(1, 99),
    vmin=None,
    vmax=None,
    share_clim=True,
    vector_brightness="amplitude",
    vector_alpha="uniform",
    vector_shift=0.0,
    vector_flip_y=False,
    show_colorwheel=False,
    colorwheel_scale=0.18,
    colorwheel_panel=-1,
    show_quiver=True,
    quiver_count=13,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_style=None,
    show_marker=False,
    marker_color="cyan",
    marker_size=18,
    show_circle=False,
    circle_color="cyan",
    circle_linewidth=0.8,
    show_scalebar=True,
    scalebar_length=None,
    scalebar_color="white",
    scalebar_loc="lower left",
    scalebar_fontsize=7,
    annotate=True,
    show_axis_ticks=False,
    show_axis_labels=False,
    shared_axis_ticks=True,
    axis_tick_count=4,
    objective_label="Obj.",
    objective_unit="",
    objective_format=".1f",
    objective_source="metadata",
    objective_as_percent="auto",
    objective_in_mT=False,
    objective_mT_per_percent=30.0,
    include_missing_image_indices=True,
    default_bubble_type=2,
    missing_object_label="Stripe",
    pre_object_center_shift=None,
    skip_missing=True,
    title=None,
    save_path=None,
):
    """Plot a time evolution montage for one JSON-tracked object id.

    By default this loads phase images from ``./data/phase/<basename>.npy``.
    Use ``image_kind="mag"`` to load ``./data/mag/<basename> mag.npy`` and plot
    magnetic-induction magnitude, or ``image_kind="induction_vector"`` for
    in-plane induction orientation and magnitude using the same CIELAB rendering
    as ``plot_magnetic_induction_type_comparison``.
    magnetic-induction magnitude instead. ``frame_range`` selects an inclusive
    range in sorted JSON/image-file order, so duplicate timestamps like
    ``1104 ...`` and ``1104 ... 0001`` remain distinct consecutive frames.
    ``index_range`` selects by sorted matching-object occurrence order. It may
    also be ``(start, stop, stride)``; when a bound is negative, it selects
    global image indices relative to the object's first real occurrence, so
    ``index_range=(-1, 3, 2)`` selects offsets ``-1, 1, 3``. Use
    ``time_range`` only when filtering by the leading timestamp-like image
    number is really desired.
    Use ``index_values=[-1, 1, 3]`` to select explicit offsets from the first
    real object occurrence; ``image_index_values=[...]`` selects absolute sorted
    JSON/image indices.
    If ``frame_range``/``image_index_range`` includes frames before the object
    exists, those frames are retained by default and centered on the first real
    object occurrence. Missing pre-object frames are labeled ``Stripe`` by
    default. ``pre_object_center_shift=(dx, dy)`` shifts all pre-object/missing
    centers; pass ``[(dx0, dy0), (dx1, dy1), ...]`` for per-frame shifts.
    Set ``panel_center="image"`` to center every crop on the middle of its
    source image, or pass a fixed ``(x, y)`` center in source-image pixels.
    """
    if image_index_range is None and frame_range is not None:
        image_index_range = frame_range
    records = find_json_object_occurrences(
        obj,
        json_folder=json_folder,
        index_range=index_range,
        index_values=index_values,
        image_index_range=image_index_range,
        image_index_values=image_index_values,
        time_range=time_range,
        include_missing_image_indices=include_missing_image_indices,
        default_missing_type=default_bubble_type,
    )
    if occurrence_range is not None:
        start, stop = occurrence_range
        records = records[start:stop]
    if step is not None and int(step) > 1:
        records = records[::int(step)]
    if max_frames is not None:
        records = records[:int(max_frames)]
    if not records:
        raise ValueError(f"No JSON occurrences found for object { _object_id_from_json_object(obj)!r}.")

    panels = []
    for record in records:
        image_path = _time_evolution_image_path(record["basename"], image_folder, image_kind)
        if not image_path.exists():
            if skip_missing:
                continue
            raise FileNotFoundError(image_path)
        panel_data = _load_time_evolution_panel_data(
            record["basename"],
            image_folder=image_folder,
            image_kind=image_kind,
        )
        if isinstance(panel_center, str):
            if panel_center.lower() not in {"image", "frame", "middle", "center"}:
                raise ValueError(
                    "panel_center must be None, 'image', or an (x, y) coordinate."
                )
            nrows_image, ncols_image = panel_data["image"].shape[:2]
            center = ((ncols_image - 1) / 2.0, (nrows_image - 1) / 2.0)
        elif panel_center is not None:
            center_values = np.asarray(panel_center, dtype=float).ravel()
            if center_values.size != 2 or not np.all(np.isfinite(center_values)):
                raise ValueError(
                    "panel_center must be None, 'image', or an (x, y) coordinate."
                )
            center = (float(center_values[0]), float(center_values[1]))
        else:
            center = _time_evolution_record_center_xy(
                record,
                pre_object_center_shift=pre_object_center_shift,
            )
        pixel_size = record["pixel_size"]
        if fov_size is not None:
            if real_space:
                side_length = float(fov_size) / _real_space_unit_scale(real_space_unit)
                bounds = _bounds_from_center_real_fov(center, panel_data["image"].shape, pixel_size, side_length)
            else:
                bounds = _bounds_from_center(center, panel_data["image"].shape, float(fov_size) / 2.0)
        else:
            radius = float(record["object"].get("r", 20.0))
            half_width = crop_half_width
            if half_width is None:
                half_width = max(80.0, 4.0 * radius)
            bounds = _bounds_from_center(center, panel_data["image"].shape, half_width)
        panel = {
            "record": record,
            "image": panel_data["image"],
            "Bx": panel_data["Bx"],
            "By": panel_data["By"],
            "Bmag": panel_data["Bmag"],
            "image_path": panel_data["path"],
            "center": center,
            "bounds": bounds,
            "pixel_size": pixel_size,
        }
        panels.append(panel)

    if not panels:
        raise FileNotFoundError("No matching image files were found for the selected object occurrences.")

    values_for_clim = []
    if share_clim:
        for panel in panels:
            values = _time_evolution_clim_values(panel, image_kind)
            if values.size:
                values_for_clim.append(values)
    if share_clim and values_for_clim:
        vmin, vmax = _limits_from_panel_values(
            np.concatenate(values_for_clim),
            percentiles=clim_percentiles,
            vmin=vmin,
            vmax=vmax,
        )

    if cmap is None:
        cmap = "gray" if str(image_kind).lower() == "phase" else "magma"
    ncols = max(1, min(int(ncols), len(panels)))
    nrows = int(np.ceil(len(panels) / ncols))
    if figsize is None:
        fig_width, _ = _figsize(width)
        figsize = (fig_width, fig_width * nrows / ncols)

    apply_prb_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=dpi, squeeze=False, constrained_layout=True)
    axes_flat = axes.ravel()
    axis_ticks = None
    if show_axis_ticks and shared_axis_ticks and fov_size is not None:
        axis_ticks = _shared_axis_ticks(float(fov_size), tick_count=axis_tick_count)

    scalebar_unit = _real_space_unit_label(real_space_unit) if real_space else "px"
    for panel_idx, (ax, panel) in enumerate(zip(axes_flat, panels)):
        local_vmin, local_vmax = vmin, vmax
        if not share_clim:
            local_vmin, local_vmax = _limits_from_panel_values(
                _time_evolution_clim_values(panel, image_kind),
                percentiles=clim_percentiles,
                vmin=vmin,
                vmax=vmax,
            )
        _draw_time_evolution_panel(
            ax,
            panel,
            image_kind=image_kind,
            cmap=cmap,
            vmin=local_vmin,
            vmax=local_vmax,
            real_space=real_space,
            real_space_unit=real_space_unit,
            image_origin=image_origin,
            vector_brightness=vector_brightness,
            vector_alpha=vector_alpha,
            vector_shift=vector_shift,
            vector_flip_y=vector_flip_y,
            show_quiver=show_quiver,
            quiver_count=quiver_count,
            quiver_color=quiver_color,
            quiver_alpha_range=quiver_alpha_range,
            quiver_length_fraction=quiver_length_fraction,
            quiver_width=quiver_width,
            quiver_style=quiver_style,
            show_marker=show_marker,
            marker_color=marker_color,
            marker_size=marker_size,
            show_circle=show_circle,
            circle_color=circle_color,
            circle_linewidth=circle_linewidth,
            show_axis_ticks=show_axis_ticks,
            show_axis_labels=show_axis_labels,
            axis_ticks=axis_ticks,
        )
        if show_scalebar and panel_idx % ncols == 0:
            _add_panel_scalebar(
                ax,
                length=scalebar_length,
                unit_label=scalebar_unit,
                color=scalebar_color,
                loc=scalebar_loc,
                fontsize=scalebar_fontsize,
            )
        if annotate:
            ax.set_title(
                _object_panel_title(
                    panel["record"],
                    objective_label=objective_label,
                    objective_unit=objective_unit,
                    objective_format=objective_format,
                    objective_source=objective_source,
                    objective_as_percent=objective_as_percent,
                    objective_in_mT=objective_in_mT,
                    objective_mT_per_percent=objective_mT_per_percent,
                    default_bubble_type=default_bubble_type,
                    missing_object_label=missing_object_label,
                ),
                pad=2,
            )

    for ax in axes_flat[len(panels):]:
        ax.set_visible(False)

    if title:
        fig.suptitle(title)
    if show_colorwheel and _is_time_evolution_vector_kind(image_kind):
        visible_axes = axes_flat[:len(panels)]
        wheel_ax = visible_axes[int(colorwheel_panel)]
        _add_induction_colorwheel(
            wheel_ax,
            scale=colorwheel_scale,
            brightness=vector_brightness,
            alpha=vector_alpha,
            shift=vector_shift,
            flip_y=vector_flip_y,
        )
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig, axes, panels


def _full_image_crop_bounds(image_shape, crop_sides=0, crop_top_bottom=0):
    """Return pixel-edge bounds after trimming full-frame image margins."""
    nrows, ncols = tuple(np.asarray(image_shape, dtype=int).ravel()[:2])

    def _pair(value, name):
        values = np.asarray(0 if value is None else value, dtype=float).ravel()
        if values.size == 1:
            values = np.repeat(values, 2)
        elif values.size != 2:
            raise ValueError(f"{name} must be a scalar or a two-value sequence.")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"{name} values must be finite and non-negative.")
        return float(values[0]), float(values[1])

    left, right = _pair(crop_sides, "crop_sides")
    bottom, top = _pair(crop_top_bottom, "crop_top_bottom")
    if left + right >= ncols:
        raise ValueError("crop_sides removes the entire image width.")
    if bottom + top >= nrows:
        raise ValueError("crop_top_bottom removes the entire image height.")
    return (
        -0.5 + left,
        ncols - 0.5 - right,
        -0.5 + bottom,
        nrows - 0.5 - top,
    )


def plot_json_object_full_image_evolution(
    obj,
    json_folder="./data/json",
    phase_folder="./data/phase",
    mag_folder="./data/mag",
    frame_range=None,
    index_range=None,
    index_values=None,
    image_index_range=None,
    image_index_values=None,
    time_range=None,
    occurrence_range=None,
    max_frames=None,
    step=1,
    crop_sides=0,
    crop_top_bottom=0,
    real_space=True,
    real_space_unit="nm",
    image_origin="lower",
    width="double",
    figsize=None,
    dpi=DEFAULT_FIGURE_DPI,
    phase_cmap="gray",
    clim_percentiles=(1, 99),
    phase_vmin=None,
    phase_vmax=None,
    induction_vmin=0.0,
    induction_vmax=None,
    share_phase_clim=True,
    share_induction_clim=True,
    vector_brightness="amplitude",
    vector_alpha="uniform",
    vector_shift=0.0,
    vector_flip_y=False,
    show_quiver=True,
    quiver_count=21,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_style=None,
    show_colorwheel=True,
    colorwheel_scale=0.14,
    colorwheel_panel=-1,
    show_scalebar=True,
    scalebar_length=None,
    scalebar_color="white",
    scalebar_loc="lower left",
    scalebar_fontsize=7,
    show_axis=False,
    annotate=True,
    panel_labels=True,
    panel_label_color="white",
    panel_label_facecolor="black",
    panel_label_alpha=0.48,
    objective_label="Obj.",
    objective_unit="",
    objective_format=".1f",
    objective_source="metadata",
    objective_as_percent="auto",
    objective_in_mT=False,
    objective_mT_per_percent=30.0,
    include_missing_image_indices=True,
    default_bubble_type=2,
    missing_object_label="Stripe",
    skip_missing=True,
    column_wspace=0.025,
    row_hspace=0.035,
    title=None,
    save_path=None,
):
    """Plot full-frame phase and magnetic-induction evolution in two rows.

    Each selected acquisition occupies one column. The top row contains phase
    contrast and the bottom row contains the CIELAB rendering of in-plane
    magnetic-induction orientation and magnitude. ``crop_sides`` is measured
    in source-image pixels and accepts either one symmetric value or
    ``(left, right)``. ``crop_top_bottom`` similarly accepts a symmetric value
    or ``(bottom, top)``.

    Frame selection follows :func:`plot_json_object_evolution_summary`, so
    ``index_range``, ``index_values``, ``image_index_range``, and ``time_range``
    can be used unchanged between the two functions.
    """
    if image_index_range is None and frame_range is not None:
        image_index_range = frame_range
    records = find_json_object_occurrences(
        obj,
        json_folder=json_folder,
        index_range=index_range,
        index_values=index_values,
        image_index_range=image_index_range,
        image_index_values=image_index_values,
        time_range=time_range,
        include_missing_image_indices=include_missing_image_indices,
        default_missing_type=default_bubble_type,
    )
    if occurrence_range is not None:
        start, stop = occurrence_range
        records = records[start:stop]
    if step is not None and int(step) > 1:
        records = records[::int(step)]
    if max_frames is not None:
        records = records[:int(max_frames)]
    if not records:
        raise ValueError(f"No JSON occurrences found for object {_object_id_from_json_object(obj)!r}.")

    phase_panels = []
    induction_panels = []
    retained_records = []
    for record in records:
        phase_path = _time_evolution_image_path(
            record["basename"], phase_folder, "phase"
        )
        mag_path = _time_evolution_image_path(
            record["basename"], mag_folder, "induction_vector"
        )
        if not phase_path.exists() or not mag_path.exists():
            if skip_missing:
                continue
            missing_path = phase_path if not phase_path.exists() else mag_path
            raise FileNotFoundError(missing_path)

        phase_data = _load_time_evolution_panel_data(
            record["basename"],
            image_folder=phase_folder,
            image_kind="phase",
        )
        induction_data = _load_time_evolution_panel_data(
            record["basename"],
            image_folder=mag_folder,
            image_kind="induction_vector",
        )
        if phase_data["image"].shape != induction_data["Bmag"].shape:
            raise ValueError(
                f"Phase and induction shapes differ for {record['basename']}: "
                f"{phase_data['image'].shape} versus {induction_data['Bmag'].shape}."
            )

        bounds = _full_image_crop_bounds(
            phase_data["image"].shape,
            crop_sides=crop_sides,
            crop_top_bottom=crop_top_bottom,
        )
        center = _object_center_xy(record["object"])
        base_panel = {
            "record": record,
            "center": center,
            "bounds": bounds,
            "pixel_size": record["pixel_size"],
        }
        phase_panels.append({**base_panel, **phase_data, "image_path": phase_data["path"]})
        induction_panels.append({
            **base_panel,
            **induction_data,
            "image_path": induction_data["path"],
        })
        retained_records.append(record)

    if not retained_records:
        raise FileNotFoundError("No matching phase/induction image pairs were found.")

    def _shared_limits(panels, image_kind, percentiles, vmin, vmax, shared):
        if not shared:
            return vmin, vmax
        values = [_time_evolution_clim_values(panel, image_kind) for panel in panels]
        values = [value for value in values if value.size]
        if not values:
            return vmin, vmax
        return _limits_from_panel_values(
            np.concatenate(values),
            percentiles=percentiles,
            vmin=vmin,
            vmax=vmax,
        )

    phase_vmin, phase_vmax = _shared_limits(
        phase_panels,
        "phase",
        clim_percentiles,
        phase_vmin,
        phase_vmax,
        share_phase_clim,
    )
    induction_vmin, induction_vmax = _shared_limits(
        induction_panels,
        "induction_vector",
        clim_percentiles,
        induction_vmin,
        induction_vmax,
        share_induction_clim,
    )

    ncols = len(retained_records)
    if figsize is None:
        fig_width, _ = _figsize(width)
        xmin, xmax, ymin, ymax = phase_panels[0]["bounds"]
        px, py = _normalize_pixel_size(phase_panels[0]["pixel_size"])
        panel_aspect = ((ymax - ymin) * py) / ((xmax - xmin) * px)
        panel_width = fig_width / max(ncols, 1)
        figsize = (fig_width, max(1.8, 2.0 * panel_width * panel_aspect + 0.35))

    apply_prb_style()
    fig, axes = plt.subplots(
        2,
        ncols,
        figsize=figsize,
        dpi=dpi,
        squeeze=False,
        constrained_layout=False,
    )
    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.06,
        top=0.93 if annotate or title else 0.985,
        wspace=column_wspace,
        hspace=row_hspace,
    )
    scalebar_unit = _real_space_unit_label(real_space_unit) if real_space else "px"

    for col, (phase_panel, induction_panel) in enumerate(
        zip(phase_panels, induction_panels)
    ):
        local_phase_vmin, local_phase_vmax = phase_vmin, phase_vmax
        if not share_phase_clim:
            local_phase_vmin, local_phase_vmax = _limits_from_panel_values(
                _time_evolution_clim_values(phase_panel, "phase"),
                percentiles=clim_percentiles,
                vmin=phase_vmin,
                vmax=phase_vmax,
            )
        local_induction_vmin, local_induction_vmax = induction_vmin, induction_vmax
        if not share_induction_clim:
            local_induction_vmin, local_induction_vmax = _limits_from_panel_values(
                _time_evolution_clim_values(induction_panel, "induction_vector"),
                percentiles=clim_percentiles,
                vmin=induction_vmin,
                vmax=induction_vmax,
            )

        _draw_time_evolution_panel(
            axes[0, col],
            phase_panel,
            image_kind="phase",
            cmap=phase_cmap,
            vmin=local_phase_vmin,
            vmax=local_phase_vmax,
            real_space=real_space,
            real_space_unit=real_space_unit,
            image_origin=image_origin,
            show_axis_ticks=show_axis,
            show_axis_labels=show_axis,
        )
        _draw_time_evolution_panel(
            axes[1, col],
            induction_panel,
            image_kind="induction_vector",
            vmin=local_induction_vmin,
            vmax=local_induction_vmax,
            real_space=real_space,
            real_space_unit=real_space_unit,
            image_origin=image_origin,
            vector_brightness=vector_brightness,
            vector_alpha=vector_alpha,
            vector_shift=vector_shift,
            vector_flip_y=vector_flip_y,
            show_quiver=show_quiver,
            quiver_count=quiver_count,
            quiver_color=quiver_color,
            quiver_alpha_range=quiver_alpha_range,
            quiver_length_fraction=quiver_length_fraction,
            quiver_width=quiver_width,
            quiver_style=quiver_style,
            show_axis_ticks=show_axis,
            show_axis_labels=show_axis,
        )

        if annotate:
            axes[0, col].set_title(
                _object_panel_title(
                    phase_panel["record"],
                    objective_label=objective_label,
                    objective_unit=objective_unit,
                    objective_format=objective_format,
                    objective_source=objective_source,
                    objective_as_percent=objective_as_percent,
                    objective_in_mT=objective_in_mT,
                    objective_mT_per_percent=objective_mT_per_percent,
                    default_bubble_type=default_bubble_type,
                    missing_object_label=missing_object_label,
                ),
                pad=2,
            )
        if show_scalebar and col == 0:
            for ax in axes[:, col]:
                _add_panel_scalebar(
                    ax,
                    length=scalebar_length,
                    unit_label=scalebar_unit,
                    color=scalebar_color,
                    loc=scalebar_loc,
                    fontsize=scalebar_fontsize,
                )

    if not show_axis:
        axes[0, 0].set_ylabel("Phase", labelpad=4)
        axes[1, 0].set_ylabel("Magnetic\ninduction", labelpad=4)
    if panel_labels:
        for label_index, ax in enumerate(axes.ravel()):
            _add_subplot_label(
                ax,
                label_index,
                color=panel_label_color,
                facecolor=panel_label_facecolor,
                alpha=panel_label_alpha,
            )
    if show_colorwheel:
        wheel_col = int(colorwheel_panel)
        if wheel_col < 0:
            wheel_col += ncols
        wheel_col = int(np.clip(wheel_col, 0, ncols - 1))
        _add_induction_colorwheel(
            axes[1, wheel_col],
            scale=colorwheel_scale,
            brightness=vector_brightness,
            alpha=vector_alpha,
            shift=vector_shift,
            flip_y=vector_flip_y,
        )
    if title:
        fig.suptitle(title)
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig, axes, {
        "records": retained_records,
        "phase_panels": phase_panels,
        "induction_panels": induction_panels,
    }


def plot_json_object_evolution_summary(
    obj,
    json_folder="./data/json",
    phase_folder="./data/phase",
    mag_folder="./data/mag",
    frame_range=None,
    index_range=None,
    index_values=None,
    image_index_range=None,
    image_index_values=None,
    time_range=None,
    occurrence_range=None,
    max_frames=None,
    step=1,
    strip_fov_size=300,
    overview_fov_size=None,
    overview_crop_half_width=None,
    overview_full_frame=False,
    overview_center=None,
    final_record_index=-1,
    show_overview_montage_box=True,
    overview_montage_box_color="white",
    overview_montage_box_linewidth=1.0,
    overview_montage_box_linestyle="-",
    overview_montage_box_alpha=0.95,
    real_space=True,
    real_space_unit="nm",
    image_origin="lower",
    width="double",
    figsize=None,
    dpi=DEFAULT_FIGURE_DPI,
    include_phase_montage=False,
    phase_cmap="gray",
    clim_percentiles=(1, 99),
    phase_vmin=None,
    phase_vmax=None,
    induction_vmin=0.0,
    induction_vmax=None,
    montage_induction_vmin=None,
    montage_induction_vmax=None,
    vector_brightness="amplitude",
    vector_alpha="uniform",
    vector_shift=0.0,
    vector_flip_y=False,
    show_quiver=True,
    quiver_count=11,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_style=None,
    quiver_alpha_zero=0.0,
    overview_show_quiver=None,
    overview_quiver_count=None,
    overview_quiver_color=None,
    overview_quiver_alpha_range=None,
    overview_quiver_length_fraction=None,
    overview_quiver_width=None,
    overview_quiver_style=None,
    overview_quiver_constant_length=False,
    overview_quiver_length_zero=0.0,
    overview_quiver_length_saturation=1.0,
    overview_quiver_alpha_saturation=0.5,
    overview_quiver_alpha_zero=None,
    overview_box_quiver_length_zero=None,
    overview_box_quiver_length_saturation=None,
    overview_box_quiver_alpha_zero=None,
    overview_box_quiver_alpha_saturation=None,
    overview_box_quiver_alpha_range=None,
    montage_show_quiver=None,
    montage_quiver_count=None,
    montage_quiver_color=None,
    montage_quiver_alpha_range=None,
    montage_quiver_length_fraction=None,
    montage_quiver_width=None,
    montage_quiver_style=None,
    montage_quiver_alpha_zero=None,
    show_colorwheel=True,
    colorwheel_scale=0.16,
    panel_labels=True,
    show_marker=False,
    show_circle=False,
    marker_color="cyan",
    circle_color="cyan",
    show_scalebar=True,
    scalebar_length=None,
    scalebar_color="white",
    scalebar_loc="lower left",
    scalebar_fontsize=7,
    show_axis_ticks=False,
    show_axis_labels=False,
    shared_axis_ticks=True,
    axis_tick_count=4,
    objective_label="Obj.",
    objective_unit="",
    objective_format=".1f",
    objective_source="metadata",
    objective_as_percent="auto",
    objective_in_mT=False,
    objective_mT_per_percent=30.0,
    include_missing_image_indices=True,
    default_bubble_type=2,
    missing_object_label="Stripe",
    pre_object_center_shift=None,
    overview_wspace=0.04,
    strip_wspace=0.04,
    row_hspace=0.08,
    title=None,
    save_path=None,
):
    """Plot final-frame overview plus phase/induction strips for one object.

    The top row shows the selected final frame as phase contrast and in-plane
    magnetic induction. By default, the lower montage contains only the
    induction-vector evolution. Set ``include_phase_montage=True`` to add the
    matching phase-evolution row above it.
    A box on the overview panels marks the strip crop from the final montage
    frame.
    ``show_quiver`` and ``quiver_*`` are shared defaults; use
    ``overview_*`` and ``montage_*`` quiver arguments to tune the top induction
    overview and bottom induction strip independently.
    ``quiver_style`` accepts Matplotlib quiver properties (width, headwidth,
    headlength, edgecolor, linewidth, pivot, etc.). ``overview_quiver_style``
    and ``montage_quiver_style`` merge overrides into the shared style.
    ``induction_vmin`` and ``induction_vmax`` control the overview. The montage
    uses ``montage_induction_vmin`` and ``montage_induction_vmax``; when these
    are None they are calculated only from the cropped montage images.
    Overview-arrow length follows induction magnitude by default. Arrow opacity
    follows normalized induction magnitude and reaches its maximum at
    ``overview_quiver_alpha_saturation``; larger magnitudes use the same
    maximum opacity. ``quiver_alpha_zero`` sets the normalized magnitude at
    which opacity is zero; overview and montage overrides are available.
    ``overview_quiver_length_zero`` and
    ``overview_quiver_length_saturation`` similarly control where overview
    arrows have zero and maximum length. Box-specific length controls inherit
    the outside-box overview settings when left as None.
    ``overview_box_quiver_alpha_zero``,
    ``overview_box_quiver_alpha_saturation``, and
    ``overview_box_quiver_alpha_range`` independently control arrows inside
    the red montage box and inherit the overview settings when left as None.
    Set ``objective_in_mT=True`` (or objective_unit="mT") to replace Obj. labels
    with signed mT. ``objective_mT_per_percent=30`` implements 5% = 150 mT.
    ``overview_montage_box_linewidth`` controls the overview crop box width.
    Set ``panel_labels=False`` to hide PRB-style subplot labels.
    If ``frame_range``/``image_index_range`` starts before the object exists,
    pre-object frames are retained and centered on the first real object
    occurrence. ``pre_object_center_shift=(dx, dy)`` shifts only those
    pre-object/missing-frame centers in full-image pixel coordinates.
    ``index_range`` and ``image_index_range`` may include a third stride value;
    for example, ``index_range=(-1, 3, 2)`` selects offsets ``-1, 1, 3``.
    Use ``index_values=[-1, 1, 3]`` to select explicit offsets from first
    appearance. Missing pre-object panels are labeled ``Stripe`` by default;
    pass ``pre_object_center_shift=[(dx0, dy0), (dx1, dy1), ...]`` for
    per-frame shifts.
    """
    if image_index_range is None and frame_range is not None:
        image_index_range = frame_range
    records = find_json_object_occurrences(
        obj,
        json_folder=json_folder,
        index_range=index_range,
        index_values=index_values,
        image_index_range=image_index_range,
        image_index_values=image_index_values,
        time_range=time_range,
        include_missing_image_indices=include_missing_image_indices,
        default_missing_type=default_bubble_type,
    )
    if occurrence_range is not None:
        start, stop = occurrence_range
        records = records[start:stop]
    if step is not None and int(step) > 1:
        records = records[::int(step)]
    if max_frames is not None:
        records = records[:int(max_frames)]
    if not records:
        raise ValueError(f"No JSON occurrences found for object {_object_id_from_json_object(obj)!r}.")

    phase_panels = []
    induction_panels = []
    for record in records:
        center = _time_evolution_record_center_xy(
            record,
            pre_object_center_shift=pre_object_center_shift,
        )
        pixel_size = record["pixel_size"]
        if real_space:
            side_length = float(strip_fov_size) / _real_space_unit_scale(real_space_unit)
        else:
            side_length = None

        induction_data = _load_time_evolution_panel_data(
            record["basename"],
            image_folder=mag_folder,
            image_kind="induction_vector",
        )
        phase_data = None
        if include_phase_montage:
            phase_data = _load_time_evolution_panel_data(
                record["basename"],
                image_folder=phase_folder,
                image_kind="phase",
            )
        reference_shape = (
            phase_data["image"].shape
            if phase_data is not None
            else induction_data["Bmag"].shape
        )
        if real_space:
            bounds = _bounds_from_center_real_fov(center, reference_shape, pixel_size, side_length)
        else:
            bounds = _bounds_from_center(center, reference_shape, float(strip_fov_size) / 2.0)

        base_panel = {
            "record": record,
            "center": center,
            "bounds": bounds,
            "pixel_size": pixel_size,
        }
        if phase_data is not None:
            phase_panels.append({**base_panel, **phase_data, "image_path": phase_data["path"]})
        induction_panels.append({**base_panel, **induction_data, "image_path": induction_data["path"]})

    final_panel_index = int(final_record_index)
    if final_panel_index < 0:
        final_panel_index += len(records)
    final_panel_index = int(np.clip(final_panel_index, 0, len(records) - 1))
    final_record = records[final_panel_index]
    final_center = (
        overview_center
        if overview_center is not None
        else _time_evolution_record_center_xy(
            final_record,
            pre_object_center_shift=pre_object_center_shift,
        )
    )
    final_phase_data = _load_time_evolution_panel_data(
        final_record["basename"],
        image_folder=phase_folder,
        image_kind="phase",
    )
    final_induction_data = _load_time_evolution_panel_data(
        final_record["basename"],
        image_folder=mag_folder,
        image_kind="induction_vector",
    )
    final_pixel_size = final_record["pixel_size"]
    effective_overview_fov_size = overview_fov_size
    if (
        not overview_full_frame
        and effective_overview_fov_size is None
        and overview_crop_half_width is None
        and strip_fov_size is not None
    ):
        effective_overview_fov_size = 4.0 * float(strip_fov_size)

    if overview_full_frame:
        overview_bounds = (-0.5, final_phase_data["image"].shape[1] - 0.5, -0.5, final_phase_data["image"].shape[0] - 0.5)
    elif effective_overview_fov_size is not None:
        if real_space:
            overview_side = float(effective_overview_fov_size) / _real_space_unit_scale(real_space_unit)
            overview_bounds = _bounds_from_center_real_fov(
                final_center,
                final_phase_data["image"].shape,
                final_pixel_size,
                overview_side,
            )
        else:
            overview_bounds = _bounds_from_center(
                final_center,
                final_phase_data["image"].shape,
                float(effective_overview_fov_size) / 2.0,
            )
    elif overview_crop_half_width is not None:
        overview_bounds = _bounds_from_center(
            final_center,
            final_phase_data["image"].shape,
            overview_crop_half_width,
        )
    else:
        overview_bounds = (-0.5, final_phase_data["image"].shape[1] - 0.5, -0.5, final_phase_data["image"].shape[0] - 0.5)

    final_base_panel = {
        "record": final_record,
        "center": final_center,
        "bounds": overview_bounds,
        "pixel_size": final_pixel_size,
    }
    final_phase_panel = {**final_base_panel, **final_phase_data, "image_path": final_phase_data["path"]}
    final_induction_panel = {**final_base_panel, **final_induction_data, "image_path": final_induction_data["path"]}

    phase_values = [
        _time_evolution_clim_values(panel, "phase")
        for panel in [final_phase_panel] + phase_panels
    ]
    phase_values = [values for values in phase_values if values.size]
    if phase_values:
        phase_vmin, phase_vmax = _limits_from_panel_values(
            np.concatenate(phase_values),
            percentiles=clim_percentiles,
            vmin=phase_vmin,
            vmax=phase_vmax,
        )
    overview_induction_values = _time_evolution_clim_values(
        final_induction_panel, "induction_vector"
    )
    if overview_induction_values.size:
        induction_vmin, induction_vmax = _limits_from_panel_values(
            overview_induction_values,
            percentiles=clim_percentiles,
            vmin=induction_vmin,
            vmax=induction_vmax,
        )
    montage_induction_values = [
        _time_evolution_clim_values(panel, "induction_vector")
        for panel in induction_panels
    ]
    montage_induction_values = [
        values for values in montage_induction_values if values.size
    ]
    if montage_induction_values:
        montage_induction_vmin, montage_induction_vmax = _limits_from_panel_values(
            np.concatenate(montage_induction_values),
            percentiles=clim_percentiles,
            vmin=montage_induction_vmin,
            vmax=montage_induction_vmax,
        )

    n_strip = len(records)
    grid_cols = max(1, n_strip)
    if figsize is None:
        fig_width, _ = _figsize(width)
        usable_width = fig_width * 0.88
        overview_height = usable_width / 2.0
        strip_height = usable_width / max(grid_cols, 1)
        montage_rows = 2 if include_phase_montage else 1
        figsize = (fig_width, overview_height + montage_rows * strip_height + 0.8)

    apply_prb_style()
    fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=False)
    n_rows = 3 if include_phase_montage else 2
    height_ratios = [2.0, 1.0, 1.0] if include_phase_montage else [2.0, 1.0]
    outer_gs = fig.add_gridspec(n_rows, 1, height_ratios=height_ratios, hspace=row_hspace)
    overview_gs = outer_gs[0].subgridspec(1, 2, wspace=overview_wspace)
    phase_gs = (
        outer_gs[1].subgridspec(1, grid_cols, wspace=strip_wspace)
        if include_phase_montage
        else None
    )
    induction_row = 2 if include_phase_montage else 1
    induction_gs = outer_gs[induction_row].subgridspec(1, grid_cols, wspace=strip_wspace)
    ax_phase_overview = fig.add_subplot(overview_gs[0, 0])
    ax_induction_overview = fig.add_subplot(overview_gs[0, 1])
    phase_axes = (
        [fig.add_subplot(phase_gs[0, i]) for i in range(grid_cols)]
        if include_phase_montage
        else []
    )
    induction_axes = [fig.add_subplot(induction_gs[0, i]) for i in range(grid_cols)]
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.055, top=0.95)
    for ax in phase_axes:
        ax.set_anchor("S")
    for ax in induction_axes:
        ax.set_anchor("N")

    strip_axis_ticks = None
    if show_axis_ticks and shared_axis_ticks and strip_fov_size is not None:
        strip_axis_ticks = _shared_axis_ticks(float(strip_fov_size), tick_count=axis_tick_count)
    overview_axis_ticks = None
    if (
        show_axis_ticks
        and shared_axis_ticks
        and not overview_full_frame
        and effective_overview_fov_size is not None
    ):
        overview_axis_ticks = _shared_axis_ticks(float(effective_overview_fov_size), tick_count=axis_tick_count)
    scalebar_unit = _real_space_unit_label(real_space_unit) if real_space else "px"
    montage_panels = phase_panels if include_phase_montage else induction_panels
    final_strip_bounds = (
        montage_panels[final_panel_index]["bounds"] if montage_panels else None
    )
    resolved_overview_alpha_range = (
        quiver_alpha_range if overview_quiver_alpha_range is None
        else overview_quiver_alpha_range
    )
    if overview_quiver_alpha_saturation is not None:
        overview_quiver_alpha_saturation = float(overview_quiver_alpha_saturation)
        if not 0.0 < overview_quiver_alpha_saturation <= 1.0:
            raise ValueError("overview_quiver_alpha_saturation must be in (0, 1]")
    resolved_overview_alpha_zero = (
        quiver_alpha_zero if overview_quiver_alpha_zero is None
        else overview_quiver_alpha_zero
    )
    resolved_box_alpha_zero = (
        resolved_overview_alpha_zero if overview_box_quiver_alpha_zero is None
        else overview_box_quiver_alpha_zero
    )
    resolved_box_alpha_saturation = (
        overview_quiver_alpha_saturation
        if overview_box_quiver_alpha_saturation is None
        else overview_box_quiver_alpha_saturation
    )
    resolved_box_alpha_range = (
        resolved_overview_alpha_range
        if overview_box_quiver_alpha_range is None
        else overview_box_quiver_alpha_range
    )
    resolved_box_length_zero = (
        overview_quiver_length_zero
        if overview_box_quiver_length_zero is None
        else overview_box_quiver_length_zero
    )
    resolved_box_length_saturation = (
        overview_quiver_length_saturation
        if overview_box_quiver_length_saturation is None
        else overview_box_quiver_length_saturation
    )
    resolved_montage_alpha_zero = (
        quiver_alpha_zero if montage_quiver_alpha_zero is None
        else montage_quiver_alpha_zero
    )
    overview_quiver_kwargs = {
        "show_quiver": show_quiver if overview_show_quiver is None else overview_show_quiver,
        "quiver_count": quiver_count if overview_quiver_count is None else overview_quiver_count,
        "quiver_color": quiver_color if overview_quiver_color is None else overview_quiver_color,
        "quiver_alpha_range": resolved_overview_alpha_range,
        "quiver_length_fraction": quiver_length_fraction if overview_quiver_length_fraction is None else overview_quiver_length_fraction,
        "quiver_width": quiver_width if overview_quiver_width is None else overview_quiver_width,
        "quiver_style": {**(quiver_style or {}), **(overview_quiver_style or {})},
        "quiver_constant_length": bool(overview_quiver_constant_length),
        "quiver_length_zero": overview_quiver_length_zero,
        "quiver_length_saturation": overview_quiver_length_saturation,
        "quiver_alpha_saturation": overview_quiver_alpha_saturation,
        "quiver_alpha_zero": resolved_overview_alpha_zero,
        "quiver_focus_bounds": final_strip_bounds,
        "quiver_focus_length_zero": resolved_box_length_zero,
        "quiver_focus_length_saturation": resolved_box_length_saturation,
        "quiver_focus_alpha_range": resolved_box_alpha_range,
        "quiver_focus_alpha_saturation": resolved_box_alpha_saturation,
        "quiver_focus_alpha_zero": resolved_box_alpha_zero,
    }
    montage_quiver_kwargs = {
        "show_quiver": show_quiver if montage_show_quiver is None else montage_show_quiver,
        "quiver_count": quiver_count if montage_quiver_count is None else montage_quiver_count,
        "quiver_color": quiver_color if montage_quiver_color is None else montage_quiver_color,
        "quiver_alpha_range": quiver_alpha_range if montage_quiver_alpha_range is None else montage_quiver_alpha_range,
        "quiver_length_fraction": quiver_length_fraction if montage_quiver_length_fraction is None else montage_quiver_length_fraction,
        "quiver_width": quiver_width if montage_quiver_width is None else montage_quiver_width,
        "quiver_style": {**(quiver_style or {}), **(montage_quiver_style or {})},
        "quiver_alpha_zero": resolved_montage_alpha_zero,
    }

    phase_overview_display = _draw_time_evolution_panel(
        ax_phase_overview,
        final_phase_panel,
        image_kind="phase",
        cmap=phase_cmap,
        vmin=phase_vmin,
        vmax=phase_vmax,
        real_space=real_space,
        real_space_unit=real_space_unit,
        image_origin=image_origin,
        show_marker=show_marker,
        marker_color=marker_color,
        show_circle=show_circle,
        circle_color=circle_color,
        show_axis_ticks=show_axis_ticks,
        show_axis_labels=show_axis_labels,
        axis_ticks=overview_axis_ticks,
    )
    if show_scalebar:
        _add_panel_scalebar(
            ax_phase_overview,
            length=scalebar_length,
            unit_label=scalebar_unit,
            color=scalebar_color,
            loc=scalebar_loc,
            fontsize=scalebar_fontsize,
        )
    induction_overview_display = _draw_time_evolution_panel(
        ax_induction_overview,
        final_induction_panel,
        image_kind="induction_vector",
        vmin=induction_vmin,
        vmax=induction_vmax,
        real_space=real_space,
        real_space_unit=real_space_unit,
        image_origin=image_origin,
        vector_brightness=vector_brightness,
        vector_alpha=vector_alpha,
        vector_shift=vector_shift,
        vector_flip_y=vector_flip_y,
        **overview_quiver_kwargs,
        show_marker=show_marker,
        marker_color=marker_color,
        show_circle=show_circle,
        circle_color=circle_color,
        show_axis_ticks=show_axis_ticks,
        show_axis_labels=show_axis_labels,
        axis_ticks=overview_axis_ticks,
    )
    if show_overview_montage_box and montage_panels:
        _add_bounds_rectangle(
            ax_phase_overview,
            final_strip_bounds,
            phase_overview_display,
            edgecolor=overview_montage_box_color,
            linewidth=overview_montage_box_linewidth,
            linestyle=overview_montage_box_linestyle,
            alpha=overview_montage_box_alpha,
        )
        _add_bounds_rectangle(
            ax_induction_overview,
            final_strip_bounds,
            induction_overview_display,
            edgecolor=overview_montage_box_color,
            linewidth=overview_montage_box_linewidth,
            linestyle=overview_montage_box_linestyle,
            alpha=overview_montage_box_alpha,
        )
    ax_phase_overview.set_title(
        "Phase | "
        + _object_panel_title(
            final_record,
            objective_label=objective_label,
            objective_unit=objective_unit,
            objective_format=objective_format,
            objective_source=objective_source,
            objective_as_percent=objective_as_percent,
            objective_in_mT=objective_in_mT,
            objective_mT_per_percent=objective_mT_per_percent,
            default_bubble_type=default_bubble_type,
            missing_object_label=missing_object_label,
        ),
        pad=3,
    )
    ax_induction_overview.set_title(
        "Magnetic induction | "
        + _object_panel_title(
            final_record,
            objective_label=objective_label,
            objective_unit=objective_unit,
            objective_format=objective_format,
            objective_source=objective_source,
            objective_as_percent=objective_as_percent,
            objective_in_mT=objective_in_mT,
            objective_mT_per_percent=objective_mT_per_percent,
            default_bubble_type=default_bubble_type,
            missing_object_label=missing_object_label,
        ),
        pad=3,
    )

    for idx, ax in enumerate(phase_axes):
        if idx >= n_strip:
            ax.set_visible(False)
            continue
        _draw_time_evolution_panel(
            ax,
            phase_panels[idx],
            image_kind="phase",
            cmap=phase_cmap,
            vmin=phase_vmin,
            vmax=phase_vmax,
            real_space=real_space,
            real_space_unit=real_space_unit,
            image_origin=image_origin,
            show_marker=show_marker,
            marker_color=marker_color,
            show_circle=show_circle,
            circle_color=circle_color,
            show_axis_ticks=show_axis_ticks,
            show_axis_labels=show_axis_labels,
            axis_ticks=strip_axis_ticks,
        )
        if show_scalebar and idx == 0:
            _add_panel_scalebar(
                ax,
                length=scalebar_length,
                unit_label=scalebar_unit,
                color=scalebar_color,
                loc=scalebar_loc,
                fontsize=scalebar_fontsize,
            )
        ax.set_title(
            _object_panel_title(
                phase_panels[idx]["record"],
                objective_label,
                objective_unit,
                objective_format=objective_format,
                objective_source=objective_source,
                objective_as_percent=objective_as_percent,
                objective_in_mT=objective_in_mT,
                objective_mT_per_percent=objective_mT_per_percent,
                default_bubble_type=default_bubble_type,
                missing_object_label=missing_object_label,
            ),
            pad=2,
        )

    for idx, ax in enumerate(induction_axes):
        if idx >= n_strip:
            ax.set_visible(False)
            continue
        _draw_time_evolution_panel(
            ax,
            induction_panels[idx],
            image_kind="induction_vector",
            vmin=montage_induction_vmin,
            vmax=montage_induction_vmax,
            real_space=real_space,
            real_space_unit=real_space_unit,
            image_origin=image_origin,
            vector_brightness=vector_brightness,
            vector_alpha=vector_alpha,
            vector_shift=vector_shift,
            vector_flip_y=vector_flip_y,
            **montage_quiver_kwargs,
            show_marker=show_marker,
            marker_color=marker_color,
            show_circle=show_circle,
            circle_color=circle_color,
            show_axis_ticks=show_axis_ticks,
            show_axis_labels=show_axis_labels,
            axis_ticks=strip_axis_ticks,
        )
        if show_scalebar and idx == 0:
            _add_panel_scalebar(
                ax,
                length=scalebar_length,
                unit_label=scalebar_unit,
                color=scalebar_color,
                loc=scalebar_loc,
                fontsize=scalebar_fontsize,
            )
        if not include_phase_montage:
            ax.set_title(
                _object_panel_title(
                    induction_panels[idx]["record"],
                    objective_label,
                    objective_unit,
                    objective_format=objective_format,
                    objective_source=objective_source,
                    objective_as_percent=objective_as_percent,
                    objective_in_mT=objective_in_mT,
                    objective_mT_per_percent=objective_mT_per_percent,
                    default_bubble_type=default_bubble_type,
                    missing_object_label=missing_object_label,
                ),
                pad=2,
            )

    if panel_labels:
        label_axes = [ax_phase_overview, ax_induction_overview]
        label_axes.extend(phase_axes[:n_strip])
        label_axes.extend(induction_axes[:n_strip])
        for label_idx, ax in enumerate(label_axes):
            _add_subplot_label(ax, label_idx)

    if phase_axes:
        phase_axes[0].set_ylabel("Phase", labelpad=4)
    induction_axes[0].set_ylabel("Magnetic\ninduction", labelpad=4)

    if show_colorwheel:
        _add_induction_colorwheel(
            ax_induction_overview,
            scale=colorwheel_scale,
            brightness=vector_brightness,
            alpha=vector_alpha,
            shift=vector_shift,
            flip_y=vector_flip_y,
        )
    if title:
        fig.suptitle(title)
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig, {
        "phase_overview": ax_phase_overview,
        "induction_overview": ax_induction_overview,
        "phase_strip": phase_axes,
        "induction_strip": induction_axes,
    }, {
        "records": records,
        "phase_panels": phase_panels,
        "induction_panels": induction_panels,
        "final_record": final_record,
    }


def plot_experimental_induction_overlay(
    npz_path,
    mag_path=None,
    mag_folder="./data/mag",
    json_path=None,
    json_folder="./data/json",
    basename=None,
    Bx=None,
    By=None,
    Bmag=None,
    ax=None,
    dpi=DEFAULT_FIGURE_DPI,
    cmap="magma",
    contour_color="cyan",
    contour_linewidth=1.0,
    show_points=False,
    zoom_to_domain=True,
    zoom_margin=30,
    induction_mode="vector",
    vector_brightness="amplitude",
    vector_alpha="uniform",
    vector_shift=0.0,
    vector_flip_y=False,
    show_quiver=True,
    quiver_count=13,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_style=None,
    show_colorwheel=True,
    colorwheel_scale=0.22,
    colorwheel_align_x="right",
    colorwheel_align_y="bottom",
    cbar_region="image",
    cbar_percentiles=None,
    vmin=None,
    vmax=None,
    real_space=True,
    real_space_unit="nm",
    image_origin="lower",
    show_json_center=True,
    tight_layout=True,
    title=None,
    save_path=None,
):
    """Plot experimental magnetic induction with saved ridge contour overlaid.

    ``induction_mode="vector"`` maps ``Bx + i By`` to a CIELAB-like color image:
    hue is in-plane induction direction and brightness is ``|B_ind.``. Use
    ``induction_mode="magnitude"`` for the previous scalar induction plot.
    By default, image axes are shown in real-space units using the saved
    ``pixel_size`` metadata, falling back to the matching JSON metadata.
    """
    data = load_ridge_analysis(npz_path)
    contour = np.asarray(data["contour_points"], dtype=float)

    obj_idx = None
    if basename is None:
        basename, obj_idx = _experimental_basename_obj_idx(npz_path)
    else:
        _, obj_idx = _experimental_basename_obj_idx(npz_path)

    Bx_plot, By_plot, Bmag_plot = _load_experimental_induction(
        mag_path=mag_path,
        mag_folder=mag_folder,
        basename=basename,
        Bx=Bx,
        By=By,
        Bmag=Bmag,
    )
    json_data = _load_experimental_json(
        json_path=json_path,
        json_folder=json_folder,
        basename=basename,
    )
    pixel_size = _pixel_size_from_analysis_data(
        data,
        default=_pixel_size_from_json(json_data),
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5), dpi=dpi)
    else:
        fig = ax.figure

    zoom_bounds = None
    if zoom_to_domain and contour.size:
        xmin = max(float(np.nanmin(contour[:, 0])) - zoom_margin, -0.5)
        xmax = min(float(np.nanmax(contour[:, 0])) + zoom_margin, Bmag_plot.shape[1] - 0.5)
        ymin = max(float(np.nanmin(contour[:, 1])) - zoom_margin, -0.5)
        ymax = min(float(np.nanmax(contour[:, 1])) + zoom_margin, Bmag_plot.shape[0] - 0.5)
        zoom_bounds = (xmin, xmax, ymin, ymax)
    display_bounds = zoom_bounds
    if display_bounds is None:
        display_bounds = (-0.5, Bmag_plot.shape[1] - 0.5, -0.5, Bmag_plot.shape[0] - 0.5)
    display = _display_geometry(
        Bmag_plot.shape,
        display_bounds,
        pixel_size=pixel_size,
        real_space=real_space,
        real_space_unit=real_space_unit,
        origin=image_origin,
    )
    imshow_kwargs = {"origin": image_origin}
    if display["extent"] is not None:
        imshow_kwargs["extent"] = display["extent"]

    vmin, vmax = _induction_magnitude_limits(
        Bmag_plot,
        region=cbar_region,
        zoom_bounds=zoom_bounds,
        percentiles=cbar_percentiles,
        vmin=vmin,
        vmax=vmax,
    )

    if induction_mode in {"vector", "cielab", "components", "xy"}:
        if Bx_plot is None or By_plot is None:
            raise ValueError("Vector induction plotting requires Bx and By, not only Bmag.")
        rgba = _cielab_induction_rgba(
            Bx_plot,
            By_plot,
            vmin=0.0 if vmin is None else vmin,
            vmax=vmax,
            brightness=vector_brightness,
            alpha=vector_alpha,
            shift=vector_shift,
            flip_y=vector_flip_y,
        )
        im = ax.imshow(rgba, **imshow_kwargs)
    elif induction_mode in {"magnitude", "bmag", "|B|"}:
        im = ax.imshow(Bmag_plot, cmap=cmap, vmin=vmin, vmax=vmax, **imshow_kwargs)
    else:
        raise ValueError("induction_mode must be 'vector' or 'magnitude'.")
    if show_quiver and Bx_plot is not None and By_plot is not None:
        _draw_induction_quiver(
            ax,
            Bx_plot,
            By_plot,
            Bmag_plot,
            display_bounds,
            display,
            vmin=0.0 if vmin is None else vmin,
            vmax=vmax,
            vector_flip_y=vector_flip_y,
            count=quiver_count,
            color=quiver_color,
            alpha_range=quiver_alpha_range,
            length_fraction=quiver_length_fraction,
            width=quiver_width,
            style=quiver_style,
        )
    contour_display = display["transform_points"](contour)
    ax.plot(contour_display[:, 0], contour_display[:, 1], color=contour_color, linewidth=contour_linewidth)
    if show_points:
        ax.scatter(contour_display[:, 0], contour_display[:, 1], s=4, color=contour_color, alpha=0.45)
    if show_json_center and json_data is not None and obj_idx is not None:
        objects = json_data.get("objects", [])
        if 0 <= obj_idx < len(objects):
            obj = objects[obj_idx]
            if "x" in obj and "y" in obj:
                center_display = display["transform_points"]([[float(obj["x"]), float(obj["y"])]])[0]
                ax.scatter(
                    center_display[0],
                    center_display[1],
                    marker="x",
                    s=36,
                    color="white",
                    linewidths=1.0,
                    label=f"JSON obj {obj_idx}",
                )

    ax.set_xlim(*display["xlim"])
    ax.set_ylim(*display["ylim"])

    if title is None:
        btype = data.get("bubble_type", "?")
        obj_id = data.get("obj_id", "?")
        title = f"{basename} | Object {obj_id}, {_type_label(btype)}"
    ax.set_title(title)
    unit_label = display["unit_label"]
    ax.set_xlabel(f"x ({unit_label})")
    ax.set_ylabel(f"y ({unit_label})")
    if induction_mode in {"vector", "cielab", "components", "xy"}:
        if show_colorwheel:
            _add_induction_colorwheel(
                ax,
                scale=colorwheel_scale,
                align_x=colorwheel_align_x,
                align_y=colorwheel_align_y,
                brightness=vector_brightness,
                alpha=vector_alpha,
                shift=vector_shift,
                flip_y=vector_flip_y,
            )
    else:
        fig.colorbar(im, ax=ax, label=r"$|B_{\mathrm{ind.}}|$ (T)")
    if show_json_center and json_data is not None and obj_idx is not None:
        ax.legend(loc="best", fontsize=8)
    if tight_layout:
        fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig, ax


def plot_experimental_typing_diagnostic(
    npz_path,
    simulation_npz_paths,
    *,
    mag_path=None,
    mag_folder="./data/mag",
    json_path=None,
    json_folder="./data/json",
    simulation_bubble_type=(2, 3),
    use_original=False,
    wrap_angle=True,
    width="double",
    dpi=DEFAULT_FIGURE_DPI,
    save_path=None,
    induction_kwargs=None,
    average_bins=60,
    average_min_count=2,
    average_error="sem",
    average_error_every=3,
    average_error_capsize=1.5,
    average_filter_quadrant=True,
    average_quadrant_radius=np.pi / 8,
    average_quadrant_mode="opposite",
    average_linewidth=2.1,
    average_alpha=0.95,
    point_alpha=0.45,
    marker_size=9,
    panel_labels=True,
    title=None,
):
    """Diagnostic figure for checking one experimental bubble type assignment.

    The left panel shows the experimental magnetic-induction overlay for the
    selected ridge. The right panel compares that bubble's helicity points
    against binned simulated helicity averages grouped by bubble type. By
    default, only simulated Type II and Type III curves are shown.
    """
    def _as_path_list(paths):
        if isinstance(paths, (str, os.PathLike)):
            return [paths]
        return list(paths)

    data = load_ridge_analysis(npz_path)
    exp_type = int(data.get("bubble_type")) if data.get("bubble_type") is not None else None
    metric_key = "helicity_original" if use_original else "helicity"
    angle_key = "angle_original" if use_original else "angle"
    if metric_key not in data:
        raise KeyError(f"'{metric_key}' not found in {npz_path}")
    if angle_key not in data:
        raise KeyError(f"'{angle_key}' not found in {npz_path}")

    simulation_npz_paths = _as_path_list(simulation_npz_paths)
    selected_sim_types = _normalize_bubble_type_filter(simulation_bubble_type)

    apply_prb_style()
    fig_width, _ = _figsize(width)
    fig, (ax_induction, ax_helicity) = plt.subplots(
        1,
        2,
        figsize=(fig_width, 3.25),
        dpi=dpi,
        gridspec_kw={"width_ratios": [1.0, 1.24], "wspace": 0.34},
    )

    induction_options = {
        "zoom_to_domain": True,
        "induction_mode": "vector",
        "show_json_center": False,
        "show_points": False,
    }
    if induction_kwargs:
        induction_options.update(induction_kwargs)
    induction_options.setdefault(
        "title",
        f"Experimental induction\n{_type_label(exp_type)}",
    )
    plot_experimental_induction_overlay(
        npz_path,
        mag_path=mag_path,
        mag_folder=mag_folder,
        json_path=json_path,
        json_folder=json_folder,
        ax=ax_induction,
        dpi=dpi,
        save_path=None,
        tight_layout=False,
        **induction_options,
    )

    exp_y = _scale_values(data[metric_key], metric_key, data)
    exp_x = data[angle_key]
    exp_color = _type_color(exp_type)
    x_plot, y_plot, _ = _plot_segmented_curve(
        ax_helicity,
        exp_x,
        exp_y,
        color=exp_color,
        metric_name=metric_key,
        label=f"Selected LTEM {_type_label(exp_type)}",
        point_alpha=point_alpha,
        marker_size=marker_size,
        wrap_angle=wrap_angle,
        draw_points=True,
        draw_lines=False,
    )

    sim_curves_by_type = {}
    skipped = 0
    for sim_path in simulation_npz_paths:
        sim_data = load_ridge_analysis(sim_path)
        sim_type = int(sim_data.get("bubble_type")) if sim_data.get("bubble_type") is not None else None
        if not _bubble_type_matches(sim_type, selected_sim_types):
            continue
        if metric_key not in sim_data or angle_key not in sim_data:
            skipped += 1
            continue
        sim_y = _scale_values(sim_data[metric_key], metric_key, sim_data)
        sim_x = sim_data[angle_key]
        sim_y, sim_x, _ = clean_helicity_angle(
            sim_y,
            sim_x,
            wrap_angle=wrap_angle,
            return_breaks=True,
        )
        keep = np.isfinite(sim_x) & np.isfinite(sim_y)
        if average_filter_quadrant:
            keep &= _helicity_quadrant_average_mask(
                sim_x,
                sim_y,
                radius=average_quadrant_radius,
                mode=average_quadrant_mode,
            )
        sim_x = np.asarray(sim_x, dtype=float).ravel()[keep]
        sim_y = np.asarray(sim_y, dtype=float).ravel()[keep]
        if sim_x.size == 0:
            continue
        sim_curves_by_type.setdefault(sim_type, []).append((sim_x, sim_y))

    if not sim_curves_by_type:
        raise ValueError("No simulation helicity curves remain after filtering.")

    all_x = list(np.asarray(x_plot, dtype=float).ravel())
    all_y = list(np.asarray(y_plot, dtype=float).ravel())
    plotted_sim = False
    for sim_type in sorted(sim_curves_by_type, key=lambda value: (value is None, value if value is not None else 9999)):
        avg_x, avg_y, avg_err, _ = _binned_average_curves(
            sim_curves_by_type[sim_type],
            bins=average_bins,
            xlim=(-np.pi, np.pi) if wrap_angle else None,
            circular_y=True,
            min_count=average_min_count,
            error=average_error,
        )
        if avg_x.size == 0:
            continue
        plotted_sim = True
        color = _type_color(sim_type)
        linewidth = average_linewidth + (0.35 if sim_type == exp_type else 0.0)
        ax_helicity.plot(
            avg_x,
            avg_y,
            color=color,
            linewidth=linewidth,
            alpha=average_alpha,
            label=f"Sim. {_type_label(sim_type)}",
            zorder=5,
        )
        if average_error is not None and np.any(np.isfinite(avg_err)):
            err_idx = np.where(np.isfinite(avg_err))[0][::max(int(average_error_every), 1)]
            ax_helicity.errorbar(
                avg_x[err_idx],
                avg_y[err_idx],
                yerr=avg_err[err_idx],
                fmt="none",
                ecolor=color,
                elinewidth=0.75,
                capsize=average_error_capsize,
                alpha=0.65 * average_alpha,
                zorder=4,
            )
        all_x.extend(avg_x.tolist())
        all_y.extend(avg_y.tolist())

    if not plotted_sim:
        ax_helicity.text(
            0.5,
            0.5,
            "No simulation averages",
            ha="center",
            va="center",
            transform=ax_helicity.transAxes,
        )

    if title is None:
        obj_id = data.get("obj_id", "?")
        title = f"Helicity typing check | Object {obj_id}, assigned {_type_label(exp_type)}"
    ax_helicity.set_title(title)
    _format_axis(
        ax_helicity,
        xlabel=r"Contour angle $\theta$ (rad)",
        ylabel=_metric_label("helicity"),
        angle_x=True,
        helicity_y=True,
        x_values=np.asarray(all_x, dtype=float),
        y_values=np.asarray(all_y, dtype=float),
        wrap_angle=wrap_angle,
    )
    ax_helicity.legend(loc="best", frameon=False, handlelength=1.6)
    if skipped:
        ax_helicity.text(
            0.99,
            0.02,
            f"{skipped} sim file(s) missing keys",
            ha="right",
            va="bottom",
            fontsize=6.2,
            color="#666666",
            transform=ax_helicity.transAxes,
        )

    if panel_labels:
        label_kwargs = {
            "color": "black",
            "facecolor": "white",
            "alpha": 0.72,
            "fontsize": 8,
        }
        _add_subplot_label(ax_induction, 0, **label_kwargs)
        _add_subplot_label(ax_helicity, 1, **label_kwargs)

    fig.set_dpi(dpi)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.16, top=0.86, wspace=0.34)
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig, (ax_induction, ax_helicity)


def _bounds_from_center(center, image_shape, half_width):
    if center is None:
        return (-0.5, image_shape[1] - 0.5, -0.5, image_shape[0] - 0.5)
    cx, cy = np.asarray(center, dtype=float).ravel()[:2]
    if np.ndim(half_width) == 0:
        hx = hy = float(half_width)
    else:
        hw = np.asarray(half_width, dtype=float).ravel()
        hx = float(hw[0])
        hy = float(hw[1] if hw.size > 1 else hw[0])
    xmin = max(cx - hx, -0.5)
    xmax = min(cx + hx, image_shape[1] - 0.5)
    ymin = max(cy - hy, -0.5)
    ymax = min(cy + hy, image_shape[0] - 0.5)
    return (xmin, xmax, ymin, ymax)


def _bounds_from_contour(contour, image_shape, margin=30):
    contour = np.asarray(contour, dtype=float)
    if contour.ndim != 2 or contour.shape[0] == 0:
        return (-0.5, image_shape[1] - 0.5, -0.5, image_shape[0] - 0.5)
    xmin = max(float(np.nanmin(contour[:, 0])) - margin, -0.5)
    xmax = min(float(np.nanmax(contour[:, 0])) + margin, image_shape[1] - 0.5)
    ymin = max(float(np.nanmin(contour[:, 1])) - margin, -0.5)
    ymax = min(float(np.nanmax(contour[:, 1])) + margin, image_shape[0] - 0.5)
    return (xmin, xmax, ymin, ymax)


def _bounds_center(bounds):
    xmin, xmax, ymin, ymax = bounds
    return ((xmin + xmax) / 2.0, (ymin + ymax) / 2.0)


def _bounds_real_spans(bounds, pixel_size=(1.0, 1.0)):
    xmin, xmax, ymin, ymax = bounds
    px, py = _normalize_pixel_size(pixel_size)
    return (xmax - xmin) * px, (ymax - ymin) * py


def _bounds_from_center_real_fov(center, image_shape, pixel_size, side_length):
    """Return pixel bounds for a square real-space FOV centered near ``center``."""
    cx, cy = np.asarray(center, dtype=float).ravel()[:2]
    px, py = _normalize_pixel_size(pixel_size)
    nrows, ncols = tuple(np.asarray(image_shape, dtype=int).ravel()[:2])
    x_span = min(float(side_length) / px, float(ncols))
    y_span = min(float(side_length) / py, float(nrows))

    def _axis_bounds(c, span, low, high):
        min_value = low
        max_value = high
        if span >= max_value - min_value:
            return min_value, max_value
        lo = c - span / 2.0
        hi = c + span / 2.0
        if lo < min_value:
            hi += min_value - lo
            lo = min_value
        if hi > max_value:
            lo -= hi - max_value
            hi = max_value
        return max(lo, min_value), min(hi, max_value)

    xmin, xmax = _axis_bounds(cx, x_span, -0.5, ncols - 0.5)
    ymin, ymax = _axis_bounds(cy, y_span, -0.5, nrows - 0.5)
    return (xmin, xmax, ymin, ymax)


def _standardize_induction_panel_bounds(
    panels,
    *,
    square_fov=True,
    shared_fov=True,
    fov_size=None,
    real_space=True,
    real_space_unit="nm",
):
    """Make induction panels use square and optionally shared display FOVs."""
    flat = [panel for row in panels for panel in row]
    if not square_fov and not shared_fov and fov_size is None:
        return None

    if real_space:
        natural_sides = [
            max(_bounds_real_spans(panel["bounds"], panel.get("pixel_size", (1.0, 1.0))))
            for panel in flat
        ]
        if fov_size is not None:
            side_length = float(fov_size) / _real_space_unit_scale(real_space_unit)
        elif shared_fov:
            side_length = max(natural_sides)
        else:
            side_length = None

        for panel, natural_side in zip(flat, natural_sides):
            target_side = side_length if side_length is not None else natural_side
            center = _bounds_center(panel["bounds"])
            panel["bounds"] = _bounds_from_center_real_fov(
                center,
                panel["Bmag"].shape,
                panel.get("pixel_size", (1.0, 1.0)),
                target_side,
            )

        display_side = (side_length if side_length is not None else max(natural_sides)) * _real_space_unit_scale(real_space_unit)
    else:
        natural_sides = [
            max(panel["bounds"][1] - panel["bounds"][0], panel["bounds"][3] - panel["bounds"][2])
            for panel in flat
        ]
        side = float(fov_size) if fov_size is not None else (max(natural_sides) if shared_fov else None)
        for panel, natural_side in zip(flat, natural_sides):
            target_side = side if side is not None else natural_side
            center = _bounds_center(panel["bounds"])
            panel["bounds"] = _bounds_from_center(center, panel["Bmag"].shape, target_side / 2.0)
        display_side = side if side is not None else max(natural_sides)

    return float(display_side)


def _shared_axis_ticks(max_value, tick_count=4):
    if max_value is None or not np.isfinite(max_value) or max_value <= 0 or tick_count <= 1:
        return None
    max_value = float(max_value)
    raw_step = float(max_value) / max(int(tick_count) - 1, 1)
    desired_ticks = int(tick_count)
    max_ticks = max(2 * desired_ticks + 4, 8)
    tol = max(abs(max_value), 1.0) * 1e-9
    nice_bases = np.array([1.0, 1.25, 2.0, 2.5, 5.0, 10.0])
    min_exp = int(np.floor(np.log10(max_value))) - 6
    max_exp = int(np.ceil(np.log10(max_value))) + 1

    exact_candidates = []
    for exp in range(min_exp, max_exp + 1):
        for base in nice_bases:
            step = float(base * (10.0 ** exp))
            if step <= 0:
                continue
            intervals = max_value / step
            rounded = int(np.round(intervals))
            if rounded < 1 or rounded + 1 > max_ticks:
                continue
            if not np.isclose(intervals, rounded, rtol=1e-9, atol=tol / step):
                continue
            ticks = np.linspace(0.0, max_value, rounded + 1)
            exact_candidates.append((step, rounded + 1, ticks))

    if exact_candidates:
        below = [item for item in exact_candidates if item[0] <= raw_step + tol]
        if below:
            return max(below, key=lambda item: item[0])[2]
        return min(exact_candidates, key=lambda item: item[0])[2]
    return np.linspace(0.0, max_value, desired_ticks)


def _values_in_bounds(image, bounds):
    image = np.asarray(image, dtype=float)
    xmin, xmax, ymin, ymax = bounds
    x0 = max(int(np.floor(xmin + 0.5)), 0)
    x1 = min(int(np.ceil(xmax + 0.5)), image.shape[1])
    y0 = max(int(np.floor(ymin + 0.5)), 0)
    y1 = min(int(np.ceil(ymax + 0.5)), image.shape[0])
    if x1 <= x0 or y1 <= y0:
        values = image.ravel()
    else:
        values = image[y0:y1, x0:x1].ravel()
    return values[np.isfinite(values)]


def _limits_from_panel_values(values, percentiles=None, vmin=None, vmax=None):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return (0.0 if vmin is None else vmin, 1.0 if vmax is None else vmax)
    if percentiles is not None:
        low, high = percentiles
        cmin, cmax = np.nanpercentile(finite, [low, high])
    else:
        cmin, cmax = np.nanmin(finite), np.nanmax(finite)
    if vmin is None:
        vmin = float(cmin)
    if vmax is None:
        vmax = float(cmax)
    return vmin, vmax


def _draw_induction_quiver(
    ax,
    Bx,
    By,
    Bmag,
    bounds,
    display,
    *,
    vmin=0.0,
    vmax=None,
    vector_flip_y=False,
    count=13,
    color="white",
    alpha_range=(0.0, 0.85),
    length_fraction=0.62,
    width=0.003,
    zorder=8,
    style=None,
    constant_length=False,
    length_zero=0.0,
    length_saturation=None,
    alpha_saturation=None,
    alpha_zero=0.0,
    focus_bounds=None,
    focus_length_zero=None,
    focus_length_saturation=None,
    focus_alpha_range=None,
    focus_alpha_saturation=None,
    focus_alpha_zero=None,
):
    """Overlay quiver arrows whose length and opacity follow local induction magnitude."""
    if Bx is None or By is None or count is None or int(count) <= 0:
        return None

    Bx = np.asarray(Bx, dtype=float)
    By = np.asarray(By, dtype=float)
    Bmag = np.asarray(Bmag, dtype=float)
    xmin, xmax, ymin, ymax = bounds
    count = int(count)

    x_span = max(float(xmax - xmin), 1.0)
    y_span = max(float(ymax - ymin), 1.0)
    nx = max(2, count)
    ny = max(2, int(round(count * y_span / x_span)))
    x_margin = x_span / (2 * nx)
    y_margin = y_span / (2 * ny)
    xs = np.linspace(xmin + x_margin, xmax - x_margin, nx)
    ys = np.linspace(ymin + y_margin, ymax - y_margin, ny)
    xx, yy = np.meshgrid(xs, ys)

    coords = [yy.ravel(), xx.ravel()]
    bx = ndi.map_coordinates(Bx, coords, order=1, mode="nearest")
    by = ndi.map_coordinates(By, coords, order=1, mode="nearest")
    mag = ndi.map_coordinates(Bmag, coords, order=1, mode="nearest")
    if vector_flip_y:
        by = -by

    finite = np.isfinite(bx) & np.isfinite(by) & np.isfinite(mag)
    mag_vec = np.hypot(bx, by)
    finite &= mag_vec > 0
    if not np.any(finite):
        return None

    if vmax is None or not np.isfinite(vmax):
        visible_mag = mag[np.isfinite(mag)]
        vmax = float(np.nanmax(visible_mag)) if visible_mag.size else 1.0
    if vmin is None or not np.isfinite(vmin):
        vmin = 0.0
    denom = float(vmax) - float(vmin)
    if denom <= 0 or not np.isfinite(denom):
        denom = max(abs(float(vmax)), 1.0)
    amp = np.clip((mag - float(vmin)) / denom, 0.0, 1.0)
    inside_focus = None
    if focus_bounds is not None:
        focus_xmin, focus_xmax, focus_ymin, focus_ymax = map(float, focus_bounds)
        sample_x = xx.ravel()
        sample_y = yy.ravel()
        inside_focus = (
            (sample_x >= focus_xmin) & (sample_x <= focus_xmax)
            & (sample_y >= focus_ymin) & (sample_y <= focus_ymax)
        )

    def _normalized_response(zero_value, saturation_value, name):
        zero_value = float(zero_value)
        saturation_value = 1.0 if saturation_value is None else float(saturation_value)
        if not 0.0 <= zero_value < saturation_value <= 1.0:
            raise ValueError(
                f"{name}_zero and {name}_saturation must satisfy "
                "0 <= zero < saturation <= 1"
            )
        return np.clip(
            (amp - zero_value) / (saturation_value - zero_value), 0.0, 1.0
        )

    display_points = display["transform_points"](np.column_stack((xx.ravel(), yy.ravel())))
    xlim = display["xlim"]
    ylim = display["ylim"]
    display_x_span = abs(float(xlim[1] - xlim[0]))
    display_y_span = abs(float(ylim[0] - ylim[1]))
    spacing = min(display_x_span / max(nx, 1), display_y_span / max(ny, 1))
    max_length = spacing * float(length_fraction)

    u = np.zeros_like(bx, dtype=float)
    v = np.zeros_like(by, dtype=float)
    if constant_length:
        arrow_scale = np.ones_like(amp)
    else:
        arrow_scale = _normalized_response(length_zero, length_saturation, "length")
        if inside_focus is not None:
            focus_scale = _normalized_response(
                length_zero if focus_length_zero is None else focus_length_zero,
                length_saturation if focus_length_saturation is None else focus_length_saturation,
                "focus_length",
            )
            arrow_scale[inside_focus] = focus_scale[inside_focus]
    u[finite] = (bx[finite] / mag_vec[finite]) * arrow_scale[finite] * max_length
    v[finite] = (by[finite] / mag_vec[finite]) * arrow_scale[finite] * max_length

    import matplotlib.colors as mcolors

    style = dict(style or {})
    color = style.pop("color", color)
    rgba = np.tile(mcolors.to_rgba(color), (len(bx), 1))
    def _mapped_alpha(current_range, current_zero, current_saturation):
        alpha_min, alpha_max = map(float, current_range)
        zero = float(current_zero)
        scaled = _normalized_response(zero, current_saturation, "alpha")
        values = np.clip(alpha_min + scaled * (alpha_max - alpha_min), 0.0, 1.0)
        values[amp <= zero] = 0.0
        return values

    rgba[:, 3] = _mapped_alpha(alpha_range, alpha_zero, alpha_saturation)
    if inside_focus is not None:
        focus_values = _mapped_alpha(
            alpha_range if focus_alpha_range is None else focus_alpha_range,
            alpha_zero if focus_alpha_zero is None else focus_alpha_zero,
            alpha_saturation if focus_alpha_saturation is None else focus_alpha_saturation,
        )
        rgba[inside_focus, 3] = focus_values[inside_focus]
    rgba[~finite, 3] = 0.0

    options = dict(
        angles="xy", scale_units="xy", scale=1, color=rgba, pivot="middle",
        width=width, headwidth=3.8, headlength=4.8, headaxislength=4.2,
        minlength=0, zorder=zorder,
    )
    options.update(style)
    return ax.quiver(display_points[:, 0], display_points[:, 1], u, v, **options)


def _draw_induction_panel(
    ax,
    panel,
    *,
    induction_mode="vector",
    vector_brightness="amplitude",
    vector_alpha="uniform",
    vector_shift=0.0,
    vector_flip_y=False,
    cmap="magma",
    contour_color="white",
    contour_linewidth=0.9,
    show_contours=True,
    show_quiver=False,
    quiver_count=13,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_style=None,
    center_color="white",
    show_center=False,
    vmin=0.0,
    vmax=None,
    real_space=True,
    real_space_unit="nm",
    show_axis_ticks=False,
    show_axis_labels=False,
    axis_ticks=None,
    image_origin="lower",
):
    Bx = panel.get("Bx")
    By = panel.get("By")
    Bmag = panel["Bmag"]
    bounds = panel["bounds"]
    display = _display_geometry(
        Bmag.shape,
        bounds,
        pixel_size=panel.get("pixel_size", (1.0, 1.0)),
        real_space=real_space,
        real_space_unit=real_space_unit,
        origin=image_origin,
    )
    imshow_kwargs = {"origin": image_origin}
    if display["extent"] is not None:
        imshow_kwargs["extent"] = display["extent"]

    if induction_mode in {"vector", "cielab", "components", "xy"}:
        if Bx is None or By is None:
            raise ValueError(f"Panel {panel.get('label', '')!r} has no Bx/By arrays for vector plotting.")
        rgba = _cielab_induction_rgba(
            Bx,
            By,
            vmin=vmin,
            vmax=vmax,
            brightness=vector_brightness,
            alpha=vector_alpha,
            shift=vector_shift,
            flip_y=vector_flip_y,
        )
        ax.imshow(rgba, **imshow_kwargs)
    elif induction_mode in {"magnitude", "bmag", "|B|"}:
        ax.imshow(Bmag, cmap=cmap, vmin=vmin, vmax=vmax, **imshow_kwargs)
    else:
        raise ValueError("induction_mode must be 'vector' or 'magnitude'.")

    if show_quiver:
        _draw_induction_quiver(
            ax,
            Bx,
            By,
            Bmag,
            bounds,
            display,
            vmin=vmin,
            vmax=vmax,
            vector_flip_y=vector_flip_y,
            count=quiver_count,
            color=quiver_color,
            alpha_range=quiver_alpha_range,
            length_fraction=quiver_length_fraction,
            width=quiver_width,
            style=quiver_style,
        )

    contour = panel.get("contour")
    if show_contours and contour is not None and np.asarray(contour).size:
        contour = display["transform_points"](contour)
        ax.plot(contour[:, 0], contour[:, 1], color=contour_color, linewidth=contour_linewidth)

    center = panel.get("center")
    if show_center and center is not None:
        cx, cy = display["transform_points"]([np.asarray(center, dtype=float).ravel()[:2]])[0]
        ax.scatter(cx, cy, marker="+", s=36, color=center_color, linewidths=0.9)

    ax.set_xlim(*display["xlim"])
    ax.set_ylim(*display["ylim"])
    ax.set_aspect("equal")
    if show_axis_ticks and axis_ticks is not None:
        ax.set_xticks(axis_ticks)
        ax.set_yticks(axis_ticks)
    elif not show_axis_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    if show_axis_labels:
        unit_label = display["unit_label"]
        ax.set_xlabel(f"x ({unit_label})")
        ax.set_ylabel(f"y ({unit_label})")


def plot_magnetic_induction_type_comparison(
    exp_type1_mag_path,
    exp_type1_center,
    exp_type2_npz_path,
    exp_type3_npz_path,
    sim_type1_npz_path,
    sim_type2_npz_path,
    sim_type3_npz_path,
    *,
    ovf_dir=None,
    magnetization_scale=1.0,
    exp_mag_folder="./data/mag",
    exp_json_folder="./data/json",
    exp_type1_pixel_size=None,
    exp_type1_half_width=85,
    zoom_margin=28,
    square_fov=True,
    shared_fov=True,
    fov_size=None,
    sim_coordinate_mode="analysis",
    simulation_induction_by_type=None,
    simulation_induction_by_frame=None,
    width="single",
    figsize=None,
    dpi=DEFAULT_FIGURE_DPI,
    type_titles=("Type I", "Type II", "Type III"),
    row_labels=("Experiment", "Simulation"),
    column_titles=("Experiment", "Simulation"),
    layout="type_rows",
    layout_hspace=0.02,
    layout_wspace=0.02,
    induction_mode="vector",
    vector_brightness="amplitude",
    vector_alpha="uniform",
    vector_shift=0.0,
    vector_flip_y=False,
    cmap="magma",
    normalization="dataset",
    cbar_percentiles=(1, 99),
    vmin=None,
    vmax=None,
    show_contours=False,
    show_ridge_line=None,
    contour_color="white",
    contour_linewidth=0.9,
    show_quiver=True,
    quiver_count=13,
    quiver_color="white",
    quiver_alpha_range=(0.0, 0.85),
    quiver_length_fraction=0.62,
    quiver_width=0.003,
    quiver_style=None,
    show_type1_center=False,
    show_colorwheel=True,
    colorwheel_panel=None,
    colorwheel_scale=0.20,
    colorwheel_align_x="right",
    colorwheel_align_y="bottom",
    panel_labels=True,
    real_space=True,
    real_space_unit="nm",
    image_origin="lower",
    show_axis=False,
    shared_axis_ticks=True,
    axis_tick_count=4,
    show_scalebar=None,
    scalebar_length=None,
    scalebar_color="white",
    scalebar_loc="lower left",
    scalebar_fontsize=None,
    text_size=8,
    show_field_labels=True,
    field_mT_per_percent=30.0,
    field_format=".1f",
    field_label_kwargs=None,
    simulation_field_mT_by_type=None,
    simulation_field_start_mT=200.0,
    simulation_field_sweep_mT=100.0,
    simulation_field_n_frames=400,
    save_path=None,
    **sim_induction_kwargs,
):
    """PRB-ready comparison of experimental and simulated induction images.

    The experimental Type I panel is specified manually by a magnetic induction
    file and a bubble center because Type I objects are not saved as ridge NPZs.
    The simulation Type I/II/III paths are saved simulation ridge-analysis NPZs;
    their ``simulation_frame`` metadata is used to recover the matching OVF
    induction image from ``ovf_dir`` or ``simulation_induction_by_frame``. If
    ``ovf_dir`` is omitted, the code attempts to infer it from the saved ridge
    metadata and the usual local project layout. The center is interpreted as
    ``(x, y)`` in full-image pixels; the displayed panel geometry is converted
    to real-space units from saved pixel-size metadata. For a manual Type I
    image whose JSON cannot be inferred, pass
    ``exp_type1_pixel_size=(px, py)`` in meters.

    The default ``layout="type_rows"`` uses the 3.37-inch PRB single-column
    format with Type I/II/III as rows and Experiment/Simulation as columns.
    ``layout="dataset_rows"`` uses the 7-inch PRB double-column format for the
    2 x 3 arrangement. The layout controls width unless ``figsize`` is given. All panels
    use a square, shared field of view and do not draw ridge/contour overlays.
    Set ``show_contours=True`` or
    ``show_ridge_line=True`` to draw the saved contour. Set ``fov_size`` to
    manually choose the square side length in ``real_space_unit``. Images use
    ``image_origin="lower"`` by default. White quiver arrows are overlaid by
    default; their direction follows ``(Bx, By)`` and their length/opacity
    follow local induction magnitude. ``show_axis=False`` hides both ticks and
    labels and, by default, adds a scalebar to the first subplot. The default
    ``normalization="dataset"`` gives experiment and simulation separate
    magnitude scales in either layout, so their absolute calibration
    difference does not suppress either source while preserving Type I/II/III
    contrast within each dataset.
    ``show_field_labels=True`` annotates experimental panels in signed mT from
    objective metadata, using ``field_mT_per_percent=30`` (5% = 150 mT).
    Simulation labels use a saved ``simulation_field_mT`` when available;
    otherwise they use ``200 + (100 / 400) * frame`` mT. Override the schedule
    with ``simulation_field_start_mT``, ``simulation_field_sweep_mT``, and
    ``simulation_field_n_frames``, or pass ``simulation_field_mT_by_type``.
    ``text_size=8`` controls all text in this figure. ``quiver_style`` accepts
    Matplotlib quiver properties; ``field_label_kwargs`` styles field text.
    """
    import simulation_ridge_analysis as sra

    if not np.isfinite(field_mT_per_percent) or field_mT_per_percent <= 0:
        raise ValueError("field_mT_per_percent must be finite and positive")
    text_size = float(text_size)
    if not np.isfinite(text_size) or text_size <= 0:
        raise ValueError("text_size must be finite and positive")
    if scalebar_fontsize is None:
        scalebar_fontsize = text_size
    # Validate the schedule once, even if explicit field overrides are supplied.
    _simulation_frame_field_mT(
        0, start_mT=simulation_field_start_mT,
        sweep_mT=simulation_field_sweep_mT,
        n_frames=simulation_field_n_frames,
    )

    apply_prb_style()
    legacy_axis_ticks = sim_induction_kwargs.pop("show_axis_ticks", None)
    legacy_axis_labels = sim_induction_kwargs.pop("show_axis_labels", None)
    if legacy_axis_ticks is not None or legacy_axis_labels is not None:
        show_axis = bool(legacy_axis_ticks) or bool(legacy_axis_labels)
    show_axis = bool(show_axis)
    if show_scalebar is None:
        show_scalebar = not show_axis

    layout_aliases = {
        "type_rows": "type_rows",
        "types": "type_rows",
        "3x2": "type_rows",
        "single": "type_rows",
        "single_column": "type_rows",
        "dataset_rows": "dataset_rows",
        "datasets": "dataset_rows",
        "2x3": "dataset_rows",
        "legacy": "dataset_rows",
    }
    layout = layout_aliases.get(str(layout).lower(), layout)
    if layout not in {"type_rows", "dataset_rows"}:
        raise ValueError("layout must be 'type_rows' or 'dataset_rows'.")

    if show_ridge_line is not None:
        show_contours = bool(show_ridge_line)

    def _experimental_panel_from_npz(npz_path, label):
        data = load_ridge_analysis(npz_path)
        basename, _ = _experimental_basename_obj_idx(npz_path)
        contour = np.asarray(data["contour_points"], dtype=float)
        Bx, By, Bmag = _load_experimental_induction(
            mag_folder=exp_mag_folder,
            basename=basename,
        )
        json_data = _load_experimental_json(
            json_folder=exp_json_folder,
            basename=basename,
        )
        return {
            "label": label,
            "dataset": "experiment",
            "field_mT": _objective_field_mT((json_data or {}).get("metadata", {}).get("obj"),
                                             mT_per_percent=field_mT_per_percent),
            "Bx": Bx,
            "By": By,
            "Bmag": Bmag,
            "contour": contour,
            "bounds": _bounds_from_contour(contour, Bmag.shape, margin=zoom_margin),
            "pixel_size": _pixel_size_from_analysis_data(
                data,
                default=_pixel_size_from_json(json_data),
            ),
        }

    def _simulation_override(type_id):
        if simulation_induction_by_type is None:
            return {}
        value = simulation_induction_by_type.get(type_id, None)
        if value is None:
            return {}
        if isinstance(value, dict):
            return {
                "Bx": value.get("Bx"),
                "By": value.get("By"),
                "Bmag": value.get("Bmag"),
            }
        if len(value) == 2:
            return {"Bx": value[0], "By": value[1]}
        if len(value) >= 3:
            return {"Bx": value[0], "By": value[1], "Bmag": value[2]}
        raise ValueError("simulation_induction_by_type values must be dicts or (Bx, By[, Bmag]) tuples.")

    def _simulation_panel_from_npz(npz_path, label, type_id):
        induction_override = _simulation_override(type_id)
        panel = sra.simulation_ridge_induction_panel(
            npz_path,
            ovf_dir=ovf_dir,
            induction_by_frame=simulation_induction_by_frame,
            coordinate_mode=sim_coordinate_mode,
            zoom_margin=zoom_margin,
            Bx=induction_override.get("Bx"),
            By=induction_override.get("By"),
            Bmag=induction_override.get("Bmag"),
            magnetization_scale=magnetization_scale,
            **sim_induction_kwargs,
        )
        panel["label"] = label
        panel["dataset"] = "simulation"
        if simulation_field_mT_by_type is not None:
            panel["field_mT"] = simulation_field_mT_by_type.get(type_id)
        else:
            saved_field = panel.get("data", {}).get("simulation_field_mT")
            if saved_field is not None:
                panel["field_mT"] = float(np.asarray(saved_field).item())
            else:
                panel["field_mT"] = _simulation_frame_field_mT(
                    panel.get("frame"),
                    start_mT=simulation_field_start_mT,
                    sweep_mT=simulation_field_sweep_mT,
                    n_frames=simulation_field_n_frames,
                )
        return panel

    exp1_Bx, exp1_By, exp1_Bmag = _load_experimental_induction(mag_path=exp_type1_mag_path)
    exp1_basename = _experimental_basename_from_mag_path(exp_type1_mag_path)
    exp1_json = _load_experimental_json(
        json_folder=exp_json_folder,
        basename=exp1_basename,
    )
    exp1_pixel_size = (
        _normalize_pixel_size(exp_type1_pixel_size)
        if exp_type1_pixel_size is not None
        else _pixel_size_from_json(exp1_json)
    )
    experimental_panels = [
        {
            "label": type_titles[0],
            "dataset": "experiment",
            "field_mT": _objective_field_mT((exp1_json or {}).get("metadata", {}).get("obj"),
                                             mT_per_percent=field_mT_per_percent),
            "Bx": exp1_Bx,
            "By": exp1_By,
            "Bmag": exp1_Bmag,
            "center": exp_type1_center,
            "bounds": _bounds_from_center(exp_type1_center, exp1_Bmag.shape, exp_type1_half_width),
            "pixel_size": exp1_pixel_size,
            "is_manual_type1": True,
        },
        _experimental_panel_from_npz(exp_type2_npz_path, type_titles[1]),
        _experimental_panel_from_npz(exp_type3_npz_path, type_titles[2]),
    ]
    simulation_panels = [
        _simulation_panel_from_npz(sim_type1_npz_path, type_titles[0], 1),
        _simulation_panel_from_npz(sim_type2_npz_path, type_titles[1], 2),
        _simulation_panel_from_npz(sim_type3_npz_path, type_titles[2], 3),
    ]

    if layout == "type_rows":
        panels = [
            [experimental_panels[type_idx], simulation_panels[type_idx]]
            for type_idx in range(3)
        ]
        grid_row_labels = tuple(type_titles)
        grid_column_titles = tuple(column_titles)
    else:
        panels = [experimental_panels, simulation_panels]
        grid_row_labels = tuple(row_labels)
        grid_column_titles = tuple(type_titles)

    nrows = len(panels)
    ncols = len(panels[0])
    if len(grid_row_labels) != nrows:
        raise ValueError(f"Expected {nrows} row labels, got {len(grid_row_labels)}.")
    if len(grid_column_titles) != ncols:
        raise ValueError(f"Expected {ncols} column titles, got {len(grid_column_titles)}.")

    shared_display_side = _standardize_induction_panel_bounds(
        panels,
        square_fov=square_fov,
        shared_fov=shared_fov,
        fov_size=fov_size,
        real_space=real_space,
        real_space_unit=real_space_unit,
    )

    axis_ticks = None
    if show_axis and shared_axis_ticks:
        if shared_display_side is not None:
            axis_ticks = _shared_axis_ticks(shared_display_side, tick_count=axis_tick_count)
        else:
            display_sides = []
            for row in panels:
                for panel in row:
                    display = _display_geometry(
                        panel["Bmag"].shape,
                        panel["bounds"],
                        pixel_size=panel.get("pixel_size", (1.0, 1.0)),
                        real_space=real_space,
                        real_space_unit=real_space_unit,
                        origin=image_origin,
                    )
                    x_span = abs(display["xlim"][1] - display["xlim"][0])
                    y_span = abs(display["ylim"][0] - display["ylim"][1])
                    display_sides.append(min(x_span, y_span))
            if display_sides:
                axis_ticks = _shared_axis_ticks(min(display_sides), tick_count=axis_tick_count)

    def _panel_values(panel):
        return _values_in_bounds(panel["Bmag"], panel["bounds"])

    if normalization == "panel":
        limits = [[_limits_from_panel_values(_panel_values(panel), cbar_percentiles, vmin, vmax) for panel in row] for row in panels]
    elif normalization == "column":
        column_limits = []
        for col_idx in range(ncols):
            values = [
                _panel_values(panels[row_idx][col_idx])
                for row_idx in range(nrows)
                if _panel_values(panels[row_idx][col_idx]).size
            ]
            column_limits.append(
                _limits_from_panel_values(
                    np.concatenate(values),
                    cbar_percentiles,
                    vmin,
                    vmax,
                )
            )
        limits = [
            [column_limits[col_idx] for col_idx in range(ncols)]
            for _ in range(nrows)
        ]
    elif normalization in {"dataset", "source"}:
        dataset_limits = {}
        for dataset_name, dataset_panels in (
            ("experiment", experimental_panels),
            ("simulation", simulation_panels),
        ):
            values = [
                _panel_values(panel)
                for panel in dataset_panels
                if _panel_values(panel).size
            ]
            if values:
                dataset_limits[dataset_name] = _limits_from_panel_values(
                    np.concatenate(values),
                    cbar_percentiles,
                    vmin,
                    vmax,
                )
        limits = [
            [dataset_limits[panel["dataset"]] for panel in row]
            for row in panels
        ]
    elif normalization == "row":
        limits = []
        for row in panels:
            row_values = np.concatenate([_panel_values(panel) for panel in row if _panel_values(panel).size])
            row_lim = _limits_from_panel_values(row_values, cbar_percentiles, vmin, vmax)
            limits.append([row_lim for _ in row])
    elif normalization == "all":
        all_values = np.concatenate([
            _panel_values(panel)
            for row in panels
            for panel in row
            if _panel_values(panel).size
        ])
        all_lim = _limits_from_panel_values(all_values, cbar_percentiles, vmin, vmax)
        limits = [[all_lim for _ in row] for row in panels]
    else:
        raise ValueError(
            "normalization must be 'column', 'dataset', 'panel', 'row', or 'all'."
        )

    if figsize is None:
        # The comparison layout determines its APS publication width. This also
        # prevents a stale width="double" notebook argument from enlarging the
        # single-column type_rows layout.
        fig_width = (
            PRB_SINGLE_COLUMN_IN
            if layout == "type_rows"
            else PRB_DOUBLE_COLUMN_IN
        )
        figsize = (fig_width, fig_width * nrows / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        dpi=dpi,
        squeeze=False,
        constrained_layout=False,
    )
    if show_axis:
        left = 0.16 if layout == "type_rows" else 0.12
        bottom = 0.075
        top = 0.94
    else:
        left = 0.11 if layout == "type_rows" else 0.08
        bottom = 0.015
        top = 0.955
    effective_hspace = max(float(layout_hspace), 0.24) if show_axis else float(layout_hspace)
    effective_wspace = max(float(layout_wspace), 0.20) if show_axis else float(layout_wspace)
    fig.subplots_adjust(
        left=left,
        right=0.995,
        bottom=bottom,
        top=top,
        hspace=effective_hspace,
        wspace=effective_wspace,
    )
    scalebar_unit = _real_space_unit_label(real_space_unit) if real_space else "px"

    for row_idx, row in enumerate(panels):
        for col_idx, panel in enumerate(row):
            ax = axes[row_idx, col_idx]
            lim_vmin, lim_vmax = limits[row_idx][col_idx]
            if induction_mode in {"vector", "cielab", "components", "xy"} and vmin is None:
                lim_vmin = 0.0
            _draw_induction_panel(
                ax,
                panel,
                induction_mode=induction_mode,
                vector_brightness=vector_brightness,
                vector_alpha=vector_alpha,
                vector_shift=vector_shift,
                vector_flip_y=vector_flip_y,
                cmap=cmap,
                contour_color=contour_color,
                contour_linewidth=contour_linewidth,
                show_contours=show_contours and not panel.get("is_manual_type1", False),
                show_quiver=show_quiver,
                quiver_count=quiver_count,
                quiver_color=quiver_color,
                quiver_alpha_range=quiver_alpha_range,
                quiver_length_fraction=quiver_length_fraction,
                quiver_width=quiver_width,
                quiver_style=quiver_style,
                show_center=show_type1_center and panel.get("is_manual_type1", False),
                vmin=lim_vmin,
                vmax=lim_vmax,
                real_space=real_space,
                real_space_unit=real_space_unit,
                show_axis_ticks=show_axis,
                show_axis_labels=show_axis,
                axis_ticks=axis_ticks,
                image_origin=image_origin,
            )
            ax.tick_params(axis="both", labelsize=text_size)
            ax.xaxis.label.set_size(text_size)
            ax.yaxis.label.set_size(text_size)
            if row_idx == 0:
                ax.set_title(grid_column_titles[col_idx], pad=2, fontsize=text_size)
            if col_idx == 0:
                if show_axis:
                    unit_label = _real_space_unit_label(real_space_unit) if real_space else "px"
                    ax.set_ylabel(f"{grid_row_labels[row_idx]}\ny ({unit_label})", labelpad=5, fontsize=text_size)
                else:
                    ax.set_ylabel(grid_row_labels[row_idx], labelpad=4, fontsize=text_size)
                ax.yaxis.set_label_position("left")
            if show_scalebar and row_idx == 0 and col_idx == 0:
                _add_panel_scalebar(
                    ax,
                    length=scalebar_length,
                    unit_label=scalebar_unit,
                    color=scalebar_color,
                    loc=scalebar_loc,
                    fontsize=scalebar_fontsize,
                )
            if show_field_labels and panel.get("field_mT") is not None:
                label_style = dict(
                    fontsize=text_size, color="black", ha="right", va="top", zorder=10,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5),
                )
                label_style.update(field_label_kwargs or {})
                ax.text(0.97, 0.97, f"{panel['field_mT']:{field_format}} mT",
                        transform=ax.transAxes, **label_style)
            if panel_labels:
                _add_subplot_label(ax, row_idx * ncols + col_idx, fontsize=text_size)

    if show_colorwheel and induction_mode in {"vector", "cielab", "components", "xy"}:
        if colorwheel_panel is None:
            colorwheel_panel = (nrows - 1, ncols - 1)
        cw_row, cw_col = colorwheel_panel
        if not (0 <= int(cw_row) < nrows and 0 <= int(cw_col) < ncols):
            raise ValueError(
                f"colorwheel_panel={colorwheel_panel!r} is outside the {nrows} x {ncols} layout."
            )
        _add_induction_colorwheel(
            axes[int(cw_row), int(cw_col)],
            scale=colorwheel_scale,
            align_x=colorwheel_align_x,
            align_y=colorwheel_align_y,
            brightness=vector_brightness,
            alpha=vector_alpha,
            shift=vector_shift,
            flip_y=vector_flip_y,
        )

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig, axes


def plot_induction_type_comparison_figure(*args, **kwargs):
    """Alias for plot_magnetic_induction_type_comparison."""
    return plot_magnetic_induction_type_comparison(*args, **kwargs)


def plot_ridge_property_histogram(npz_paths, property_name='area', bins=20, bubble_type=None,
                                  width="single", save_path=None):
    """Plot a histogram of a single property across multiple ridge NPZ files.
    
    Parameters
    ----------
    npz_paths : list
        Paths to NPZ files
    property_name : str
        Property name to histogram
    bins : int
        Number of histogram bins
    bubble_type : int, optional
        Filter by bubble type (1, 2, or 3). If None, include all types.
    """
    values = []
    missing = []
    for p in npz_paths:
        d = load_ridge_analysis(p)
        if bubble_type is not None and d.get('bubble_type') != bubble_type:
            continue
        if property_name in d:
            values.extend(_histogram_values(d, property_name).tolist())
        else:
            missing.append(p)

    if len(values) == 0:
        raise ValueError(f"Property '{property_name}' not found in any file")

    apply_prb_style()
    fig, ax = plt.subplots(figsize=_figsize(width, height=2.25))
    color = _type_color(bubble_type)
    ax.hist(values, bins=bins, color=color, alpha=0.9, edgecolor='white', linewidth=0.4)
    ax.set_xlabel(_metric_label(property_name))
    ax.set_ylabel('Count')
    _format_axis(ax)
    fig = _finish_figure(fig, save_path)
    if missing:
        print(f"Warning: property '{property_name}' missing in {len(missing)} files")
    return fig

def split_ridges_by_properties(npz_paths, primary='area', secondary='eccentricity', n_clusters=2,
                               bubble_type=None, width="single", save_path=None):
    """Split ridge paths into two groups based on selected numerical properties.
    
    Parameters
    ----------
    npz_paths : list
        Paths to NPZ files
    primary : str
        Primary property for x-axis
    secondary : str
        Secondary property for y-axis
    n_clusters : int
        Number of clusters for KMeans
    bubble_type : int, optional
        Filter by bubble type (1, 2, or 3). If None, include all types.
    """
    from sklearn.cluster import KMeans

    records = []
    for p in npz_paths:
        d = load_ridge_analysis(p)
        if bubble_type is not None and d.get('bubble_type') != bubble_type:
            continue
        if primary in d and secondary in d:
            x_val = _scale_values(np.asarray(d[primary]).ravel(), primary, d)[0]
            y_val = _scale_values(np.asarray(d[secondary]).ravel(), secondary, d)[0]
            records.append((p, float(x_val), float(y_val)))

    if len(records) < n_clusters:
        raise ValueError('Not enough valid ridge data points for clustering')

    paths, xvals, yvals = zip(*records)
    data_mat = np.column_stack((xvals, yvals))

    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(data_mat)
    labels = kmeans.labels_

    groups = {i: [] for i in range(n_clusters)}
    for p, lbl in zip(paths, labels):
        groups[lbl].append(p)

    apply_prb_style()
    fig, ax = plt.subplots(figsize=_figsize(width, height=2.4))
    for lbl in sorted(groups):
        mask = labels == lbl
        ax.scatter(np.array(xvals)[mask], np.array(yvals)[mask], label=f'cluster {lbl}',
                   alpha=0.85, s=12, linewidths=0)
    _format_axis(ax, xlabel=_metric_label(primary), ylabel=_metric_label(secondary))
    ax.legend(loc='best', frameon=False, handlelength=1.2)
    _finish_figure(fig, save_path)

    return groups

def plot_type_comparison_histogram(npz_paths, property_name='area', bins=20,
                                   width="double", save_path=None):
    """Plot histograms of a single property for bubble types that have data.
    Supports both scalar properties (area, radius_mean) and array properties (helicity, bmag, width).
    
    Parameters
    ----------
    npz_paths : list
        Paths to NPZ files
    property_name : str
        Property name to histogram (scalar or array)
    bins : int
        Number of histogram bins
    """
    # Per-pixel properties (arrays) vs per-ridge properties (scalars)
    per_pixel_properties = PER_POINT_PROPERTIES
    
    # Collect data by type dynamically
    type_data = {}  # {bubble_type: [flattened_values]}
    type_counts = {}  # {bubble_type: pixel or bubble count}
    all_values = []  # For computing shared x-axis limits
    is_per_pixel = property_name in per_pixel_properties
    
    for p in npz_paths:
        d = load_ridge_analysis(p)
        if property_name not in d:
            continue
        
        val = d[property_name]
        values = _histogram_values(d, property_name).tolist()
        
        btype = d.get('bubble_type')
        if btype is not None:
            # Convert to native Python int (in case it's numpy type)
            btype = int(btype)
            if btype not in type_data:
                type_data[btype] = []
                type_counts[btype] = 0
            type_data[btype].extend(values)
            
            # Count pixels for per-pixel, bubbles for per-ridge
            if is_per_pixel:
                if isinstance(val, np.ndarray):
                    type_counts[btype] += len(val.flatten())
                else:
                    type_counts[btype] += 1
            else:
                # Per-ridge: each value is one bubble
                type_counts[btype] += 1
            
            all_values.extend(values)
    
    if len(type_data) == 0:
        raise ValueError(f"Property '{property_name}' not found in any file")
    
    xlim = _histogram_xlim(all_values, property_name)
    bin_edges = _histogram_bin_edges(xlim, bins)
    
    # Get axis labels
    xlabel = _metric_label(property_name)
    ylabel = 'Pixel count' if is_per_pixel else 'Bubble count'
    count_label = 'px' if is_per_pixel else 'n'
    
    # Determine subplot layout based on number of types with data
    n_types = len(type_data)
    if n_types == 1:
        apply_prb_style()
        fig, axes = plt.subplots(1, 1, figsize=_figsize("single", height=2.25))
        axes = [axes]
    else:
        apply_prb_style()
        fig, axes = plt.subplots(1, n_types, figsize=_figsize(width, height=2.25, ncols=n_types), sharey=True)
    
    # Plot histogram for each type that has data
    for idx, btype in enumerate(sorted(type_data.keys())):
        ax = axes[idx]
        values = type_data[btype]
        color = _type_color(btype)
        
        ax.hist(values, bins=bin_edges, color=color, alpha=0.9, edgecolor='white', linewidth=0.4)
        count_value = type_counts[btype]
        title = f'{_type_label(btype)} ({count_label}={count_value})'
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        if idx == 0:
            ax.set_ylabel(ylabel)
        ax.set_xlim(xlim)  # Shared x-axis
        _format_axis(ax)
    
    return _finish_figure(fig, save_path)

def plot_all_property_histograms(
    npz_paths,
    bins=20,
    properties=None,
    width="double",
    save_path=None,
    exclude_type1=False,
    area_median_window=None,
    balance_type_counts=False,
    balance_types=(2, 3),
    random_state=None,
):
    """Plot histograms for all available properties across all bubble types.
    
    Parameters
    ----------
    npz_paths : list
        Paths to NPZ files
    bins : int
        Number of histogram bins
    properties : list, optional
        List of properties to plot. If None, auto-detect common properties.
        Excludes non-numeric properties and arrays like contour_points.
    exclude_type1 : bool, optional
        If True, remove Type I ridges before plotting.
    area_median_window : tuple, optional
        If provided as (low_factor, high_factor), keep only ridges with
        projected area between low_factor * median(area) and
        high_factor * median(area), calculated separately for each bubble type.
    balance_type_counts : bool, optional
        If True, randomly downsample the listed balance_types so each has the
        same number of ridges as the least-populated type in that set.
    balance_types : tuple, optional
        Bubble types to balance when balance_type_counts is True.
    random_state : int, optional
        Seed for reproducible type balancing.
    """
    # Per-pixel properties (arrays) vs per-ridge properties (scalars)
    per_pixel_properties = PER_POINT_PROPERTIES
    metadata_properties = HISTOGRAM_METADATA_PROPERTIES

    npz_paths = list(npz_paths)

    def _path_bubble_type(path):
        btype = load_ridge_analysis(path).get("bubble_type")
        return int(btype) if btype is not None else None

    if exclude_type1:
        npz_paths = [p for p in npz_paths if _path_bubble_type(p) != 1]

    if area_median_window is not None:
        low_factor, high_factor = area_median_window
        path_areas_by_type = {}
        for p in npz_paths:
            d = load_ridge_analysis(p)
            if "area" not in d:
                continue
            area = np.asarray(d["area"], dtype=float).ravel()
            if area.size and np.isfinite(area[0]):
                btype = d.get("bubble_type")
                btype = int(btype) if btype is not None else None
                path_areas_by_type.setdefault(btype, []).append((p, float(area[0])))

        if not path_areas_by_type:
            raise ValueError("No finite projected areas found for area_median_window filtering")

        filtered_paths = []
        for btype, path_areas in path_areas_by_type.items():
            areas = np.array([area for _, area in path_areas], dtype=float)
            finite_areas = areas[np.isfinite(areas)]
            if finite_areas.size == 0:
                continue
            median_area = float(np.nanmedian(finite_areas))
            lo = float(low_factor) * median_area
            hi = float(high_factor) * median_area
            filtered_paths.extend([p for p, area in path_areas if lo <= area <= hi])
        npz_paths = filtered_paths

    if not npz_paths:
        raise ValueError("No NPZ paths remain after histogram filtering")

    if balance_type_counts:
        rng = np.random.default_rng(random_state)
        balance_types = tuple(int(t) for t in balance_types)
        paths_by_type = {btype: [] for btype in balance_types}
        other_paths = []

        for p in npz_paths:
            btype = _path_bubble_type(p)
            if btype in paths_by_type:
                paths_by_type[btype].append(p)
            else:
                other_paths.append(p)

        nonempty_counts = [len(paths) for paths in paths_by_type.values() if len(paths) > 0]
        if nonempty_counts:
            target_count = min(nonempty_counts)
            balanced_paths = list(other_paths)
            for btype in balance_types:
                paths = paths_by_type[btype]
                if len(paths) > target_count:
                    indices = rng.choice(len(paths), size=target_count, replace=False)
                    balanced_paths.extend([paths[i] for i in sorted(indices)])
                else:
                    balanced_paths.extend(paths)
            npz_paths = sorted(balanced_paths, key=lambda path: str(path))

        if not npz_paths:
            raise ValueError("No NPZ paths remain after type-count balancing")

    if properties is None:
        # Auto-detect common properties (exclude metadata and geometric arrays)
        exclude = DEFAULT_HISTOGRAM_EXCLUDE_PROPERTIES
        
        # Load first file to determine available properties
        d_sample = load_ridge_analysis(npz_paths[0])
        candidate_props = [k for k in d_sample.keys() if k not in exclude]
        
        # Filter to numeric/array properties
        properties = []
        for prop in sorted(candidate_props):
            val = d_sample[prop]
            arr = np.asarray(val)
            if isinstance(val, (int, float, np.integer, np.floating)) or np.issubdtype(arr.dtype, np.number):
                properties.append(prop)
        properties = _order_properties_for_histograms(properties)
    else:
        properties = [prop for prop in properties if prop not in metadata_properties]

    if not properties:
        raise ValueError("No plottable properties remain after histogram filtering")
    
    # Create large grid of subplots (properties x types)
    n_props = len(properties)
    
    # Determine bubble types present
    type_set = set()
    for p in npz_paths:
        d = load_ridge_analysis(p)
        btype = d.get('bubble_type')
        if btype is not None:
            type_set.add(int(btype))
    types = sorted(type_set)
    n_types = len(types)
    
    if n_types == 0:
        raise ValueError("No bubble types found in NPZ files")
    
    # Create grid: rows=properties, columns=types
    apply_prb_style()
    fig, axes = plt.subplots(
        n_props,
        n_types,
        figsize=_figsize(width, height=max(1.65 * n_props, 2.4), nrows=n_props, ncols=n_types),
        sharey='row',
    )
    if n_props == 1 and n_types == 1:
        axes = [[axes]]
    elif n_props == 1:
        axes = [axes]
    elif n_types == 1:
        axes = [[ax] for ax in axes]

    property_payloads = {}
    property_group_values = {}
    for prop_name in properties:
        is_per_pixel = prop_name in per_pixel_properties
        all_values = []
        type_data = {}
        type_counts = {}

        for p in npz_paths:
            d = load_ridge_analysis(p)
            if prop_name not in d:
                continue

            val = d[prop_name]
            values = _histogram_values(d, prop_name).tolist()

            btype = d.get('bubble_type')
            if btype is not None:
                btype = int(btype)
                if btype not in type_data:
                    type_data[btype] = []
                    type_counts[btype] = 0
                type_data[btype].extend(values)

                if is_per_pixel:
                    if isinstance(val, np.ndarray):
                        type_counts[btype] += len(val.flatten())
                    else:
                        type_counts[btype] += 1
                else:
                    type_counts[btype] += 1

                all_values.extend(values)

        property_payloads[prop_name] = {
            "is_per_pixel": is_per_pixel,
            "all_values": all_values,
            "type_data": type_data,
            "type_counts": type_counts,
        }
        group = _property_axis_group(prop_name)
        property_group_values.setdefault(group, []).extend(all_values)

    property_xlims = {}
    property_bins = {}
    for prop_name in properties:
        group = _property_axis_group(prop_name)
        xlim = _histogram_xlim(property_group_values.get(group, []), prop_name)
        property_xlims[prop_name] = xlim
        property_bins[prop_name] = _histogram_bin_edges(xlim, bins)
    
    # Plot each property for each type
    for row, prop_name in enumerate(properties):
        payload = property_payloads[prop_name]
        is_per_pixel = payload["is_per_pixel"]
        type_data = payload["type_data"]
        type_counts = payload["type_counts"]
        xlim = property_xlims[prop_name]
        bin_edges = property_bins[prop_name]
        
        # Get unit label and axis labels
        xlabel = _metric_label(prop_name)
        ylabel = 'Pixel count' if is_per_pixel else 'Bubble count'
        count_label = 'px' if is_per_pixel else 'n'
        
        # Plot for each type
        for col, btype in enumerate(types):
            ax = axes[row][col]
            
            if btype in type_data:
                values = type_data[btype]
                color = _type_color(btype)
                ax.hist(values, bins=bin_edges, color=color, alpha=0.9, edgecolor='white', linewidth=0.35)
                ax.set_xlim(xlim)
                
                count_value = type_counts[btype]
                count_str = f'{count_label}={count_value}'
                
                # Title includes property name for all columns
                title = f'{_property_title(prop_name)} | {_type_label(btype)} ({count_str})'
                ax.set_title(title)
                
                # All subplots get x-label with units
                ax.set_xlabel(xlabel)
                
                # Left column gets y-label
                if col == 0:
                    ax.set_ylabel(ylabel)
            else:
                ax.text(0.5, 0.5, f'No data', ha='center', va='center', transform=ax.transAxes)
                ax.set_xlim(xlim)
                if col == 0:
                    ax.set_ylabel(ylabel)
            
            _format_axis(ax)
    
    return _finish_figure(fig, save_path)


def plot_experimental_simulation_histograms(
    experimental_npz_paths,
    simulation_npz_paths,
    bins=20,
    properties=None,
    width="double",
    save_path=None,
    exclude_type1=False,
    area_median_window=None,
    balance_type_counts=False,
    balance_types=(2, 3),
    random_state=None,
    density=False,
    layout="by_type",
    property_grid_cols=2,
    print_counts=True,
    experimental_label="Experiment",
    simulation_label="Simulation",
    include_ridge_comparison=True,
    ridge_metric="helicity",
    ridge_scatter=False,
    ridge_scatter_alpha=0.12,
    ridge_average=True,
    average_linewidth=2.2,
    experimental_average_linestyle="-",
    simulation_average_linestyle="--",
    experimental_average_colors=None,
    simulation_average_colors=None,
    average_error="sem",
    average_error_every=3,
    average_error_capsize=1.5,
    average_error_linewidth=0.75,
    average_error_alpha=0.65,
    reference_alpha=0.6,
    reference_linewidth=1.0,
    ridge_height=3.4,
    ridge_rows=2,
    hist_hspace=0.85,
    hist_wspace=0.30,
    property_grid_hspace=0.46,
    property_grid_wspace=0.22,
    helicity_inset=True,
    helicity_inset_simulation_path=None,
    helicity_inset_ovf_dir="auto",
    helicity_inset_induction_by_frame=None,
    helicity_inset_magnetization_scale=1.0,
    helicity_inset_coordinate_mode="analysis",
    helicity_inset_zoom_margin=18,
    helicity_inset_induction_kwargs=None,
    helicity_inset_bounds=(0.035, 0.075, 0.25, 0.36),
    helicity_inset_point_angle=None,
    panel_labels=True,
    panel_label_start=0,
    panel_label_kwargs=None,
    histogram_count_note=False,
    histogram_count_note_text=None,
    ridge_kwargs=None,
):
    """Overlay experimental and simulated ridge-property histograms.

    Rows are properties and columns are bubble types. Within each panel,
    experimental and simulated distributions use the same bin edges.

    Parameters
    ----------
    experimental_npz_paths, simulation_npz_paths : list
        Ridge-analysis NPZ paths for experimental and simulated datasets.
    bins : int or array-like
        Number of bins, or explicit bin edges.
    properties : list, optional
        Properties to plot. If None, use plottable properties common to both
        datasets after the default histogram exclusions.
    exclude_type1 : bool, optional
        If True, remove Type I ridges before plotting.
    area_median_window : tuple, optional
        If provided as (low_factor, high_factor), keep ridges with projected
        area within that type-specific median window. Applied separately to
        the experimental and simulated path sets.
    balance_type_counts : bool, optional
        If True, randomly downsample the listed balance_types within each
        dataset to the least-populated type count in that dataset.
    density : bool, optional
        If True, normalize each plotted histogram to per-bin fraction. This is
        intentionally not Matplotlib's probability-density normalization, so
        wide-unit quantities like area do not get tiny y-axis values.
    layout : {"by_type", "by_dataset", "property_grid"}, optional
        ``"by_type"`` makes columns by bubble type and overlays experiment with
        simulation. ``"by_dataset"`` makes columns by dataset and overlays
        bubble types within experiment and simulation separately.
        ``"property_grid"`` makes a compact grid of properties; each panel
        overlays all plotted bubble types, with experiment filled and
        simulation drawn as outlines.
    property_grid_cols : int, optional
        Number of columns for ``layout="property_grid"``. The default gives a
        2 x 2 histogram grid when four properties are plotted.
    print_counts : bool, optional
        If True, print bubble counts and histogram value/pixel counts after
        filtering and balancing. Useful for writing the figure caption without
        crowding the panel titles.
    include_ridge_comparison : bool, optional
        If True, add a bottom row spanning all columns with
        ``compare_experimental_simulation_ridges``. Width and helicity
        histogram properties are excluded so the bottom row carries the
        helicity information.
    ridge_scatter, ridge_average : bool, optional
        Select raw scatter points, averaged lines, or both in the bottom ridge
        comparison. Set ``ridge_scatter=True, ridge_average=False`` for scatter
        only.
    ridge_scatter_alpha : float, optional
        Opacity of the raw scatter points in the bottom ridge comparison.
    average_linewidth : float, optional
        Line width for averaged ridge curves.
    experimental_average_linestyle, simulation_average_linestyle : str, optional
        Line styles used for the experimental and simulation averages.
    experimental_average_colors, simulation_average_colors : mapping, optional
        Bubble-type-to-color mappings for the experimental and simulation
        average curves and their error bars.
    average_error : {None, "sem", "std", "ci95"}, optional
        Uncertainty shown on the averaged ridge curves. Pass None to hide it.
    average_error_every : int, optional
        Draw every nth error bar.
    average_error_capsize : float, optional
        Error-bar cap size in points.
    average_error_linewidth, average_error_alpha : float, optional
        Error-bar stroke width and opacity.
    reference_alpha : float, optional
        Opacity of the ideal helicity reference curves.
    reference_linewidth : float, optional
        Stroke width of the ideal helicity reference curves.
    ridge_rows : int, optional
        Number of GridSpec rows spanned by the bottom ridge comparison panel.
    hist_hspace, hist_wspace : float, optional
        GridSpec spacing between histogram panels.
    property_grid_hspace, property_grid_wspace : float, optional
        Tighter GridSpec spacing used by ``layout="property_grid"``.
    helicity_inset : bool, optional
        If True, add a compact wall-helicity definition schematic to the
        lower-left corner of the combined helicity panel.
    helicity_inset_simulation_path : path-like, optional
        Exact simulation ridge-analysis NPZ used for the helicity inset. When
        provided, the inset renders the matching CIELAB magnetic-induction
        image and annotates one local ridge point.
    helicity_inset_ovf_dir, helicity_inset_induction_by_frame : optional
        Full-induction sources for ``helicity_inset_simulation_path``. The
        default ``helicity_inset_ovf_dir="auto"`` tries to infer the OVF
        directory from saved simulation metadata.
    helicity_inset_magnetization_scale : float, optional
        Magnetization scale passed to the OVF induction calculation.
    helicity_inset_coordinate_mode : {"analysis", "physical"}, optional
        Coordinate convention for the inset simulation induction image.
    helicity_inset_zoom_margin : float, optional
        Pixel margin around the inset simulation ridge.
    helicity_inset_induction_kwargs : dict, optional
        Extra keyword arguments passed to the simulation OVF induction helper.
    helicity_inset_bounds : tuple, optional
        Inset bounds in ridge-axis coordinates as (x0, y0, width, height).
        Increase the width/height entries to make the inset larger.
    helicity_inset_point_angle : float or sequence of float, optional
        Ridge contour angle(s), in radians, used to choose the annotated
        helicity point. If None, the function considers ``+pi/2`` and
        ``-pi/2`` using the saved, profile-aligned ridge ``angle`` array, then
        chooses the one with more room for the normal-vector label.
    panel_labels : bool, optional
        If True, add subplot labels across every histogram panel and the
        bottom ridge-comparison panel.
    panel_label_start : int, optional
        Zero-based starting index for subplot labels; 0 gives ``(a)``.
    panel_label_kwargs : dict, optional
        Extra keyword arguments passed to ``_add_subplot_label``.
    histogram_count_note : bool, optional
        For ``layout="property_grid"``, add one compact bubble-count note
        below the histogram grid instead of repeating counts in panel titles.
    histogram_count_note_text : str, optional
        Custom count-note text. If None, bubble counts are generated from the
        filtered experimental and simulation path sets.
    ridge_kwargs : dict, optional
        Extra keyword arguments passed to ``compare_experimental_simulation_ridges``.
    """
    ridge_kwargs = {} if ridge_kwargs is None else dict(ridge_kwargs)
    panel_label_kwargs = {} if panel_label_kwargs is None else dict(panel_label_kwargs)
    helicity_inset_induction_kwargs = (
        {} if helicity_inset_induction_kwargs is None else dict(helicity_inset_induction_kwargs)
    )
    experimental_npz_paths = list(experimental_npz_paths)
    simulation_npz_paths = list(simulation_npz_paths)

    def _path_bubble_type(path):
        btype = load_ridge_analysis(path).get("bubble_type")
        return int(btype) if btype is not None else None

    def _filter_paths(paths, dataset_key, seed_offset=0):
        paths = list(paths)

        if exclude_type1:
            paths = [p for p in paths if _path_bubble_type(p) != 1]

        if area_median_window is not None:
            low_factor, high_factor = area_median_window
            path_areas_by_type = {}
            for p in paths:
                d = load_ridge_analysis(p)
                if "area" not in d:
                    continue
                area = np.asarray(d["area"], dtype=float).ravel()
                if area.size and np.isfinite(area[0]):
                    btype = d.get("bubble_type")
                    btype = int(btype) if btype is not None else None
                    path_areas_by_type.setdefault(btype, []).append((p, float(area[0])))

            filtered_paths = []
            for _, path_areas in path_areas_by_type.items():
                areas = np.array([area for _, area in path_areas], dtype=float)
                finite_areas = areas[np.isfinite(areas)]
                if finite_areas.size == 0:
                    continue
                median_area = float(np.nanmedian(finite_areas))
                lo = float(low_factor) * median_area
                hi = float(high_factor) * median_area
                filtered_paths.extend([p for p, area in path_areas if lo <= area <= hi])
            paths = filtered_paths

        if balance_type_counts and paths:
            seed = None if random_state is None else int(random_state) + seed_offset
            rng = np.random.default_rng(seed)
            balance_type_tuple = tuple(int(t) for t in balance_types)
            paths_by_type = {btype: [] for btype in balance_type_tuple}
            other_paths = []
            for p in paths:
                btype = _path_bubble_type(p)
                if btype in paths_by_type:
                    paths_by_type[btype].append(p)
                else:
                    other_paths.append(p)

            nonempty_counts = [len(group_paths) for group_paths in paths_by_type.values() if group_paths]
            if nonempty_counts:
                target_count = min(nonempty_counts)
                balanced_paths = list(other_paths)
                for btype in balance_type_tuple:
                    group_paths = paths_by_type[btype]
                    if len(group_paths) > target_count:
                        indices = rng.choice(len(group_paths), size=target_count, replace=False)
                        balanced_paths.extend([group_paths[i] for i in sorted(indices)])
                    else:
                        balanced_paths.extend(group_paths)
                paths = sorted(balanced_paths, key=lambda path: str(path))

        return paths

    experimental_npz_paths = _filter_paths(
        experimental_npz_paths,
        "experiment",
        seed_offset=0,
    )
    simulation_npz_paths = _filter_paths(
        simulation_npz_paths,
        "simulation",
        seed_offset=10000,
    )

    if not experimental_npz_paths:
        raise ValueError("No experimental NPZ paths remain after histogram filtering")
    if not simulation_npz_paths:
        raise ValueError("No simulation NPZ paths remain after histogram filtering")

    def _numeric_properties(paths):
        prop_sets = []
        for p in paths:
            d = load_ridge_analysis(p)
            props = set()
            for key, val in d.items():
                if (
                    key in DEFAULT_HISTOGRAM_EXCLUDE_PROPERTIES
                    or key in COMPARISON_HISTOGRAM_EXCLUDE_PROPERTIES
                ):
                    continue
                arr = np.asarray(val)
                if isinstance(val, (int, float, np.integer, np.floating)) or np.issubdtype(arr.dtype, np.number):
                    props.add(key)
            if props:
                prop_sets.append(props)
        if not prop_sets:
            return set()
        return set.intersection(*prop_sets)

    if properties is None:
        experimental_props = _numeric_properties(experimental_npz_paths)
        simulation_props = _numeric_properties(simulation_npz_paths)
        properties = _order_properties_for_histograms(experimental_props & simulation_props)
    else:
        properties = [
            prop for prop in properties
            if prop not in HISTOGRAM_METADATA_PROPERTIES
            and prop not in COMPARISON_HISTOGRAM_EXCLUDE_PROPERTIES
            and prop not in {"positive_chirality_length", "negative_chirality_length", "projected_dw_area"}
        ]

    if not properties and not include_ridge_comparison:
        raise ValueError("No common plottable properties found for experimental and simulation histograms")

    type_set = set()
    for paths in (experimental_npz_paths, simulation_npz_paths):
        for p in paths:
            btype = _path_bubble_type(p)
            if btype is not None:
                type_set.add(btype)
    types = sorted(type_set)
    if not types:
        raise ValueError("No bubble types found in experimental or simulation NPZ files")

    datasets = (
        (experimental_label, experimental_npz_paths),
        (simulation_label, simulation_npz_paths),
    )

    def _bubble_count_note():
        if histogram_count_note_text is not None:
            return str(histogram_count_note_text)
        parts = []
        for dataset_label, paths in datasets:
            counts = {}
            for p in paths:
                btype = _path_bubble_type(p)
                if btype is None:
                    continue
                counts[btype] = counts.get(btype, 0) + 1
            count_bits = [
                f"{_type_label(btype)} n={counts[btype]}"
                for btype in types
                if counts.get(btype, 0) > 0
            ]
            if count_bits:
                parts.append(f"{dataset_label}: " + ", ".join(count_bits))
        return "; ".join(parts)

    layout_aliases = {
        "overlay": "by_type",
        "by_type": "by_type",
        "type": "by_type",
        "dataset": "by_dataset",
        "by_dataset": "by_dataset",
        "source": "by_dataset",
        "property": "property_grid",
        "properties": "property_grid",
        "by_property": "property_grid",
        "property_grid": "property_grid",
        "compact": "property_grid",
        "merged": "property_grid",
        "2x2": "property_grid",
    }
    layout = layout_aliases.get(layout, layout)
    if layout not in {"by_type", "by_dataset", "property_grid"}:
        raise ValueError("layout must be 'by_type', 'by_dataset', or 'property_grid'")

    payloads = {}
    property_group_values = {}
    for prop_name in properties:
        is_per_point = prop_name in PER_POINT_PROPERTIES
        payload = {"is_per_point": is_per_point, "data": {}, "counts": {}}
        for dataset_label, paths in datasets:
            payload["data"][dataset_label] = {}
            payload["counts"][dataset_label] = {}
            for p in paths:
                d = load_ridge_analysis(p)
                if prop_name not in d:
                    continue
                btype = d.get("bubble_type")
                if btype is None:
                    continue
                btype = int(btype)
                values = _histogram_values(d, prop_name)
                if values.size == 0:
                    continue
                payload["data"][dataset_label].setdefault(btype, []).extend(values.tolist())
                count_increment = int(values.size) if is_per_point else 1
                payload["counts"][dataset_label][btype] = (
                    payload["counts"][dataset_label].get(btype, 0) + count_increment
                )
                group = _property_axis_group(prop_name)
                property_group_values.setdefault(group, []).extend(values.tolist())
        payloads[prop_name] = payload

    property_xlims = {}
    property_bins = {}
    for prop_name in properties:
        group = _property_axis_group(prop_name)
        xlim = _histogram_xlim(property_group_values.get(group, []), prop_name)
        property_xlims[prop_name] = xlim
        property_bins[prop_name] = _histogram_bin_edges(xlim, bins)

    def _hist_weights(values):
        if not density:
            return None
        n = len(values)
        if n == 0:
            return None
        return np.ones(n, dtype=float) / float(n)

    def _hist_ylabel(is_per_point):
        if density:
            return "Pixel fraction" if is_per_point else "Bubble fraction"
        return "Pixel count" if is_per_point else "Bubble count"

    def _format_count_map(counts, *, empty="none"):
        bits = [
            f"{_type_label(btype)}={int(counts.get(btype, 0))}"
            for btype in types
            if int(counts.get(btype, 0)) > 0
        ]
        return ", ".join(bits) if bits else empty

    if print_counts:
        print("Histogram counts after filtering:")
        print("  Bubble counts:")
        for dataset_label, paths in datasets:
            bubble_counts = {}
            for p in paths:
                btype = _path_bubble_type(p)
                if btype is not None:
                    bubble_counts[btype] = bubble_counts.get(btype, 0) + 1
            print(f"    {dataset_label}: {_format_count_map(bubble_counts)}")

        if properties:
            print("  Histogram value counts:")
            for prop_name in properties:
                payload = payloads[prop_name]
                unit = "pixel/point values" if payload["is_per_point"] else "bubble values"
                print(f"    {_property_title(prop_name)} ({unit}):")
                for dataset_label, _ in datasets:
                    print(
                        f"      {dataset_label}: "
                        f"{_format_count_map(payload['counts'].get(dataset_label, {}))}"
                    )

    n_props = len(properties)
    n_types = len(types)
    if layout == "property_grid":
        n_cols = max(int(property_grid_cols), 1)
        n_hist_rows = int(np.ceil(n_props / n_cols)) if n_props else 0
        grid_hspace = float(property_grid_hspace)
        grid_wspace = float(property_grid_wspace)
    else:
        n_cols = n_types if layout == "by_type" else len(datasets)
        n_hist_rows = n_props
        grid_hspace = float(hist_hspace)
        grid_wspace = float(hist_wspace)
    apply_prb_style()
    if include_ridge_comparison:
        ridge_rows = max(int(ridge_rows), 1)
        fig_width, _ = _figsize(width)
        hist_height = max(1.75 * max(n_hist_rows, 1), 1.75)
        fig = plt.figure(
            figsize=(fig_width, max(hist_height + float(ridge_height), 2.8)),
            dpi=DEFAULT_FIGURE_DPI,
            constrained_layout=False,
        )
        ridge_ratio = max(float(ridge_height) / max(ridge_rows, 1) / 1.25, 1.0)
        height_ratios = [1.0] * n_hist_rows + [ridge_ratio] * ridge_rows
        gs = fig.add_gridspec(
            n_hist_rows + ridge_rows,
            n_cols,
            height_ratios=height_ratios,
            hspace=grid_hspace,
            wspace=grid_wspace,
        )
        axes = [
            [fig.add_subplot(gs[row, col]) for col in range(n_cols)]
            for row in range(n_hist_rows)
        ]
        ridge_ax = fig.add_subplot(gs[n_hist_rows:n_hist_rows + ridge_rows, :])
    else:
        fig, axes_raw = plt.subplots(
            n_hist_rows,
            n_cols,
            figsize=_figsize(width, height=max(1.9 * max(n_hist_rows, 1), 2.6), nrows=max(n_hist_rows, 1), ncols=n_cols),
            sharey=False if layout == "property_grid" else "row",
        )
        ridge_ax = None
        if n_hist_rows == 1 and n_cols == 1:
            axes = [[axes_raw]]
        elif n_hist_rows == 1:
            axes = [list(np.atleast_1d(axes_raw))]
        elif n_cols == 1:
            axes = [[ax] for ax in np.atleast_1d(axes_raw)]
        else:
            axes = axes_raw

    if layout == "by_type":
        for row, prop_name in enumerate(properties):
            payload = payloads[prop_name]
            is_per_point = payload["is_per_point"]
            xlim = property_xlims[prop_name]
            bin_edges = property_bins[prop_name]
            ylabel = _hist_ylabel(is_per_point)
            count_label = "px" if is_per_point else "n"

            for col, btype in enumerate(types):
                ax = axes[row][col]
                type_color = _type_color(btype)
                exp_values = payload["data"].get(experimental_label, {}).get(btype, [])
                sim_values = payload["data"].get(simulation_label, {}).get(btype, [])

                if exp_values:
                    ax.hist(
                        exp_values,
                        bins=bin_edges,
                        density=False,
                        weights=_hist_weights(exp_values),
                        color=type_color,
                        alpha=0.48,
                        edgecolor="white",
                        linewidth=0.35,
                        label=experimental_label,
                    )
                if sim_values:
                    ax.hist(
                        sim_values,
                        bins=bin_edges,
                        density=False,
                        weights=_hist_weights(sim_values),
                        histtype="step",
                        color="#222222",
                        linewidth=1.0,
                        label=simulation_label,
                    )

                if not exp_values and not sim_values:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)

                exp_count = payload["counts"].get(experimental_label, {}).get(btype, 0)
                sim_count = payload["counts"].get(simulation_label, {}).get(btype, 0)
                ax.set_title(
                    f"{_property_title(prop_name)} | {_type_label(btype)}\n"
                    f"{experimental_label} {count_label}={exp_count}, {simulation_label} {count_label}={sim_count}"
                )
                ax.set_xlabel(_metric_label(prop_name))
                if col == 0:
                    ax.set_ylabel(ylabel)
                ax.set_xlim(xlim)
                _format_axis(ax)
    elif layout == "property_grid":
        flat_axes = [ax for row_axes in axes for ax in row_axes]
        for idx, prop_name in enumerate(properties):
            ax = flat_axes[idx]
            payload = payloads[prop_name]
            is_per_point = payload["is_per_point"]
            xlim = property_xlims[prop_name]
            bin_edges = property_bins[prop_name]
            ylabel = _hist_ylabel(is_per_point)
            plotted = False

            for btype in types:
                type_color = _type_color(btype)
                exp_values = payload["data"].get(experimental_label, {}).get(btype, [])
                sim_values = payload["data"].get(simulation_label, {}).get(btype, [])

                if exp_values:
                    plotted = True
                    ax.hist(
                        exp_values,
                        bins=bin_edges,
                        density=False,
                        weights=_hist_weights(exp_values),
                        color=type_color,
                        alpha=0.40,
                        edgecolor="white",
                        linewidth=0.35,
                        label=f"{experimental_label} {_type_label(btype)}",
                    )
                if sim_values:
                    plotted = True
                    ax.hist(
                        sim_values,
                        bins=bin_edges,
                        density=False,
                        weights=_hist_weights(sim_values),
                        histtype="step",
                        color=type_color,
                        linewidth=1.25,
                        label=f"{simulation_label} {_type_label(btype)}",
                    )

            if not plotted:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)

            ax.set_xlabel(_metric_label(prop_name))
            if idx % n_cols == 0:
                ax.set_ylabel(ylabel)
            ax.set_xlim(xlim)
            _format_axis(ax)

        for ax in flat_axes[n_props:]:
            ax.set_visible(False)

        if histogram_count_note:
            count_note = _bubble_count_note()
            if count_note:
                fig.text(
                    0.5,
                    0.022 if include_ridge_comparison else 0.015,
                    count_note,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#444444",
                )
    else:
        for row, prop_name in enumerate(properties):
            payload = payloads[prop_name]
            is_per_point = payload["is_per_point"]
            xlim = property_xlims[prop_name]
            bin_edges = property_bins[prop_name]
            ylabel = _hist_ylabel(is_per_point)
            count_label = "px" if is_per_point else "n"

            for col, (dataset_label, _) in enumerate(datasets):
                ax = axes[row][col]
                count_bits = []
                plotted = False

                for btype in types:
                    values = payload["data"].get(dataset_label, {}).get(btype, [])
                    count_value = payload["counts"].get(dataset_label, {}).get(btype, 0)
                    count_bits.append(f"{_type_label(btype)} {count_label}={count_value}")
                    if not values:
                        continue
                    plotted = True
                    ax.hist(
                        values,
                        bins=bin_edges,
                        density=False,
                        weights=_hist_weights(values),
                        color=_type_color(btype),
                        alpha=0.42,
                        edgecolor="white",
                        linewidth=0.35,
                        label=_type_label(btype),
                    )

                if not plotted:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)

                ax.set_title(
                    f"{_property_title(prop_name)} | {dataset_label}\n"
                    + ", ".join(count_bits)
                )
                ax.set_xlabel(_metric_label(prop_name))
                if col == 0:
                    ax.set_ylabel(ylabel)
                ax.set_xlim(xlim)
                _format_axis(ax)

    if ridge_ax is not None:
        ridge_options = {
            "bubble_type": balance_types,
            "experimental_label": experimental_label,
            "simulation_label": simulation_label,
            "filter_outliers": False,
            "flag_outliers": False,
            "point_alpha": ridge_scatter_alpha,
            "scatter": ridge_scatter,
            "average": ridge_average,
            "average_bins": 60,
            "average_error": average_error,
            "average_error_every": average_error_every,
            "average_error_capsize": average_error_capsize,
            "average_error_linewidth": average_error_linewidth,
            "average_error_alpha": average_error_alpha,
            "reference_alpha": reference_alpha,
            "reference_linewidth": reference_linewidth,
            "average_filter_quadrant": True,
            "average_alpha": 1.0,
            "average_linewidth": average_linewidth,
            "experimental_average_linestyle": experimental_average_linestyle,
            "simulation_average_linestyle": simulation_average_linestyle,
            "experimental_average_colors": experimental_average_colors,
            "simulation_average_colors": simulation_average_colors,
        }
        ridge_options.update(ridge_kwargs)
        compare_experimental_simulation_ridges(
            experimental_npz_paths,
            simulation_npz_paths,
            metric=ridge_metric,
            ax=ridge_ax,
            finish=False,
            **ridge_options,
        )
        if helicity_inset and ridge_metric in {"helicity", "helicity_original"}:
            _add_helicity_definition_inset(
                ridge_ax,
                simulation_npz_paths=simulation_npz_paths,
                simulation_npz_path=helicity_inset_simulation_path,
                ovf_dir=helicity_inset_ovf_dir,
                induction_by_frame=helicity_inset_induction_by_frame,
                magnetization_scale=helicity_inset_magnetization_scale,
                coordinate_mode=helicity_inset_coordinate_mode,
                zoom_margin=helicity_inset_zoom_margin,
                induction_kwargs=helicity_inset_induction_kwargs,
                bounds=helicity_inset_bounds,
                point_angle=helicity_inset_point_angle,
            )

    handles = []
    labels = []
    hist_axes = [ax for row_axes in axes for ax in row_axes if ax.get_visible()]
    for ax in hist_axes:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        for handle, label in zip(ax_handles, ax_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if handles and hist_axes:
        hist_axes[-1].legend(
            handles,
            labels,
            loc="upper right",
            frameon=False,
            handlelength=1.4,
        )
    if panel_labels:
        label_axes = hist_axes + ([ridge_ax] if ridge_ax is not None else [])
        default_label_kwargs = {
            "x": 0.025,
            "y": 0.95,
            "color": "black",
            "facecolor": "white",
            "alpha": 0.72,
            "fontsize": 8,
        }
        default_label_kwargs.update(panel_label_kwargs)
        for label_idx, label_ax in enumerate(label_axes, start=int(panel_label_start)):
            _add_subplot_label(label_ax, label_idx, **default_label_kwargs)
    if include_ridge_comparison:
        fig.set_dpi(DEFAULT_FIGURE_DPI)
        fig.subplots_adjust(left=0.075, right=0.995, bottom=0.07, top=0.965)
        if save_path is not None:
            fig.savefig(save_path, dpi=DEFAULT_FIGURE_DPI)
        return fig
    if layout == "property_grid":
        fig.set_dpi(DEFAULT_FIGURE_DPI)
        fig.subplots_adjust(
            left=0.085,
            right=0.995,
            bottom=0.12,
            top=0.98,
            hspace=property_grid_hspace,
            wspace=property_grid_wspace,
        )
        if save_path is not None:
            fig.savefig(save_path, dpi=DEFAULT_FIGURE_DPI)
        return fig
    return _finish_figure(fig, save_path)


def plot_simulation_experimental_histograms(*args, **kwargs):
    """Alias for plot_experimental_simulation_histograms."""
    return plot_experimental_simulation_histograms(*args, **kwargs)


def plot_experimental_simulation_histograms_with_ridges(*args, **kwargs):
    """Comparison histograms with a bottom ridge metric panel."""
    kwargs.setdefault("include_ridge_comparison", True)
    return plot_experimental_simulation_histograms(*args, **kwargs)


def batch_analyze_masks_to_npz(mag_folder, json_folder, mask_folder, output_folder=None):
    """Batch analyze ridge masks and generate NPZ analysis files.
    
    Loads masks, magnetic data, and JSON metadata from separate folders and generates
    ridge analysis NPZ files using the full-image mask coordinates.
    
    Parameters
    ----------
    mag_folder : str or Path
        Folder containing magnetic data files (.npy magnitude files)
    json_folder : str or Path
        Folder containing JSON metadata files
    mask_folder : str or Path
        Folder containing ridge mask .npy files (format: {basename}_obj{idx}_ridge_mask.npy)
    output_folder : str or Path, optional
        Output folder for NPZ files (default: same as mask_folder)
    """
    from ridge_editor import adjust_helicity_and_angle, get_boundary_contour, compute_width_along_normal
    
    mask_folder = Path(mask_folder)
    mag_folder = Path(mag_folder)
    json_folder = Path(json_folder)
    output_folder = Path(output_folder) if output_folder else mask_folder
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Find all mask files
    mask_files = sorted(mask_folder.glob('*_ridge_mask.npy'))
    
    for mask_path in mask_files:
        # Extract base filename and obj_idx from mask filename
        # Format: {basename}_obj{idx}_ridge_mask.npy
        stem = mask_path.stem  # Remove .npy
        if not stem.endswith('_ridge_mask'):
            continue
        
        stem = stem[:-11]  # Remove '_ridge_mask'
        parts = stem.rsplit('_obj', 1)
        if len(parts) != 2:
            print(f"Could not parse {mask_path.name}, skipping")
            continue
        
        basename = parts[0]
        try:
            obj_idx = int(parts[1])
        except ValueError:
            print(f"Could not parse obj_idx from {mask_path.name}, skipping")
            continue
        
        # Load magnetic data
        mag_path = mag_folder / f'{basename} mag.npy'
        if not mag_path.exists():
            print(f"Magnetic file not found: {mag_path}, skipping")
            continue
        
        B = np.load(mag_path)  # (n, n, 2)
        Bx, By = B[..., 0], B[..., 1]
        Bmag = np.sqrt(Bx**2 + By**2)
        
        # Load JSON metadata
        json_path = json_folder / f'{basename}.json'
        if not json_path.exists():
            print(f"JSON file not found: {json_path}, skipping")
            continue
        
        with open(json_path, 'r') as f:
            json_data = json.load(f)
        
        # Load mask
        mask = np.load(mask_path)
        if mask.dtype != bool:
            mask = mask.astype(bool)
        
        # Get object metadata
        bubble_type = None
        obj_id = None
        pixel_size = (1.0, 1.0)  # Default pixel size
        
        if isinstance(json_data, dict) and 'objects' in json_data:
            obj_list = json_data['objects']
            if obj_idx < len(obj_list):
                if 'type' in obj_list[obj_idx]:
                    bubble_type = int(obj_list[obj_idx]['type'])
                if 'id' in obj_list[obj_idx]:
                    obj_id = str(obj_list[obj_idx]['id'])
        
        # Extract pixel size from JSON if available
        if isinstance(json_data, dict) and 'metadata' in json_data:
            metadata = json_data['metadata']
            if isinstance(metadata, dict) and 'pixelsize' in metadata:
                ps = metadata['pixelsize']
                if isinstance(ps, (list, tuple, np.ndarray)) and len(ps) >= 2:
                    pixel_size = (float(ps[1]), float(ps[0]))
                elif isinstance(ps, (int, float)):
                    pixel_size = (float(ps), float(ps))
        
        px, py = pixel_size
        pixel_area = float(px * py)
        
        print(f"Analyzing {mask_path.name}...", end=' ')
        
        try:
            # Analyze the mask (full image, no selection region)
            analysis = _analyze_contour_from_mask(
                mask, Bx, By, Bmag, pixel_size, json_data, obj_idx
            )
            
            if analysis is not None:
                # Save NPZ
                output_path = output_folder / f'{basename}_obj{obj_idx}_ridge_analysis.npz'
                analysis['bubble_type'] = bubble_type
                analysis['obj_id'] = obj_id
                np.savez(output_path, **analysis)
                print(f"✓ Saved to {output_path.name}")
            else:
                print("No valid contour found")
        except Exception as e:
            print(f"Error: {e}")

def _analyze_contour_from_points(contour_points, Bx, By, Bmag, pixel_size,
                                 source_mask=None, closed=None):
    """Analyze an ordered ridge path, which may be open or closed.

    ``contour_points`` are expected as ``(x, y)`` coordinates. This is intended
    for simulated Bmag ridge centerlines constrained by projected DW masks,
    where the detected ridge may be an open arc rather than a filled domain.
    """
    from scipy import ndimage as ndi
    from ridge_editor import compute_width_along_normal

    contour_arr = np.asarray(contour_points, dtype=float)
    if contour_arr.ndim != 2 or contour_arr.shape[0] < 2 or contour_arr.shape[1] < 2:
        return None
    contour_arr = contour_arr[:, :2]

    px, py = pixel_size
    closed_path = _is_closed_point_path(contour_arr) if closed is None else bool(closed)

    if source_mask is not None:
        source_mask = np.asarray(source_mask, dtype=bool)
        labels = ndi.label(source_mask)[0]
        mask_area = float(np.sum(source_mask) * (px * py))
        center_y, center_x = ndi.center_of_mass(source_mask)
        if not np.isfinite(center_x) or not np.isfinite(center_y):
            center_x = float(np.nanmean(contour_arr[:, 0]))
            center_y = float(np.nanmean(contour_arr[:, 1]))
        object_mask = source_mask
    else:
        labels = None
        mask_area = 0.0
        center_x = float(np.nanmean(contour_arr[:, 0]))
        center_y = float(np.nanmean(contour_arr[:, 1]))
        object_mask = np.zeros_like(Bmag, dtype=bool)

    center_of_mass = (center_x, center_y)
    contour_area = _path_enclosed_area(contour_arr, pixel_size) if closed_path else mask_area
    n_points = contour_arr.shape[0]

    contour_out = []
    bmag_vals = []
    bx_vals = []
    by_vals = []
    normal_x = []
    normal_y = []
    helicity_vals = []
    widths = []

    for i, (x, y) in enumerate(contour_arr):
        if closed_path:
            x_prev, y_prev = contour_arr[i - 1]
            x_next, y_next = contour_arr[(i + 1) % n_points]
        else:
            if i == 0:
                x_prev, y_prev = contour_arr[i]
                x_next, y_next = contour_arr[i + 1]
            elif i == n_points - 1:
                x_prev, y_prev = contour_arr[i - 1]
                x_next, y_next = contour_arr[i]
            else:
                x_prev, y_prev = contour_arr[i - 1]
                x_next, y_next = contour_arr[i + 1]

        dx = (x_next - x_prev) * px
        dy = (y_next - y_prev) * py
        tangent = np.array([dx, dy], dtype=float)
        nt = np.linalg.norm(tangent)
        if nt < 1e-12:
            continue
        tangent /= nt

        normal = np.array([-tangent[1], tangent[0]])
        radial = np.array([(x - center_x) * px, (y - center_y) * py])
        nr = np.linalg.norm(radial)
        if nr > 1e-12 and np.dot(normal, radial / nr) < 0:
            normal = -normal

        Bx_val = ndi.map_coordinates(Bx, [[y], [x]], order=1, mode='nearest')[0]
        By_val = ndi.map_coordinates(By, [[y], [x]], order=1, mode='nearest')[0]
        Bmag_val = ndi.map_coordinates(Bmag, [[y], [x]], order=1, mode='nearest')[0]

        if np.hypot(Bx_val, By_val) > 0:
            ang_B = np.arctan2(By_val, Bx_val)
            ang_n = np.arctan2(normal[1], normal[0])
            helicity = np.arctan2(np.sin(ang_B - ang_n), np.cos(ang_B - ang_n))
        else:
            helicity = np.nan

        dx_pix = x_next - x_prev
        dy_pix = y_next - y_prev
        tangent_pix = np.array([dx_pix, dy_pix], dtype=float)
        tangent_pix_norm = np.linalg.norm(tangent_pix)
        if tangent_pix_norm > 1e-12:
            tangent_pix /= tangent_pix_norm
            normal_pix = np.array([-tangent_pix[1], tangent_pix[0]])
            if np.dot(normal_pix, np.array([x - center_x, y - center_y])) < 0:
                normal_pix = -normal_pix
            width = compute_width_along_normal(x, y, normal_pix, Bmag, object_mask, pixel_size)
        else:
            width = 0.0

        contour_out.append((x, y))
        bmag_vals.append(float(Bmag_val))
        bx_vals.append(float(Bx_val))
        by_vals.append(float(By_val))
        normal_x.append(float(normal[0]))
        normal_y.append(float(normal[1]))
        helicity_vals.append(float(helicity))
        widths.append(float(width))

    if len(contour_out) < 2:
        return None

    contour_out = np.asarray(contour_out, dtype=float)
    helicity_arr = np.asarray(helicity_vals, dtype=float)
    width_arr = np.asarray(widths, dtype=float)
    bmag_arr = np.asarray(bmag_vals, dtype=float)
    bx_arr = np.asarray(bx_vals, dtype=float)
    by_arr = np.asarray(by_vals, dtype=float)

    dx = contour_out[:, 0] - center_x
    dy = contour_out[:, 1] - center_y
    radius = np.linalg.norm(np.column_stack((dx, dy)), axis=1)
    angle = np.arctan2(dy, dx)

    angle_original = np.array(angle, dtype=float)
    helicity_original = np.array(helicity_arr, dtype=float)
    helicity_arr, angle, helicity_breaks = clean_helicity_angle(
        helicity_arr, angle, return_breaks=True
    )
    helicity_segment = np.zeros(len(angle), dtype=int)
    for segment_id, seg in enumerate(_segments_from_breaks(len(angle), helicity_breaks)):
        helicity_segment[seg] = segment_id

    positive_chirality_length, negative_chirality_length = _chirality_lengths(
        contour_out,
        helicity_arr,
        pixel_size,
    )

    return {
        'center_of_mass': center_of_mass,
        'area': contour_area,
        'mask_area': mask_area,
        'pixel_size': pixel_size,
        'eccentricity': _path_eccentricity(contour_out),
        'contour_points': contour_out,
        'bmag': bmag_arr,
        'bx': bx_arr,
        'by': by_arr,
        'normal_x': np.asarray(normal_x, dtype=float),
        'normal_y': np.asarray(normal_y, dtype=float),
        'helicity': helicity_arr,
        'helicity_original': helicity_original,
        'helicity_original_mean': float(np.nanmean(helicity_original)),
        'helicity_original_std': float(np.nanstd(helicity_original)),
        'angle': angle,
        'angle_original': angle_original,
        'helicity_segment': helicity_segment,
        'width': width_arr,
        'helicity_mean': float(np.nanmean(helicity_arr)),
        'helicity_std': float(np.nanstd(helicity_arr)),
        'width_mean': float(np.nanmean(width_arr)),
        'width_std': float(np.nanstd(width_arr)),
        'positive_chirality_length': positive_chirality_length,
        'negative_chirality_length': negative_chirality_length,
        'bmag_mean': float(np.nanmean(bmag_arr)),
        'bmag_std': float(np.nanstd(bmag_arr)),
        'bx_mean': float(np.nanmean(bx_arr)),
        'bx_std': float(np.nanstd(bx_arr)),
        'by_mean': float(np.nanmean(by_arr)),
        'by_std': float(np.nanstd(by_arr)),
        'radius': radius,
        'radius_mean': float(np.nanmean(radius)),
        'radius_std': float(np.nanstd(radius)),
        'ridge_path_closed': closed_path,
    }


def _analyze_contour_from_mask(mask, Bx, By, Bmag, pixel_size, json_data, obj_idx):
    """Analyze a ridge mask and return analysis dictionary.
    
    Adapted from RidgeEditor._analyze_contour to work without the class context,
    using full-image coordinates and masks.
    
    Parameters
    ----------
    mask : ndarray
        Boolean mask of ridge (full image)
    Bx, By, Bmag : ndarray
        Magnetic field components (full image)
    pixel_size : tuple
        (px, py) physical pixel size
    json_data : dict
        JSON metadata
    obj_idx : int
        Object index in JSON
    
    Returns
    -------
    dict or None
        Analysis dictionary with per-point arrays and statistics, or None if invalid
    """
    from skimage import measure
    from ridge_editor import get_boundary_contour, compute_width_along_normal
    
    # Select primary connected component
    labels = measure.label(mask)
    if labels.max() == 0:
        return None
    
    # Find largest component
    component_sizes = np.bincount(labels.flat)
    primary_label = np.argmax(component_sizes[1:]) + 1  # Skip background (0)
    object_mask = (labels == primary_label)
    
    props = measure.regionprops(object_mask.astype(np.uint8))
    if len(props) == 0:
        return None
    p = props[0]
    
    # Centroid and area
    centroid_y, centroid_x = p.centroid
    center_of_mass = (centroid_x, centroid_y)
    px, py = pixel_size
    mask_area = float(p.area) * (px * py)
    area = mask_area
    eccentricity = p.eccentricity
    
    # Get ordered contour from boundary of filled mask
    contour = get_boundary_contour(object_mask)
    if contour.shape[0] == 0:
        return None
    
    # Ensure contour starts at maximum Bmag location for consistent cycle alignment
    vals = ndi.map_coordinates(Bmag, [contour[:, 0], contour[:, 1]], order=1, mode='nearest')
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
    
    # Determine winding (CCW positive, CW negative) in physical units
    x_phys = contour[:, 1] * px
    y_phys = contour[:, 0] * py
    signed_area = 0.5 * np.sum(x_phys[:-1] * y_phys[1:] - x_phys[1:] * y_phys[:-1])
    is_ccw = signed_area > 0
    
    for i in range(len(contour)):
        y, x = contour[i]
        
        # Tangent in physical coordinates
        y_prev, x_prev = contour[i - 1]
        y_next, x_next = contour[(i + 1) % len(contour)]
        dx = (x_next - x_prev) * px
        dy = (y_next - y_prev) * py
        tangent = np.array([dx, dy])
        nt = np.linalg.norm(tangent)
        if nt < 1e-12:
            continue
        tangent /= nt
        
        # Normal (orthogonal, outward)
        normal = np.array([-tangent[1], tangent[0]])
        radial = np.array([(x - centroid_x) * px, (y - centroid_y) * py])
        nr = np.linalg.norm(radial)
        if nr > 1e-12 and np.dot(normal, radial / nr) < 0:
            normal = -normal
        
        # Sample B field at subpixel location
        Bx_val = ndi.map_coordinates(Bx, [[y], [x]], order=1, mode='nearest')[0]
        By_val = ndi.map_coordinates(By, [[y], [x]], order=1, mode='nearest')[0]
        Bmag_val = ndi.map_coordinates(Bmag, [[y], [x]], order=1, mode='nearest')[0]
        
        if np.hypot(Bx_val, By_val) > 0:
            ang_B = np.arctan2(By_val, Bx_val)
            ang_n = np.arctan2(normal[1], normal[0])
            helicity = np.arctan2(np.sin(ang_B - ang_n), np.cos(ang_B - ang_n))
        else:
            helicity = np.nan
        
        # Width along pixel-space normal
        dx_pix = x_next - x_prev
        dy_pix = y_next - y_prev
        tangent_pix = np.array([dx_pix, dy_pix])
        tangent_pix_norm = np.linalg.norm(tangent_pix)
        if tangent_pix_norm > 1e-12:
            tangent_pix /= tangent_pix_norm
            normal_pix = np.array([-tangent_pix[1], tangent_pix[0]])
            if np.dot(normal_pix, np.array([x - centroid_x, y - centroid_y])) < 0:
                normal_pix = -normal_pix
            
            # Compute width along normal
            width = compute_width_along_normal(x, y, normal_pix, Bmag, object_mask, pixel_size)
        else:
            width = 0.0
        
        contour_points.append((x, y))
        bmag_vals.append(float(Bmag_val))
        bx_vals.append(float(Bx_val))
        by_vals.append(float(By_val))
        normal_x.append(float(normal[0]))
        normal_y.append(float(normal[1]))
        helicity_vals.append(float(helicity))
        widths.append(float(width))
    
    # Compute mean and std dev for per-point values
    helicity_arr = np.array(helicity_vals, dtype=float)
    width_arr = np.array(widths, dtype=float)
    bmag_arr = np.array(bmag_vals, dtype=float)
    bx_arr = np.array(bx_vals, dtype=float)
    by_arr = np.array(by_vals, dtype=float)
    
    helicity_original_mean = float(np.nanmean(helicity_arr))
    helicity_original_std = float(np.nanstd(helicity_arr))
    width_mean = float(np.nanmean(width_arr))
    width_std = float(np.nanstd(width_arr))
    bmag_mean = float(np.nanmean(bmag_arr))
    bmag_std = float(np.nanstd(bmag_arr))
    bx_mean = float(np.nanmean(bx_arr))
    bx_std = float(np.nanstd(bx_arr))
    by_mean = float(np.nanmean(by_arr))
    by_std = float(np.nanstd(by_arr))
    
    # Compute radius and angle arrays from centroid
    cx, cy = center_of_mass
    contour_arr = np.array(contour_points, dtype=float)
    enclosed_area = _path_enclosed_area(contour_arr, pixel_size)
    if np.isfinite(enclosed_area) and enclosed_area > 0:
        area = enclosed_area
    dx = contour_arr[:, 0] - cx
    dy = contour_arr[:, 1] - cy
    radius = np.linalg.norm(np.column_stack((dx, dy)), axis=1)
    angle = np.arctan2(dy, dx)
    
    # Save original versions before adjustment
    angle_original = np.array(angle, dtype=float)
    helicity_original = np.array(helicity_arr, dtype=float)
    
    # Clean helicity and angle for plotting. Artificial angular branch-cut
    # jumps are unwrapped; large remaining helicity jumps are kept as
    # segment boundaries because they correspond to Bloch-line-like features.
    helicity_arr, angle, helicity_breaks = clean_helicity_angle(
        helicity_arr, angle, return_breaks=True
    )
    helicity_segment = np.zeros(len(angle), dtype=int)
    for segment_id, seg in enumerate(_segments_from_breaks(len(angle), helicity_breaks)):
        helicity_segment[seg] = segment_id
    helicity_mean = float(np.nanmean(helicity_arr))
    helicity_std = float(np.nanstd(helicity_arr))
    
    radius_mean = float(np.nanmean(radius))
    radius_std = float(np.nanstd(radius))
    positive_chirality_length, negative_chirality_length = _chirality_lengths(
        contour_arr,
        helicity_arr,
        pixel_size,
    )
    
    analysis = {
        'center_of_mass': center_of_mass,
        'area': area,
        'mask_area': mask_area,
        'area_definition': 'contour_enclosed',
        'pixel_size': pixel_size,
        'eccentricity': float(eccentricity),
        'contour_points': np.array(contour_points, dtype=float),
        'bmag': bmag_arr,
        'bx': bx_arr,
        'by': by_arr,
        'normal_x': np.array(normal_x, dtype=float),
        'normal_y': np.array(normal_y, dtype=float),
        'helicity': helicity_arr,
        'helicity_original': helicity_original,
        'helicity_original_mean': helicity_original_mean,
        'helicity_original_std': helicity_original_std,
        'angle': angle,
        'angle_original': angle_original,
        'helicity_segment': helicity_segment,
        'width': width_arr,
        'helicity_mean': helicity_mean,
        'helicity_std': helicity_std,
        'width_mean': width_mean,
        'width_std': width_std,
        'positive_chirality_length': positive_chirality_length,
        'negative_chirality_length': negative_chirality_length,
        'bmag_mean': bmag_mean,
        'bmag_std': bmag_std,
        'bx_mean': bx_mean,
        'bx_std': bx_std,
        'by_mean': by_mean,
        'by_std': by_std,
        'radius': radius,
        'radius_mean': radius_mean,
        'radius_std': radius_std,
    }
    
    return analysis
