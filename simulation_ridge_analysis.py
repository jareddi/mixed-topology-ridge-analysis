"""Ridge analysis helpers for micromagnetic simulation/domain-tracker data.

The domain-tracker HDF5 chronology files store packed 3D masks and per-domain
metadata, but not the raw magnetization arrays. This module bridges that format
to the experimental ridge analysis code by projecting a selected domain-wall
mask to 2D and analyzing it against simulated magnetic induction arrays.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping

import numpy as np


def _require_h5py():
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Reading domain-tracker HDF5 files requires h5py. Install h5py in "
            "the notebook/kernel environment used for simulation analysis."
        ) from exc
    return h5py


def _decode_attr(value, default=None):
    if value is None:
        return default
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _domain_key(domain_id):
    if isinstance(domain_id, str) and domain_id.startswith("domain_"):
        return domain_id
    return f"domain_{domain_id}"


def _domain_sort_key(key):
    try:
        return int(key.split("_", 1)[1])
    except (IndexError, ValueError):
        return key


def _frame_index(frames, frame):
    frames = np.asarray(frames)
    if frames.size == 0:
        raise ValueError("Domain has no saved frames.")
    if frame is None:
        return frames.size - 1
    matches = np.flatnonzero(frames == frame)
    if matches.size == 0:
        raise ValueError(f"Frame {frame} is not present in this domain.")
    return int(matches[0])


def summarize_domain_chron_hdf5(h5_path, max_domains=10):
    """Return a compact summary of a domain-tracker chronology HDF5 file."""
    h5py = _require_h5py()
    h5_path = Path(h5_path)

    with h5py.File(h5_path, "r") as h5:
        domain_keys = sorted(
            [key for key in h5.keys() if key.startswith("domain_")],
            key=_domain_sort_key,
        )
        domains = []
        for key in domain_keys[:max_domains]:
            group = h5[key]
            frames = np.asarray(group["frames"])
            domain_types = _decode_attr(group.attrs.get("type"), [])
            domains.append(
                {
                    "domain_id": _decode_attr(group.attrs.get("domain_id"), key),
                    "key": key,
                    "n_frames": int(frames.size),
                    "first_frame": int(frames[0]) if frames.size else None,
                    "last_frame": int(frames[-1]) if frames.size else None,
                    "shape": _decode_attr(group.attrs.get("shape")),
                    "voxel": _decode_attr(group.attrs.get("voxel")),
                    "tags": _decode_attr(group.attrs.get("tags"), []),
                    "types": sorted(set(domain_types)) if domain_types else [],
                    "is_stripe": bool(any(_decode_attr(group.attrs.get("is_stripe"), []))),
                }
            )

        return {
            "path": str(h5_path),
            "attrs": {name: _decode_attr(value) for name, value in h5.attrs.items()},
            "n_domains": len(domain_keys),
            "domains": domains,
        }


def select_best_simulation_domain_frames(
    h5_path,
    rotation_threshold_deg=170.0,
    stability_threshold_deg=2.0,
    stability_window=4,
    type2_transition_offset=4,
    include_never_type3=True,
    print_selection=True,
):
    """Select representative Type-II and Type-III frames from DomainChron data.

    Eligible domains either remain Type II or contain a Type II -> Type III ->
    Type II history. Rotation completion is the first frame after cumulative
    Bloch-line rotation exceeds ``rotation_threshold_deg`` for which
    ``stability_window`` consecutive frame-to-frame changes are no larger than
    ``stability_threshold_deg``.

    If rotation stabilizes while the domain is Type III, that frame represents
    Type III and the fourth chronology frame after the later Type-III-to-II
    transition represents Type II. If the domain returns to Type II before
    rotation stabilizes, the stabilized frame represents Type II and no Type-III
    frame is selected. Never-Type-III domains contribute only a Type-II frame.
    """
    h5py = _require_h5py()
    h5_path = Path(h5_path)
    rotation_threshold = float(rotation_threshold_deg)
    stability_threshold = float(stability_threshold_deg)
    stability_window = max(1, int(stability_window))

    def _types(group, count):
        values = _decode_attr(group.attrs.get("type"), [])
        values = list(np.asarray(values).ravel()) if values is not None else []
        values.extend([None] * max(0, count - len(values)))
        result = []
        for value in values[:count]:
            try:
                result.append(int(value))
            except (TypeError, ValueError):
                result.append(None)
        return result

    def _orientation_series(group):
        if "bl_orientations_by_type" in group:
            orientation_group = group["bl_orientations_by_type"]
            return [
                (key, np.asarray(orientation_group[key], dtype=float), 2 * np.pi)
                for key in ("in", "out")
                if key in orientation_group
            ]
        if "bls" in group and "center" in group["properties"]:
            count = len(group["frames"])
            centers = np.asarray(group["properties/center"], dtype=float)
            shape = np.asarray(_decode_attr(group.attrs.get("shape"), []), dtype=float)
            by_type = {key: np.full(count, np.nan, dtype=float) for key in ("in", "out")}

            def _periodic_delta(delta, length):
                if not np.isfinite(length) or length <= 0:
                    return delta
                if delta > length / 2:
                    return delta - length
                if delta < -length / 2:
                    return delta + length
                return delta

            for index in range(min(count, len(centers))):
                frame_key = f"frame_{index:04d}"
                if frame_key not in group["bls"]:
                    continue
                raw = group["bls"][frame_key][()]
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                try:
                    entries = json.loads(raw) if isinstance(raw, str) else raw
                except (TypeError, json.JSONDecodeError):
                    continue
                if not isinstance(entries, Mapping):
                    continue
                representatives = {key: (None, -np.inf) for key in by_type}
                for bl in entries.values():
                    if not isinstance(bl, Mapping):
                        continue
                    bl_type = bl.get("type")
                    position = bl.get("position")
                    if bl_type not in representatives or position is None:
                        continue
                    extent = bl.get("z_extent", (0, 0))
                    z_range = (
                        float(extent[1]) - float(extent[0])
                        if extent is not None and len(extent) >= 2
                        else 0.0
                    )
                    if z_range >= representatives[bl_type][1]:
                        representatives[bl_type] = (np.asarray(position, dtype=float), z_range)
                for bl_type, (position, _) in representatives.items():
                    if position is None or position.size < 2 or centers.shape[1] < 2:
                        continue
                    width = shape[0] if shape.size > 0 else np.nan
                    height = shape[1] if shape.size > 1 else np.nan
                    dx = _periodic_delta(position[0] - centers[index, 0], width)
                    dy = _periodic_delta(position[1] - centers[index, 1], height)
                    by_type[bl_type][index] = np.arctan2(dy, dx)
            if any(np.any(np.isfinite(values)) for values in by_type.values()):
                return [(key, values, 2 * np.pi) for key, values in by_type.items()]
        if "bl_orientations" in group and "values" in group["bl_orientations"]:
            return [
                ("pair", np.asarray(group["bl_orientations/values"], dtype=float), np.pi)
            ]
        return []

    def _completion_index(frames, values, period):
        values = np.asarray(values, dtype=float).ravel()
        count = min(len(frames), len(values))
        values = values[:count]
        valid_indices = np.flatnonzero(np.isfinite(values))
        if valid_indices.size < 2:
            return None

        valid_values = values[valid_indices]
        half_period = float(period) / 2
        valid_deltas = np.diff(valid_values)
        valid_deltas = (valid_deltas + half_period) % float(period) - half_period
        unwrapped_valid = valid_values[0] + np.r_[0.0, np.cumsum(valid_deltas)]
        cumulative = np.full(count, np.nan, dtype=float)
        cumulative[valid_indices] = np.rad2deg(unwrapped_valid - unwrapped_valid[0])

        step_change = np.full(count, np.nan, dtype=float)
        for index in range(1, count):
            if (
                np.isfinite(values[index - 1])
                and np.isfinite(values[index])
                and int(frames[index]) == int(frames[index - 1]) + 1
            ):
                wrapped_delta = values[index] - values[index - 1]
                wrapped_delta = (wrapped_delta + half_period) % float(period) - half_period
                step_change[index] = abs(np.rad2deg(wrapped_delta))

        for index in range(1, count - stability_window + 1):
            if not np.isfinite(cumulative[index]) or abs(cumulative[index]) <= rotation_threshold:
                continue
            window = step_change[index:index + stability_window]
            if window.size == stability_window and np.all(
                np.isfinite(window) & (window <= stability_threshold)
            ):
                return index
        return None

    selections = []
    skipped = []
    with h5py.File(h5_path, "r") as h5:
        domain_names = sorted(
            (name for name in h5 if name.startswith("domain_")),
            key=lambda name: int(name.split("_", 1)[1]),
        )
        for group_name in domain_names:
            domain_id = int(group_name.split("_", 1)[1])
            group = h5[group_name]
            frames = np.asarray(group["frames"], dtype=int).ravel()
            if np.any(frames == 0):
                skipped.append({"domain_id": domain_id, "reason": "exists_at_frame_zero"})
                continue
            types = _types(group, len(frames))
            has_type2 = 2 in types
            has_type3 = 3 in types
            if not has_type2 or (not has_type3 and not include_never_type3):
                continue

            first_type3 = next((i for i, value in enumerate(types) if value == 3), None)
            return_type2 = None
            if first_type3 is not None and 2 in types[:first_type3]:
                return_type2 = next(
                    (i for i in range(first_type3 + 1, len(types)) if types[i] == 2),
                    None,
                )
            if has_type3 and return_type2 is None:
                continue

            completion_candidates = []
            for orientation_name, values, period in _orientation_series(group):
                index = _completion_index(frames, values, period)
                if index is not None:
                    completion_candidates.append((index, orientation_name))
            if not completion_candidates:
                skipped.append({"domain_id": domain_id, "reason": "rotation_not_stabilized"})
                continue
            completion_index, orientation_name = min(completion_candidates)
            completion_type = types[completion_index]

            base = {
                "domain_id": domain_id,
                "rotation_completion_frame": int(frames[completion_index]),
                "rotation_completion_index": int(completion_index),
                "orientation_series": orientation_name,
            }
            if not has_type3:
                if completion_type == 2:
                    selections.append(
                        {**base, "bubble_type": 2, "frame": int(frames[completion_index]),
                         "reason": "never_type3_rotation_stabilized"}
                    )
                continue

            if completion_type == 3 and completion_index < return_type2:
                selections.append(
                    {**base, "bubble_type": 3, "frame": int(frames[completion_index]),
                     "reason": "type3_rotation_stabilized"}
                )
                type2_index = return_type2 + int(type2_transition_offset)
                if type2_index < len(frames) and types[type2_index] == 2:
                    selections.append(
                        {**base, "bubble_type": 2, "frame": int(frames[type2_index]),
                         "transition_frame": int(frames[return_type2]),
                         "reason": "type3_to_type2_plus_offset"}
                    )
                else:
                    skipped.append({"domain_id": domain_id, "reason": "type2_offset_unavailable"})
            elif completion_type == 2 and completion_index >= return_type2:
                selections.append(
                    {**base, "bubble_type": 2, "frame": int(frames[completion_index]),
                     "transition_frame": int(frames[return_type2]),
                     "reason": "rotation_completed_after_type2_return"}
                )
            else:
                skipped.append({"domain_id": domain_id, "reason": "completion_not_type2_or_type3"})

    selections.sort(key=lambda row: (row["domain_id"], row["bubble_type"], row["frame"]))
    if print_selection:
        print(
            f"Selected {len(selections)} simulation domain/type frame(s) "
            f"(rotation > {rotation_threshold:g} deg; "
            f"{stability_window} changes <= {stability_threshold:g} deg)."
        )
        for row in selections:
            print(
                f"  domain {row['domain_id']:>3}, Type {row['bubble_type']}, "
                f"frame {row['frame']:>3}: {row['reason']}"
            )
        if skipped:
            print(f"Skipped {len(skipped)} domain selection(s); inspect result['skipped'].")
    return {"selections": selections, "skipped": skipped}


def _read_packed_mask(mask_group, frame_idx):
    format_type = _decode_attr(mask_group.attrs.get("format"), "old")
    if format_type == "packed_concatenated":
        sizes = np.asarray(mask_group["sizes"])
        if frame_idx >= sizes.size:
            raise IndexError(f"Mask frame index {frame_idx} is out of range.")
        start = int(np.sum(sizes[:frame_idx], dtype=np.int64))
        stop = start + int(sizes[frame_idx])
        return np.asarray(mask_group["data"][start:stop], dtype=np.uint8)

    key = f"frame_{frame_idx:04d}"
    if key not in mask_group:
        raise KeyError(f"Missing packed mask dataset {mask_group.name}/{key}.")
    return np.asarray(mask_group[key], dtype=np.uint8)


def unpack_domain_mask(packed_mask, shape):
    """Unpack a domain-tracker mask produced by ``np.packbits(mask.ravel())``."""
    shape = tuple(int(dim) for dim in shape)
    n_bits = int(np.prod(shape))
    bits = np.unpackbits(np.asarray(packed_mask, dtype=np.uint8))[:n_bits]
    if bits.size != n_bits:
        raise ValueError(
            f"Packed mask contains {bits.size} bits, but shape {shape} needs {n_bits}."
        )
    return bits.reshape(shape).astype(bool)


def project_domain_mask(mask3d, z_axis=-1, mode="any"):
    """Project a 3D domain/core mask to the 2D LTEM image plane."""
    mask3d = np.asarray(mask3d, dtype=bool)
    if mode == "any":
        return np.any(mask3d, axis=z_axis)
    if mode == "sum":
        return np.sum(mask3d, axis=z_axis)
    if mode == "middle":
        z_axis = z_axis % mask3d.ndim
        middle = mask3d.shape[z_axis] // 2
        return np.take(mask3d, middle, axis=z_axis)
    raise ValueError("mode must be 'any', 'sum', or 'middle'.")


def _periodic_axis_roll(mask, axis):
    occupied = np.flatnonzero(np.any(mask, axis=1-axis))
    if occupied.size == 0 or occupied.size == mask.shape[axis]:
        return 0

    n = mask.shape[axis]
    coords = np.sort(occupied)
    gaps = np.diff(coords)
    wrap_gap = coords[0] + n - coords[-1]
    all_gaps = np.r_[gaps, wrap_gap]
    gap_idx = int(np.argmax(all_gaps))

    if gap_idx == coords.size - 1:
        start = int(coords[0])
        end = int(coords[-1])
    else:
        start = int(coords[gap_idx + 1])
        end = int(coords[gap_idx])

    arc_len = (end - start) % n
    center = (start + arc_len / 2.0) % n
    return int(round(n / 2.0 - center))


def periodic_recenter_mask(mask, *arrays):
    """Roll a periodic mask away from image edges and apply the same roll to arrays."""
    mask = np.asarray(mask, dtype=bool)
    roll_y = _periodic_axis_roll(mask, axis=0)
    roll_x = _periodic_axis_roll(mask, axis=1)
    shifted_mask = np.roll(np.roll(mask, roll_y, axis=0), roll_x, axis=1)
    shifted_arrays = [
        np.roll(np.roll(np.asarray(arr), roll_y, axis=0), roll_x, axis=1)
        for arr in arrays
    ]
    return shifted_mask, shifted_arrays, (roll_y, roll_x)


def _filled_domain_from_dw_mask(dw_mask):
    from scipy import ndimage as ndi

    dw_mask = np.asarray(dw_mask, dtype=bool)
    labels, n_labels = ndi.label(dw_mask)
    if n_labels > 1:
        sizes = np.bincount(labels.ravel())
        keep = int(np.argmax(sizes[1:]) + 1)
        dw_mask = labels == keep
    return ndi.binary_fill_holes(dw_mask)


def _mask_center(mask):
    from scipy import ndimage as ndi

    center_y, center_x = ndi.center_of_mass(np.asarray(mask, dtype=bool))
    if not np.isfinite(center_x) or not np.isfinite(center_y):
        y, x = np.nonzero(mask)
        if x.size == 0:
            return (0.0, 0.0)
        center_x, center_y = float(np.mean(x)), float(np.mean(y))
    return (float(center_x), float(center_y))


def _outer_radius_pixels(filled_mask, center_xy):
    from skimage import measure

    contours = measure.find_contours(np.asarray(filled_mask, dtype=float), 0.5)
    if not contours:
        return 0.0
    contour = max(contours, key=len)
    cx, cy = center_xy
    radii = np.hypot(contour[:, 1] - cx, contour[:, 0] - cy)
    finite = radii[np.isfinite(radii)]
    return float(np.nanmean(finite)) if finite.size else 0.0


def outward_dilate_dw_mask(dw_mask, outer_radius_factor=1.5, min_expansion=1):
    """Expand the projected DW mask outward while preserving the inner hole.

    The expansion distance is chosen so the mean outer radius of the filled
    domain grows by roughly ``outer_radius_factor``. The interior of the DW ring
    is not dilated into: the returned search mask is the original DW mask plus
    only the outside shell.
    """
    from scipy import ndimage as ndi

    dw_mask = np.asarray(dw_mask, dtype=bool)
    filled = _filled_domain_from_dw_mask(dw_mask)
    center_xy = _mask_center(filled)
    outer_radius = _outer_radius_pixels(filled, center_xy)
    expansion = max(float(min_expansion), (float(outer_radius_factor) - 1.0) * outer_radius)
    if expansion <= 0:
        return dw_mask.copy(), {
            "filled_mask": filled,
            "center_xy": center_xy,
            "outer_radius": outer_radius,
            "expansion_pixels": 0.0,
        }

    outside_distance = ndi.distance_transform_edt(~filled)
    outside_shell = (~filled) & (outside_distance <= expansion)
    search_mask = dw_mask | outside_shell
    return search_mask, {
        "filled_mask": filled,
        "center_xy": center_xy,
        "outer_radius": outer_radius,
        "expansion_pixels": float(expansion),
    }


def _normalize_to_uint8(values, mask):
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(values.shape, dtype=np.uint8)
    finite_mask = mask & np.isfinite(values)
    if not np.any(finite_mask):
        return out

    vals = values[finite_mask]
    vmin, vmax = np.nanpercentile(vals, [1, 99])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    if vmax <= vmin:
        out[finite_mask] = 255
        return out

    scaled = np.clip((values - vmin) / (vmax - vmin), 0, 1)
    out[finite_mask] = np.round(255 * scaled[finite_mask]).astype(np.uint8)
    return out


def _fallback_bmag_ridge_mask(Bmag, constraint_mask, smooth_sigma=1.0, percentile=55):
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize

    Bwork = np.asarray(Bmag, dtype=float)
    constraint_mask = np.asarray(constraint_mask, dtype=bool)
    if smooth_sigma and smooth_sigma > 0:
        Bwork = ndi.gaussian_filter(Bwork, smooth_sigma)

    finite_mask = constraint_mask & np.isfinite(Bwork)
    if not np.any(finite_mask):
        return np.zeros_like(constraint_mask, dtype=bool)

    threshold = np.nanpercentile(Bwork[finite_mask], percentile)
    candidate = finite_mask & (Bwork >= threshold)
    candidate = ndi.binary_closing(candidate, iterations=1)
    ridge_mask = skeletonize(candidate)
    if not np.any(ridge_mask):
        ridge_mask = skeletonize(constraint_mask)
    return ridge_mask & constraint_mask


def detect_bmag_ridge_within_mask(
    Bmag,
    constraint_mask,
    line_widths=(3, 5, 7),
    low_contrast=10,
    high_contrast=50,
    min_len=0,
    smooth_sigma=1.0,
    mask_dilation=0,
    output_dilation=1,
    fallback_percentile=55,
    ridge_detector_kwargs=None,
):
    """Detect a bright ``Bmag`` ridge constrained to a projected DW mask."""
    from scipy import ndimage as ndi

    Bwork = np.asarray(Bmag, dtype=float)
    constraint_mask = np.asarray(constraint_mask, dtype=bool)
    if mask_dilation and mask_dilation > 0:
        constraint_mask = ndi.binary_dilation(constraint_mask, iterations=int(mask_dilation))
    if smooth_sigma and smooth_sigma > 0:
        Bwork = ndi.gaussian_filter(Bwork, smooth_sigma)

    ridge_mask = np.zeros_like(constraint_mask, dtype=bool)
    try:
        from ridge_detector import RidgeDetector  # type: ignore

        img = _normalize_to_uint8(Bwork, constraint_mask)
        kwargs = {
            "line_widths": np.asarray(line_widths),
            "low_contrast": low_contrast,
            "high_contrast": high_contrast,
            "min_len": min_len,
            "max_len": 0,
            "dark_line": False,
            "estimate_width": False,
            "extend_line": True,
            "correct_pos": False,
        }
        if ridge_detector_kwargs:
            kwargs.update(ridge_detector_kwargs)
        detector = RidgeDetector(**kwargs)
        detector.detect_lines(img)

        for contour in detector.contours:
            cols = np.round(contour.col).astype(int)
            rows = np.round(contour.row).astype(int)
            valid = (
                (rows >= 0) & (rows < ridge_mask.shape[0]) &
                (cols >= 0) & (cols < ridge_mask.shape[1])
            )
            ridge_mask[rows[valid], cols[valid]] = True
        ridge_mask &= constraint_mask
    except Exception:
        ridge_mask = np.zeros_like(constraint_mask, dtype=bool)

    if not np.any(ridge_mask):
        ridge_mask = _fallback_bmag_ridge_mask(
            Bwork,
            constraint_mask,
            smooth_sigma=0,
            percentile=fallback_percentile,
        )

    if output_dilation and output_dilation > 0:
        ridge_mask = ndi.binary_dilation(ridge_mask, iterations=int(output_dilation))
        ridge_mask &= constraint_mask
    return ridge_mask


def closed_bmag_loop_within_mask(
    Bmag,
    search_mask,
    center_xy=None,
    n_angles=None,
    smooth_sigma=1.0,
    min_valid_fraction=0.35,
    path_smoothing_sigma=3.0,
):
    """Build a closed loop by taking the strongest allowed Bmag point per angle."""
    from scipy import ndimage as ndi

    Bwork = np.asarray(Bmag, dtype=float)
    search_mask = np.asarray(search_mask, dtype=bool)
    if smooth_sigma and smooth_sigma > 0:
        Bwork = ndi.gaussian_filter(Bwork, smooth_sigma)
    if center_xy is None:
        center_xy = _mask_center(search_mask)
    cx, cy = center_xy

    y, x = np.nonzero(search_mask & np.isfinite(Bwork))
    if x.size < 8:
        return np.empty((0, 2), dtype=float), False

    two_pi = 2 * np.pi
    angles = (np.arctan2(y - cy, x - cx) + two_pi) % two_pi
    radii = np.hypot(x - cx, y - cy)
    mean_radius = float(np.nanmean(radii)) if radii.size else 64.0
    if n_angles is None:
        n_angles = int(np.clip(np.ceil(2 * np.pi * mean_radius), 180, 1440))

    bins = np.linspace(0, 2 * np.pi, int(n_angles) + 1)
    bin_idx = np.clip(np.searchsorted(bins, angles, side="right") - 1, 0, int(n_angles) - 1)
    selected = np.full((int(n_angles), 2), np.nan, dtype=float)
    selected_scores = np.full(int(n_angles), -np.inf, dtype=float)

    scores = Bwork[y, x]
    # Prefer strong Bmag but lightly discourage jumping to the extreme outer edge.
    target_radius = np.nanmedian(radii)
    radius_penalty = 0.05 * np.nanstd(scores) if np.nanstd(scores) > 0 else 0.0
    if radius_penalty:
        scores = scores - radius_penalty * np.abs(radii - target_radius) / max(target_radius, 1.0)

    for idx, score, xx, yy in zip(bin_idx, scores, x, y):
        if score > selected_scores[idx]:
            selected_scores[idx] = float(score)
            selected[idx] = (float(xx), float(yy))

    valid = np.all(np.isfinite(selected), axis=1)
    valid_fraction = float(np.mean(valid))
    if np.count_nonzero(valid) < 8 or valid_fraction < min_valid_fraction:
        return np.empty((0, 2), dtype=float), False

    centers = 0.5 * (bins[:-1] + bins[1:])
    valid_angles = centers[valid]
    valid_x = selected[valid, 0]
    valid_y = selected[valid, 1]
    interp_angles = np.r_[valid_angles - 2*np.pi, valid_angles, valid_angles + 2*np.pi]
    interp_x = np.r_[valid_x, valid_x, valid_x]
    interp_y = np.r_[valid_y, valid_y, valid_y]
    order = np.argsort(interp_angles)
    path_x = np.interp(centers, interp_angles[order], interp_x[order])
    path_y = np.interp(centers, interp_angles[order], interp_y[order])
    if path_smoothing_sigma and path_smoothing_sigma > 0:
        path_x = ndi.gaussian_filter1d(path_x, path_smoothing_sigma, mode="wrap")
        path_y = ndi.gaussian_filter1d(path_y, path_smoothing_sigma, mode="wrap")
    path = np.column_stack((path_x, path_y))

    # Rotate to the strongest sampled point for stable angle/helicity starts.
    rows = np.clip(np.round(path[:, 1]).astype(int), 0, Bwork.shape[0] - 1)
    cols = np.clip(np.round(path[:, 0]).astype(int), 0, Bwork.shape[1] - 1)
    start = int(np.nanargmax(Bwork[rows, cols]))
    path = np.vstack((path[start:], path[:start], path[start:start + 1]))
    return path, _polygon_area_pixels(path) > 1.0


def fit_ellipse_contour(points, n_points=None, trim_quantile=0.95):
    """Fit an ellipse to points and return a smooth closed contour."""
    points = np.asarray(points, dtype=float)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.shape[0] < 5:
        return np.empty((0, 2), dtype=float), None

    if trim_quantile is not None:
        center0 = np.nanmean(points, axis=0)
        radii0 = np.linalg.norm(points - center0, axis=1)
        keep = radii0 <= np.nanquantile(radii0, trim_quantile)
        if np.count_nonzero(keep) >= 5:
            points_fit = points[keep]
        else:
            points_fit = points
    else:
        points_fit = points

    try:
        import cv2 as cv  # type: ignore

        cv_points = points_fit.astype(np.float32).reshape(-1, 1, 2)
        (cx, cy), (diam0, diam1), angle_deg = cv.fitEllipse(cv_points)
        axis0 = float(diam0) / 2.0
        axis1 = float(diam1) / 2.0
        angle = np.deg2rad(float(angle_deg))

        if axis1 > axis0:
            major = axis1
            minor = axis0
            angle += np.pi / 2.0
        else:
            major = axis0
            minor = axis1

        if major <= 0 or minor <= 0:
            raise ValueError("Degenerate OpenCV ellipse fit")

        if n_points is None:
            n_points = int(np.clip(points.shape[0], 180, 1440))
        theta = np.linspace(0, 2 * np.pi, int(n_points), endpoint=False)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        x = major * np.cos(theta)
        y = minor * np.sin(theta)
        contour = np.column_stack((
            cx + x * cos_a - y * sin_a,
            cy + x * sin_a + y * cos_a,
        ))
        contour = np.vstack((contour, contour[:1]))
        eccentricity = float(np.sqrt(max(0.0, 1.0 - (minor / major)**2)))
        params = {
            "center": np.array([cx, cy], dtype=float),
            "axes": np.array([major, minor], dtype=float),
            "angle": float(angle),
            "eccentricity": eccentricity,
            "area_pixels": float(np.pi * major * minor),
            "method": "opencv_fitEllipse",
        }
        return contour.astype(float), params
    except Exception:
        pass

    def _fit(xy):
        center = np.nanmean(xy, axis=0)
        centered = xy - center
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        axes = np.sqrt(np.maximum(2.0 * eigvals, 0.0))
        return center, axes, eigvecs

    center, axes, eigvecs = _fit(points)
    if np.any(axes <= 0):
        return np.empty((0, 2), dtype=float), None

    normalized = (points - center) @ eigvecs
    radial = np.sqrt((normalized[:, 0] / axes[0])**2 + (normalized[:, 1] / axes[1])**2)
    keep = radial <= np.nanquantile(radial, trim_quantile)
    if np.count_nonzero(keep) >= 5:
        center, axes, eigvecs = _fit(points[keep])

    major, minor = float(axes[0]), float(axes[1])
    if major <= 0 or minor <= 0:
        return np.empty((0, 2), dtype=float), None

    if n_points is None:
        n_points = int(np.clip(points.shape[0], 180, 1440))
    theta = np.linspace(0, 2 * np.pi, int(n_points), endpoint=False)
    unit = np.column_stack((major * np.cos(theta), minor * np.sin(theta)))
    contour = unit @ eigvecs.T + center
    contour = np.vstack((contour, contour[:1]))
    angle = float(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    eccentricity = float(np.sqrt(max(0.0, 1.0 - (minor / major)**2)))
    params = {
        "center": center,
        "axes": np.array([major, minor], dtype=float),
        "angle": angle,
        "eccentricity": eccentricity,
        "area_pixels": float(np.pi * major * minor),
        "method": "pca_fallback",
    }
    return contour.astype(float), params


def order_ridge_mask_path(ridge_mask, Bmag=None):
    """Return an ordered ``(x, y)`` path from a possibly open ridge mask."""
    from scipy import ndimage as ndi
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from skimage.morphology import skeletonize

    ridge_mask = np.asarray(ridge_mask, dtype=bool)
    if not np.any(ridge_mask):
        return np.empty((0, 2), dtype=float), False

    labels, n_labels = ndi.label(ridge_mask)
    if n_labels > 1:
        sizes = np.bincount(labels.ravel())
        keep = int(np.argmax(sizes[1:]) + 1)
        ridge_mask = labels == keep

    skel = skeletonize(ridge_mask)
    coords = np.column_stack(np.nonzero(skel))  # y, x
    n = coords.shape[0]
    if n == 0:
        coords = np.column_stack(np.nonzero(ridge_mask))
        n = coords.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=float), False
    if n == 1:
        y, x = coords[0]
        return np.array([[x, y]], dtype=float), False

    index = {tuple(coord): i for i, coord in enumerate(coords)}
    rows = []
    cols = []
    weights = []
    for i, (y, x) in enumerate(coords):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                j = index.get((y + dy, x + dx))
                if j is None:
                    continue
                rows.append(i)
                cols.append(j)
                weights.append(float(np.hypot(dx, dy)))

    graph = csr_matrix((weights, (rows, cols)), shape=(n, n))
    degrees = np.diff(graph.indptr)
    endpoints = np.flatnonzero(degrees <= 1)
    closed = endpoints.size == 0

    if endpoints.size >= 2:
        dist, predecessors = dijkstra(graph, indices=endpoints, return_predecessors=True)
        endpoint_dist = dist[:, endpoints]
        start_ep, end_ep = np.unravel_index(np.nanargmax(endpoint_dist), endpoint_dist.shape)
        start = int(endpoints[start_ep])
        end = int(endpoints[end_ep])
        pred = predecessors[start_ep]
        path = [end]
        cur = end
        while cur != start and cur != -9999:
            cur = int(pred[cur])
            path.append(cur)
        path = path[::-1]
    else:
        if Bmag is not None:
            vals = np.asarray(Bmag)[coords[:, 0], coords[:, 1]]
            start = int(np.nanargmax(vals))
        else:
            center = np.mean(coords, axis=0)
            start = int(np.argmax(np.linalg.norm(coords - center, axis=1)))
        path = [start]
        visited = {start}
        current = start
        while len(visited) < n:
            neighbors = graph.indices[graph.indptr[current]:graph.indptr[current + 1]]
            choices = [int(nb) for nb in neighbors if int(nb) not in visited]
            if not choices:
                break
            if Bmag is not None:
                next_idx = max(choices, key=lambda idx: float(np.asarray(Bmag)[coords[idx, 0], coords[idx, 1]]))
            else:
                next_idx = choices[0]
            path.append(next_idx)
            visited.add(next_idx)
            current = next_idx

    path_coords = coords[np.asarray(path, dtype=int)]
    path_xy = np.column_stack((path_coords[:, 1], path_coords[:, 0])).astype(float)
    return path_xy, closed


def centerline_path_from_mask(mask, Bmag=None):
    """Skeletonize a thick ring-like mask and return its ordered centerline."""
    from scipy import ndimage as ndi
    from skimage import measure
    from skimage.morphology import skeletonize

    mask = np.asarray(mask, dtype=bool)
    distance = ndi.distance_transform_edt(mask)
    max_distance = float(np.nanmax(distance)) if np.any(mask) else 0.0
    if max_distance > 1.0:
        level = max(1.0, 0.5 * max_distance)
        contours = measure.find_contours(distance, level)
        closed_contours = [
            contour for contour in contours
            if len(contour) >= 8 and np.linalg.norm(contour[0] - contour[-1]) <= 2.0
        ]
        if closed_contours:
            contour = max(closed_contours, key=len)
            path_xy = np.column_stack((contour[:, 1], contour[:, 0])).astype(float)
            if Bmag is not None:
                rows = np.clip(np.round(path_xy[:, 1]).astype(int), 0, np.asarray(Bmag).shape[0] - 1)
                cols = np.clip(np.round(path_xy[:, 0]).astype(int), 0, np.asarray(Bmag).shape[1] - 1)
                start = int(np.nanargmax(np.asarray(Bmag)[rows, cols]))
                path_xy = np.vstack((path_xy[start:], path_xy[:start], path_xy[start:start + 1]))
            elif np.linalg.norm(path_xy[0] - path_xy[-1]) > 1e-6:
                path_xy = np.vstack((path_xy, path_xy[:1]))
            return path_xy, True

    centerline = skeletonize(mask)
    return order_ridge_mask_path(centerline, Bmag=Bmag)


def _polygon_area_pixels(path_xy):
    path_xy = np.asarray(path_xy, dtype=float)
    if path_xy.ndim != 2 or path_xy.shape[0] < 3:
        return 0.0
    x = path_xy[:, 0]
    y = path_xy[:, 1]
    if np.linalg.norm(path_xy[0] - path_xy[-1]) > 2.0:
        x = np.r_[x, x[0]]
        y = np.r_[y, y[0]]
    return float(abs(0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))


def _graph_path_on_mask(mask, start_xy, end_xy, avoid_xy=None, avoid_radius=1.5):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    work_mask = np.asarray(mask, dtype=bool).copy()
    if avoid_xy is not None:
        avoid_xy = np.asarray(avoid_xy, dtype=float)
        yy, xx = np.nonzero(work_mask)
        if yy.size:
            pts_xy = np.column_stack((xx, yy)).astype(float)
            endpoint_keep = (
                (np.linalg.norm(pts_xy - np.asarray(start_xy, dtype=float), axis=1) <= avoid_radius + 1.0) |
                (np.linalg.norm(pts_xy - np.asarray(end_xy, dtype=float), axis=1) <= avoid_radius + 1.0)
            )
            avoid = np.zeros(pts_xy.shape[0], dtype=bool)
            for point in avoid_xy:
                avoid |= np.linalg.norm(pts_xy - point, axis=1) <= avoid_radius
            avoid &= ~endpoint_keep
            work_mask[yy[avoid], xx[avoid]] = False

    coords = np.column_stack(np.nonzero(work_mask))  # y, x
    n = coords.shape[0]
    if n == 0:
        return np.empty((0, 2), dtype=float)

    start_yx = np.array([start_xy[1], start_xy[0]], dtype=float)
    end_yx = np.array([end_xy[1], end_xy[0]], dtype=float)
    start_idx = int(np.argmin(np.linalg.norm(coords - start_yx, axis=1)))
    end_idx = int(np.argmin(np.linalg.norm(coords - end_yx, axis=1)))
    if start_idx == end_idx:
        y, x = coords[start_idx]
        return np.array([[x, y]], dtype=float)

    index = {tuple(coord): i for i, coord in enumerate(coords)}
    rows = []
    cols = []
    weights = []
    for i, (y, x) in enumerate(coords):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                j = index.get((y + dy, x + dx))
                if j is None:
                    continue
                rows.append(i)
                cols.append(j)
                weights.append(float(np.hypot(dx, dy)))

    graph = csr_matrix((weights, (rows, cols)), shape=(n, n))
    _, predecessors = dijkstra(graph, indices=end_idx, return_predecessors=True)
    path = [start_idx]
    cur = start_idx
    while cur != end_idx and cur != -9999:
        cur = int(predecessors[cur])
        path.append(cur)
    if path[-1] != end_idx:
        return np.empty((0, 2), dtype=float)

    path_coords = coords[np.asarray(path, dtype=int)]
    return np.column_stack((path_coords[:, 1], path_coords[:, 0])).astype(float)


def close_path_with_mask_centerline(path_xy, mask, Bmag=None, max_endpoint_gap=2.0,
                                    avoid_existing_path=True):
    """Close an open ridge path by connecting endpoints along the mask centerline."""
    path_xy = np.asarray(path_xy, dtype=float)
    if path_xy.ndim != 2 or path_xy.shape[0] < 2:
        return path_xy, False
    if np.linalg.norm(path_xy[0] - path_xy[-1]) <= max_endpoint_gap:
        return np.vstack([path_xy, path_xy[:1]]), True

    from skimage.morphology import skeletonize

    centerline = skeletonize(np.asarray(mask, dtype=bool))
    connector = _graph_path_on_mask(
        centerline,
        path_xy[-1],
        path_xy[0],
        avoid_xy=path_xy if avoid_existing_path else None,
    )
    if connector.shape[0] < 2:
        connector = _graph_path_on_mask(centerline, path_xy[-1], path_xy[0])
    if connector.shape[0] < 2:
        return path_xy, False

    pieces = [path_xy]
    if np.linalg.norm(connector[0] - path_xy[-1]) > 1e-6:
        pieces.append(connector[:1])
    pieces.append(connector[1:])
    closed_path = np.vstack(pieces)
    if np.linalg.norm(closed_path[0] - closed_path[-1]) > max_endpoint_gap:
        closed_path = np.vstack([closed_path, closed_path[:1]])
    closed = np.linalg.norm(closed_path[0] - closed_path[-1]) <= max_endpoint_gap
    closed = closed and _polygon_area_pixels(closed_path) > 1.0
    return closed_path, closed


def _shift_image(values, shift):
    dy, dx = shift
    return np.roll(np.roll(values, int(dy), axis=0), int(dx), axis=1)


def _best_induction_shift(Bmag, constraint_mask, radius=1):
    """Choose a small integer shift maximizing high ``Bmag`` values in the DW mask."""
    Bmag = np.asarray(Bmag, dtype=float)
    constraint_mask = np.asarray(constraint_mask, dtype=bool)
    best_shift = (0, 0)
    best_score = -np.inf
    for dy in range(-int(radius), int(radius) + 1):
        for dx in range(-int(radius), int(radius) + 1):
            shifted = _shift_image(Bmag, (dy, dx))
            vals = shifted[constraint_mask & np.isfinite(shifted)]
            if vals.size == 0:
                continue
            score = float(np.nanpercentile(vals, 90))
            if score > best_score:
                best_score = score
                best_shift = (dy, dx)
    return best_shift


def load_domain_frame_masks(h5_path, domain_id, frame=None, mask_kinds=("dw", "core")):
    """Load and unpack selected masks for one domain at one saved frame."""
    h5py = _require_h5py()
    h5_path = Path(h5_path)

    with h5py.File(h5_path, "r") as h5:
        key = _domain_key(domain_id)
        if key not in h5:
            raise KeyError(f"{key} not found in {h5_path}.")
        group = h5[key]

        frames = np.asarray(group["frames"])
        frame_idx = _frame_index(frames, frame)
        shape = tuple(int(dim) for dim in _decode_attr(group.attrs.get("shape")))
        voxel = tuple(float(dim) for dim in _decode_attr(group.attrs.get("voxel")))
        domain_types = _decode_attr(group.attrs.get("type"), [])
        is_stripe = _decode_attr(group.attrs.get("is_stripe"), [])

        masks = {}
        for mask_kind in mask_kinds:
            if mask_kind not in group:
                continue
            packed = _read_packed_mask(group[mask_kind], frame_idx)
            masks[mask_kind] = unpack_domain_mask(packed, shape)

        return {
            "path": str(h5_path),
            "domain_id": _decode_attr(group.attrs.get("domain_id"), domain_id),
            "domain_key": key,
            "frame": int(frames[frame_idx]),
            "frame_index": int(frame_idx),
            "shape": shape,
            "voxel": voxel,
            "tags": _decode_attr(group.attrs.get("tags"), []),
            "type": domain_types[frame_idx] if frame_idx < len(domain_types) else None,
            "is_stripe": bool(is_stripe[frame_idx]) if frame_idx < len(is_stripe) else None,
            "masks": masks,
        }


def _match_projected_array(values, target_shape, name):
    values = np.asarray(values, dtype=float)
    if values.shape == target_shape:
        return values
    if values.T.shape == target_shape:
        return values.T
    raise ValueError(
        f"{name} has shape {values.shape}, but projected mask has shape {target_shape}."
    )


def _json_stub_for_ridge_analysis(record, pixel_size):
    return {
        "metadata": {"pixelsize": [float(pixel_size[1]), float(pixel_size[0])]},
        "objects": [
            {
                "id": str(record["domain_id"]),
                "type": record.get("type"),
                "tags": record.get("tags", []),
            }
        ],
    }


def analyze_simulation_domain_from_induction(
    h5_path,
    domain_id,
    frame=None,
    Bx=None,
    By=None,
    Bmag=None,
    mask_kind="dw",
    z_axis=-1,
    projection="any",
    pixel_size=None,
    ridge_from_bmag=True,
    induction_shift=None,
    auto_induction_shift=False,
    induction_shift_radius=1,
    ridge_line_widths=(3, 5, 7),
    ridge_low_contrast=10,
    ridge_high_contrast=50,
    ridge_min_len=0,
    ridge_smooth_sigma=1.0,
    ridge_mask_dilation=0,
    ridge_output_dilation=1,
    ridge_fallback_percentile=55,
    ridge_detector_kwargs=None,
    periodic_recenter=True,
    use_outward_dw_dilation=True,
    dw_outer_radius_factor=1.5,
    dw_min_outer_expansion=1,
    force_closed_bmag_loop=True,
    closed_loop_min_valid_fraction=0.35,
    closed_loop_smoothing_sigma=3.0,
    debug=False,
):
    """Run ridge analysis for one simulated domain using supplied induction maps.

    Parameters
    ----------
    h5_path : path-like
        Domain-tracker chronology HDF5 file.
    domain_id, frame
        Domain and saved frame to analyze. If ``frame`` is omitted, the last
        saved frame for that domain is used.
    Bx, By : array-like
        2D simulated magnetic induction components in tesla, matching the
        projected mask shape. If the arrays are transposed relative to the mask,
        they are transposed automatically.
    Bmag : array-like, optional
        Magnitude map. Defaults to ``hypot(Bx, By)``.
    """
    if Bx is None or By is None:
        raise ValueError("Bx and By induction arrays are required for ridge analysis.")

    import ridge_analysis as ridge

    record = load_domain_frame_masks(h5_path, domain_id, frame, mask_kinds=(mask_kind,))
    if mask_kind not in record["masks"]:
        raise KeyError(f"Mask kind {mask_kind!r} is not present for this domain.")

    mask2d = project_domain_mask(record["masks"][mask_kind], z_axis=z_axis, mode=projection)
    if mask2d.dtype != bool:
        mask2d = mask2d > 0

    Bx = _match_projected_array(Bx, mask2d.shape, "Bx")
    By = _match_projected_array(By, mask2d.shape, "By")
    if Bmag is None:
        Bmag = np.hypot(Bx, By)
    else:
        Bmag = _match_projected_array(Bmag, mask2d.shape, "Bmag")

    periodic_roll = (0, 0)
    if periodic_recenter:
        mask2d, shifted_arrays, periodic_roll = periodic_recenter_mask(mask2d, Bx, By, Bmag)
        Bx, By, Bmag = shifted_arrays

    if auto_induction_shift:
        induction_shift = _best_induction_shift(
            Bmag,
            mask2d,
            radius=induction_shift_radius,
        )
    if induction_shift is not None:
        Bx = _shift_image(Bx, induction_shift)
        By = _shift_image(By, induction_shift)
        Bmag = _shift_image(Bmag, induction_shift)

    if pixel_size is None:
        voxel = record["voxel"]
        pixel_size = (float(voxel[0]), float(voxel[1]))
    json_data = _json_stub_for_ridge_analysis(record, pixel_size)

    projected_mask_area = float(np.sum(mask2d) * float(pixel_size[0]) * float(pixel_size[1]))
    search_mask = mask2d
    dilation_info = {
        "filled_mask": _filled_domain_from_dw_mask(mask2d),
        "center_xy": _mask_center(mask2d),
        "outer_radius": 0.0,
        "expansion_pixels": 0.0,
    }
    if ridge_from_bmag and use_outward_dw_dilation:
        search_mask, dilation_info = outward_dilate_dw_mask(
            mask2d,
            outer_radius_factor=dw_outer_radius_factor,
            min_expansion=dw_min_outer_expansion,
        )
    analysis_mask = mask2d
    ridge_detection_used = "projected_mask"
    ridge_path_closed = None
    close_attempted = False
    close_succeeded = False
    closed_loop_attempted = False
    closed_loop_succeeded = False
    detected_ridge_points = None
    angular_bmag_points = None
    ellipse_params = None
    if debug:
        print(
            f"[simulation_ridge] domain={record['domain_id']} frame={record['frame']} "
            f"type={record.get('type')} ridge_from_bmag={ridge_from_bmag}"
        )
        if ridge_from_bmag and use_outward_dw_dilation:
            print(
                "[simulation_ridge] outward DW search mask: "
                f"outer_radius={dilation_info['outer_radius']:.1f}px "
                f"expansion={dilation_info['expansion_pixels']:.1f}px "
                f"original_px={int(np.sum(mask2d))} search_px={int(np.sum(search_mask))}"
            )
    if ridge_from_bmag:
        detected_mask = detect_bmag_ridge_within_mask(
            Bmag,
            search_mask,
            line_widths=ridge_line_widths,
            low_contrast=ridge_low_contrast,
            high_contrast=ridge_high_contrast,
            min_len=ridge_min_len,
            smooth_sigma=ridge_smooth_sigma,
            mask_dilation=ridge_mask_dilation,
            output_dilation=ridge_output_dilation,
            fallback_percentile=ridge_fallback_percentile,
            ridge_detector_kwargs=ridge_detector_kwargs,
        )
        analysis = None
        if np.any(detected_mask):
            analysis_mask = detected_mask
            ridge_detection_used = "bmag_constrained"
            ridge_points, ridge_path_closed = order_ridge_mask_path(analysis_mask, Bmag=Bmag)
            detected_ridge_points = np.array(ridge_points, dtype=float)
            if debug:
                print(f"[simulation_ridge] Bmag ridge path closed: {ridge_path_closed}")

            if force_closed_bmag_loop and not ridge_path_closed:
                closed_loop_attempted = True
                loop_points, loop_closed = closed_bmag_loop_within_mask(
                    Bmag,
                    search_mask,
                    center_xy=dilation_info.get("center_xy"),
                    smooth_sigma=ridge_smooth_sigma,
                    min_valid_fraction=closed_loop_min_valid_fraction,
                    path_smoothing_sigma=closed_loop_smoothing_sigma,
                )
                if loop_closed:
                    angular_bmag_points = np.array(loop_points, dtype=float)
                    ellipse_points, ellipse_params = fit_ellipse_contour(loop_points)
                    if ellipse_params is not None:
                        ridge_points = ellipse_points
                        ridge_detection_used = "bmag_closed_loop_ellipse"
                    else:
                        ridge_points = loop_points
                        ridge_detection_used = "bmag_closed_loop"
                    ridge_path_closed = True
                    closed_loop_succeeded = True
                    if debug:
                        print(
                            "[simulation_ridge] closed Bmag loop succeeded"
                            + ("; ellipse fit succeeded" if ellipse_params is not None else "; ellipse fit failed")
                        )
                elif debug:
                    print("[simulation_ridge] closed Bmag loop failed")

            if not ridge_path_closed:
                close_attempted = True
                ridge_points, ridge_path_closed = close_path_with_mask_centerline(
                    ridge_points,
                    search_mask,
                    Bmag=Bmag,
                    avoid_existing_path=True,
                )
                close_succeeded = bool(ridge_path_closed)
                if debug:
                    print(f"[simulation_ridge] attempted centerline closure: {close_succeeded}")
            if force_closed_bmag_loop and not ridge_path_closed:
                analysis = None
                if debug:
                    print("[simulation_ridge] rejecting open Bmag ridge path")
            else:
                analysis = ridge._analyze_contour_from_points(
                    ridge_points,
                    Bx,
                    By,
                    Bmag,
                    pixel_size,
                    source_mask=search_mask,
                    closed=ridge_path_closed,
                )

        if analysis is None and force_closed_bmag_loop:
            closed_loop_attempted = True
            ridge_points, ridge_path_closed = closed_bmag_loop_within_mask(
                Bmag,
                search_mask,
                center_xy=dilation_info.get("center_xy"),
                smooth_sigma=ridge_smooth_sigma,
                min_valid_fraction=closed_loop_min_valid_fraction,
                path_smoothing_sigma=closed_loop_smoothing_sigma,
            )
            closed_loop_succeeded = bool(ridge_path_closed)
            if closed_loop_succeeded:
                angular_bmag_points = np.array(ridge_points, dtype=float)
                ellipse_points, ellipse_params = fit_ellipse_contour(ridge_points)
                if ellipse_params is not None:
                    ridge_points = ellipse_points
                    ridge_detection_used = "bmag_closed_loop_ellipse"
                else:
                    ridge_detection_used = "bmag_closed_loop"
                detected_ridge_points = np.array(ridge_points, dtype=float)
                if debug:
                    print(
                        "[simulation_ridge] closed Bmag loop succeeded without line-detector path"
                        + ("; ellipse fit succeeded" if ellipse_params is not None else "; ellipse fit failed")
                    )
                analysis = ridge._analyze_contour_from_points(
                    ridge_points,
                    Bx,
                    By,
                    Bmag,
                    pixel_size,
                    source_mask=search_mask,
                    closed=True,
                )
            elif debug:
                print("[simulation_ridge] closed Bmag loop failed without line-detector path")
    else:
        ridge_detection_used = "projected_mask_centerline"
        ridge_points, ridge_path_closed = centerline_path_from_mask(mask2d, Bmag=Bmag)
        detected_ridge_points = np.array(ridge_points, dtype=float)
        if debug:
            print(f"[simulation_ridge] projected-mask centerline closed: {ridge_path_closed}")
        if not ridge_path_closed:
            close_attempted = True
            ridge_points, ridge_path_closed = close_path_with_mask_centerline(
                ridge_points,
                mask2d,
                Bmag=Bmag,
                avoid_existing_path=False,
            )
            close_succeeded = bool(ridge_path_closed)
            if debug:
                print(f"[simulation_ridge] attempted centerline closure: {close_succeeded}")
        if not ridge_path_closed:
            analysis = None
            if debug:
                print("[simulation_ridge] rejecting open projected-mask centerline")
        else:
            analysis = ridge._analyze_contour_from_points(
                ridge_points,
                Bx,
                By,
                Bmag,
                pixel_size,
                source_mask=mask2d,
                closed=ridge_path_closed,
            )

    if analysis is None and ridge_from_bmag:
        ridge_detection_used = "projected_mask_fallback"
        ridge_points, ridge_path_closed = centerline_path_from_mask(mask2d, Bmag=Bmag)
        detected_ridge_points = np.array(ridge_points, dtype=float)
        if debug:
            print(f"[simulation_ridge] fallback centerline closed: {ridge_path_closed}")
        if not ridge_path_closed:
            close_attempted = True
            ridge_points, ridge_path_closed = close_path_with_mask_centerline(
                ridge_points,
                mask2d,
                Bmag=Bmag,
                avoid_existing_path=False,
            )
            close_succeeded = bool(ridge_path_closed)
            if debug:
                print(f"[simulation_ridge] attempted fallback closure: {close_succeeded}")
        if not ridge_path_closed:
            analysis = None
            if debug:
                print("[simulation_ridge] rejecting open fallback centerline")
        else:
            analysis = ridge._analyze_contour_from_points(
                ridge_points,
                Bx,
                By,
                Bmag,
                pixel_size,
                source_mask=mask2d,
                closed=ridge_path_closed,
            )
    if analysis is None:
        return None

    analysis.update(
        {
            "simulation_source": record["path"],
            "simulation_domain_id": record["domain_id"],
            "simulation_frame": record["frame"],
            "simulation_frame_index": record["frame_index"],
            "simulation_mask_kind": mask_kind,
            "simulation_projection": projection,
            "simulation_type": record.get("type"),
            "simulation_tags": np.asarray(record.get("tags", []), dtype=object),
            "simulation_is_stripe": record.get("is_stripe"),
            "simulation_ridge_detection": ridge_detection_used,
            "simulation_induction_shift": np.asarray(induction_shift if induction_shift is not None else (0, 0), dtype=int),
            "simulation_periodic_roll": np.asarray(periodic_roll, dtype=int),
            "simulation_ridge_path_closed": bool(ridge_path_closed) if ridge_path_closed is not None else bool(analysis.get("ridge_path_closed", True)),
            "simulation_close_attempted": bool(close_attempted),
            "simulation_close_succeeded": bool(close_succeeded),
            "simulation_closed_loop_attempted": bool(closed_loop_attempted),
            "simulation_closed_loop_succeeded": bool(closed_loop_succeeded),
            "simulation_detected_ridge_points": np.asarray(
                detected_ridge_points if detected_ridge_points is not None else analysis["contour_points"],
                dtype=float,
            ),
            "simulation_angular_bmag_points": np.asarray(
                angular_bmag_points if angular_bmag_points is not None else [],
                dtype=float,
            ),
            "simulation_ellipse_center": (
                np.asarray(ellipse_params["center"], dtype=float)
                if ellipse_params is not None else np.array([np.nan, np.nan], dtype=float)
            ),
            "simulation_ellipse_axes": (
                np.asarray(ellipse_params["axes"], dtype=float)
                if ellipse_params is not None else np.array([np.nan, np.nan], dtype=float)
            ),
            "simulation_ellipse_angle": (
                float(ellipse_params["angle"]) if ellipse_params is not None else np.nan
            ),
            "simulation_ellipse_eccentricity": (
                float(ellipse_params["eccentricity"]) if ellipse_params is not None else np.nan
            ),
            "simulation_ellipse_method": (
                ellipse_params.get("method", "") if ellipse_params is not None else ""
            ),
            "projected_dw_area": projected_mask_area,
            "projected_dw_mask_pixels": int(np.sum(mask2d)),
            "simulation_search_mask_pixels": int(np.sum(search_mask)),
            "simulation_dw_outer_radius_pixels": float(dilation_info.get("outer_radius", 0.0)),
            "simulation_dw_outer_expansion_pixels": float(dilation_info.get("expansion_pixels", 0.0)),
            "bubble_type": record.get("type"),
            "obj_id": str(record["domain_id"]),
        }
    )
    if debug:
        print(
            f"[simulation_ridge] result detection={analysis['simulation_ridge_detection']} "
            f"closed={analysis['simulation_ridge_path_closed']} "
            f"close_attempted={analysis['simulation_close_attempted']} "
            f"close_succeeded={analysis['simulation_close_succeeded']} "
            f"closed_loop_succeeded={analysis['simulation_closed_loop_succeeded']}"
        )
    return analysis


def induction_from_magnetization_ltempy(magnetization, voxel, simulator=None, **kwargs):
    """Project a magnetization array to induction using a supplied/ltempy simulator.

    The HDF5 chronology files do not contain raw magnetization. Pass a callable
    ``simulator(magnetization, voxel, **kwargs) -> (Bx, By)`` when using a known
    ltempy workflow. This wrapper leaves the ridge-analysis side independent of
    a particular ltempy API version while keeping the intended hook explicit.
    """
    if simulator is not None:
        return simulator(magnetization, voxel, **kwargs)

    try:
        import ltempy as lp  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "ltempy is not importable in this Python environment. Pass Bx/By "
            "directly, or provide simulator=... from the environment where "
            "ltempy is installed."
        ) from exc

    candidates = (
        "induction_from_magnetization",
        "magnetization_to_induction",
        "simulate_induction",
    )
    for name in candidates:
        func = getattr(lp, name, None)
        if callable(func):
            return func(magnetization, voxel=voxel, **kwargs)

    raise NotImplementedError(
        "ltempy is installed, but this wrapper did not find a recognized "
        "magnetization-to-induction function. Pass simulator=... with the "
        "ltempy call you use for these simulations."
    )


def _require_ovf2io():
    try:
        import ovf2io as ovf  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Reading OVF magnetization files requires ovf2io. Install ovf2io "
            "in the notebook/kernel environment used for simulation analysis."
        ) from exc
    return ovf


def discover_ovf_frames(ovf_dir, glob_pattern="m*.ovf", frame_regex=r"(\d+)(?=\.ovf$)"):
    """Return ``{frame_number: ovf_path}`` for OVF files in a directory."""
    ovf_dir = Path(ovf_dir)
    pattern = re.compile(frame_regex)
    frame_paths = {}
    for path in sorted(ovf_dir.glob(glob_pattern)):
        match = pattern.search(path.name)
        if match is None:
            continue
        frame_paths[int(match.group(1))] = path
    return frame_paths


def hdf5_saved_frames(h5_path, domain_ids=None):
    """Return sorted frame numbers present in the selected HDF5 domain chronologies."""
    h5py = _require_h5py()
    h5_path = Path(h5_path)
    frames = set()
    with h5py.File(h5_path, "r") as h5:
        if domain_ids is None:
            domain_ids = [
                _domain_sort_key(key)
                for key in h5.keys()
                if key.startswith("domain_")
            ]
        for domain_id in domain_ids:
            key = _domain_key(domain_id)
            if key not in h5:
                continue
            frames.update(int(frame) for frame in np.asarray(h5[key]["frames"]))
    return sorted(frames)


def overlapping_ovf_hdf5_frames(h5_path, ovf_dir, domain_ids=None, **discover_kwargs):
    """Return sorted frames that have both an OVF file and HDF5 domain data."""
    ovf_frames = discover_ovf_frames(ovf_dir, **discover_kwargs)
    h5_frames = set(hdf5_saved_frames(h5_path, domain_ids=domain_ids))
    return sorted(frame for frame in ovf_frames if frame in h5_frames)


def read_ovf_magnetization(ovf_path, magnetization_scale=1.0):
    """Load ``m_x``, ``m_y``, ``m_z`` and metadata from an OVF file."""
    ovf = _require_ovf2io()
    data = ovf.read_ovf(Path(ovf_path))
    fields = data["data"]
    scale = float(magnetization_scale)
    return (
        np.asarray(fields["m_x"], dtype=float) * scale,
        np.asarray(fields["m_y"], dtype=float) * scale,
        np.asarray(fields["m_z"], dtype=float) * scale,
        data.get("metadata", {}),
    )


def _collapse_ltempy_induction(induction, z_projection="sum"):
    induction = np.asarray(induction, dtype=float)
    if induction.ndim == 3 and induction.shape[0] == 2:
        return induction[0], induction[1]
    if induction.ndim == 4 and induction.shape[0] == 2:
        if z_projection == "sum":
            return np.nansum(induction[0], axis=-1), np.nansum(induction[1], axis=-1)
        if z_projection == "mean":
            return np.nanmean(induction[0], axis=-1), np.nanmean(induction[1], axis=-1)
        if z_projection == "middle":
            middle = induction.shape[-1] // 2
            return induction[0, :, :, middle], induction[1, :, :, middle]
        if isinstance(z_projection, (int, np.integer)):
            return induction[0, :, :, int(z_projection)], induction[1, :, :, int(z_projection)]
        raise ValueError("z_projection must be 'sum', 'mean', or 'middle'.")
    raise ValueError(
        "Expected ltempy induction with shape (2, nx, ny) or (2, nx, ny, nz); "
        f"got {induction.shape}."
    )


def induction_from_ovf(
    ovf_path,
    magnetization_scale=1.0,
    simulator=None,
    dx=None,
    dy=None,
    thickness=None,
    z_projection="mean",
    transpose_axes=(1, 0, 2),
    blur_radius=0,
    beam_tilt_degrees=None,
    **ltempy_kwargs,
):
    """Read an OVF magnetization file and calculate projected induction."""
    mx, my, mz, metadata = read_ovf_magnetization(
        ovf_path,
        magnetization_scale=magnetization_scale,
    )
    if transpose_axes is not None:
        mx = np.transpose(mx, transpose_axes)
        my = np.transpose(my, transpose_axes)
        mz = np.transpose(mz, transpose_axes)

    if dx is None:
        dx = float(metadata.get("xstepsize", 1.0))
    if dy is None:
        dy = float(metadata.get("ystepsize", 1.0))
    if thickness is None:
        thickness = float(metadata.get("zstepsize", 6e-8))
    if beam_tilt_degrees is not None and "p" not in ltempy_kwargs:
        angle = np.deg2rad(float(beam_tilt_degrees))
        ltempy_kwargs["p"] = np.array([0.0, np.sin(angle), np.cos(angle)])

    if simulator is not None:
        induction = simulator(
            mx,
            my,
            mz,
            dx=dx,
            dy=dy,
            thickness=thickness,
            **ltempy_kwargs,
        )
    else:
        try:
            import ltempy as lp  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "ltempy is not importable in this Python environment. Use the "
                "ltempy notebook kernel, or pass simulator=... to "
                "induction_from_ovf/build_simulation_histogram_directory_from_ovf."
            ) from exc
        induction = lp.ind_from_mag(
            mx,
            my,
            mz,
            dx=dx,
            dy=dy,
            thickness=thickness,
            **ltempy_kwargs,
        )

    Bx, By = _collapse_ltempy_induction(induction, z_projection=z_projection)
    if blur_radius and blur_radius > 0:
        try:
            import ltempy as lp  # type: ignore
            Bx = np.real(lp.gaussian_blur(Bx, blur_radius=blur_radius))
            By = np.real(lp.gaussian_blur(By, blur_radius=blur_radius))
        except ImportError as exc:
            raise ImportError("blur_radius requires ltempy.gaussian_blur") from exc
    return {
        "Bx": Bx,
        "By": By,
        "Bmag": np.hypot(Bx, By),
        "pixel_size": (float(dx), float(dy)),
        "thickness": float(thickness),
    }


def phase_from_ovf(
    ovf_path,
    magnetization_scale=1.0,
    simulator=None,
    dx=None,
    dy=None,
    defocus=0.5e-3,
    thickness=None,
    transpose_axes=(1, 0, 2),
    blur_radius=0,
    beam_tilt_degrees=None,
    **ltempy_kwargs,
):
    """Read an OVF magnetization file and simulate LTEM phase contrast."""
    mx, my, mz, metadata = read_ovf_magnetization(
        ovf_path,
        magnetization_scale=magnetization_scale,
    )
    if transpose_axes is not None:
        mx = np.transpose(mx, transpose_axes)
        my = np.transpose(my, transpose_axes)
        mz = np.transpose(mz, transpose_axes)

    if dx is None:
        dx = float(metadata.get("xstepsize", 1.0))
    if dy is None:
        dy = float(metadata.get("ystepsize", 1.0))
    if thickness is None:
        thickness = float(metadata.get("zstepsize", 6e-8))
    if beam_tilt_degrees is not None and "p" not in ltempy_kwargs:
        angle = np.deg2rad(float(beam_tilt_degrees))
        ltempy_kwargs["p"] = np.array([0.0, np.sin(angle), np.cos(angle)])

    if simulator is not None:
        phase = simulator(
            mx,
            my,
            mz,
            dx=dx,
            dy=dy,
            defocus=defocus,
            thickness=thickness,
            **ltempy_kwargs,
        )
    else:
        try:
            import ltempy as lp  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "ltempy is not importable in this Python environment. Use the "
                "ltempy notebook kernel, or pass simulator=... to phase_from_ovf."
            ) from exc
        phase = lp.img_from_mag(
            mx,
            my,
            mz,
            dx=dx,
            dy=dy,
            defocus=defocus,
            thickness=thickness,
            **ltempy_kwargs,
        )

    phase = np.asarray(np.real(phase), dtype=float)
    if phase.ndim == 3:
        phase = np.nanmean(phase, axis=-1)
    if blur_radius and blur_radius > 0:
        try:
            import ltempy as lp  # type: ignore
            phase = np.real(lp.gaussian_blur(phase, blur_radius=blur_radius))
        except ImportError as exc:
            raise ImportError("blur_radius requires ltempy.gaussian_blur") from exc
    return {
        "image": phase,
        "pixel_size": (float(dx), float(dy)),
        "thickness": float(thickness),
        "defocus": float(defocus),
    }


def _analysis_scalar(data, key, default=None):
    if key not in data:
        return default
    value = data[key]
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
    if arr.size == 1:
        return arr.ravel()[0].item()
    return value


def _simulation_frame_from_ridge_data(data, ridge_npz_path=None):
    frame = _analysis_scalar(data, "simulation_frame")
    if frame is not None:
        return int(frame)
    if ridge_npz_path is not None:
        match = re.search(r"frame[_-]?(\d+)", Path(ridge_npz_path).stem)
        if match:
            return int(match.group(1))
    raise KeyError(
        "Simulation ridge NPZ does not contain 'simulation_frame', and the "
        "frame could not be inferred from the filename."
    )


def _simulation_name_stems_from_source(data):
    source = _analysis_scalar(data, "simulation_source")
    stems = []
    if source is not None:
        stem = Path(str(source)).stem
        stems.append(stem)
        stems.append(re.sub(r"_chron.*$", "", stem))
        stems.append(re.sub(r"_v\d+.*$", "", stem))
        stems.append(re.sub(r"_v\d+_chron.*$", "", stem))
    return [stem for stem in dict.fromkeys(stems) if stem]


def _ovf_dir_contains_frame(path, frame, glob_pattern, frame_regex):
    if path is None:
        return None
    path = Path(path).expanduser()
    if path.is_file() and path.suffix.lower() == ".ovf":
        path = path.parent
    if not path.is_dir():
        return None
    try:
        frame_paths = discover_ovf_frames(
            path,
            glob_pattern=glob_pattern,
            frame_regex=frame_regex,
        )
    except Exception:
        return None
    if int(frame) in frame_paths:
        return path
    return None


def infer_ovf_dir_for_simulation_ridge(
    ridge_npz_path=None,
    npz_data=None,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
):
    """Infer the OVF directory for a saved simulation ridge NPZ when possible."""
    if npz_data is None:
        if ridge_npz_path is None:
            return None
        with np.load(ridge_npz_path, allow_pickle=True) as loaded:
            npz_data = {key: loaded[key] for key in loaded.files}

    frame = _simulation_frame_from_ridge_data(npz_data, ridge_npz_path)
    candidates = []
    for key in ("simulation_ovf_dir", "ovf_dir", "simulation_ovf_path", "ovf_path"):
        value = _analysis_scalar(npz_data, key)
        if value is not None:
            candidates.append(Path(str(value)))

    if ridge_npz_path is not None:
        ridge_parent = Path(ridge_npz_path).expanduser().parent
        candidates.extend([ridge_parent, ridge_parent.parent])

    source = _analysis_scalar(npz_data, "simulation_source")
    if source is not None:
        source_path = Path(str(source)).expanduser()
        candidates.extend([source_path.parent, source_path.parent.parent])

    module_dir = Path(__file__).resolve().parent
    project_roots = [
        module_dir,
        module_dir.parent,
        module_dir.parent / "talapas" / "mumax3",
        Path.home() / "Documents" / "Projects" / "talapas" / "mumax3",
    ]
    stems = _simulation_name_stems_from_source(npz_data)
    for root in project_roots:
        candidates.append(root)
        for stem in stems:
            candidates.extend([
                root / stem,
                root / f"{stem}.out",
                root / "dw_collapse" / stem,
                root / "dw_collapse" / f"{stem}.out",
                root / "dw_collapse" / "FeGd" / stem,
                root / "dw_collapse" / "FeGd" / f"{stem}.out",
            ])

    for candidate in dict.fromkeys(candidates):
        resolved = _ovf_dir_contains_frame(candidate, frame, glob_pattern, frame_regex)
        if resolved is not None:
            return resolved
    return None


def _prepare_overlay_induction_components(
    npz_data,
    ovf_dir=None,
    Bx=None,
    By=None,
    Bmag=None,
    ridge_npz_path=None,
    magnetization_scale=1.0,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
    **induction_kwargs,
):
    if Bx is None or By is None:
        if Bmag is not None:
            Bmag = np.asarray(Bmag, dtype=float)
            Bx = None
            By = None
        else:
            frame = _simulation_frame_from_ridge_data(npz_data, ridge_npz_path)
            if ovf_dir is None or str(ovf_dir).lower() == "auto":
                ovf_dir = infer_ovf_dir_for_simulation_ridge(
                    ridge_npz_path=ridge_npz_path,
                    npz_data=npz_data,
                    glob_pattern=glob_pattern,
                    frame_regex=frame_regex,
                )
            if ovf_dir is None:
                raise ValueError(
                    "Simulation ridge NPZs store the analyzed contour and per-point "
                    "ridge values, but not the full induction image. Provide "
                    "ovf_dir=<directory containing matching m*.ovf files>, "
                    "simulation_induction_by_frame=..., or Bx/By/Bmag arrays. "
                    f"Could not infer an OVF directory for frame {frame}."
                )
            frame_paths = discover_ovf_frames(
                ovf_dir,
                glob_pattern=glob_pattern,
                frame_regex=frame_regex,
            )
            if frame not in frame_paths:
                raise KeyError(f"No OVF file found for frame {frame}.")
            induction = induction_from_ovf(
                frame_paths[frame],
                magnetization_scale=magnetization_scale,
                **induction_kwargs,
            )
            Bx = np.asarray(induction["Bx"], dtype=float)
            By = np.asarray(induction["By"], dtype=float)
            Bmag = np.asarray(induction["Bmag"], dtype=float)
    else:
        Bx = np.asarray(Bx, dtype=float)
        By = np.asarray(By, dtype=float)
        if Bmag is None:
            Bmag = np.hypot(Bx, By)
        else:
            Bmag = np.asarray(Bmag, dtype=float)

    periodic_roll = np.asarray(_analysis_scalar(npz_data, "simulation_periodic_roll", (0, 0)), dtype=int)
    induction_shift = np.asarray(_analysis_scalar(npz_data, "simulation_induction_shift", (0, 0)), dtype=int)

    if Bx is not None:
        Bx = _shift_image(Bx, tuple(periodic_roll))
        Bx = _shift_image(Bx, tuple(induction_shift))
    if By is not None:
        By = _shift_image(By, tuple(periodic_roll))
        By = _shift_image(By, tuple(induction_shift))
    Bmag = _shift_image(Bmag, tuple(periodic_roll))
    Bmag = _shift_image(Bmag, tuple(induction_shift))
    return Bx, By, Bmag


def _prepare_overlay_induction(
    npz_data,
    ovf_dir=None,
    Bx=None,
    By=None,
    Bmag=None,
    ridge_npz_path=None,
    magnetization_scale=1.0,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
    **induction_kwargs,
):
    _, _, Bmag = _prepare_overlay_induction_components(
        npz_data,
        ovf_dir=ovf_dir,
        Bx=Bx,
        By=By,
        Bmag=Bmag,
        ridge_npz_path=ridge_npz_path,
        magnetization_scale=magnetization_scale,
        glob_pattern=glob_pattern,
        frame_regex=frame_regex,
        **induction_kwargs,
    )
    return Bmag


def _prepare_overlay_phase(
    npz_data,
    ovf_dir=None,
    phase=None,
    phase_by_frame=None,
    ridge_npz_path=None,
    magnetization_scale=1.0,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
    **phase_kwargs,
):
    if phase is None:
        frame = _simulation_frame_from_ridge_data(npz_data, ridge_npz_path)
        if phase_by_frame is not None:
            phase_source = _resolve_induction(phase_by_frame, frame)
            if isinstance(phase_source, Mapping):
                phase = phase_source.get("phase", phase_source.get("image"))
            else:
                phase = phase_source
        else:
            if ovf_dir is None or str(ovf_dir).lower() == "auto":
                ovf_dir = infer_ovf_dir_for_simulation_ridge(
                    ridge_npz_path=ridge_npz_path,
                    npz_data=npz_data,
                    glob_pattern=glob_pattern,
                    frame_regex=frame_regex,
                )
            if ovf_dir is None:
                raise ValueError(
                    "Provide ovf_dir=<directory containing matching m*.ovf files> "
                    "or phase_by_frame=... to simulate/load phase images."
                )
            frame_paths = discover_ovf_frames(
                ovf_dir,
                glob_pattern=glob_pattern,
                frame_regex=frame_regex,
            )
            if frame not in frame_paths:
                raise KeyError(f"No OVF file found for frame {frame}.")
            phase = phase_from_ovf(
                frame_paths[frame],
                magnetization_scale=magnetization_scale,
                **phase_kwargs,
            )["image"]

    phase = np.asarray(phase, dtype=float)
    periodic_roll = np.asarray(_analysis_scalar(npz_data, "simulation_periodic_roll", (0, 0)), dtype=int)
    induction_shift = np.asarray(_analysis_scalar(npz_data, "simulation_induction_shift", (0, 0)), dtype=int)
    phase = _shift_image(phase, tuple(periodic_roll))
    phase = _shift_image(phase, tuple(induction_shift))
    return phase


def load_simulation_ridge_induction(
    ridge_npz_path,
    ovf_dir=None,
    induction_by_frame=None,
    Bx=None,
    By=None,
    Bmag=None,
    magnetization_scale=1.0,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
    **induction_kwargs,
):
    """Load full induction maps for one saved simulation ridge-analysis NPZ.

    ``ridge_npz_path`` is expected to be one of the NPZ files returned by
    ``build_simulation_histogram_directory`` or
    ``build_simulation_histogram_directory_from_ovf``. The saved
    ``simulation_frame`` is used to select the matching OVF file or entry in
    ``induction_by_frame``. Saved periodic recentering and induction-shift
    metadata are applied so the full induction image aligns with the stored
    ``contour_points``.
    """
    with np.load(ridge_npz_path, allow_pickle=True) as loaded:
        data = {key: loaded[key] for key in loaded.files}

    if induction_by_frame is not None and Bx is None and By is None and Bmag is None:
        frame = _simulation_frame_from_ridge_data(data, ridge_npz_path)
        induction = _resolve_induction(induction_by_frame, frame)
        if isinstance(induction, Mapping):
            Bx = induction.get("Bx")
            By = induction.get("By")
            Bmag = induction.get("Bmag")
        else:
            Bx, By = induction[:2]
            Bmag = induction[2] if len(induction) > 2 else None

    Bx_out, By_out, Bmag_out = _prepare_overlay_induction_components(
        data,
        ovf_dir=ovf_dir,
        Bx=Bx,
        By=By,
        Bmag=Bmag,
        ridge_npz_path=ridge_npz_path,
        magnetization_scale=magnetization_scale,
        glob_pattern=glob_pattern,
        frame_regex=frame_regex,
        **induction_kwargs,
    )
    return {
        "path": Path(ridge_npz_path),
        "data": data,
        "Bx": Bx_out,
        "By": By_out,
        "Bmag": Bmag_out,
        "pixel_size": tuple(np.asarray(data.get("pixel_size", (1.0, 1.0)), dtype=float).ravel()[:2]),
        "frame": _analysis_scalar(data, "simulation_frame"),
        "domain_id": _analysis_scalar(data, "simulation_domain_id"),
        "bubble_type": _analysis_scalar(data, "bubble_type"),
    }


def simulation_ridge_induction_panel(
    ridge_npz_path,
    ovf_dir=None,
    induction_by_frame=None,
    coordinate_mode="analysis",
    zoom_margin=30,
    magnetization_scale=1.0,
    Bx=None,
    By=None,
    Bmag=None,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
    **induction_kwargs,
):
    """Build a plotting panel from a simulation ridge NPZ and its OVF induction."""
    ridge = load_simulation_ridge_induction(
        ridge_npz_path,
        ovf_dir=ovf_dir,
        induction_by_frame=induction_by_frame,
        Bx=Bx,
        By=By,
        Bmag=Bmag,
        magnetization_scale=magnetization_scale,
        glob_pattern=glob_pattern,
        frame_regex=frame_regex,
        **induction_kwargs,
    )
    data = ridge["data"]
    contour = np.asarray(data["contour_points"], dtype=float)
    Bmag_plot, contour_plot = _overlay_image_for_display(
        ridge["Bmag"],
        contour,
        coordinate_mode=coordinate_mode,
    )
    if ridge["Bx"] is not None and ridge["By"] is not None:
        Bx_plot, _ = _overlay_image_for_display(
            ridge["Bx"],
            contour,
            coordinate_mode=coordinate_mode,
        )
        By_plot, _ = _overlay_image_for_display(
            ridge["By"],
            contour,
            coordinate_mode=coordinate_mode,
        )
    else:
        Bx_plot = None
        By_plot = None

    pixel_size = tuple(ridge["pixel_size"])
    if coordinate_mode == "physical":
        pixel_size = (pixel_size[1], pixel_size[0])

    return {
        "label": None,
        "Bx": Bx_plot,
        "By": By_plot,
        "Bmag": Bmag_plot,
        "contour": contour_plot,
        "bounds": (
            max(float(np.nanmin(contour_plot[:, 0])) - zoom_margin, -0.5),
            min(float(np.nanmax(contour_plot[:, 0])) + zoom_margin, Bmag_plot.shape[1] - 0.5),
            max(float(np.nanmin(contour_plot[:, 1])) - zoom_margin, -0.5),
            min(float(np.nanmax(contour_plot[:, 1])) + zoom_margin, Bmag_plot.shape[0] - 0.5),
        ),
        "pixel_size": pixel_size,
        "ridge_data": data,
        "ridge_path": Path(ridge_npz_path),
        "frame": ridge["frame"],
        "domain_id": ridge["domain_id"],
        "bubble_type": ridge["bubble_type"],
    }


def _sample_image_at_contour(image, contour):
    from scipy import ndimage as ndi

    contour = np.asarray(contour, dtype=float)
    if contour.size == 0:
        return np.array([], dtype=float)
    return ndi.map_coordinates(
        np.asarray(image, dtype=float),
        [contour[:, 1], contour[:, 0]],
        order=1,
        mode="nearest",
    )


def _overlay_image_for_display(Bmag, contour, coordinate_mode="analysis"):
    """Prepare Bmag/contour for display.

    ``analysis`` uses the same array convention as the saved ridge analysis:
    x is array axis 1 and y is array axis 0. ``physical`` transposes the image
    and swaps contour coordinates, which is often the intuitive Mumax x-y view.
    """
    Bmag = np.asarray(Bmag, dtype=float)
    contour = np.asarray(contour, dtype=float)
    if coordinate_mode == "analysis":
        return Bmag, contour
    if coordinate_mode == "physical":
        return Bmag.T, contour[:, [1, 0]]
    raise ValueError("coordinate_mode must be 'analysis' or 'physical'.")


def diagnose_simulation_overlay_alignment(npz_path, ovf_dir=None, Bmag=None,
                                          magnetization_scale=1.0, **induction_kwargs):
    """Return mean sampled Bmag along the contour for common display transforms."""
    data = np.load(npz_path, allow_pickle=True)
    contour = np.asarray(data["contour_points"], dtype=float)
    Bmag_base = _prepare_overlay_induction(
        data,
        ovf_dir=ovf_dir,
        Bmag=Bmag,
        magnetization_scale=magnetization_scale,
        **induction_kwargs,
    )

    variants = {
        "analysis": (Bmag_base, contour),
        "physical_transpose": (Bmag_base.T, contour[:, [1, 0]]),
        "image_transpose_only": (Bmag_base.T, contour),
        "contour_swap_only": (Bmag_base, contour[:, [1, 0]]),
    }
    scores = {}
    for name, (img, pts) in variants.items():
        in_bounds = (
            (pts[:, 0] >= 0) & (pts[:, 0] <= img.shape[1] - 1) &
            (pts[:, 1] >= 0) & (pts[:, 1] <= img.shape[0] - 1)
        )
        vals = _sample_image_at_contour(img, pts[in_bounds])
        scores[name] = {
            "mean_bmag": float(np.nanmean(vals)) if vals.size else np.nan,
            "median_bmag": float(np.nanmedian(vals)) if vals.size else np.nan,
            "n_points": int(vals.size),
        }
    return scores


def plot_simulation_induction_overlay(
    npz_path,
    ovf_dir=None,
    induction_by_frame=None,
    Bx=None,
    By=None,
    Bmag=None,
    magnetization_scale=1.0,
    ax=None,
    dpi=600,
    cmap="magma",
    contour_color="cyan",
    contour_linewidth=1.0,
    detected_color="yellow",
    detected_linewidth=0.8,
    show_detected=True,
    show_angular_bmag=True,
    angular_color="white",
    show_points=False,
    coordinate_mode="analysis",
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
    title=None,
    save_path=None,
    **induction_kwargs,
):
    """Plot simulated magnetic induction with the saved analyzed contour overlaid.

    Parameters
    ----------
    npz_path : path-like
        One NPZ produced by ``build_simulation_histogram_directory``.
    ovf_dir : path-like, optional
        Directory containing OVF files. Required unless ``Bmag`` or ``Bx``/``By``
        arrays are supplied directly.
    magnetization_scale : float
        Scale applied to normalized OVF magnetization before calling ltempy.
    """
    import matplotlib.pyplot as plt
    from ridge_analysis import (
        _add_induction_colorwheel,
        _cielab_induction_rgba,
        _display_geometry,
        _draw_induction_quiver,
        _induction_magnitude_limits,
        _pixel_size_from_analysis_data,
        _type_label,
    )

    data = np.load(npz_path, allow_pickle=True)
    pixel_size = _pixel_size_from_analysis_data(data)
    if coordinate_mode == "physical":
        pixel_size = (pixel_size[1], pixel_size[0])
    if induction_by_frame is not None and Bx is None and By is None and Bmag is None:
        frame = _simulation_frame_from_ridge_data(data, npz_path)
        induction = _resolve_induction(induction_by_frame, frame)
        if isinstance(induction, Mapping):
            Bx = induction.get("Bx")
            By = induction.get("By")
            Bmag = induction.get("Bmag")
        else:
            Bx, By = induction[:2]
            Bmag = induction[2] if len(induction) > 2 else None
    Bx_base, By_base, Bmag_base = _prepare_overlay_induction_components(
        data,
        ovf_dir=ovf_dir,
        Bx=Bx,
        By=By,
        Bmag=Bmag,
        ridge_npz_path=npz_path,
        magnetization_scale=magnetization_scale,
        **induction_kwargs,
    )
    contour = np.asarray(data["contour_points"], dtype=float)
    Bmag_plot, contour_plot = _overlay_image_for_display(
        Bmag_base,
        contour,
        coordinate_mode=coordinate_mode,
    )
    if Bx_base is not None and By_base is not None:
        Bx_plot, _ = _overlay_image_for_display(Bx_base, contour, coordinate_mode=coordinate_mode)
        By_plot, _ = _overlay_image_for_display(By_base, contour, coordinate_mode=coordinate_mode)
    else:
        Bx_plot = None
        By_plot = None

    detected_plot = None
    if show_detected and "simulation_detected_ridge_points" in data:
        detected = np.asarray(data["simulation_detected_ridge_points"], dtype=float)
        _, detected_plot = _overlay_image_for_display(
            Bmag_base,
            detected,
            coordinate_mode=coordinate_mode,
        )
    angular_plot = None
    if show_angular_bmag and "simulation_angular_bmag_points" in data:
        angular = np.asarray(data["simulation_angular_bmag_points"], dtype=float)
        if angular.ndim == 2 and angular.shape[0] > 0:
            _, angular_plot = _overlay_image_for_display(
                Bmag_base,
                angular,
                coordinate_mode=coordinate_mode,
            )

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5), dpi=dpi)
    else:
        fig = ax.figure

    zoom_bounds = None
    if zoom_to_domain and contour_plot.size:
        xmin = max(float(np.nanmin(contour_plot[:, 0])) - zoom_margin, -0.5)
        xmax = min(float(np.nanmax(contour_plot[:, 0])) + zoom_margin, Bmag_plot.shape[1] - 0.5)
        ymin = max(float(np.nanmin(contour_plot[:, 1])) - zoom_margin, -0.5)
        ymax = min(float(np.nanmax(contour_plot[:, 1])) + zoom_margin, Bmag_plot.shape[0] - 0.5)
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

    contour_display = display["transform_points"](contour_plot)
    if detected_plot is not None and detected_plot.shape[0] >= 2:
        detected_display = display["transform_points"](detected_plot)
        ax.plot(
            detected_display[:, 0],
            detected_display[:, 1],
            color=detected_color,
            linewidth=detected_linewidth,
            linestyle="--",
            label="detected ridge",
        )
    if angular_plot is not None and angular_plot.shape[0] >= 2:
        angular_display = display["transform_points"](angular_plot)
        ax.scatter(
            angular_display[:, 0],
            angular_display[:, 1],
            s=3,
            color=angular_color,
            alpha=0.35,
            linewidths=0,
            label="angular Bmag support",
        )
    ax.plot(
        contour_display[:, 0],
        contour_display[:, 1],
        color=contour_color,
        linewidth=contour_linewidth,
        label="analyzed contour",
    )
    if show_points:
        ax.scatter(contour_display[:, 0], contour_display[:, 1], s=4, color=contour_color, alpha=0.45)

    ax.set_xlim(*display["xlim"])
    ax.set_ylim(*display["ylim"])

    if title is None:
        domain_id = _analysis_scalar(data, "simulation_domain_id", "?")
        frame = _analysis_scalar(data, "simulation_frame", "?")
        btype = _analysis_scalar(data, "bubble_type", "?")
        closed = _analysis_scalar(data, "simulation_ridge_path_closed", "?")
        title = f"Domain {domain_id}, frame {frame}, {_type_label(btype)}, closed={closed}"
    ax.set_title(title)
    unit_label = display["unit_label"]
    ax.set_xlabel(f"x ({unit_label})")
    ax.set_ylabel(f"y ({unit_label})")
    if detected_plot is not None or angular_plot is not None:
        ax.legend(loc="upper right", fontsize=8)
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
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi)
    return fig, ax


def plot_simulation_ridge_evolution_summary(
    ridge_npz_paths,
    ovf_dir=None,
    induction_by_frame=None,
    phase_by_frame=None,
    magnetization_scale=1.0,
    frame_range=None,
    index_range=None,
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
    coordinate_mode="analysis",
    real_space=True,
    real_space_unit="nm",
    image_origin="lower",
    width="double",
    figsize=None,
    dpi=600,
    phase_cmap="gray",
    clim_percentiles=(1, 99),
    phase_vmin=None,
    phase_vmax=None,
    induction_vmin=0.0,
    induction_vmax=None,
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
    overview_show_quiver=None,
    overview_quiver_count=None,
    overview_quiver_color=None,
    overview_quiver_alpha_range=None,
    overview_quiver_length_fraction=None,
    overview_quiver_width=None,
    overview_quiver_style=None,
    montage_show_quiver=None,
    montage_quiver_count=None,
    montage_quiver_color=None,
    montage_quiver_alpha_range=None,
    montage_quiver_length_fraction=None,
    montage_quiver_width=None,
    montage_quiver_style=None,
    show_colorwheel=True,
    colorwheel_scale=0.16,
    show_scalebar=True,
    scalebar_length=None,
    scalebar_color="white",
    scalebar_loc="lower left",
    scalebar_fontsize=7,
    show_axis_ticks=False,
    show_axis_labels=False,
    shared_axis_ticks=True,
    axis_tick_count=4,
    overview_wspace=0.04,
    strip_wspace=0.04,
    row_hspace=0.16,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
    phase_kwargs=None,
    induction_kwargs=None,
    title=None,
    save_path=None,
):
    """Plot simulated phase/induction evolution from simulation ridge NPZs.

    This is the simulation analogue of
    ``ridge_analysis.plot_json_object_evolution_summary``. Pass ridge-analysis
    NPZ files for one simulated domain over time. The function sorts them by
    ``simulation_frame``, uses each saved contour to center the montage panels,
    and loads/simulates matching phase and induction maps from OVF files unless
    ``phase_by_frame`` / ``induction_by_frame`` are supplied.
    """
    import matplotlib.pyplot as plt
    import ridge_analysis as ra

    phase_kwargs = {} if phase_kwargs is None else dict(phase_kwargs)
    induction_kwargs = {} if induction_kwargs is None else dict(induction_kwargs)

    paths = [Path(path) for path in np.atleast_1d(ridge_npz_paths).tolist()]
    if not paths:
        raise ValueError("ridge_npz_paths must contain at least one simulation ridge NPZ.")

    def _path_frame(path):
        with np.load(path, allow_pickle=True) as loaded:
            data = {key: loaded[key] for key in loaded.files}
        return _simulation_frame_from_ridge_data(data, path)

    paths = sorted(paths, key=lambda path: (_path_frame(path), str(path)))
    if frame_range is not None:
        lo, hi = frame_range
        paths = [
            path for path in paths
            if (lo is None or _path_frame(path) >= int(lo))
            and (hi is None or _path_frame(path) <= int(hi))
        ]
    if index_range is not None:
        start, stop = index_range
        n_paths = len(paths)
        start = 0 if start is None else int(start)
        stop = n_paths - 1 if stop is None else int(stop)
        if start < 0:
            start += n_paths
        if stop < 0:
            stop += n_paths
        start = max(start, 0)
        stop = min(stop, n_paths - 1)
        paths = paths[start:stop + 1]
    if step is not None and int(step) > 1:
        paths = paths[::int(step)]
    if max_frames is not None:
        paths = paths[:int(max_frames)]
    if not paths:
        raise ValueError("No simulation ridge NPZs remain after filtering.")

    def _contour_center(contour):
        contour = np.asarray(contour, dtype=float)
        if contour.ndim == 2 and contour.shape[0]:
            return (float(np.nanmean(contour[:, 0])), float(np.nanmean(contour[:, 1])))
        return (0.0, 0.0)

    def _panel_title(panel):
        parts = []
        if panel.get("frame") is not None:
            parts.append(f"Frame {int(panel['frame'])}")
        if panel.get("bubble_type") is not None:
            try:
                parts.append(ra._type_label(int(panel["bubble_type"])))
            except (TypeError, ValueError):
                parts.append(ra._type_label(panel["bubble_type"]))
        return " | ".join(parts) if parts else str(panel.get("ridge_path", ""))

    phase_panels = []
    induction_panels = []
    for path in paths:
        induction_panel = simulation_ridge_induction_panel(
            path,
            ovf_dir=ovf_dir,
            induction_by_frame=induction_by_frame,
            coordinate_mode=coordinate_mode,
            zoom_margin=0,
            magnetization_scale=magnetization_scale,
            glob_pattern=glob_pattern,
            frame_regex=frame_regex,
            **induction_kwargs,
        )
        data = induction_panel["ridge_data"]
        contour = np.asarray(data["contour_points"], dtype=float)
        phase_base = _prepare_overlay_phase(
            data,
            ovf_dir=ovf_dir,
            phase_by_frame=phase_by_frame,
            ridge_npz_path=path,
            magnetization_scale=magnetization_scale,
            glob_pattern=glob_pattern,
            frame_regex=frame_regex,
            **phase_kwargs,
        )
        phase_image, _ = _overlay_image_for_display(
            phase_base,
            contour,
            coordinate_mode=coordinate_mode,
        )
        center = _contour_center(induction_panel["contour"])
        pixel_size = induction_panel["pixel_size"]
        if real_space:
            side_length = float(strip_fov_size) / ra._real_space_unit_scale(real_space_unit)
            bounds = ra._bounds_from_center_real_fov(
                center,
                phase_image.shape,
                pixel_size,
                side_length,
            )
        else:
            bounds = ra._bounds_from_center(
                center,
                phase_image.shape,
                float(strip_fov_size) / 2.0,
            )

        common = {
            "record": {"object": {"type": induction_panel.get("bubble_type")}},
            "center": center,
            "bounds": bounds,
            "pixel_size": pixel_size,
            "frame": induction_panel.get("frame"),
            "domain_id": induction_panel.get("domain_id"),
            "bubble_type": induction_panel.get("bubble_type"),
            "ridge_path": path,
            "ridge_data": data,
            "contour": induction_panel["contour"],
        }
        phase_panels.append({
            **common,
            "image": phase_image,
            "Bx": None,
            "By": None,
            "Bmag": None,
            "image_path": path,
        })
        induction_panels.append({
            **common,
            "image": induction_panel["Bmag"],
            "Bx": induction_panel["Bx"],
            "By": induction_panel["By"],
            "Bmag": induction_panel["Bmag"],
            "image_path": path,
        })

    final_panel_index = int(final_record_index)
    if final_panel_index < 0:
        final_panel_index += len(phase_panels)
    final_panel_index = int(np.clip(final_panel_index, 0, len(phase_panels) - 1))
    final_phase_panel = dict(phase_panels[final_panel_index])
    final_induction_panel = dict(induction_panels[final_panel_index])
    final_center = overview_center if overview_center is not None else final_phase_panel["center"]

    effective_overview_fov_size = overview_fov_size
    if (
        not overview_full_frame
        and effective_overview_fov_size is None
        and overview_crop_half_width is None
        and strip_fov_size is not None
    ):
        effective_overview_fov_size = 4.0 * float(strip_fov_size)

    image_shape = final_phase_panel["image"].shape
    if overview_full_frame:
        overview_bounds = (-0.5, image_shape[1] - 0.5, -0.5, image_shape[0] - 0.5)
    elif effective_overview_fov_size is not None:
        if real_space:
            overview_side = float(effective_overview_fov_size) / ra._real_space_unit_scale(real_space_unit)
            overview_bounds = ra._bounds_from_center_real_fov(
                final_center,
                image_shape,
                final_phase_panel["pixel_size"],
                overview_side,
            )
        else:
            overview_bounds = ra._bounds_from_center(
                final_center,
                image_shape,
                float(effective_overview_fov_size) / 2.0,
            )
    elif overview_crop_half_width is not None:
        overview_bounds = ra._bounds_from_center(
            final_center,
            image_shape,
            overview_crop_half_width,
        )
    else:
        overview_bounds = (-0.5, image_shape[1] - 0.5, -0.5, image_shape[0] - 0.5)
    final_phase_panel["bounds"] = overview_bounds
    final_induction_panel["bounds"] = overview_bounds
    final_phase_panel["center"] = final_center
    final_induction_panel["center"] = final_center

    phase_values = [
        ra._values_in_bounds(panel["image"], panel["bounds"])
        for panel in [final_phase_panel] + phase_panels
    ]
    phase_values = [values for values in phase_values if values.size]
    if phase_values:
        phase_vmin, phase_vmax = ra._limits_from_panel_values(
            np.concatenate(phase_values),
            percentiles=clim_percentiles,
            vmin=phase_vmin,
            vmax=phase_vmax,
        )
    induction_values = [
        ra._values_in_bounds(panel["Bmag"], panel["bounds"])
        for panel in [final_induction_panel] + induction_panels
    ]
    induction_values = [values for values in induction_values if values.size]
    if induction_values:
        induction_vmin, induction_vmax = ra._limits_from_panel_values(
            np.concatenate(induction_values),
            percentiles=clim_percentiles,
            vmin=induction_vmin,
            vmax=induction_vmax,
        )

    n_strip = len(phase_panels)
    grid_cols = max(1, n_strip)
    if figsize is None:
        fig_width, _ = ra._figsize(width)
        usable_width = fig_width * 0.88
        overview_height = usable_width / 2.0
        strip_height = usable_width / max(grid_cols, 1)
        figsize = (fig_width, overview_height + 2.0 * strip_height + 0.8)

    ra.apply_prb_style()
    fig = plt.figure(figsize=figsize, dpi=dpi, constrained_layout=False)
    outer_gs = fig.add_gridspec(3, 1, height_ratios=[2.0, 1.0, 1.0], hspace=row_hspace)
    overview_gs = outer_gs[0].subgridspec(1, 2, wspace=overview_wspace)
    phase_gs = outer_gs[1].subgridspec(1, grid_cols, wspace=strip_wspace)
    induction_gs = outer_gs[2].subgridspec(1, grid_cols, wspace=strip_wspace)
    ax_phase_overview = fig.add_subplot(overview_gs[0, 0])
    ax_induction_overview = fig.add_subplot(overview_gs[0, 1])
    phase_axes = [fig.add_subplot(phase_gs[0, i]) for i in range(grid_cols)]
    induction_axes = [fig.add_subplot(induction_gs[0, i]) for i in range(grid_cols)]
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.055, top=0.95)

    strip_axis_ticks = None
    if show_axis_ticks and shared_axis_ticks and strip_fov_size is not None:
        strip_axis_ticks = ra._shared_axis_ticks(float(strip_fov_size), tick_count=axis_tick_count)
    overview_axis_ticks = None
    if (
        show_axis_ticks
        and shared_axis_ticks
        and not overview_full_frame
        and effective_overview_fov_size is not None
    ):
        overview_axis_ticks = ra._shared_axis_ticks(
            float(effective_overview_fov_size),
            tick_count=axis_tick_count,
        )
    scalebar_unit = ra._real_space_unit_label(real_space_unit) if real_space else "px"
    overview_quiver_kwargs = {
        "show_quiver": show_quiver if overview_show_quiver is None else overview_show_quiver,
        "quiver_count": quiver_count if overview_quiver_count is None else overview_quiver_count,
        "quiver_color": quiver_color if overview_quiver_color is None else overview_quiver_color,
        "quiver_alpha_range": quiver_alpha_range if overview_quiver_alpha_range is None else overview_quiver_alpha_range,
        "quiver_length_fraction": quiver_length_fraction if overview_quiver_length_fraction is None else overview_quiver_length_fraction,
        "quiver_width": quiver_width if overview_quiver_width is None else overview_quiver_width,
        "quiver_style": {**(quiver_style or {}), **(overview_quiver_style or {})},
    }
    montage_quiver_kwargs = {
        "show_quiver": show_quiver if montage_show_quiver is None else montage_show_quiver,
        "quiver_count": quiver_count if montage_quiver_count is None else montage_quiver_count,
        "quiver_color": quiver_color if montage_quiver_color is None else montage_quiver_color,
        "quiver_alpha_range": quiver_alpha_range if montage_quiver_alpha_range is None else montage_quiver_alpha_range,
        "quiver_length_fraction": quiver_length_fraction if montage_quiver_length_fraction is None else montage_quiver_length_fraction,
        "quiver_width": quiver_width if montage_quiver_width is None else montage_quiver_width,
        "quiver_style": {**(quiver_style or {}), **(montage_quiver_style or {})},
    }

    phase_overview_display = ra._draw_time_evolution_panel(
        ax_phase_overview,
        final_phase_panel,
        image_kind="phase",
        cmap=phase_cmap,
        vmin=phase_vmin,
        vmax=phase_vmax,
        real_space=real_space,
        real_space_unit=real_space_unit,
        image_origin=image_origin,
        show_axis_ticks=show_axis_ticks,
        show_axis_labels=show_axis_labels,
        axis_ticks=overview_axis_ticks,
    )
    if show_scalebar:
        ra._add_panel_scalebar(
            ax_phase_overview,
            length=scalebar_length,
            unit_label=scalebar_unit,
            color=scalebar_color,
            loc=scalebar_loc,
            fontsize=scalebar_fontsize,
        )
    induction_overview_display = ra._draw_time_evolution_panel(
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
        show_axis_ticks=show_axis_ticks,
        show_axis_labels=show_axis_labels,
        axis_ticks=overview_axis_ticks,
    )
    if show_overview_montage_box and phase_panels:
        final_strip_bounds = phase_panels[final_panel_index]["bounds"]
        ra._add_bounds_rectangle(
            ax_phase_overview,
            final_strip_bounds,
            phase_overview_display,
            edgecolor=overview_montage_box_color,
            linewidth=overview_montage_box_linewidth,
            linestyle=overview_montage_box_linestyle,
            alpha=overview_montage_box_alpha,
        )
        ra._add_bounds_rectangle(
            ax_induction_overview,
            final_strip_bounds,
            induction_overview_display,
            edgecolor=overview_montage_box_color,
            linewidth=overview_montage_box_linewidth,
            linestyle=overview_montage_box_linestyle,
            alpha=overview_montage_box_alpha,
        )
    ax_phase_overview.set_title("Phase | " + _panel_title(final_phase_panel), pad=3)
    ax_induction_overview.set_title("Magnetic induction | " + _panel_title(final_induction_panel), pad=3)

    for idx, ax in enumerate(phase_axes):
        panel = phase_panels[idx]
        ra._draw_time_evolution_panel(
            ax,
            panel,
            image_kind="phase",
            cmap=phase_cmap,
            vmin=phase_vmin,
            vmax=phase_vmax,
            real_space=real_space,
            real_space_unit=real_space_unit,
            image_origin=image_origin,
            show_axis_ticks=show_axis_ticks,
            show_axis_labels=show_axis_labels,
            axis_ticks=strip_axis_ticks,
        )
        if show_scalebar and idx == 0:
            ra._add_panel_scalebar(
                ax,
                length=scalebar_length,
                unit_label=scalebar_unit,
                color=scalebar_color,
                loc=scalebar_loc,
                fontsize=scalebar_fontsize,
            )
        ax.set_title(_panel_title(panel), pad=2)

    for idx, ax in enumerate(induction_axes):
        panel = induction_panels[idx]
        ra._draw_time_evolution_panel(
            ax,
            panel,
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
            **montage_quiver_kwargs,
            show_axis_ticks=show_axis_ticks,
            show_axis_labels=show_axis_labels,
            axis_ticks=strip_axis_ticks,
        )
        if show_scalebar and idx == 0:
            ra._add_panel_scalebar(
                ax,
                length=scalebar_length,
                unit_label=scalebar_unit,
                color=scalebar_color,
                loc=scalebar_loc,
                fontsize=scalebar_fontsize,
            )

    phase_axes[0].set_ylabel("Phase", labelpad=4)
    induction_axes[0].set_ylabel("Magnetic\ninduction", labelpad=4)

    if show_colorwheel:
        ra._add_induction_colorwheel(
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
        "paths": paths,
        "phase_panels": phase_panels,
        "induction_panels": induction_panels,
        "final_path": paths[final_panel_index],
        "final_panel_index": final_panel_index,
    }


def ovf_induction_source(
    ovf_dir,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
    cache=True,
    **induction_kwargs,
):
    """Create a cached ``frame -> {Bx, By, Bmag}`` source from an OVF directory."""
    frame_paths = discover_ovf_frames(
        ovf_dir,
        glob_pattern=glob_pattern,
        frame_regex=frame_regex,
    )
    induction_cache = {}

    def get_induction(frame):
        frame = int(frame)
        if cache and frame in induction_cache:
            return induction_cache[frame]
        if frame not in frame_paths:
            raise KeyError(f"No OVF file found for frame {frame}.")
        induction = induction_from_ovf(frame_paths[frame], **induction_kwargs)
        if cache:
            induction_cache[frame] = induction
        return induction

    get_induction.frame_paths = frame_paths
    get_induction.cache = induction_cache
    return get_induction


def analyze_simulation_domain_from_magnetization(
    h5_path,
    domain_id,
    frame=None,
    magnetization=None,
    simulator=None,
    induction=None,
    **kwargs,
):
    """Analyze one simulated domain from raw magnetization or precomputed induction."""
    if induction is None:
        if magnetization is None:
            raise ValueError("Provide either induction=(Bx, By) or a magnetization array.")
        record = load_domain_frame_masks(h5_path, domain_id, frame, mask_kinds=())
        induction = induction_from_magnetization_ltempy(
            magnetization,
            record["voxel"],
            simulator=simulator,
            **kwargs.pop("ltempy_kwargs", {}),
        )

    if isinstance(induction, Mapping):
        Bx = induction["Bx"]
        By = induction["By"]
        Bmag = induction.get("Bmag")
        if "pixel_size" in induction and "pixel_size" not in kwargs:
            kwargs["pixel_size"] = tuple(np.asarray(induction["pixel_size"], dtype=float).ravel()[:2])
    else:
        Bx, By = induction[:2]
        Bmag = induction[2] if len(induction) > 2 else None

    return analyze_simulation_domain_from_induction(
        h5_path,
        domain_id,
        frame=frame,
        Bx=Bx,
        By=By,
        Bmag=Bmag,
        **kwargs,
    )


def _resolve_induction(induction_by_frame, frame):
    if callable(induction_by_frame):
        return induction_by_frame(frame)
    if frame in induction_by_frame:
        return induction_by_frame[frame]
    if str(frame) in induction_by_frame:
        return induction_by_frame[str(frame)]
    raise KeyError(f"No induction arrays supplied for frame {frame}.")


def batch_analyze_simulation_domains(
    h5_path,
    induction_by_frame,
    domain_ids=None,
    frames=None,
    skip_failed=True,
    **kwargs,
):
    """Analyze many simulated domains using a frame-indexed induction source.

    ``induction_by_frame`` may be a callable ``frame -> (Bx, By[, Bmag])`` or a
    mapping keyed by integer/string frame numbers.
    """
    h5py = _require_h5py()
    h5_path = Path(h5_path)
    analyses = {}

    with h5py.File(h5_path, "r") as h5:
        if domain_ids is None:
            domain_ids = [
                _domain_sort_key(key)
                for key in h5.keys()
                if key.startswith("domain_")
            ]

        for domain_id in domain_ids:
            group = h5[_domain_key(domain_id)]
            saved_frames = np.asarray(group["frames"], dtype=int)
            use_frames = saved_frames if frames is None else np.intersect1d(saved_frames, frames)
            for frame in use_frames:
                try:
                    induction = _resolve_induction(induction_by_frame, int(frame))
                    result = analyze_simulation_domain_from_magnetization(
                        h5_path,
                        domain_id,
                        frame=int(frame),
                        induction=induction,
                        **kwargs,
                    )
                    if result is not None:
                        analyses[(domain_id, int(frame))] = result
                except Exception:
                    if not skip_failed:
                        raise

    return analyses


def save_simulation_ridge_analysis_files(analyses, output_dir, prefix="simulation"):
    """Save one ridge-analysis NPZ per simulated domain/frame.

    The files written by this helper are compatible with the histogram helpers
    in ``ridge_analysis.py`` because each NPZ contains the usual unprefixed
    analysis keys for one ridge/bubble.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for key, analysis in sorted(analyses.items(), key=lambda item: item[0]):
        domain_id, frame = key
        output_path = output_dir / f"{prefix}_domain_{domain_id}_frame_{frame}_ridge_analysis.npz"
        np.savez_compressed(output_path, **analysis)
        paths.append(output_path)
    return paths


def build_simulation_histogram_directory(
    h5_path,
    induction_by_frame,
    output_dir,
    domain_ids=None,
    frames=None,
    prefix="simulation",
    skip_failed=True,
    **kwargs,
):
    """Analyze simulated domains and write notebook-ready histogram NPZ files.

    This is the main convenience function for creating a separate simulation
    directory that can be passed directly to ``ridge_analysis`` histogram plots.
    By default, the downstream analysis uses the projected ``dw`` mask as the
    ridge seed and samples the supplied induction maps along that contour.
    """
    if isinstance(induction_by_frame, (str, Path)):
        return build_simulation_histogram_directory_from_ovf(
            h5_path,
            induction_by_frame,
            output_dir,
            domain_ids=domain_ids,
            frames=frames,
            prefix=prefix,
            skip_failed=skip_failed,
            **kwargs,
        )

    analyses = batch_analyze_simulation_domains(
        h5_path,
        induction_by_frame,
        domain_ids=domain_ids,
        frames=frames,
        skip_failed=skip_failed,
        **kwargs,
    )
    if not analyses:
        raise RuntimeError(
            "No simulation ridge analyses were produced. If skip_failed=True, "
            "try skip_failed=False to see the first underlying error."
        )
    return save_simulation_ridge_analysis_files(analyses, output_dir, prefix=prefix)


def build_simulation_histogram_directory_from_ovf(
    h5_path,
    ovf_dir,
    output_dir,
    domain_ids=None,
    frames=None,
    glob_pattern="m*.ovf",
    frame_regex=r"(\d+)(?=\.ovf$)",
    prefix="simulation",
    skip_failed=True,
    **kwargs,
):
    """Build notebook-ready simulation NPZs from HDF5 masks and OVF files.

    Only frames present in both the domain chronology HDF5 and the OVF directory
    are processed. The OVF file names are mapped to frame numbers using
    ``frame_regex``; the default maps ``m000123.ovf`` to frame ``123``.
    """
    ovf_frames = discover_ovf_frames(
        ovf_dir,
        glob_pattern=glob_pattern,
        frame_regex=frame_regex,
    )
    available_frames = set(hdf5_saved_frames(h5_path, domain_ids=domain_ids))
    overlap = sorted(frame for frame in ovf_frames if frame in available_frames)
    if frames is not None:
        requested_frames = {int(frame) for frame in frames}
        overlap = [frame for frame in overlap if frame in requested_frames]
    if not overlap:
        raise ValueError(
            "No overlapping frames found between the HDF5 chronology and OVF directory."
        )

    induction_kwargs = {
        key: kwargs.pop(key)
        for key in list(kwargs)
        if key
        in {
            "magnetization_scale",
            "simulator",
            "dx",
            "dy",
            "thickness",
            "z_projection",
            "transpose_axes",
            "blur_radius",
            "beam_tilt_degrees",
            "p",
        }
    }
    induction_source = ovf_induction_source(
        ovf_dir,
        glob_pattern=glob_pattern,
        frame_regex=frame_regex,
        **induction_kwargs,
    )
    return build_simulation_histogram_directory(
        h5_path,
        induction_source,
        output_dir,
        domain_ids=domain_ids,
        frames=overlap,
        prefix=prefix,
        skip_failed=skip_failed,
        **kwargs,
    )


def build_best_simulation_histogram_directory(
    h5_path,
    ovf_dir,
    output_dir,
    rotation_threshold_deg=170.0,
    stability_threshold_deg=2.0,
    stability_window=4,
    type2_transition_offset=4,
    include_never_type3=True,
    prefix="simulation",
    skip_existing=True,
    skip_missing_ovf=True,
    skip_failed=True,
    **kwargs,
):
    """Select and generate only the representative simulation ridge NPZs."""
    selection = select_best_simulation_domain_frames(
        h5_path,
        rotation_threshold_deg=rotation_threshold_deg,
        stability_threshold_deg=stability_threshold_deg,
        stability_window=stability_window,
        type2_transition_offset=type2_transition_offset,
        include_never_type3=include_never_type3,
        print_selection=True,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    available_ovf_frames = set(discover_ovf_frames(ovf_dir))
    missing_ovf_targets = [
        item for item in selection["selections"]
        if int(item["frame"]) not in available_ovf_frames
    ]
    if missing_ovf_targets:
        print("Selected simulation targets without matching OVF files:")
        for item in missing_ovf_targets:
            print(
                f"  domain {item['domain_id']}, Type {item['bubble_type']}, "
                f"frame {item['frame']}"
            )
        if not skip_missing_ovf:
            missing_frames = sorted({int(item["frame"]) for item in missing_ovf_targets})
            raise FileNotFoundError(
                "Missing OVF files for selected absolute frames: "
                + ", ".join(map(str, missing_frames))
            )

    targets_by_frame = {}
    paths = []
    for item in selection["selections"]:
        frame = int(item["frame"])
        if frame not in available_ovf_frames:
            continue
        domain_id = int(item["domain_id"])
        output_path = output_dir / (
            f"{prefix}_domain_{domain_id}_frame_{frame}_ridge_analysis.npz"
        )
        if skip_existing and output_path.exists():
            paths.append(output_path)
            continue
        targets_by_frame.setdefault(frame, []).append(domain_id)

    for frame, domain_ids in sorted(targets_by_frame.items()):
        paths.extend(
            build_simulation_histogram_directory_from_ovf(
                h5_path,
                ovf_dir,
                output_dir,
                domain_ids=sorted(set(domain_ids)),
                frames=[frame],
                prefix=prefix,
                skip_failed=skip_failed,
                **kwargs,
            )
        )
    paths = sorted(set(paths), key=str)
    print(f"Representative simulation ridge directory: {len(paths)} NPZ file(s) in {output_dir}")
    return paths


def save_simulation_ridge_analysis(analyses, output_path):
    """Save a dictionary of simulation ridge analyses to an npz archive."""
    output = {}
    for key, analysis in analyses.items():
        domain_id, frame = key
        prefix = f"domain_{domain_id}_frame_{frame}"
        for prop, values in analysis.items():
            output[f"{prefix}_{prop}"] = values
    np.savez_compressed(output_path, **output)
    return Path(output_path)
