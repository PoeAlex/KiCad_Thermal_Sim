"""
Visualization functions for ThermalSim.

This module provides Matplotlib-based plotting functions for thermal
simulation results and geometry previews.
"""

import inspect
import os
import sys
import math
import tempfile
import subprocess

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

import pcbnew


def _downsample_layer_block_max(layer, stride):
    """Downsample a 2D temperature array via hotspot-preserving block-max pooling."""
    arr = np.asarray(layer)
    if arr.dtype == np.bool_:
        rows, cols = arr.shape
        if stride <= 1 or rows == 0 or cols == 0:
            return arr.astype(np.float64)
        out_rows = (rows + stride - 1) // stride
        out_cols = (cols + stride - 1) // stride
        pad_rows = out_rows * stride - rows
        pad_cols = out_cols * stride - cols
        if pad_rows == 0 and pad_cols == 0:
            return arr.reshape(out_rows, stride, out_cols, stride).any(axis=(1, 3)).astype(np.float64)
        padded = np.zeros((out_rows * stride, out_cols * stride), dtype=bool)
        padded[:rows, :cols] = arr
        return padded.reshape(out_rows, stride, out_cols, stride).any(axis=(1, 3)).astype(np.float64)

    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = np.asarray(arr, dtype=np.float64)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    rows, cols = arr.shape
    if stride <= 1 or rows == 0 or cols == 0:
        return np.asarray(arr, dtype=np.float64)

    out_rows = (rows + stride - 1) // stride
    out_cols = (cols + stride - 1) // stride
    pad_rows = out_rows * stride - rows
    pad_cols = out_cols * stride - cols

    finite = np.isfinite(arr)
    all_finite = bool(np.all(finite))
    if all_finite and pad_rows == 0 and pad_cols == 0:
        pooled = arr.reshape(out_rows, stride, out_cols, stride).max(axis=(1, 3))
        return np.asarray(pooled, dtype=np.float64)

    padded = np.full((out_rows * stride, out_cols * stride), -np.inf, dtype=work_dtype)
    if all_finite:
        padded[:rows, :cols] = arr
    else:
        padded[:rows, :cols] = np.where(finite, arr, work_dtype(-np.inf))

    pooled = padded.reshape(out_rows, stride, out_cols, stride).max(axis=(1, 3))
    if not all_finite:
        pooled = np.where(np.isfinite(pooled), pooled, np.nan)
    return np.asarray(pooled, dtype=np.float64)


def _downsample_for_plot(layer, max_plot_dim=800):
    """Downsample a 2D array for Matplotlib imshow while preserving full-grid extent."""
    rows, cols = layer.shape[:2]
    max_axis = max(rows, cols)
    if max_axis > max_plot_dim:
        stride = int(math.ceil(max_axis / max_plot_dim))
        return _downsample_layer_block_max(layer, stride), [-0.5, cols - 0.5, rows - 0.5, -0.5]
    return layer, None


def _layer_to_json_list(layer):
    """Convert a 2D layer array into a row-major JSON-safe list rounded to 3 decimals."""
    arr = np.asarray(layer, dtype=np.float64)
    if arr.size == 0:
        return []
    finite = np.isfinite(arr)
    if np.all(finite):
        return np.round(arr, 3).ravel(order="C").tolist()

    safe = np.where(finite, arr, 0.0)
    result = np.round(safe, 3).ravel(order="C").tolist()
    non_finite_indices = np.flatnonzero(~finite.ravel(order="C")).tolist()
    for idx in non_finite_indices:
        result[idx] = None
    return result


def _layer_to_json_2d(layer, decimals=3):
    """Convert a 2D layer array into a nested 2D JSON-safe list."""
    arr = np.asarray(layer, dtype=np.float64)
    if arr.size == 0:
        return []
    finite = np.isfinite(arr)
    if np.all(finite):
        return np.round(arr, decimals).tolist()

    safe = np.where(finite, arr, 0.0)
    rounded = np.round(safe, decimals).tolist()
    rows, cols = arr.shape
    for r in range(rows):
        for c in range(cols):
            if not finite[r, c]:
                rounded[r][c] = None
    return rounded


def _get_masked_cmap(name, bad_color="#f3f4f6"):
    """Return a copy of a Matplotlib colormap with masked cells set to bad_color."""
    if hasattr(matplotlib, "colormaps"):
        cmap = matplotlib.colormaps[name].copy()
    else:
        cmap = plt.get_cmap(name).copy()
    cmap.set_bad(bad_color)
    return cmap


def _compute_active_crop_slice(arr, min_margin=8, pad_frac=0.10, area_threshold=0.60):
    """Compute bounding-box crop indices when active non-zero cells occupy <60% of the board."""
    _, rows, cols = arr.shape
    active = np.any(np.isfinite(arr) & (arr > 0.0), axis=0)
    ys, xs = np.nonzero(active)
    if ys.size == 0 or rows <= 0 or cols <= 0:
        return 0, rows, 0, cols, False

    r0, r1 = int(ys.min()), int(ys.max())
    c0, c1 = int(xs.min()), int(xs.max())
    pad_r = max(int(min_margin), int(math.ceil(pad_frac * (r1 - r0 + 1))))
    pad_c = max(int(min_margin), int(math.ceil(pad_frac * (c1 - c0 + 1))))

    cr0 = max(0, r0 - pad_r)
    cr1 = min(rows, r1 + pad_r + 1)
    cc0 = max(0, c0 - pad_c)
    cc1 = min(cols, c1 + pad_c + 1)

    full_area = rows * cols
    crop_area = (cr1 - cr0) * (cc1 - cc0)
    if full_area > 0 and crop_area < area_threshold * full_area:
        return cr0, cr1, cc0, cc1, True
    return 0, rows, 0, cols, False


def _normalize_copper_mask(copper_mask, layer_count, rows, cols):
    """Normalize an optional 2D/3D copper mask to shape (layer_count, rows, cols)."""
    if copper_mask is None:
        return None
    cm = np.asarray(copper_mask, dtype=bool)
    if cm.ndim == 2 and cm.shape == (rows, cols):
        return np.broadcast_to(cm[np.newaxis, :, :], (layer_count, rows, cols))
    if cm.ndim == 3 and cm.shape == (layer_count, rows, cols):
        return cm
    return None


def _compute_layer_p99_vmax(layer, fallback_vmax=1e-18):
    """Compute P99, Peak, colorbar vmax, and extend mode over positive finite cells."""
    finite_pos = layer[np.isfinite(layer) & (layer > 0.0)]
    if finite_pos.size == 0:
        return 0.0, 0.0, max(float(fallback_vmax), 1e-18), "neither"
    max_val = float(np.max(finite_pos))
    p99_val = float(np.percentile(finite_pos, 99.0))
    if p99_val <= 0.0:
        p99_val = max_val
    if max_val > p99_val * 1.05:
        return p99_val, max_val, max(p99_val, 1e-18), "max"
    return p99_val, max_val, max(max_val, 1e-18), "neither"


def _plot_masked_layer_with_copper(ax, plot_layer, copper_disp, cmap, vmax, extent):
    """Plot positive cells with neutral-gray masking and optional copper underlay."""
    ax.set_facecolor("#f3f4f6")
    active_disp = np.isfinite(plot_layer) & (plot_layer > 0.0)
    masked_layer = np.ma.masked_where(~active_disp, plot_layer)
    im = ax.imshow(
        masked_layer,
        cmap=cmap,
        origin="upper",
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
        extent=extent,
    )
    if copper_disp is not None:
        unexcited_copper = np.asarray(copper_disp, dtype=bool) & (~active_disp)
        if np.any(unexcited_copper):
            cu_overlay = np.ma.masked_where(
                ~unexcited_copper,
                np.ones(plot_layer.shape, dtype=np.float64),
            )
            ax.imshow(
                cu_overlay,
                cmap=ListedColormap(["#e2e8f0"]),
                origin="upper",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
                extent=extent,
            )
    return im


def build_interactive_heatmap_payload(
    T,
    amb,
    layer_names,
    res_mm,
    x_min_mm=0.0,
    y_min_mm=0.0,
    show_all=True,
    max_delta_c=250.0,
    max_dim=320,
    current_density_map=None,
    joule_loss_map=None,
):
    """
    Build a JSON-safe payload for the interactive HTML heatmap viewer.

    Parameters
    ----------
    T : np.ndarray
        Temperature array, shape (layers, rows, cols).
    amb : float
        Ambient temperature in degrees Celsius.
    layer_names : list of str
        Names for each layer.
    res_mm : float
        Grid resolution in millimeters.
    x_min_mm : float, optional
        Minimum x coordinate of the simulated area in millimeters.
    y_min_mm : float, optional
        Minimum y coordinate of the simulated area in millimeters.
    show_all : bool, optional
        Whether all layers are visible in the interactive viewer.
    max_delta_c : float, optional
        Maximum color scale range above ambient.
    max_dim : int or None, optional
        Maximum grid dimension along the longer axis before hotspot-preserving
        block-max downsampling is applied. Defaults to 320. Set to None or <= 0
        to disable downsampling.
    current_density_map : np.ndarray, optional
        Optional current density array of shape ``(layers, rows, cols)`` in A/mm^2.
    joule_loss_map : np.ndarray, optional
        Optional Joule loss array of shape ``(layers, rows, cols)`` in W/cell.

    Returns
    -------
    dict
        JSON-safe payload for the HTML report viewer.
    """
    T = np.asarray(T)
    if T.ndim != 3:
        raise ValueError("Temperature array T must have shape (layers, rows, cols)")

    layer_count, rows, cols = T.shape
    if show_all or layer_count <= 1:
        visible_indices = list(range(layer_count))
    else:
        visible_indices = sorted({0, layer_count - 1})

    finite_mask = np.isfinite(T)
    if np.any(finite_mask):
        vmax = float(np.max(T[finite_mask]))
    else:
        vmax = float(amb)
    vmax = min(vmax, float(amb) + float(max_delta_c))
    vmax = max(vmax, float(amb))

    max_axis = max(rows, cols)
    if max_dim is not None and int(max_dim) > 0 and max_axis > int(max_dim):
        stride = int(math.ceil(max_axis / int(max_dim)))
    else:
        stride = 1
    downsampled = stride > 1

    orig_res_mm = float(res_mm)
    display_res_mm = orig_res_mm * stride

    def _layer_name(index):
        if index < len(layer_names):
            return str(layer_names[index])
        if index == 0:
            return "Top (F.Cu)"
        if index == layer_count - 1:
            return "Bottom (B.Cu)"
        return f"Inner {index}"

    layers = []
    for index in visible_indices:
        layer = np.asarray(T[index], dtype=np.float64)
        finite_layer = np.isfinite(layer)
        if np.any(finite_layer):
            layer_min = float(np.min(layer[finite_layer]))
            layer_max = float(np.max(layer[finite_layer]))
        else:
            layer_min = float(amb)
            layer_max = float(amb)
        display_layer = _downsample_layer_block_max(layer, stride) if downsampled else layer
        disp_rows, disp_cols = display_layer.shape
        flat_data = _layer_to_json_list(display_layer)
        layers.append({
            "index": int(index),
            "name": _layer_name(index),
            "rows": int(disp_rows),
            "cols": int(disp_cols),
            "min_c": round(layer_min, 3),
            "max_c": round(layer_max, 3),
            "data": flat_data,
        })

    payload = {
        "ambient_c": round(float(amb), 3),
        "vmin_c": round(float(amb), 3),
        "vmax_c": round(vmax, 3),
        "res_mm": round(display_res_mm, 6),
        "original_res_mm": round(orig_res_mm, 6),
        "x_min_mm": round(float(x_min_mm), 6),
        "y_min_mm": round(float(y_min_mm), 6),
        "original_rows": int(rows),
        "original_cols": int(cols),
        "downsample_stride": int(stride),
        "downsampled": bool(downsampled),
        "visible_layer_indices": visible_indices,
        "layers": layers,
    }

    if current_density_map is not None:
        j_arr = np.asarray(current_density_map)
        if not np.issubdtype(j_arr.dtype, np.floating):
            j_arr = np.asarray(j_arr, dtype=np.float64)
        if j_arr.ndim == 2:
            j_arr = j_arr[np.newaxis, :, :]
        if j_arr.shape == (layer_count, rows, cols):
            j_nz = j_arr[np.isfinite(j_arr) & (j_arr > 0.0)]
            j_max = float(np.max(j_nz)) if j_nz.size > 0 else 0.0
            j_p99 = float(np.percentile(j_nz, 99.0)) if j_nz.size > 0 else 0.0
            if j_p99 <= 0.0:
                j_p99 = j_max
            j_layers = []
            for index in visible_indices:
                j_layer = j_arr[index]
                disp_j = _downsample_layer_block_max(j_layer, stride) if downsampled else j_layer
                j_layers.append(_layer_to_json_2d(disp_j, decimals=3))
            payload["current_density_layers"] = j_layers
            payload["current_density_p99"] = round(j_p99, 4)
            payload["current_density_max"] = round(j_max, 4)

    if joule_loss_map is not None:
        q_arr = np.asarray(joule_loss_map)
        if not np.issubdtype(q_arr.dtype, np.floating):
            q_arr = np.asarray(q_arr, dtype=np.float64)
        if q_arr.ndim == 1 and q_arr.size == layer_count * rows * cols:
            q_arr = q_arr.reshape((layer_count, rows, cols))
        elif q_arr.ndim == 2:
            q_arr = q_arr[np.newaxis, :, :]
        if q_arr.shape == (layer_count, rows, cols):
            cell_area_mm2 = max(orig_res_mm * orig_res_mm, 1e-9)
            scale_mw_mm2 = 1000.0 / cell_area_mm2
            q_nz = q_arr[np.isfinite(q_arr) & (q_arr > 0.0)]
            q_max = float(np.max(q_nz)) * scale_mw_mm2 if q_nz.size > 0 else 0.0
            q_p99 = float(np.percentile(q_nz, 99.0)) * scale_mw_mm2 if q_nz.size > 0 else 0.0
            if q_p99 <= 0.0:
                q_p99 = q_max
            q_layers = []
            for index in visible_indices:
                q_layer = q_arr[index]
                disp_q = _downsample_layer_block_max(q_layer, stride) if downsampled else np.asarray(q_layer, dtype=np.float64)
                q_layers.append(_layer_to_json_2d(disp_q * scale_mw_mm2, decimals=4))
            payload["joule_loss_layers"] = q_layers
            payload["joule_loss_p99"] = round(q_p99, 4)
            payload["joule_loss_max"] = round(q_max, 4)

    return payload


def save_stackup_plot(T, H, amb, layer_names, fname, t_elapsed=None):
    """
    Save a multi-layer temperature plot to file.

    Parameters
    ----------
    T : np.ndarray
        Temperature array, shape (layers, rows, cols).
    H : np.ndarray
        Heatsink mask, shape (rows, cols).
    amb : float
        Ambient temperature for color scale minimum.
    layer_names : list of str
        Names for each layer.
    fname : str
        Output filename.
    t_elapsed : float, optional
        Elapsed simulation time for title annotation.
    """
    vmax = np.max(T)
    if vmax > amb + 250:
        vmax = amb + 250

    count = len(T)
    if count == 1:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        axes = [ax]
    elif count == 2:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes = axes.flatten()
    else:
        cols_grid = 2
        rows_grid = math.ceil(count / 2)
        fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(12, 4 * rows_grid))
        axes = axes.flatten()

    labels = []
    for i in range(count):
        if i < len(layer_names):
            labels.append(layer_names[i])
        elif i == 0:
            labels.append("Top (F.Cu)")
        elif i == count - 1:
            labels.append("Bottom (B.Cu)")
        else:
            labels.append(f"Inner {i}")

    for i in range(count):
        if i >= len(axes):
            break
        ax = axes[i]
        name = labels[i]
        max_temp = np.max(T[i])
        if t_elapsed is not None:
            ax.set_title(f"{name} - t = {t_elapsed:.1f} s - Max: {max_temp:.1f}C")
        else:
            ax.set_title(f"{name} - Max: {max_temp:.1f}C")
        plot_layer, extent = _downsample_for_plot(T[i])
        im = ax.imshow(
            plot_layer, cmap='inferno', origin='upper',
            vmin=amb, vmax=vmax, interpolation='bilinear', extent=extent
        )
        plt.colorbar(im, ax=ax)
        ax.axis('off')
        if i == count - 1 and np.max(H) > 0:
            ax.contour(H, levels=[0.5], colors='white', linewidths=2, linestyles='--')

    for j in range(count, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()


def save_snapshot(T, H, amb, layer_names, idx, t_elapsed, out_dir=None):
    """
    Save a time-series snapshot to file.

    Parameters
    ----------
    T : np.ndarray
        Temperature array, shape (layers, rows, cols).
    H : np.ndarray
        Heatsink mask.
    amb : float
        Ambient temperature.
    layer_names : list of str
        Layer names.
    idx : int
        Snapshot index number.
    t_elapsed : float
        Elapsed simulation time.
    out_dir : str, optional
        Output directory. Defaults to module directory.

    Returns
    -------
    str
        Path to saved snapshot file.
    """
    out_dir = out_dir or os.path.dirname(__file__)
    try:
        os.makedirs(out_dir, exist_ok=True)
        fname = os.path.join(out_dir, f"snap_{idx:02d}_t{t_elapsed:.1f}.png")
        save_stackup_plot(T, H, amb, layer_names, fname, t_elapsed=t_elapsed)
        return fname
    except Exception:
        tmp = tempfile.gettempdir()
        fname = os.path.join(tmp, f"snap_{idx:02d}_t{t_elapsed:.1f}.png")
        save_stackup_plot(T, H, amb, layer_names, fname, t_elapsed=t_elapsed)
        return fname


def save_joule_loss_map(
    q_joule,
    layer_count=None,
    rows=None,
    cols=None,
    layer_names=None,
    x_min_mm=0.0,
    y_min_mm=0.0,
    res_mm=1.0,
    electrical_summary=None,
    out_dir=None,
    copper_mask=None,
):
    """
    Save a per-layer Joule-loss map for current-path diagnostics.

    Parameters
    ----------
    q_joule : np.ndarray
        Flattened or 3D Joule heat source vector in watts per thermal node.
    layer_count : int, optional
        Number of copper layers.
    rows, cols : int, optional
        Grid dimensions.
    layer_names : list of str, optional
        Names for each layer.
    x_min_mm, y_min_mm : float, optional
        Grid origin in millimeters.
    res_mm : float, optional
        Grid resolution in millimeters.
    electrical_summary : dict, optional
        Current-path diagnostics containing terminal positions.
    out_dir : str, optional
        Output directory.
    copper_mask : np.ndarray, optional
        Optional boolean copper mask of shape ``(layers, rows, cols)`` or ``(rows, cols)``.

    Returns
    -------
    str or None
        Path to saved image, or None when no Joule data is available.
    """
    if q_joule is None:
        return None
    q_arr = np.asarray(q_joule)
    if not np.issubdtype(q_arr.dtype, np.floating):
        q_arr = np.asarray(q_arr, dtype=np.float64)
    if layer_names is None and isinstance(layer_count, (list, tuple)):
        layer_names = list(layer_count)
        layer_count = None
    if q_arr.ndim == 3 and (layer_count is None or rows is None or cols is None):
        layer_count, rows, cols = q_arr.shape
    if layer_count is None or rows is None or cols is None:
        return None
    layer_count = int(layer_count)
    rows = int(rows)
    cols = int(cols)
    expected = layer_count * rows * cols
    if q_arr.size != expected or expected <= 0:
        return None
    layer_names = list(layer_names) if layer_names is not None else []
    res_mm_val = 1.0 if res_mm is None else float(res_mm)

    q_layers = q_arr.reshape((layer_count, rows, cols))
    if not np.any(np.isfinite(q_layers)) or float(np.nanmax(q_layers)) <= 0.0:
        return None

    out_dir = out_dir or os.path.dirname(__file__)
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, "joule_loss_map.png")

    cm_norm = _normalize_copper_mask(copper_mask, layer_count, rows, cols)
    cr0, cr1, cc0, cc1, cropped = _compute_active_crop_slice(q_layers)
    q_view = q_layers[:, cr0:cr1, cc0:cc1]
    cm_view = cm_norm[:, cr0:cr1, cc0:cc1] if cm_norm is not None else None
    crop_rows, crop_cols = q_view.shape[1], q_view.shape[2]

    nz_global = q_view[np.isfinite(q_view) & (q_view > 0.0)]
    global_p99 = float(np.percentile(nz_global, 99.0)) if nz_global.size > 0 else 1e-18

    count = layer_count
    if count == 1:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        axes = [ax]
    elif count == 2:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes = axes.flatten()
    else:
        cols_grid = 2
        rows_grid = math.ceil(count / 2)
        fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(12, 4 * rows_grid))
        axes = axes.flatten()

    terminals = []
    for net in (electrical_summary or {}).get("nets", []) or []:
        terminals.extend(net.get("terminal_diagnostics", []) or [])

    cmap = _get_masked_cmap("magma", "#f3f4f6")
    for i in range(count):
        ax = axes[i]
        name = layer_names[i] if i < len(layer_names) else f"Layer {i}"
        layer = q_view[i]
        plot_layer, extent = _downsample_for_plot(layer)
        copper_disp = None
        if cm_view is not None:
            cm_layer = cm_view[i]
            if extent is not None:
                stride = int(math.ceil(max(crop_rows, crop_cols) / 800))
                copper_disp = _downsample_layer_block_max(cm_layer.astype(np.float64), stride) > 0.0
            else:
                copper_disp = cm_layer

        p99_l, max_l, vmax_l, extend_mode = _compute_layer_p99_vmax(layer, fallback_vmax=global_p99)
        im = _plot_masked_layer_with_copper(ax, plot_layer, copper_disp, cmap, vmax_l, extent)
        p99_mw = p99_l * 1e3
        max_mw = max_l * 1e3
        ax.set_title(f"{name} Joule Loss — P99: {p99_mw:.3f} | Peak: {max_mw:.3f} mW/cell")
        for term in terminals:
            term_layer = str(term.get("layer", ""))
            if term_layer not in (name, "All copper (PTH)", "All copper"):
                continue
            try:
                col = (float(term["x_mm"]) - float(x_min_mm)) / res_mm_val - cc0
                row = (float(term["y_mm"]) - float(y_min_mm)) / res_mm_val - cr0
            except Exception:
                continue
            if col < -2.0 or col > crop_cols + 2.0 or row < -2.0 or row > crop_rows + 2.0:
                continue
            current = float(term.get("current_a", 0.0) or 0.0)
            marker = "^" if current >= 0.0 else "v"
            color = "#e31a1c" if current >= 0.0 else "#1f78b4"
            ax.scatter([col], [row], marker=marker, s=52, c=color, edgecolors="white", linewidths=0.8, zorder=5)
            ax.text(
                col + 1.5,
                row + 1.5,
                str(term.get("name", "")),
                color="#0f172a",
                fontsize=7,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none"),
                zorder=6,
            )
        plt.colorbar(im, ax=ax, label="Cell loss (W)", extend=extend_mode)
        ax.axis("off")

    for j in range(count, len(axes)):
        axes[j].axis("off")

    if cropped:
        fig.suptitle(
            f"Joule Loss (cropped to active path: {crop_rows}x{crop_cols} of {rows}x{cols} cells)",
            fontsize=10,
        )
        plt.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    return output_file


def save_current_density_map(current_density_map, layer_names, out_dir=None, copper_mask=None):
    """
    Save a per-layer DC current-density map (A/mm^2) with peak-preserving pooling.

    Parameters
    ----------
    current_density_map : np.ndarray
        3D current density array of shape ``(layers, rows, cols)`` in A/mm^2.
    layer_names : list of str
        Names for each copper layer.
    out_dir : str, optional
        Output directory. Defaults to module directory.
    copper_mask : np.ndarray, optional
        Optional boolean copper mask of shape ``(layers, rows, cols)`` or ``(rows, cols)``.

    Returns
    -------
    str or None
        Path to saved ``current_density.png`` image, or None when no valid
        non-zero current density data is available.
    """
    if current_density_map is None:
        return None
    j_arr = np.asarray(current_density_map)
    if not np.issubdtype(j_arr.dtype, np.floating):
        j_arr = np.asarray(j_arr, dtype=np.float64)
    if j_arr.ndim == 2:
        j_arr = j_arr[np.newaxis, :, :]
    if j_arr.ndim != 3 or j_arr.size <= 0:
        return None
    finite_mask = np.isfinite(j_arr)
    if not np.any(finite_mask):
        return None
    vmax_global = float(np.nanmax(j_arr))
    if vmax_global <= 0.0:
        return None

    layer_count, rows, cols = int(j_arr.shape[0]), int(j_arr.shape[1]), int(j_arr.shape[2])
    out_dir = out_dir or os.path.dirname(__file__)
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, "current_density.png")

    cm_norm = _normalize_copper_mask(copper_mask, layer_count, rows, cols)
    cr0, cr1, cc0, cc1, cropped = _compute_active_crop_slice(j_arr)
    j_view = j_arr[:, cr0:cr1, cc0:cc1]
    cm_view = cm_norm[:, cr0:cr1, cc0:cc1] if cm_norm is not None else None
    crop_rows, crop_cols = j_view.shape[1], j_view.shape[2]

    nz_global = j_view[np.isfinite(j_view) & (j_view > 0.0)]
    global_p99 = float(np.percentile(nz_global, 99.0)) if nz_global.size > 0 else vmax_global

    if layer_count == 1:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        axes = [ax]
    elif layer_count == 2:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes = axes.flatten()
    else:
        cols_grid = 2
        rows_grid = math.ceil(layer_count / 2)
        fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(12, 4 * rows_grid))
        axes = axes.flatten()

    cmap = _get_masked_cmap("plasma", "#f3f4f6")
    for i in range(layer_count):
        ax = axes[i]
        name = layer_names[i] if i < len(layer_names) else f"Layer {i}"
        layer = j_view[i]
        plot_layer, extent = _downsample_for_plot(layer)
        copper_disp = None
        if cm_view is not None:
            cm_layer = cm_view[i]
            if extent is not None:
                stride = int(math.ceil(max(crop_rows, crop_cols) / 800))
                copper_disp = _downsample_layer_block_max(cm_layer.astype(np.float64), stride) > 0.0
            else:
                copper_disp = cm_layer

        p99_l, max_l, vmax_l, extend_mode = _compute_layer_p99_vmax(layer, fallback_vmax=global_p99)
        im = _plot_masked_layer_with_copper(ax, plot_layer, copper_disp, cmap, vmax_l, extent)
        ax.set_title(f"{name} Current Density — P99: {p99_l:.2f} | Peak: {max_l:.2f} A/mm^2")
        plt.colorbar(im, ax=ax, label="Current density (A/mm^2)", extend=extend_mode)
        ax.axis("off")

    for j in range(layer_count, len(axes)):
        axes[j].axis("off")

    if cropped:
        fig.suptitle(
            f"Current Density (cropped to active path: {crop_rows}x{crop_cols} of {rows}x{cols} cells)",
            fontsize=10,
        )
        plt.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    return output_file


def show_results_top_bot(T, H, amb, open_file=True, t_elapsed=None, out_dir=None):
    """
    Save and optionally display top/bottom layer temperature results.

    Parameters
    ----------
    T : np.ndarray
        Temperature array, shape (layers, rows, cols).
    H : np.ndarray
        Heatsink mask.
    amb : float
        Ambient temperature.
    open_file : bool, optional
        Whether to open the file in default viewer.
    t_elapsed : float, optional
        Elapsed simulation time for annotation.
    out_dir : str, optional
        Output directory.

    Returns
    -------
    str
        Path to saved file.
    """
    out_dir = out_dir or os.path.dirname(__file__)
    output_file = os.path.join(out_dir, "thermal_final.png")
    vmax = np.max(T)
    if vmax > amb + 250:
        vmax = amb + 250

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    time_label = f"t = {t_elapsed:.1f} s - " if t_elapsed is not None else ""
    ax1.set_title(f"TOP Layer ({time_label}Max: {np.max(T[0]):.1f} C)")
    top_plot, top_extent = _downsample_for_plot(T[0])
    im1 = ax1.imshow(
        top_plot, cmap='inferno', origin='upper',
        vmin=amb, vmax=vmax, interpolation='bilinear', extent=top_extent
    )
    plt.colorbar(im1, ax=ax1)
    ax2.set_title(f"BOTTOM Layer ({time_label}Max: {np.max(T[-1]):.1f} C)")
    bot_plot, bot_extent = _downsample_for_plot(T[-1])
    im2 = ax2.imshow(
        bot_plot, cmap='inferno', origin='upper',
        vmin=amb, vmax=vmax, interpolation='bilinear', extent=bot_extent
    )
    plt.colorbar(im2, ax=ax2)
    if np.max(H) > 0:
        ax2.contour(H, levels=[0.5], colors='white', linewidths=2, linestyles='--')
    plt.tight_layout()
    plt.savefig(output_file)
    plt.close()

    if open_file:
        _open_file(output_file)
    return output_file


def show_results_all_layers(T, H, amb, layer_names, open_file=True, t_elapsed=None, out_dir=None):
    """
    Save and optionally display all-layer temperature results.

    Parameters
    ----------
    T : np.ndarray
        Temperature array, shape (layers, rows, cols).
    H : np.ndarray
        Heatsink mask.
    amb : float
        Ambient temperature.
    layer_names : list of str
        Names for each layer.
    open_file : bool, optional
        Whether to open the file in default viewer.
    t_elapsed : float, optional
        Elapsed simulation time for annotation.
    out_dir : str, optional
        Output directory.

    Returns
    -------
    str
        Path to saved file.
    """
    out_dir = out_dir or os.path.dirname(__file__)
    output_file = os.path.join(out_dir, "thermal_stackup.png")
    vmax = np.max(T)
    if vmax > amb + 250:
        vmax = amb + 250

    count = len(T)
    if count == 1:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        axes = [ax]
    elif count == 2:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes = axes.flatten()
    else:
        cols_grid = 2
        rows_grid = math.ceil(count / 2)
        fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(12, 4 * rows_grid))
        axes = axes.flatten()

    labels = []
    for i in range(count):
        if i < len(layer_names):
            labels.append(layer_names[i])
        elif i == 0:
            labels.append("Top (F.Cu)")
        elif i == count - 1:
            labels.append("Bottom (B.Cu)")
        else:
            labels.append(f"Inner {i}")

    for i in range(count):
        if i >= len(axes):
            break
        ax = axes[i]
        name = labels[i]
        max_temp = np.max(T[i])
        time_label = f"t = {t_elapsed:.1f} s - " if t_elapsed is not None else ""
        ax.set_title(f"{name} - {time_label}Max: {max_temp:.1f}C")
        plot_layer, extent = _downsample_for_plot(T[i])
        im = ax.imshow(
            plot_layer, cmap='inferno', origin='upper',
            vmin=amb, vmax=vmax, interpolation='bilinear', extent=extent
        )
        plt.colorbar(im, ax=ax)
        ax.axis('off')
        if i == count - 1 and np.max(H) > 0:
            ax.contour(H, levels=[0.5], colors='white', linewidths=2, linestyles='--')

    for j in range(count, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()

    if open_file:
        _open_file(output_file)
    return output_file


def save_preview_image(
    board,
    copper_ids,
    bbox,
    pads_list,
    settings,
    layer_names,
    stack_info,
    get_pad_pixels_func,
    create_maps_func,
    derive_stackup_func,
    open_file=False,
    out_dir=None,
    geometry_state=None,
    grid_spec=None,
):
    """
    Save a geometry preview image showing copper, vias, and heat sources.

    Parameters
    ----------
    board : pcbnew.BOARD
        The KiCad board object.
    copper_ids : list of int
        Copper layer IDs in stackup order.
    bbox : pcbnew.EDA_RECT
        Board bounding box.
    pads_list : list
        List of selected pad objects.
    settings : dict
        Simulation settings.
    layer_names : list of str
        Names of copper layers.
    stack_info : dict
        Stackup information from parser.
    get_pad_pixels_func : callable
        Function to get pad pixel coordinates.
    create_maps_func : callable
        Function to create conductivity maps.
    derive_stackup_func : callable
        Function to derive stackup thicknesses.
    open_file : bool, optional
        Whether to open the file in default viewer.
    out_dir : str, optional
        Output directory.

    Returns
    -------
    str or None
        Path to saved file, or None if failed.
    """
    if not board or not bbox:
        return None

    if grid_spec is None:
        res = settings['res']
        w_mm = bbox.GetWidth() * 1e-6
        h_mm = bbox.GetHeight() * 1e-6
        x_min = bbox.GetX() * 1e-6
        y_min = bbox.GetY() * 1e-6
        cols = max(1, int(math.ceil(w_mm / res - 1e-9)))
        rows = max(1, int(math.ceil(h_mm / res - 1e-9)))
    else:
        res = float(grid_spec.actual_res_mm)
        x_min = float(grid_spec.x_min_mm)
        y_min = float(grid_spec.y_min_mm)
        rows = int(grid_spec.rows)
        cols = int(grid_spec.cols)

    # Physics constants for mapping
    k_fr4_rel = 1.0
    k_cu_rel = 400.0
    ref_cu_thick_m = 35e-6
    layer_count = len(copper_ids)

    stackup_derived = derive_stackup_func(board, copper_ids, stack_info, settings)
    cu_thick_m = [max(1e-9, th * 1e-3) for th in stackup_derived["copper_thickness_mm_used"]]
    k_cu_layers = [k_cu_rel * (th / ref_cu_thick_m) for th in cu_thick_m]

    try:
        if geometry_state is None:
            raw_plating = settings.get("via_plating_um")
            via_plating_um = max(5.0, min(100.0, 25.0 if raw_plating is None else float(raw_plating)))
            raw_fill = str(settings.get("via_fill", "plated") or "plated").strip().lower().replace("-", "_")
            via_fill = "copper" if raw_fill in {"copper", "copper_filled"} else "plated"
            extra_kwargs = {}
            try:
                params = inspect.signature(create_maps_func).parameters
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                for k_name, k_val in (
                    ("via_plating_um", via_plating_um),
                    ("via_fill", via_fill),
                    ("k_cu", 390.0),
                    ("k_fr4", 0.3),
                ):
                    if accepts_var_kw or k_name in params:
                        extra_kwargs[k_name] = k_val
            except (TypeError, ValueError):
                pass
            K, V_map, H_map = create_maps_func(
                board, copper_ids, rows, cols, x_min, y_min, res,
                settings, k_fr4_rel, k_cu_layers, 1300.0, pads_list,
                **extra_kwargs
            )
        else:
            K = None
            copper_masks = geometry_state.copper_mask
            via_map_3d = getattr(geometry_state, "via_map_3d", None)
            V_map = via_map_3d if via_map_3d is not None else geometry_state.via_map
            H_map = geometry_state.heatsink_mask

        out_dir = out_dir or settings.get('output_dir') or os.path.dirname(__file__)
        if not os.path.isdir(out_dir):
            out_dir = os.path.dirname(__file__)
        output_file = os.path.join(out_dir, "thermal_preview.png")
        count = len(K) if K is not None else len(copper_masks)
        cols_grid = 2
        rows_grid = math.ceil(count / 2)

        fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(12, 4 * rows_grid), squeeze=False)
        axes = axes.flatten()
        area_summary = str(settings.get("_preview_area_summary", "") or "")
        if area_summary:
            prefix = "Limited simulation area" if settings.get("_preview_area_limited") else "Full simulation area"
            fig.suptitle(f"{prefix}: {area_summary}", fontsize=11)

        # Build pad masks per layer
        from .geometry_mapper import get_pad_copper_layer_indices

        pad_masks = [np.zeros((rows, cols), dtype=bool) for _ in range(count)]
        pad_labels = []
        label_limit = 10
        lid_to_idx = {lid: idx for idx, lid in enumerate(copper_ids)}
        npth_attrib = getattr(pcbnew, "PAD_ATTRIB_NPTH", None)
        try:
            px_params = inspect.signature(get_pad_pixels_func).parameters
            px_accepts_layer_id = (
                "layer_id" in px_params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in px_params.values())
            )
        except (TypeError, ValueError):
            px_accepts_layer_id = False

        for pad in pads_list or []:
            try:
                if npth_attrib is not None and pad.GetAttribute() == npth_attrib:
                    continue
            except Exception:
                pass
            target_indices = [
                idx for idx in get_pad_copper_layer_indices(pad, copper_ids, lid_to_idx)
                if 0 <= idx < count
            ]
            if not target_indices and count > 0:
                pad_lid = pad.GetLayer()
                if pad_lid in lid_to_idx and 0 <= lid_to_idx[pad_lid] < count:
                    target_indices = [lid_to_idx[pad_lid]]
                else:
                    try:
                        lname = str(board.GetLayerName(pad_lid)).upper()
                    except Exception:
                        lname = ""
                    target_indices = [count - 1 if ("B." in lname or "BOT" in lname) else 0]

            any_pixels = False
            for idx in target_indices:
                if px_accepts_layer_id and idx < len(copper_ids):
                    pixels = get_pad_pixels_func(
                        pad, rows, cols, x_min, y_min, res, layer_id=copper_ids[idx]
                    )
                else:
                    pixels = get_pad_pixels_func(pad, rows, cols, x_min, y_min, res)
                if pixels:
                    any_pixels = True
                    for r, c in pixels:
                        if 0 <= r < rows and 0 <= c < cols:
                            pad_masks[idx][r, c] = True
            if any_pixels and target_indices and len(pad_labels) < label_limit:
                try:
                    pos = pad.GetPosition()
                    cx = int((pos.x * 1e-6 - x_min) / res)
                    cy = int((pos.y * 1e-6 - y_min) / res)
                except Exception:
                    cx, cy = None, None
                if cx is not None and cy is not None:
                    label = pad.GetNumber() if hasattr(pad, "GetNumber") else ""
                    pad_labels.append((target_indices[0], cx, cy, label))

        max_axis = max(rows, cols)
        stride = int(math.ceil(max_axis / 800)) if max_axis > 800 else 1
        extent = [-0.5, cols - 0.5, rows - 0.5, -0.5] if stride > 1 else None

        for i in range(count):
            ax = axes[i]
            name = layer_names[i] if i < len(layer_names) else f"Layer {i}"
            ax.set_title(f"Preview: {name}")

            # Show copper as a mask overlay
            copper_mask = (K[i] > k_fr4_rel) if K is not None else copper_masks[i].astype(bool, copy=False)
            copper_disp = (_downsample_layer_block_max(copper_mask, stride) > 0) if stride > 1 else copper_mask
            ax.imshow(copper_disp, cmap='Greens', origin='upper', interpolation='none', alpha=0.35, extent=extent)

            # Heatsink overlay (board-level)
            if settings.get('use_heatsink'):
                is_bottom = (i == count - 1) or (name == "B.Cu")
                if is_bottom:
                    h_disp = _downsample_layer_block_max(H_map, stride) if stride > 1 else H_map
                    ax.imshow(
                        np.ma.masked_where(h_disp <= 0, h_disp),
                        cmap='Blues', origin='upper', interpolation='none', alpha=0.45, extent=extent
                    )

            # Overlay vias in red (supports both 2D and 3D gap-indexed V_map)
            v_arr = np.asarray(V_map)
            if v_arr.ndim == 3 and v_arr.shape[0] > 0:
                if i == 0:
                    v_layer = v_arr[0]
                elif i >= v_arr.shape[0]:
                    v_layer = v_arr[-1]
                else:
                    v_layer = np.maximum(v_arr[i - 1], v_arr[i])
            else:
                v_layer = v_arr
            v_mask = v_layer > 1.0
            if np.any(v_mask):
                v_disp = (_downsample_layer_block_max(v_mask, stride) > 0) if stride > 1 else v_mask
                ax.imshow(
                    np.ma.masked_where(~v_disp, v_disp),
                    cmap='Reds', origin='upper', alpha=0.5, interpolation='none', extent=extent
                )

            # Overlay pads (heat sources)
            pad_mask = pad_masks[i]
            if np.any(pad_mask):
                pad_disp = (_downsample_layer_block_max(pad_mask, stride) > 0) if stride > 1 else pad_mask
                ax.imshow(
                    np.ma.masked_where(~pad_disp, pad_disp),
                    cmap='autumn', origin='upper', alpha=0.6, interpolation='none', extent=extent
                )
                for layer_idx, cx, cy, label in pad_labels:
                    if layer_idx == i:
                        ax.text(cx, cy, str(label), color='black', fontsize=8, ha='center', va='center')

            if settings.get("_preview_area_limited"):
                ax.add_patch(Rectangle(
                    (-0.5, -0.5), cols, rows,
                    fill=False, edgecolor="#d62728", linewidth=1.5,
                ))

            ax.axis('off')

        for j in range(count, len(axes)):
            axes[j].axis('off')

        plt.tight_layout(rect=(0, 0, 1, 0.96) if area_summary else None)
        plt.savefig(output_file, dpi=120)
        plt.close()

        if open_file:
            _open_file(output_file)
        return output_file

    except Exception:
        return None


def _open_file(filepath):
    """
    Open a file in the system default viewer.

    Parameters
    ----------
    filepath : str
        Path to the file to open.
    """
    try:
        if sys.platform == 'win32':
            os.startfile(filepath)
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', filepath])
        else:
            subprocess.Popen(['xdg-open', filepath])
    except Exception:
        pass
