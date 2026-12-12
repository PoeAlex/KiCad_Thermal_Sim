"""Shared zero-GUI simulation setup, grid, cost, stackup, and power helpers.

This module is the single source of truth for board-geometry estimation,
grid policy/coarsening, calibrated solver cost estimation, stackup thickness
derivation, capacity assembly, and sparse pad power distribution shared by
``thermal_plugin.py`` and ``headless_api.py``.

No GUI or ``wx`` modules may be imported here.
"""

import inspect
from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pcbnew

from .indexed_grid import INDEXED_AVAILABLE
from .capabilities import HAS_NATIVE_COMPACT, HAS_NATIVE_MG
from .electrical_solver import (
    CurrentTerminal,
    net_key_from_obj,
    net_key_from_values,
)
from .geometry_mapper import (
    get_pad_copper_layer_indices,
    get_pad_power_indices,
)
from .thermal_solver import (
    HeatsinkModel,
    JunctionCoupling,
    SparsePowerVector,
    compute_heatsink_capacity_j_k,
    normalize_environment_mode,
)
from .workflow import AreaEstimate, GridEstimate

GRID_DETAIL_PRESETS: Dict[str, Tuple[int, int]] = {
    "fast": (1_000_000, 850_000),
    "balanced": (3_000_000, 2_550_000),
    "detailed": (8_000_000, 6_800_000),
    "very_detailed": (16_000_000, 13_600_000),
}
DEFAULT_GRID_DETAIL = "balanced"
DEFAULT_GRID_NODE_BUDGET = GRID_DETAIL_PRESETS[DEFAULT_GRID_DETAIL][0]
DEFAULT_GRID_MAX_CELLS = 200_000
DEFAULT_GRID_TARGET_CELLS = 100_000
MAX_CUSTOM_GRID_NODES = 400_000_000


@dataclass
class SparsePadContribution:
    """Sparse per-pad unit power distribution on the simulation grid."""

    indices: np.ndarray
    weights: np.ndarray


def normalize_compute_engine(value: Any) -> str:
    """Normalize compute_engine setting, mapping deprecated 'legacy' to 'auto'."""
    raw = str(value or "auto").strip().lower()
    if raw == "fast_native":
        return "fast_native"
    return "auto"


def auto_fast_engine_threshold(has_native_mg: bool) -> int:
    """Return the node threshold for switching Auto compute_engine to matrix-free."""
    return 50_000 if has_native_mg else 250_000


def resolve_mesh_mode(
    settings: Dict[str, Any],
    use_fast_engine: bool,
    node_count: int,
    *,
    has_native_mg: Optional[bool] = None,
) -> str:
    """Return the active spatial mesh mode (always ``'uniform'`` since v0.4.7)."""
    _ = (settings, use_fast_engine, node_count, has_native_mg)
    return "uniform"


def normalize_via_fill(value: Any) -> str:
    """Normalize a via-fill setting into ``'copper'`` or ``'plated'``."""
    raw = str(value or "").strip().lower().replace("-", "_")
    if raw in {"copper", "copper_filled"}:
        return "copper"
    return "plated"


def resolve_via_settings(settings: Optional[Dict[str, Any]]) -> Tuple[float, str]:
    """Return clamped ``(via_plating_um, via_fill)`` from simulation settings."""
    cfg = settings or {}
    raw_plating = cfg.get("via_plating_um")
    via_plating_um = 25.0 if raw_plating is None else float(raw_plating)
    via_plating_um = max(5.0, min(100.0, via_plating_um))
    via_fill = normalize_via_fill(cfg.get("via_fill"))
    return via_plating_um, via_fill


def resolve_convection_settings(settings: Optional[Dict[str, Any]]) -> Tuple[float, float]:
    """Return ``(h_conv_top, h_conv_bottom)`` in W/(m^2*K), >= 0.0."""
    cfg = settings or {}
    raw_top = cfg.get("h_conv")
    h_top = max(0.0, float(10.0 if raw_top is None else raw_top))
    raw_bot = cfg.get("h_conv_bottom")
    h_bot = h_top if raw_bot is None else max(0.0, float(raw_bot))
    return h_top, h_bot


def call_with_supported_kwargs(
    fn: Callable[..., Any],
    *args: Any,
    optional_kwargs: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Any:
    """Invoke ``fn`` passing ``optional_kwargs`` only if accepted by its signature."""
    call_kwargs = dict(kwargs)
    if optional_kwargs:
        try:
            params = inspect.signature(fn).parameters
            accepts_var_kw = any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
            )
            for key, value in optional_kwargs.items():
                if value is None and key in {"progress_callback", "cancel_check"}:
                    continue
                if accepts_var_kw or key in params:
                    call_kwargs[key] = value
        except (TypeError, ValueError):
            pass
    return fn(*args, **call_kwargs)


def resolve_grid_limits(settings: Dict[str, Any]) -> Tuple[bool, int, int]:
    """Resolve legacy automatic grid coarsening limits from settings."""
    expert_enabled = bool(settings.get("grid_expert_limits", False))
    if not expert_enabled:
        return False, DEFAULT_GRID_MAX_CELLS, DEFAULT_GRID_TARGET_CELLS

    try:
        max_cells = int(settings.get("grid_max_cells", DEFAULT_GRID_MAX_CELLS))
        target_cells = int(settings.get("grid_target_cells", DEFAULT_GRID_TARGET_CELLS))
    except Exception:
        return False, DEFAULT_GRID_MAX_CELLS, DEFAULT_GRID_TARGET_CELLS

    if max_cells < 1000 or target_cells < 1000 or target_cells > max_cells:
        return False, DEFAULT_GRID_MAX_CELLS, DEFAULT_GRID_TARGET_CELLS
    return True, max_cells, target_cells


def resolve_grid_policy(
    settings: Dict[str, Any],
    layer_count: int,
) -> Tuple[str, bool, int, int, int]:
    """Resolve a layer-aware detail preset to 2D cell limits and total node budget."""
    layers = max(1, int(layer_count or 1))
    if "grid_detail_level" not in settings:
        expert, max_cells, target_cells = resolve_grid_limits(settings)
        detail = "custom" if expert else "legacy"
        return detail, expert, max_cells, target_cells, max_cells * layers

    detail = str(settings.get("grid_detail_level") or DEFAULT_GRID_DETAIL).strip().lower()
    detail = detail.replace(" ", "_").replace("-", "_")
    if detail not in set(GRID_DETAIL_PRESETS) | {"custom"}:
        detail = DEFAULT_GRID_DETAIL

    if detail == "custom":
        try:
            max_nodes = int(settings.get("grid_node_budget", DEFAULT_GRID_NODE_BUDGET))
        except Exception:
            max_nodes = DEFAULT_GRID_NODE_BUDGET
        max_nodes = min(MAX_CUSTOM_GRID_NODES, max(50_000, max_nodes))
        target_nodes = max(25_000, int(max_nodes * 0.85))
        expert = True
    else:
        max_nodes, target_nodes = GRID_DETAIL_PRESETS[detail]
        expert = False

    max_cells = max(1000, max_nodes // layers)
    target_cells = max(1000, min(max_cells, target_nodes // layers))
    return detail, expert, max_cells, target_cells, max_nodes


def coarsen_grid_resolution(
    width_mm: float,
    height_mm: float,
    requested_res: float,
    settings: Dict[str, Any],
    layer_count: int = 1,
) -> Tuple[float, bool, bool, int, int]:
    """Apply automatic grid coarsening when a board exceeds the active cell budget."""
    _, expert_enabled, max_cells, target_cells, _ = resolve_grid_policy(
        settings, layer_count
    )
    area = float(width_mm) * float(height_mm)
    res = float(requested_res)
    auto_coarsened = False
    if res > 0.0 and area > 0.0 and (float(width_mm) / res) * (float(height_mm) / res) > max_cells:
        res = math.sqrt(area / float(target_cells))
        auto_coarsened = True
    return res, auto_coarsened, expert_enabled, max_cells, target_cells


def estimate_solver_cost(
    nodes: int,
    settings: Dict[str, Any],
    *,
    has_native_mg: Optional[bool] = None,
    has_native_compact: Optional[bool] = None,
) -> Tuple[int, int, str]:
    """Return calibrated memory bounds (MB) and a relative runtime class."""
    nodes = max(0, int(nodes))
    mg_enabled = HAS_NATIVE_MG if has_native_mg is None else bool(has_native_mg)
    compact_enabled = (
        HAS_NATIVE_COMPACT if has_native_compact is None else bool(has_native_compact)
    )
    _ = normalize_compute_engine(settings.get("compute_engine", "auto"))

    def _ceil_mb(mb_per_million: int) -> int:
        return (nodes * mb_per_million + 999_999) // 1_000_000

    current_enabled = bool(settings.get("current_enabled", False))
    detailed = bool(settings.get("materials") or settings.get("_outline_grid"))
    transient = not settings.get("steady_state", True)
    indexed = detailed and INDEXED_AVAILABLE and mg_enabled and compact_enabled
    if indexed:
        # Estimated additional working set. Includes strip assembly and geometry.
        # Very irregular stackups may still require an uncompressed operator.
        low, high = (75, 120) if transient else (48, 85)
        if current_enabled:
            low, high = low + 30, high + 65
        memory_low = _ceil_mb(low)
        memory_high = max(12, _ceil_mb(high))
        thresholds = (2_000_000, 8_000_000, 20_000_000)
    elif compact_enabled and mg_enabled and not detailed:
        # Calibrated against real-world v0.5.5 measurements:
        # - Thermal-only 93.7M nodes -> 5.0 GiB Peak RSS (~54 MB/M)
        # - Coupled Current Heating 21.1M nodes -> 1.79 GiB Peak RSS (~87 MB/M)
        if current_enabled:
            memory_low = _ceil_mb(85)
            memory_high = _ceil_mb(130)
        else:
            memory_low = _ceil_mb(55)
            memory_high = _ceil_mb(85)
        thresholds = (2_000_000, 8_000_000, 20_000_000)
    elif mg_enabled:
        memory_low = _ceil_mb(160 if current_enabled else 130)
        memory_high = _ceil_mb(265 if current_enabled else 220)
        thresholds = (800_000, 3_000_000, 8_000_000)
    else:
        memory_low = _ceil_mb(140 if current_enabled else 110)
        memory_high = _ceil_mb(235 if current_enabled else 190)
        thresholds = (500_000, 2_000_000, 7_000_000)

    if transient and not indexed:
        memory_low += _ceil_mb(24)
        memory_high += _ceil_mb(40)

    if nodes < thresholds[0]:
        runtime = "Fast"
    elif nodes < thresholds[1]:
        runtime = "Moderate"
    elif nodes < thresholds[2]:
        runtime = "Slow"
    else:
        runtime = "Very slow"
    return memory_low, memory_high, runtime


def format_memory_error_message(
    nodes: int,
    rows: int,
    cols: int,
    layer_count: int,
    exc: Optional[BaseException] = None,
    *,
    current_enabled: bool = False,
    memory_mb_high: Optional[int] = None,
) -> str:
    """Return an actionable out-of-memory message with concrete mitigation steps."""
    nodes_val = max(0, int(nodes))
    est_mb = (
        int(memory_mb_high)
        if memory_mb_high is not None and int(memory_mb_high) > 0
        else max(1, (nodes_val * 85 + 999_999) // 1_000_000)
    )
    est_gib = est_mb / 1024.0
    lines = [
        f"Out of memory while simulating {nodes_val:,} nodes "
        f"({int(layer_count)} layers x {int(rows)} x {int(cols)}).",
        f"Estimated peak memory/commit requirement: ~{est_gib:.1f} GiB ({est_mb:,} MiB).",
    ]
    if exc is not None:
        detail = str(exc).strip()
        if detail:
            lines.append(f"Allocator detail: {detail}")
    lines.extend([
        "",
        "Recommended fixes:",
        "- Increase target cell size (coarser resolution) or lower the compute budget / max solver nodes.",
        "- Enable 'Limit simulation area' (area_mode='active') to crop to active heat sources and current paths.",
        "- On Windows, verify 64-bit KiCad/Python and increase the Windows Virtual Memory paging file (Commit Limit).",
    ])
    if current_enabled:
        lines.append(
            "- Current Heating adds electrical solver memory; try coarser resolution or disable electro-thermal coupling."
        )
    return "\n".join(lines)


def bbox_bounds_mm(bbox: Any) -> Tuple[float, float, float, float]:
    """Return a KiCad rectangle as ``(x_min, y_min, x_max, y_max)`` in mm."""
    x_min = float(bbox.GetX()) * 1e-6
    y_min = float(bbox.GetY()) * 1e-6
    return (
        x_min,
        y_min,
        x_min + float(bbox.GetWidth()) * 1e-6,
        y_min + float(bbox.GetHeight()) * 1e-6,
    )


def calculate_suggested_resolution(w_mm: float, h_mm: float, layer_count: int) -> float:
    """Calculate suggested grid resolution in mm based on board size and layer count."""
    target_nodes = 25_000 if layer_count <= 2 else 15_000
    area = max(0.0, float(w_mm)) * max(0.0, float(h_mm))
    if area > 0.0:
        suggested_res = round(math.sqrt(area / target_nodes), 2)
        if suggested_res < 0.2:
            suggested_res = 0.2
        return float(suggested_res)
    return 0.5


def estimate_simulation_area(
    board: Any,
    bbox: Any,
    settings: Dict[str, Any],
    power_pads: Optional[List[Any]] = None,
    terminals: Optional[List[CurrentTerminal]] = None,
) -> AreaEstimate:
    """Build a safe rectangular domain around heat sources and current nets."""
    board_x0, board_y0, board_x1, board_y1 = bbox_bounds_mm(bbox)
    board_w = max(0.0, board_x1 - board_x0)
    board_h = max(0.0, board_y1 - board_y0)
    legacy_limited = bool(settings.get("limit_area", False))
    mode = str(settings.get("area_mode") or ("active" if legacy_limited else "full"))
    mode = mode.strip().lower()
    if mode not in ("full", "active"):
        mode = "active" if legacy_limited else "full"
    margin = max(
        0.0,
        float(settings.get("area_margin_mm", settings.get("pad_dist_mm", 0.0)) or 0.0),
    )

    active_terms = [
        item for item in (terminals or []) if abs(float(getattr(item, "current_a", 0.0))) > 0.0
    ]
    active_keys = {
        net_key_from_values(item.net_code, item.net_name) for item in active_terms
    }
    active_names = tuple(sorted({
        str(item.net_name or net_key_from_values(item.net_code, item.net_name))
        for item in active_terms
    }))

    if mode == "full":
        return AreaEstimate(
            mode="full",
            x_min_mm=board_x0,
            y_min_mm=board_y0,
            width_mm=board_w,
            height_mm=board_h,
            board_width_mm=board_w,
            board_height_mm=board_h,
            margin_mm=margin,
            heat_source_count=len(power_pads or []),
            active_net_names=active_names,
        )

    bounds: List[Tuple[float, float, float, float]] = []
    warnings: List[str] = []
    collection_failed = False

    def add_bbox(item: Any) -> None:
        try:
            item_bbox = item.GetBoundingBox() if hasattr(item, "GetBoundingBox") else item
            x0, y0, x1, y1 = bbox_bounds_mm(item_bbox)
            if x1 > x0 and y1 > y0:
                bounds.append((x0, y0, x1, y1))
        except Exception:
            return

    for pad in power_pads or []:
        add_bbox(pad)

    if active_keys:
        try:
            footprints = list(
                board.Footprints() if hasattr(board, "Footprints") else board.GetFootprints()
            )
            for footprint in footprints:
                for pad in footprint.Pads():
                    if net_key_from_obj(pad)[0] in active_keys:
                        add_bbox(pad)
        except Exception:
            collection_failed = True

        try:
            tracks = list(board.Tracks() if hasattr(board, "Tracks") else board.GetTracks())
            for track in tracks:
                if net_key_from_obj(track)[0] in active_keys:
                    add_bbox(track)
        except Exception:
            collection_failed = True

        try:
            zones = list(board.Zones() if hasattr(board, "Zones") else board.GetZones())
            for zone in zones:
                if net_key_from_obj(zone)[0] not in active_keys:
                    continue
                if hasattr(zone, "IsFilled") and not zone.IsFilled():
                    continue
                add_bbox(zone)
        except Exception:
            collection_failed = True

    if settings.get("use_heatsink"):
        try:
            for drawing in list(board.GetDrawings() if hasattr(board, "GetDrawings") else []):
                if drawing.GetLayer() == pcbnew.Eco1_User:
                    add_bbox(drawing)
        except Exception:
            warnings.append("Thermal-pad geometry could not be included in the area estimate.")

    if collection_failed and active_keys:
        warnings.append("Current-net geometry could not be inspected safely; the full board is used.")
        return AreaEstimate(
            mode="full",
            x_min_mm=board_x0,
            y_min_mm=board_y0,
            width_mm=board_w,
            height_mm=board_h,
            board_width_mm=board_w,
            board_height_mm=board_h,
            margin_mm=margin,
            heat_source_count=len(power_pads or []),
            active_net_names=active_names,
            fallback_to_full=True,
            warnings=tuple(warnings),
        )

    if not bounds:
        warnings.append("No active source geometry was found; the full board is used.")
        return AreaEstimate(
            mode="full",
            x_min_mm=board_x0,
            y_min_mm=board_y0,
            width_mm=board_w,
            height_mm=board_h,
            board_width_mm=board_w,
            board_height_mm=board_h,
            margin_mm=margin,
            heat_source_count=0,
            active_net_names=active_names,
            fallback_to_full=True,
            warnings=tuple(warnings),
        )

    safety = max(0.0, float(settings.get("res", 0.0) or 0.0))
    x0 = max(board_x0, min(item[0] for item in bounds) - margin - safety)
    y0 = max(board_y0, min(item[1] for item in bounds) - margin - safety)
    x1 = min(board_x1, max(item[2] for item in bounds) + margin + safety)
    y1 = min(board_y1, max(item[3] for item in bounds) + margin + safety)
    area = AreaEstimate(
        mode="active",
        x_min_mm=x0,
        y_min_mm=y0,
        width_mm=max(0.0, x1 - x0),
        height_mm=max(0.0, y1 - y0),
        board_width_mm=board_w,
        board_height_mm=board_h,
        margin_mm=margin,
        heat_source_count=len(power_pads or []),
        active_net_names=active_names,
        warnings=tuple(warnings),
    )
    if active_keys and area.area_fraction >= 0.95:
        warnings.append("Active current geometry covers almost the full board; area limiting saves little work.")
        area = AreaEstimate(
            mode=area.mode,
            x_min_mm=area.x_min_mm,
            y_min_mm=area.y_min_mm,
            width_mm=area.width_mm,
            height_mm=area.height_mm,
            board_width_mm=area.board_width_mm,
            board_height_mm=area.board_height_mm,
            margin_mm=area.margin_mm,
            heat_source_count=area.heat_source_count,
            active_net_names=area.active_net_names,
            warnings=tuple(warnings),
        )
    return area


def estimate_solver_grid(
    bbox: Any,
    requested_res: float,
    settings: Dict[str, Any],
    layer_count: int,
    focus_pads: Optional[List[Any]] = None,
    area: Optional[AreaEstimate] = None,
    *,
    has_native_mg: Optional[bool] = None,
    has_native_compact: Optional[bool] = None,
) -> GridEstimate:
    """Compute the final solver grid after area limiting and coarsening."""
    original_x_min, original_y_min, original_x_max, original_y_max = bbox_bounds_mm(bbox)
    x_min, y_min = original_x_min, original_y_min
    x_max, y_max = original_x_max, original_y_max

    if area is not None:
        x_min = float(area.x_min_mm)
        y_min = float(area.y_min_mm)
        x_max = x_min + float(area.width_mm)
        y_max = y_min + float(area.height_mm)
    elif settings.get("limit_area") and settings.get("pad_dist_mm", 0.0) > 0:
        radius = float(settings["pad_dist_mm"])
        pad_xs = []
        pad_ys = []
        for pad in focus_pads or []:
            try:
                pos = pad.GetPosition()
                pad_xs.append(pos.x * 1e-6)
                pad_ys.append(pos.y * 1e-6)
            except Exception:
                continue
        if pad_xs and pad_ys:
            x_min = max(original_x_min, min(pad_xs) - radius)
            y_min = max(original_y_min, min(pad_ys) - radius)
            x_max = min(original_x_max, max(pad_xs) + radius)
            y_max = min(original_y_max, max(pad_ys) + radius)

    req_res = max(1e-4, float(requested_res))
    width = max(req_res, x_max - x_min)
    height = max(req_res, y_max - y_min)
    res, coarsened, expert, max_cells, target_cells = coarsen_grid_resolution(
        width, height, req_res, settings, layer_count
    )
    rows = max(1, int(math.ceil(height / res - 1e-9)))
    cols = max(1, int(math.ceil(width / res - 1e-9)))
    nodes = rows * cols * int(layer_count)
    detail, _, _, _, node_budget = resolve_grid_policy(settings, layer_count)
    memory_low, memory_high, runtime = estimate_solver_cost(
        nodes,
        settings,
        has_native_mg=has_native_mg,
        has_native_compact=has_native_compact,
    )
    return GridEstimate(
        requested_res_mm=float(req_res),
        actual_res_mm=float(res),
        x_min_mm=float(x_min),
        y_min_mm=float(y_min),
        width_mm=float(width),
        height_mm=float(height),
        rows=rows,
        cols=cols,
        layer_count=int(layer_count),
        auto_coarsened=bool(coarsened),
        expert_limits=bool(expert),
        max_cells=int(max_cells),
        target_cells=int(target_cells),
        detail_level=detail,
        node_budget=int(node_budget),
        memory_mb_low=memory_low,
        memory_mb_high=memory_high,
        runtime_class=runtime,
    )


def derive_stackup_thicknesses(
    board: Any,
    copper_ids: List[int],
    stack_info: Dict[str, Any],
    settings: Dict[str, Any],
) -> Dict[str, Any]:
    """Derive copper thicknesses and dielectric gaps from stackup or defaults."""
    stack_copper = stack_info.get("copper", []) if isinstance(stack_info, dict) else []
    stack_gaps = stack_info.get("dielectric_gaps_mm", []) if isinstance(stack_info, dict) else []
    stack_board_thick = stack_info.get("board_thickness_mm") if isinstance(stack_info, dict) else None

    copper_thickness_by_id: Dict[int, float] = {}
    copper_thickness_by_name: Dict[str, float] = {}
    for c in stack_copper:
        th = c.get("thickness_mm")
        if isinstance(th, (int, float)) and th > 0:
            lid = c.get("layer_id")
            name = c.get("name")
            if isinstance(lid, int):
                copper_thickness_by_id[lid] = float(th)
            if isinstance(name, str):
                copper_thickness_by_name[name] = float(th)

    cu_scale = float(settings.get("copper_thickness_scale", 1.0) or 1.0)
    copper_thickness_mm_used: List[float] = []
    for lid in copper_ids:
        th = copper_thickness_by_id.get(lid)
        if th is None:
            try:
                lname = str(board.GetLayerName(lid))
            except Exception:
                lname = ""
            th = copper_thickness_by_name.get(lname)
        if not isinstance(th, (int, float)) or th <= 0:
            th = 0.035
        copper_thickness_mm_used.append(float(th) * cu_scale)

    total_thick_mm_used = float(settings.get("thick", 1.6) or 1.6)
    if isinstance(stack_board_thick, (int, float)) and stack_board_thick > 0:
        total_thick_mm_used = float(stack_board_thick)

    fallback_gap_mm = max(0.001, total_thick_mm_used - sum(copper_thickness_mm_used)) / max(1, len(copper_ids) - 1)
    use_uniform_gap = len(stack_gaps) != max(0, len(copper_ids) - 1)
    if not use_uniform_gap:
        for g in stack_gaps:
            if not isinstance(g, (int, float)) or g <= 0:
                use_uniform_gap = True
                break
    if use_uniform_gap:
        gap_mm_used = [fallback_gap_mm] * max(0, len(copper_ids) - 1)
    else:
        gap_mm_used = [float(g) for g in stack_gaps]

    custom_applied = False
    if bool(settings.get("stackup_override_enabled", False)):
        raw_cu_um = settings.get("stackup_copper_um")
        if isinstance(raw_cu_um, (list, tuple)) and len(raw_cu_um) == len(copper_ids):
            try:
                parsed_cu = [float(v) for v in raw_cu_um]
            except (TypeError, ValueError):
                parsed_cu = []
            if len(parsed_cu) == len(copper_ids) and all(
                math.isfinite(v) and v > 0.0 for v in parsed_cu
            ):
                copper_thickness_mm_used = [v * 1e-3 * cu_scale for v in parsed_cu]
                custom_applied = True

        num_gaps = max(0, len(copper_ids) - 1)
        raw_gaps_um = settings.get("stackup_dielectric_gaps_um")
        if (
            num_gaps > 0
            and isinstance(raw_gaps_um, (list, tuple))
            and len(raw_gaps_um) == num_gaps
        ):
            try:
                parsed_gaps = [float(g) for g in raw_gaps_um]
            except (TypeError, ValueError):
                parsed_gaps = []
            if len(parsed_gaps) == num_gaps and all(
                math.isfinite(g) and g > 0.0 for g in parsed_gaps
            ):
                gap_mm_used = [g * 1e-3 for g in parsed_gaps]
                use_uniform_gap = False
                custom_applied = True

        if custom_applied and len(gap_mm_used) > 0:
            total_thick_mm_used = float(sum(copper_thickness_mm_used) + sum(gap_mm_used))

    return {
        "total_thick_mm_used": float(total_thick_mm_used),
        "stack_board_thick_mm": (
            float(stack_board_thick)
            if isinstance(stack_board_thick, (int, float))
            else None
        ),
        "copper_thickness_mm_used": copper_thickness_mm_used,
        "gap_mm_used": gap_mm_used,
        "gap_fallback_used": bool(use_uniform_gap),
        "custom_stackup_used": bool(custom_applied),
    }


def effective_fr4_control_volume_thicknesses(
    gap_m: Sequence[float],
    total_thickness_m: float,
    layer_count: int,
) -> np.ndarray:
    """Return the FR4 thickness assigned to each copper-plane control volume."""
    count = max(1, int(layer_count))
    total = max(float(total_thickness_m), 1e-5)
    if count == 1:
        return np.asarray([total], dtype=np.float64)

    gaps = np.asarray(
        list(gap_m) if gap_m is not None else [],
        dtype=np.float64,
    )
    if (
        gaps.size != count - 1
        or not np.all(np.isfinite(gaps))
        or np.any(gaps <= 0.0)
    ):
        gaps = np.full(count - 1, total / float(count - 1), dtype=np.float64)

    thicknesses = np.empty(count, dtype=np.float64)
    thicknesses[0] = 0.5 * gaps[0]
    thicknesses[-1] = 0.5 * gaps[-1]
    if count > 2:
        thicknesses[1:-1] = 0.5 * (gaps[:-1] + gaps[1:])
    return np.clip(thicknesses, 1e-6, 50e-3)


def build_dense_capacity(
    layer_count: int,
    rows: int,
    cols: int,
    copper_mask: np.ndarray,
    t_cu: Sequence[float],
    t_fr4_eff: Sequence[float],
    pixel_area: float,
    rho_cu: float,
    cp_cu: float,
    rho_fr4: float,
    cp_fr4: float,
    pad_cap_areal: float,
    heatsink_mask: np.ndarray,
) -> np.ndarray:
    """Materialize the 1D float64 heat-capacity vector for legacy/dense paths."""
    C_layers = np.empty((layer_count, rows, cols), dtype=np.float64)
    for layer_idx in range(layer_count):
        V_cu = pixel_area * t_cu[layer_idx]
        V_fr4 = pixel_area * t_fr4_eff[layer_idx]
        mask = copper_mask[layer_idx]
        C_layer = rho_fr4 * cp_fr4 * V_fr4 + np.asarray(mask, dtype=np.float64) * (rho_cu * cp_cu * V_cu)
        C_layers[layer_idx] = C_layer
    if pad_cap_areal > 0.0 and np.any(heatsink_mask):
        pad_cap_per_cell = pad_cap_areal * pixel_area
        C_layers[-1] += pad_cap_per_cell * np.asarray(heatsink_mask, dtype=np.float64)
    return C_layers.reshape(-1)


def build_compact_heatsink_model(
    dx: float,
    dy: float,
    heatsink_mask: np.ndarray,
    settings: Dict[str, Any],
    amb: float,
    *,
    heatsink_model_cls: Optional[Any] = None,
    capacity_fn: Optional[Callable[[Dict[str, Any]], float]] = None,
) -> Optional[HeatsinkModel]:
    """Build a 2D bottom-layer (plus optional top scalar) HeatsinkModel."""
    env_mode = normalize_environment_mode(settings.get("environment_mode"))
    closed_enclosure = env_mode == "closed_enclosure"
    use_heatsink = bool(settings.get("use_heatsink", True))
    sink_mode = str(settings.get("pad_sink_mode", "fixed") or "fixed").strip().lower()
    if sink_mode != "heatsink":
        return None
    hs_bool = (
        np.asarray(heatsink_mask, dtype=bool)
        if use_heatsink
        else np.zeros_like(np.asarray(heatsink_mask, dtype=bool))
    )
    pixel_area = float(dx) * float(dy)
    pad_thick_m = max(1e-6, float(settings.get("pad_th", 1.0)) * 1e-3)
    pad_k = float(settings.get("pad_k", 3.0))
    contact_factor = max(1e-6, float(settings.get("pad_contact_factor", 0.2)))
    h_sink = (pad_k / pad_thick_m) * contact_factor
    bot_pad_diag = (h_sink * pixel_area) if use_heatsink else 0.0
    rth_val = settings.get("heatsink_rth_kw", 5.0)
    rth_kw = max(1e-6, float(5.0 if rth_val is None else rth_val))
    model_cls = HeatsinkModel if heatsink_model_cls is None else heatsink_model_cls
    cap_fn = compute_heatsink_capacity_j_k if capacity_fn is None else capacity_fn

    if not closed_enclosure:
        if not use_heatsink or not np.any(hs_bool):
            return None
        pad_conductance = hs_bool.astype(np.float64).reshape(-1) * bot_pad_diag
        return model_cls(
            pad_conductance=pad_conductance,
            rth_kw=rth_kw,
            capacity_j_k=cap_fn(settings),
            initial_temp_c=float(amb),
            bottom_layer_only=True,
            environment_mode="open_air",
        )

    h_top, h_air_bot = resolve_convection_settings(settings)
    bot_air_diag = h_air_bot * pixel_area
    top_diag = h_top * pixel_area
    hs_flat = hs_bool.reshape(-1)
    bot_g = np.where(hs_flat, bot_pad_diag, bot_air_diag).astype(np.float64)
    if (float(np.sum(bot_g)) + top_diag * float(bot_g.size)) <= 0.0:
        return None
    return model_cls(
        pad_conductance=bot_g,
        rth_kw=rth_kw,
        capacity_j_k=cap_fn(settings),
        initial_temp_c=float(amb),
        bottom_layer_only=True,
        top_conductance_scalar=top_diag,
        environment_mode="closed_enclosure",
        bot_air_conductance_scalar=bot_air_diag,
        pad_mask_flat=hs_flat.astype(np.uint8),
    )


def pad_target_layer_index(
    board: Any,
    copper_ids: List[int],
    pad: Any,
    lid_to_idx: Dict[int, int],
) -> int:
    """Resolve the solver copper-layer index for a pad."""
    copper_indices = get_pad_copper_layer_indices(pad, copper_ids, lid_to_idx=lid_to_idx)
    if len(copper_indices) == 1:
        return copper_indices[0]
    if len(copper_indices) > 1:
        parent = None
        if hasattr(pad, "GetParent"):
            try:
                parent = pad.GetParent()
            except Exception:
                parent = None
        if parent is not None and hasattr(parent, "GetLayer"):
            try:
                parent_idx = lid_to_idx.get(int(parent.GetLayer()))
                if parent_idx in copper_indices:
                    return parent_idx
            except Exception:
                pass
        return copper_indices[0]

    pad_lid = pad.GetLayer()
    target_idx = lid_to_idx.get(pad_lid)
    if target_idx is not None:
        return target_idx

    try:
        lname = str(board.GetLayerName(pad_lid)).upper()
    except Exception:
        lname = ""
    return len(copper_ids) - 1 if ("B." in lname or "BOT" in lname) else 0


def normalize_power_distribution(value: Any) -> str:
    """Normalize a multi-pad power distribution mode to ``'area'`` or ``'equal'``."""
    raw = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in {"equal", "equal_per_pad", "per_pad", "split"}:
        return "equal"
    if raw in {"", "area", "area_weighted", "flux", "uniform_flux"}:
        return "area"
    return "area"


def parse_optional_rth_jc(value: Any) -> Optional[float]:
    """Parse an optional non-negative thermal resistance ``R_th,jc`` in K/W."""
    if value is None or isinstance(value, bool):
        if isinstance(value, bool):
            raise ValueError("rth_jc_k_w must be a non-negative number or null.")
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        val = float(stripped)
    else:
        val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError("rth_jc_k_w must be a finite number >= 0.")
    return float(val)


def _build_single_pad_contribution_data(
    board: Any,
    copper_ids: List[int],
    pad: Any,
    lid_to_idx: Dict[int, int],
    rows: int,
    cols: int,
    x_min: float,
    y_min: float,
    res: float,
    area_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return ``(indices, weights, footprint_2d_cells)`` normalized to 1 W for one pad."""
    copper_indices = get_pad_copper_layer_indices(pad, copper_ids, lid_to_idx=lid_to_idx)
    if len(copper_indices) > 1:
        layer_indices_list: List[np.ndarray] = []
        for layer_idx in copper_indices:
            if not (0 <= layer_idx < len(copper_ids)):
                continue
            layer_lid = copper_ids[layer_idx]
            layer_cells = get_pad_power_indices(
                pad,
                target_idx=layer_idx,
                rows=rows,
                cols=cols,
                x_min=x_min,
                y_min=y_min,
                res=res,
                layer_id=layer_lid,
                area_mask=area_mask,
            )
            if layer_cells.size:
                layer_indices_list.append(layer_cells)
        if layer_indices_list:
            layer_share = 1.0 / float(len(layer_indices_list))
            layer_weights_list = [
                np.full(arr.shape, layer_share / float(arr.size), dtype=np.float64)
                for arr in layer_indices_list
            ]
            indices = np.concatenate(layer_indices_list)
            weights = np.concatenate(layer_weights_list)
        else:
            indices = np.empty(0, dtype=np.int64)
            weights = np.empty(0, dtype=np.float64)
    else:
        target_idx = pad_target_layer_index(board, copper_ids, pad, lid_to_idx)
        target_lid = copper_ids[target_idx] if 0 <= target_idx < len(copper_ids) else None
        indices = get_pad_power_indices(
            pad,
            target_idx=target_idx,
            rows=rows,
            cols=cols,
            x_min=x_min,
            y_min=y_min,
            res=res,
            layer_id=target_lid,
            area_mask=area_mask,
        )
        if indices.size:
            weights = np.full(indices.shape, 1.0 / float(indices.size), dtype=np.float64)
        else:
            weights = np.empty(0, dtype=np.float64)

    rc = max(1, int(rows) * int(cols))
    footprint_2d_cells = int(np.unique(indices % rc).size) if indices.size else 0
    return indices, weights, footprint_2d_cells


def build_sparse_pad_contributions(
    board: Any,
    copper_ids: List[int],
    pads_list: List[Any],
    rows: int,
    cols: int,
    x_min: float,
    y_min: float,
    res: float,
    area_mask: Optional[np.ndarray] = None,
) -> List[SparsePadContribution]:
    """Build sparse per-pad unit power distributions normalized to 1 W per pad."""
    lid_to_idx = {lid: idx for idx, lid in enumerate(copper_ids)}
    contributions: List[SparsePadContribution] = []

    for pad in pads_list:
        indices, weights, _ = _build_single_pad_contribution_data(
            board,
            copper_ids,
            pad,
            lid_to_idx,
            rows,
            cols,
            x_min,
            y_min,
            res,
            area_mask=area_mask,
        )
        contributions.append(SparsePadContribution(indices=indices, weights=weights))

    return contributions


def build_sparse_source_contributions(
    board: Any,
    copper_ids: List[int],
    heat_sources: Sequence[Any],
    rows: int,
    cols: int,
    x_min: float,
    y_min: float,
    res: float,
    area_mask: Optional[np.ndarray] = None,
) -> List[SparsePadContribution]:
    """Build sparse unit-power distributions for single-pad or multi-pad heat sources."""
    lid_to_idx = {lid: idx for idx, lid in enumerate(copper_ids)}
    contributions: List[SparsePadContribution] = []

    for source in heat_sources:
        if isinstance(source, dict):
            pads_seq = list(source.get("pads") or [])
            dist = normalize_power_distribution(source.get("distribution", "area"))
        elif isinstance(source, tuple) and len(source) == 2 and isinstance(source[0], (list, tuple)):
            pads_seq = list(source[0])
            dist = normalize_power_distribution(source[1])
        elif isinstance(source, (list, tuple)):
            pads_seq = list(source)
            dist = "area"
        else:
            pads_seq = [source]
            dist = "area"

        if not pads_seq:
            contributions.append(
                SparsePadContribution(
                    indices=np.empty(0, dtype=np.int64),
                    weights=np.empty(0, dtype=np.float64),
                )
            )
            continue

        if len(pads_seq) == 1:
            indices, weights, _ = _build_single_pad_contribution_data(
                board,
                copper_ids,
                pads_seq[0],
                lid_to_idx,
                rows,
                cols,
                x_min,
                y_min,
                res,
                area_mask=area_mask,
            )
            contributions.append(SparsePadContribution(indices=indices, weights=weights))
            continue

        member_data: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for pad in pads_seq:
            indices, weights, area_cells = _build_single_pad_contribution_data(
                board,
                copper_ids,
                pad,
                lid_to_idx,
                rows,
                cols,
                x_min,
                y_min,
                res,
                area_mask=area_mask,
            )
            if indices.size:
                member_data.append((indices, weights, max(1, area_cells)))

        if not member_data:
            contributions.append(
                SparsePadContribution(
                    indices=np.empty(0, dtype=np.int64),
                    weights=np.empty(0, dtype=np.float64),
                )
            )
            continue

        if dist == "equal":
            shares = [1.0 / float(len(member_data)) for _ in member_data]
        else:
            total_area = float(sum(area_cells for _, _, area_cells in member_data))
            shares = [float(area_cells) / total_area for _, _, area_cells in member_data]

        idx_parts = [idx_arr for idx_arr, _, _ in member_data]
        weight_parts = [w_arr * share for (_, w_arr, _), share in zip(member_data, shares)]
        all_idx = np.concatenate(idx_parts)
        all_w = np.concatenate(weight_parts)

        uniq_idx, inv = np.unique(all_idx, return_inverse=True)
        merged_w = np.zeros(uniq_idx.size, dtype=np.float64)
        np.add.at(merged_w, inv, all_w)
        contributions.append(SparsePadContribution(indices=uniq_idx, weights=merged_w))

    return contributions


def build_junction_couplings(
    pad_contributions: Sequence[SparsePadContribution],
    rth_jc_values: Sequence[Optional[float]],
    names: Optional[Sequence[str]] = None,
) -> List[JunctionCoupling]:
    """Build 0D junction couplings for heat sources that specify ``rth_jc_k_w``."""
    couplings: List[JunctionCoupling] = []
    for idx, contrib in enumerate(pad_contributions):
        if idx >= len(rth_jc_values):
            break
        rth_val = parse_optional_rth_jc(rth_jc_values[idx])
        if rth_val is None or contrib.indices.size <= 1:
            continue
        name = str(names[idx]) if (names is not None and idx < len(names)) else f"source_{idx}"
        couplings.append(
            JunctionCoupling(
                indices=contrib.indices,
                weights=contrib.weights,
                rth_jc_k_w=rth_val,
                name=name,
            )
        )
    return couplings


def _pwl_interval_average(
    times: np.ndarray,
    powers: np.ndarray,
    t0: float,
    t1: float,
) -> float:
    """Return the exact analytical time-average of a clamped PWL curve over ``[t0, t1]``."""
    n = times.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(powers[0])
    t0_f = float(t0)
    t1_f = float(t1)
    dt_total = t1_f - t0_f
    if dt_total <= 0.0:
        return float(np.interp(t1_f, times, powers))

    integral = 0.0
    t_first = float(times[0])
    t_last = float(times[-1])
    if t0_f < t_first:
        integral += float(powers[0]) * (min(t1_f, t_first) - t0_f)
    if t1_f > t_last:
        integral += float(powers[-1]) * (t1_f - max(t0_f, t_last))

    t_left = times[:-1]
    t_right = times[1:]
    a = np.maximum(t_left, t0_f)
    b = np.minimum(t_right, t1_f)
    active = b > a
    if np.any(active):
        a_act = a[active]
        b_act = b[active]
        tl_act = t_left[active]
        dt_seg = t_right[active] - tl_act
        p0_act = powers[:-1][active]
        dp_act = powers[1:][active] - p0_act
        pa = p0_act + dp_act * ((a_act - tl_act) / dt_seg)
        pb = p0_act + dp_act * ((b_act - tl_act) / dt_seg)
        integral += float(np.sum(0.5 * (pa + pb) * (b_act - a_act)))

    return integral / dt_total


def build_power_vector(
    pad_sources: List[Tuple[str, Any]],
    pad_contributions: List[SparsePadContribution],
    total_nodes: int,
) -> Tuple[np.ndarray, Optional[Callable[[float], np.ndarray]]]:
    """Build the initial dense power vector and optional PWL callback."""
    q_const = np.zeros(total_nodes, dtype=np.float64)
    pwl_terms = []

    for idx, (source_type, source_value) in enumerate(pad_sources):
        if idx >= len(pad_contributions):
            break
        contribution = pad_contributions[idx]
        if contribution.indices.size == 0:
            continue
        if source_type == "const":
            q_const[contribution.indices] += float(source_value) * contribution.weights
        else:
            times, powers = source_value
            pwl_terms.append((
                np.asarray(times, dtype=np.float64),
                np.asarray(powers, dtype=np.float64),
                contribution.indices,
                contribution.weights,
            ))

    if not pwl_terms:
        return q_const, None

    q_initial = q_const.copy()
    for times, powers, indices, weights in pwl_terms:
        q_initial[indices] += float(np.interp(0.0, times, powers)) * weights

    bp_chunks = [times[np.isfinite(times)] for times, _, _, _ in pwl_terms]
    breakpoints = (
        tuple(float(val) for val in np.unique(np.concatenate(bp_chunks)))
        if bp_chunks else ()
    )
    pwl_tuple = tuple(pwl_terms)

    def q_func(t, _q_const=q_const, _pwl_terms=pwl_tuple):
        q_out = _q_const.copy()
        for times, powers, indices, weights in _pwl_terms:
            q_out[indices] += float(np.interp(t, times, powers)) * weights
        return q_out

    def step_average(t0, t1, _q_const=q_const, _pwl_terms=pwl_tuple):
        t0_f = float(t0)
        t1_f = float(t1)
        if t1_f <= t0_f:
            return q_func(t1_f)
        q_avg = _q_const.copy()
        for times, powers, indices, weights in _pwl_terms:
            q_avg[indices] += _pwl_interval_average(times, powers, t0_f, t1_f) * weights
        return q_avg

    q_func.breakpoints = breakpoints
    q_func.step_average = step_average

    return q_initial, q_func


def build_sparse_power_vector(
    pad_sources: List[Tuple[str, Any]],
    pad_contributions: List[SparsePadContribution],
    total_nodes: int,
    *,
    sparse_power_cls: Optional[Any] = None,
) -> Any:
    """Build a SparsePowerVector for constant pad sources without dense allocation."""
    idx_parts = []
    val_parts = []
    for idx, (source_type, source_value) in enumerate(pad_sources):
        if idx >= len(pad_contributions):
            break
        contribution = pad_contributions[idx]
        if contribution.indices.size == 0 or source_type != "const":
            continue
        val = float(source_value)
        if val == 0.0:
            continue
        idx_parts.append(contribution.indices)
        val_parts.append(val * contribution.weights)
    if idx_parts:
        indices = np.concatenate(idx_parts)
        values = np.concatenate(val_parts)
    else:
        indices = np.empty(0, dtype=np.int64)
        values = np.empty(0, dtype=np.float64)
    spv_cls = SparsePowerVector if sparse_power_cls is None else sparse_power_cls
    return spv_cls(indices=indices, values=values, size=total_nodes)


def _parse_pad_power_entry(pwr: Any) -> Tuple[Optional[float], bool, str]:
    """Parse a pad power entry into ``(numeric_w, is_pwl, power_label)``."""
    if pwr is None:
        return None, False, "n/a"
    if isinstance(pwr, (int, float, np.integer, np.floating)) and not isinstance(pwr, bool):
        val = float(pwr)
        if math.isfinite(val):
            return val, False, f"{val:.4f} W"
        return None, False, str(pwr)
    if isinstance(pwr, str):
        stripped = pwr.strip()
        if not stripped:
            return None, False, "n/a"
        try:
            val = float(stripped)
            if math.isfinite(val):
                return val, False, f"{val:.4f} W"
        except ValueError:
            pass
        return None, True, stripped
    return None, True, str(pwr)


def has_fixed_offset(settings, contact, amb):
    """A fixed sink at a different temperature adds an independent forcing term."""
    return bool(settings.get("use_heatsink") and settings.get("pad_sink_mode", "fixed") == "fixed"
                and not settings.get("pad_sink_temp_use_ambient", True)
                and settings.get("pad_sink_temp_c") != amb and np.any(contact))


def compute_pad_rth_metrics(
    T_final: np.ndarray,
    pad_contributions: Sequence[SparsePadContribution],
    pad_power: Sequence[Tuple[str, Any]],
    amb: float,
    *,
    steady_state: bool = False,
    heatsink_temp_c: Optional[float] = None,
    fixed_offset: bool = False,
    joule_loss_w: float = 0.0,
    self_rth_by_pad: Optional[Dict[int, float]] = None,
    heatsink_mask: Optional[np.ndarray] = None,
    layer_count: Optional[int] = None,
    source_metadata: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Compute per-pad effective/peak/self thermal resistance (or transient Z_th(t)) metrics."""
    T_arr = np.asarray(T_final, dtype=np.float64)
    T_flat = T_arr.reshape(-1)
    amb_f = float(amb)
    sink_f = float(heatsink_temp_c) if heatsink_temp_c is not None else None
    metric_kind = "R_th" if steady_state else "Z_th(t)"

    hs_flat: Optional[np.ndarray] = None
    rc = 0
    n_layers = 0
    if heatsink_mask is not None and sink_f is not None:
        hs_2d = np.asarray(heatsink_mask, dtype=float)
        if hs_2d.ndim == 2 and np.any(hs_2d):
            rc = int(hs_2d.size)
            hs_flat = hs_2d.reshape(-1)
            if layer_count is not None:
                n_layers = int(layer_count)
            elif T_arr.ndim == 3:
                n_layers = int(T_arr.shape[0])
            elif rc > 0 and T_flat.size % rc == 0:
                n_layers = int(T_flat.size // rc)

    parsed_entries: List[Tuple[int, str, SparsePadContribution, Optional[float], str]] = []
    n_active_const = 0
    n_pwl = 0
    for idx, (name, pwr) in enumerate(pad_power):
        if idx >= len(pad_contributions):
            continue
        contribution = pad_contributions[idx]
        if contribution.indices.size == 0:
            continue
        power_val, is_pwl, power_label = _parse_pad_power_entry(pwr)
        if power_val is not None and power_val > 0.0:
            n_active_const += 1
        elif is_pwl:
            n_pwl += 1
        parsed_entries.append((idx, str(name), contribution, power_val, power_label))

    is_isolated = (
        n_active_const == 1 and not fixed_offset
        and n_pwl == 0
        and float(joule_loss_w or 0.0) <= 1e-9
    )

    metrics: List[Dict[str, Any]] = []
    for idx, name, contribution, power_val, power_label in parsed_entries:
        indices = np.asarray(contribution.indices, dtype=np.int64)
        t_cells = T_flat[indices]
        weights = np.asarray(contribution.weights, dtype=np.float64)
        w_sum = float(np.sum(weights)) if weights.size == t_cells.size else 0.0
        t_avg_c = (
            float(np.sum(t_cells * weights) / w_sum)
            if w_sum > 0.0
            else float(np.mean(t_cells))
        )
        t_max_c = float(np.max(t_cells))
        delta_t_avg_c = t_avg_c - amb_f
        delta_t_max_c = t_max_c - amb_f

        if power_val is not None and power_val > 0.0:
            power_w: Optional[float] = float(power_val)
            rth_eff_k_w: Optional[float] = delta_t_avg_c / power_w
            rth_peak_k_w: Optional[float] = delta_t_max_c / power_w
            rth_to_sink_k_w: Optional[float] = (
                (t_avg_c - sink_f) / power_w if sink_f is not None else None
            )
        else:
            power_w = 0.0 if power_val is not None else None
            rth_eff_k_w = None
            rth_peak_k_w = None
            rth_to_sink_k_w = None

        t_bottom_avg_c: Optional[float] = None
        tim_coverage_pct: Optional[float] = None
        rth_top_to_bottom_k_w: Optional[float] = None
        rth_tim_k_w: Optional[float] = None
        if (
            hs_flat is not None
            and sink_f is not None
            and rc > 0
            and n_layers >= 1
            and n_layers * rc <= T_flat.size
            and power_w is not None
            and power_w > 0.0
        ):
            pos_2d = indices % rc
            in_hs = hs_flat[pos_2d]
            tim_overlap = (
                float(np.dot(weights, in_hs) / w_sum)
                if w_sum > 0.0
                else float(np.mean(in_hs))
            )
            if tim_overlap > 0.0:
                bot_indices = (n_layers - 1) * rc + pos_2d
                t_bot_cells = T_flat[bot_indices]
                t_bottom_avg_c = (
                    float(np.sum(t_bot_cells * weights) / w_sum)
                    if w_sum > 0.0
                    else float(np.mean(t_bot_cells))
                )
                rth_top_to_bottom_k_w = (t_avg_c - t_bottom_avg_c) / power_w
                rth_tim_k_w = (t_bottom_avg_c - sink_f) / power_w
                tim_coverage_pct = 100.0 * tim_overlap

        if self_rth_by_pad is not None and idx in self_rth_by_pad:
            rth_self_k_w: Optional[float] = float(self_rth_by_pad[idx])
        elif is_isolated and rth_eff_k_w is not None:
            rth_self_k_w = rth_eff_k_w
        else:
            rth_self_k_w = None

        if rth_self_k_w is not None and power_w is not None and power_w > 0.0:
            coupling_delta_t_c: Optional[float] = delta_t_avg_c - rth_self_k_w * power_w
        else:
            coupling_delta_t_c = None

        meta = (
            source_metadata[idx]
            if (source_metadata is not None and idx < len(source_metadata) and isinstance(source_metadata[idx], dict))
            else {}
        )
        pads_meta = [str(p) for p in (meta.get("pads") or []) if str(p).strip()]
        pad_count = int(meta.get("pad_count") or (len(pads_meta) if pads_meta else 1))
        distribution = (
            normalize_power_distribution(meta.get("distribution"))
            if pad_count > 1
            else None
        )
        rth_jc_k_w = parse_optional_rth_jc(meta.get("rth_jc_k_w"))
        final_power_w = meta.get("final_power_w")
        p_for_tj = (
            power_w
            if power_w is not None
            else (float(final_power_w) if final_power_w is not None else None)
        )
        if rth_jc_k_w is not None and p_for_tj is not None:
            t_j_c: Optional[float] = t_avg_c + float(p_for_tj) * rth_jc_k_w
            delta_t_j_c: Optional[float] = t_j_c - amb_f
            rth_ja_k_w: Optional[float] = (
                rth_eff_k_w + rth_jc_k_w if rth_eff_k_w is not None else None
            )
        else:
            t_j_c = None
            delta_t_j_c = None
            rth_ja_k_w = None

        metrics.append({
            "name": name,
            "power_w": power_w,
            "power_label": power_label,
            "t_avg_c": t_avg_c,
            "t_max_c": t_max_c,
            "delta_t_avg_c": delta_t_avg_c,
            "delta_t_max_c": delta_t_max_c,
            "rth_eff_k_w": rth_eff_k_w,
            "rth_peak_k_w": rth_peak_k_w,
            "rth_to_sink_k_w": rth_to_sink_k_w,
            "t_bottom_avg_c": t_bottom_avg_c,
            "tim_coverage_pct": tim_coverage_pct,
            "rth_top_to_bottom_k_w": rth_top_to_bottom_k_w,
            "rth_tim_k_w": rth_tim_k_w,
            "rth_self_k_w": rth_self_k_w,
            "coupling_delta_t_c": coupling_delta_t_c,
            "pad_count": pad_count,
            "pads": pads_meta if pads_meta else [name],
            "distribution": distribution,
            "rth_jc_k_w": rth_jc_k_w,
            "t_j_c": t_j_c,
            "delta_t_j_c": delta_t_j_c,
            "rth_ja_k_w": rth_ja_k_w,
            "metric_kind": metric_kind,
            "is_isolated": bool(is_isolated),
        })

    return metrics


def attach_junction_transient_series(
    pad_transient_history: Optional[Dict[str, Any]],
    probe_sources: Sequence[Tuple[str, Tuple[str, Any], Optional[float]]],
) -> Optional[Dict[str, Any]]:
    """Attach ``tj_c`` and ``rth_jc_k_w`` curves to transient pad probe history."""
    if not isinstance(pad_transient_history, dict):
        return pad_transient_history
    times_s = pad_transient_history.get("times_s") or []
    pads = pad_transient_history.get("pads") or []
    if not times_s or not pads:
        return pad_transient_history

    by_name: Dict[str, Tuple[Tuple[str, Any], Optional[float]]] = {}
    for idx, item in enumerate(probe_sources):
        if len(item) >= 3:
            pname, src_tuple, rth_jc = str(item[0]), item[1], parse_optional_rth_jc(item[2])
            if idx < len(pads) and str(pads[idx].get("name", "")) == pname:
                pad_entry = pads[idx]
            else:
                pad_entry = next((p for p in pads if str(p.get("name", "")) == pname), None)
            if pad_entry is None:
                by_name[pname] = (src_tuple, rth_jc)
                continue
            if rth_jc is None:
                continue
            if pad_entry.get("tj_c"):
                continue
            avg_c = pad_entry.get("avg_c") or []
            if not avg_c:
                continue
            stype, sval = src_tuple
            tj_series: List[float] = []
            for k, t_val in enumerate(times_s):
                if k >= len(avg_c):
                    break
                base_t = float(avg_c[k])
                if stype == "const":
                    if k == 0 and len(times_s) > 1 and float(t_val) == 0.0:
                        p_t = 0.0
                    else:
                        p_t = float(sval)
                else:
                    t_arr, p_arr = sval
                    p_t = float(np.interp(float(t_val), t_arr, p_arr))
                tj_series.append(base_t + p_t * rth_jc)
            if tj_series:
                pad_entry["tj_c"] = tj_series
                pad_entry["rth_jc_k_w"] = float(rth_jc)

    return pad_transient_history


def material_properties(settings):
    """Thermal SI values in the same order for dialog and batch simulations."""
    overrides = settings.get("materials", {})
    return (
        overrides.get("k_cu", 390.), overrides.get("k_fr4_z", .3),
        overrides.get("rho_cu", 8960.), overrides.get("cp_cu", 385.),
        overrides.get("rho_fr4", 1850.), overrides.get("cp_fr4", 1100.),
    )


def physical_grid(state, settings):
    """Private operator inputs. Never serialize large geometry arrays in job settings."""
    cfg = dict(settings)
    cfg["_board"] = getattr(state, "board_fraction", None)
    cfg["_barrels"] = getattr(state, "barrels", None)
    fractions = getattr(state, "trace_fraction", None)
    copper = state.copper_mask
    if fractions is not None:
        copper = np.where(fractions > 0, fractions, copper)
    simple = (fractions is None and cfg["_barrels"] is None and cfg["_board"] is None
              and (state.heatsink_mask.dtype == bool or not np.any(state.heatsink_mask))
              and not settings.get("materials"))
    return cfg, copper, simple


def correct_capacity(C, cfg, gaps, t_cu, rho_cu, cp_cu, rho_fr4, cp_fr4, area, tim):
    """Partition board and via volumes equally between adjoining layer nodes."""
    frac = cfg["_board"]
    barrels = cfg["_barrels"]
    if frac is None and barrels is None:
        return
    layers = C.reshape(len(t_cu), -1)
    if frac is not None:
        extra = tim.ravel() * float(cfg.get("pad_cap_areal", 0)) * area
        layers[-1] -= extra
        layers *= frac.ravel()
        layers[-1] += extra
    if barrels is not None:
        for i, gap in enumerate(gaps):
            active = barrels[(barrels[:, 1] <= i) & (barrels[:, 2] > i)]
            pixels = active[:, 0].astype(np.intp)
            # Copper foil already belongs to the plane. Only replace dielectric
            # in the gap and subtract the hollow bore from both half foils.
            cu, hole = active[:, 3], active[:, 4]
            excess = (cu*rho_cu*cp_cu - hole*rho_fr4*cp_fr4) * gap
            for j in (i, i+1):
                np.add.at(layers[j], pixels, .5*(excess - (hole-cu)*rho_cu*cp_cu*t_cu[j]))
        np.maximum(C, 0., out=C)
