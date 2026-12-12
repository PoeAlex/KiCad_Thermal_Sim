"""
Thermal solver using finite volume method with BDF2 time integration.

This module implements the core numerical solver for transient and steady-state
thermal simulation using unified matrix-free structured/compact operators and
multigrid-preconditioned conjugate gradients (zero SciPy).
"""

import contextlib
import ctypes
import inspect
import math
import sys
import time
import weakref
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Callable, Sequence, Tuple

import numpy as np

from .indexed_grid import IndexedGrid
from .native_core import (
    HAS_NATIVE_CORE, HAS_NATIVE_DIRECTION, apply_structured_native, pcg_direction_native,
)

try:
    from .native_core import HAS_NATIVE_MG
except ImportError:
    HAS_NATIVE_MG = False

try:
    from .native_core import (
        HAS_NATIVE_COMPACT,
        apply_compact_native,
        damped_jacobi_compact_f32_native,
        residual_restrict_2x2_compact_f32_native,
        coarsen_compact_to_f32_native,
        damped_jacobi_f32_native,
        residual_restrict_2x2_f32_native,
        prolong_add_2x2_f32_native,
        clear_native_scratch,
    )
except ImportError:
    HAS_NATIVE_COMPACT = False
    apply_compact_native = None
    damped_jacobi_compact_f32_native = None
    residual_restrict_2x2_compact_f32_native = None
    coarsen_compact_to_f32_native = None
    damped_jacobi_f32_native = None
    residual_restrict_2x2_f32_native = None
    prolong_add_2x2_f32_native = None

    def clear_native_scratch():
        pass

try:
    from .native_core import (
        HAS_NATIVE_PCG,
        apply_compact_dot_native,
        pcg_update_xr_norm2_native,
        pcg_update_p_native,
        f64_to_f32_native,
        f32_to_f64_dot_native,
        dot_f64_native,
    )
except ImportError:
    HAS_NATIVE_PCG = False
    apply_compact_dot_native = None
    pcg_update_xr_norm2_native = None
    pcg_update_p_native = None
    f64_to_f32_native = None
    f32_to_f64_dot_native = None
    dot_f64_native = None

try:
    from .native_core import (
        HAS_NATIVE_ZLINE,
        rbgs_zline_compact_f32_native,
        rbgs_zline_f32_native,
    )
except ImportError:
    HAS_NATIVE_ZLINE = False
    rbgs_zline_compact_f32_native = None
    rbgs_zline_f32_native = None


def _can_use_zline_structured() -> bool:
    return bool(HAS_NATIVE_ZLINE and rbgs_zline_f32_native is not None)


def _can_use_zline_compact() -> bool:
    return bool(
        HAS_NATIVE_ZLINE
        and rbgs_zline_compact_f32_native is not None
        and rbgs_zline_f32_native is not None
    )


def _as_1d_contiguous_f64(arr) -> np.ndarray:
    """Return ``arr`` as a 1D C-contiguous float64 array without copying when possible."""
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.float64
        and arr.ndim == 1
        and arr.flags.c_contiguous
    ):
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)


def _dot_f64(a: np.ndarray, b: np.ndarray) -> float:
    """Compute float64 dot product using native OpenMP kernel when available."""
    if HAS_NATIVE_PCG and dot_f64_native is not None:
        val = dot_f64_native(a, b)
        if val is not None:
            return float(val)
    return float(np.dot(a, b))


def _norm_f64(vec: np.ndarray) -> float:
    """Compute float64 Euclidean norm using native OpenMP dot kernel when available."""
    norm2 = _dot_f64(vec, vec)
    return math.sqrt(norm2) if not (norm2 < 0.0) else 0.0


HEATSINK_MATERIAL_CP = {
    "aluminium": 897.0,
    "copper": 385.0,
    "steel": 490.0,
    "magnesium": 1020.0,
}


def resolve_heatsink_cp(settings: Dict) -> float:
    """Resolve specific heat capacity (J/(kg*K)) for the heatsink material."""
    mat = str(settings.get("heatsink_material", "aluminium") or "aluminium").strip().lower()
    if mat == "custom":
        val = settings.get("heatsink_cp_j_kgk", 897.0)
        return max(0.0, float(897.0 if val is None else val))
    return float(HEATSINK_MATERIAL_CP.get(mat, HEATSINK_MATERIAL_CP["aluminium"]))


def compute_heatsink_capacity_j_k(settings: Dict) -> float:
    """Compute lumped 0D heatsink thermal capacity (J/K) from mass and material."""
    mass_val = settings.get("heatsink_mass_g", 50.0)
    mass_g = max(0.0, float(50.0 if mass_val is None else mass_val))
    return mass_g * 1e-3 * resolve_heatsink_cp(settings)


@dataclass
class SparsePowerVector:
    """Sparse nodal heat source vector storing only active node indices and values."""

    indices: np.ndarray
    values: np.ndarray
    size: int

    def __post_init__(self):
        self.indices = np.ascontiguousarray(self.indices, dtype=np.int64).reshape(-1)
        self.values = np.ascontiguousarray(self.values, dtype=np.float64).reshape(-1)
        self.size = int(self.size)
        if self.indices.size != self.values.size:
            raise ValueError(
                f"SparsePowerVector indices ({self.indices.size}) and "
                f"values ({self.values.size}) lengths must match."
            )

    def total_power(self) -> float:
        """Return total injected heat power (W)."""
        return float(np.sum(self.values))

    def add_to(self, out: np.ndarray) -> np.ndarray:
        """Accumulate sparse heat sources in-place into ``out``."""
        if self.indices.size:
            np.add.at(out, self.indices, self.values)
        return out

    def to_dense(self) -> np.ndarray:
        """Materialize a dense 1D float64 power vector."""
        dense = np.zeros(self.size, dtype=np.float64)
        self.add_to(dense)
        return dense


MIN_JUNCTION_COUPLING_RTH_K_W = 0.01


@dataclass
class JunctionCoupling:
    """Lumped 0D junction node coupled to a heat source's PCB pad cells."""

    indices: np.ndarray
    weights: np.ndarray
    rth_jc_k_w: float
    name: str = ""

    def __post_init__(self):
        self.indices = np.ascontiguousarray(self.indices, dtype=np.int64).reshape(-1)
        self.weights = np.ascontiguousarray(self.weights, dtype=np.float64).reshape(-1)
        self.rth_jc_k_w = float(self.rth_jc_k_w)

    @property
    def effective_rth_k_w(self) -> float:
        """Effective coupling resistance (K/W), clamped to numerical floor."""
        return max(float(self.rth_jc_k_w), MIN_JUNCTION_COUPLING_RTH_K_W)

    @property
    def conductance_w_k(self) -> float:
        """Total junction-to-pad thermal conductance (W/K)."""
        return 1.0 / self.effective_rth_k_w


def normalize_environment_mode(mode: Any) -> str:
    """Normalize environment mode to ``'open_air'`` or ``'closed_enclosure'``."""
    if mode is None:
        return "open_air"
    text = str(mode).strip().lower().replace("-", "_").replace(" ", "_")
    if text in {"closed_enclosure", "enclosure", "closed"}:
        return "closed_enclosure"
    return "open_air"


@dataclass
class HeatsinkModel:
    """Lumped 0D dynamic heatsink/enclosure coupled to PCB boundary nodes."""

    pad_conductance: np.ndarray
    rth_kw: float
    capacity_j_k: float = 0.0
    initial_temp_c: Optional[float] = None
    mode: str = "heatsink"
    bottom_layer_only: bool = False
    top_conductance_scalar: float = 0.0
    environment_mode: str = "open_air"
    bot_air_conductance_scalar: float = 0.0
    pad_mask_flat: Optional[np.ndarray] = None
    surface_fraction: Optional[np.ndarray] = None
    contact_fraction: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.pad_conductance is not None:
            self.pad_conductance = np.ascontiguousarray(
                self.pad_conductance, dtype=np.float64
            ).reshape(-1)
        self.top_conductance_scalar = max(0.0, float(self.top_conductance_scalar or 0.0))
        self.bot_air_conductance_scalar = max(
            0.0, float(self.bot_air_conductance_scalar or 0.0)
        )
        self.environment_mode = normalize_environment_mode(self.environment_mode)
        if self.pad_mask_flat is not None:
            self.pad_mask_flat = np.ascontiguousarray(
                np.asarray(self.pad_mask_flat, dtype=bool).reshape(-1), dtype=np.uint8
            )

    @property
    def g_hs_amb(self) -> float:
        """Heatsink-to-ambient thermal conductance (W/K)."""
        return 1.0 / max(float(self.rth_kw), 1e-9)

    @property
    def tau_s(self) -> float:
        """Lumped heatsink thermal time constant R_th * C_hs (seconds)."""
        return max(0.0, float(self.capacity_j_k)) * max(float(self.rth_kw), 0.0)

    @property
    def is_active(self) -> bool:
        """Return True when at least one PCB node couples to the heatsink."""
        if self.pad_conductance is None or self.pad_conductance.size == 0:
            return False
        total_g = float(np.sum(self.pad_conductance))
        if self.bottom_layer_only and self.top_conductance_scalar > 0.0:
            total_g += self.top_conductance_scalar * float(self.pad_conductance.size)
        return total_g > 0.0


def build_heatsink_coupling_vector(
    layer_count: int,
    rows: int,
    cols: int,
    dx: float,
    dy: float,
    H_map: np.ndarray,
    settings: Dict,
) -> np.ndarray:
    """Build the 1D conductance vector g (W/K) coupling PCB boundary nodes to T_hs."""
    env_mode = normalize_environment_mode(settings.get("environment_mode"))
    closed_enclosure = env_mode == "closed_enclosure"
    use_heatsink = bool(settings.get("use_heatsink", True))
    h_top, h_air_bot = _resolve_convection_coefficients(settings)
    pixel_area = float(dx) * float(dy)

    pad_thick_m = max(1e-6, float(settings.get("pad_th", 1.0)) * 1e-3)
    pad_k = float(settings.get("pad_k", 3.0))
    contact_factor = max(1e-6, float(settings.get("pad_contact_factor", 0.2)))
    h_sink = (pad_k / pad_thick_m) * contact_factor

    plane_cells = rows * cols
    g = np.zeros(layer_count * plane_cells, dtype=np.float64)
    contact = np.asarray(H_map, dtype=float).ravel() if use_heatsink else np.zeros(plane_cells)
    frac = settings.get("_board")
    surface = 1. if frac is None else frac.ravel()
    bot_slice = g[-plane_cells:]
    bot_slice += contact * (h_sink * pixel_area)
    if closed_enclosure:
        bot_slice += (surface-contact) * (h_air_bot * pixel_area)
        g[:plane_cells] += surface * (h_top * pixel_area)
    return g


def build_heatsink_model(
    layer_count: int,
    rows: int,
    cols: int,
    dx: float,
    dy: float,
    H_map: np.ndarray,
    settings: Dict,
    amb: float,
) -> Optional[HeatsinkModel]:
    """Construct a HeatsinkModel when dynamic heatsink/enclosure mode is active."""
    env_mode = normalize_environment_mode(settings.get("environment_mode"))
    closed_enclosure = env_mode == "closed_enclosure"
    use_heatsink = bool(settings.get("use_heatsink", True))
    sink_mode = str(settings.get("pad_sink_mode", "fixed") or "fixed").strip().lower()
    if sink_mode != "heatsink":
        return None
    h_map_bool = (
        np.asarray(H_map, dtype=bool)
        if use_heatsink
        else np.zeros((rows, cols), dtype=bool)
    )
    has_pad = bool(use_heatsink and np.any(h_map_bool))
    h_top, h_air_bot = _resolve_convection_coefficients(settings)
    if not closed_enclosure:
        if not has_pad:
            return None
    else:
        if not (has_pad or h_top > 0.0 or h_air_bot > 0.0):
            return None
    pad_conductance = build_heatsink_coupling_vector(
        layer_count, rows, cols, dx, dy, H_map, settings
    )
    rth_val = settings.get("heatsink_rth_kw", 5.0)
    rth_kw = max(1e-6, float(5.0 if rth_val is None else rth_val))
    pixel_area = float(dx) * float(dy)
    return HeatsinkModel(
        pad_conductance=pad_conductance,
        rth_kw=rth_kw,
        capacity_j_k=compute_heatsink_capacity_j_k(settings),
        initial_temp_c=float(amb),
        top_conductance_scalar=(h_top * pixel_area if closed_enclosure else 0.0),
        environment_mode=env_mode,
        bot_air_conductance_scalar=(h_air_bot * pixel_area if closed_enclosure else 0.0),
        pad_mask_flat=(h_map_bool.reshape(-1).astype(np.uint8) if closed_enclosure else None),
        surface_fraction=settings.get("_board"),
        contact_fraction=np.asarray(H_map).ravel() if use_heatsink else None,
    )


@dataclass
class SolverConfig:
    """
    Configuration for the thermal solver.

    Attributes
    ----------
    sim_time : float
        Total simulation time in seconds.
    amb : float
        Ambient temperature in degrees Celsius.
    dt_base : float
        Base time step in seconds.
    steps_target : int
        Target number of time steps.
    use_multi_phase : bool
        Whether to use multi-phase time stepping.
    snapshots_enabled : bool
        Whether to capture time-series snapshots.
    snap_times : List[float]
        Times at which to capture snapshots.
    steady_state : bool
        When True (and heat source is constant), solve ``K * T = Q + b`` directly
        in one linear solve instead of transient time stepping.
    early_stop : bool
        When True (and heat source is constant with no pending snapshots), stop
        transient stepping early once steady-state equilibrium is reached.
    """
    sim_time: float
    amb: float
    dt_base: float
    steps_target: int
    use_multi_phase: bool = True
    snapshots_enabled: bool = False
    snap_times: List[float] = None
    time_stepping: str = "multi_phase"
    steady_state: bool = False
    early_stop: bool = True
    track_component_peaks: bool = False
    fixed_offset: bool = False
    junctions: Optional[list] = None
    feedback: Optional[Any] = None

    def __post_init__(self):
        if self.snap_times is None:
            self.snap_times = []
        mode = str(self.time_stepping or "multi_phase").strip().lower()
        if mode not in {"auto", "geometric", "multi_phase", "two_phase", "uniform"}:
            mode = "multi_phase"
        self.time_stepping = mode


def _build_phase_plan(config: SolverConfig, node_count: int):
    """Return the validated time-step phase plan for a simulation."""
    mode = config.time_stepping
    auto_large = False
    if not config.use_multi_phase:
        mode = "uniform"
    elif mode == "geometric":
        mode = "uniform"
    elif mode == "auto":
        # Large direct-solver systems pay a high price for every distinct
        # matrix factorization (6 factorizations for 3-phase BE+BDF2 vs 1 for
        # derivative-start uniform BDF2). Switch to single-factorization
        # uniform BDF2 at 100k nodes.
        auto_large = node_count >= 100_000
        mode = "uniform" if auto_large else "multi_phase"

    if mode == "multi_phase":
        phase_defs = [
            {"name": "A", "frac": 0.08, "dt_scale": 0.5},
            {"name": "B", "frac": 0.35, "dt_scale": 1.0},
            {"name": "C", "frac": 0.57, "dt_scale": 2.0},
        ]
    elif mode == "two_phase":
        phase_defs = [
            {"name": "A", "frac": 0.15, "dt_scale": 0.5},
            {"name": "B", "frac": 0.85, "dt_scale": 1.5},
        ]
    else:
        phase_defs = [{"name": "uniform", "frac": 1.0, "dt_scale": 1.0}]
        if auto_large:
            legacy_defs = ((0.08, 0.5), (0.35, 1.0), (0.57, 2.0))
            phase_defs[0]["steps_override"] = sum(
                max(1, int(round(config.steps_target * fraction / scale)))
                for fraction, scale in legacy_defs
            )
            phase_defs[0]["derivative_start"] = True

    phase_times = [config.sim_time * p["frac"] for p in phase_defs]
    phase_times[-1] = config.sim_time - sum(phase_times[:-1])
    plan = []
    for phase_time, pdef in zip(phase_times, phase_defs):
        requested_dt = config.dt_base * pdef["dt_scale"]
        step_count = int(pdef.get("steps_override", max(1, int(round(phase_time / requested_dt)))))
        phase_dt = phase_time / step_count if phase_time > 0 else config.dt_base
        plan.append((pdef, phase_time, step_count, phase_dt))
    return mode, plan


def _build_geometric_phase_plan(config: SolverConfig):
    """Return a 5-phase geometrically growing BDF2 plan for matrix-free transients."""
    phase_specs = (
        ("G1", 0.01, 12),
        ("G2", 0.03, 12),
        ("G3", 0.08, 14),
        ("G4", 0.20, 16),
        ("G5", 0.68, 24),
    )
    phase_times = [config.sim_time * frac for _, frac, _ in phase_specs]
    phase_times[-1] = config.sim_time - sum(phase_times[:-1])

    valid_snaps = []
    if config.snapshots_enabled and config.snap_times:
        valid_snaps = sorted(
            float(t) for t in config.snap_times
            if 0.0 < float(t) <= config.sim_time + 1e-9
        )

    plan = []
    t_cursor = 0.0
    max_cap = max(24, int(config.steps_target))
    for (name, frac, base_steps), phase_time in zip(phase_specs, phase_times):
        t_end = t_cursor + phase_time
        step_count = base_steps
        if valid_snaps and phase_time > 0.0:
            snaps_in_phase = [
                t for t in valid_snaps if t_cursor - 1e-9 < t <= t_end + 1e-9
            ]
            if snaps_in_phase:
                step_count = max(step_count, len(snaps_in_phase))
                if len(snaps_in_phase) >= 2:
                    gaps = [
                        b - a
                        for a, b in zip(snaps_in_phase, snaps_in_phase[1:])
                        if (b - a) > 1e-9
                    ]
                    if gaps:
                        min_gap = min(gaps)
                        needed = int(math.ceil(phase_time / min_gap))
                        step_count = min(max_cap, max(step_count, needed))
        phase_dt = phase_time / step_count if phase_time > 0.0 else config.dt_base
        pdef = {"name": name, "frac": frac, "dt_scale": phase_dt / max(config.dt_base, 1e-12)}
        plan.append((pdef, phase_time, step_count, phase_dt))
        t_cursor = t_end
    return "geometric", plan


@dataclass
class SolverResult:
    """
    Results from the thermal solver.

    Attributes
    ----------
    T : np.ndarray
        Final temperature distribution, shape (layers, rows, cols).
    aborted : bool
        True if simulation was cancelled by user.
    step_counter : int
        Number of time steps completed.
    total_solve_time : float
        Total time spent in linear solves (seconds).
    total_factor_time : float
        Total time spent in matrix factorization (seconds).
    factor_count : int
        Number of factorizations performed.
    snapshot_stats : List[Dict]
        Statistics for each captured snapshot.
    snapshot_files : List[tuple]
        List of (time, filename) for saved snapshots.
    phase_metrics : List[Dict]
        Performance metrics for each solver phase.
    balance_history : List[Dict]
        Energy balance history for convergence checking.
    k_norm_info : Dict
        Normalization and debug information.
    """
    T: np.ndarray
    aborted: bool
    step_counter: int
    total_solve_time: float
    total_factor_time: float
    factor_count: int
    snapshot_stats: List[Dict]
    snapshot_files: List[tuple]
    phase_metrics: List[Dict]
    balance_history: List[Dict]
    k_norm_info: Dict
    T_peak: Optional[np.ndarray] = None
    pad_transient_history: Optional[Dict[str, Any]] = None


class _LinearOperator:
    """Lightweight matrix-free linear operator replacing scipy.sparse.linalg.LinearOperator."""

    def __init__(
        self,
        shape,
        matvec: Callable[[np.ndarray], np.ndarray],
        dtype=np.float64,
        *,
        matvec_into: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
        matvec_into_and_dot: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
        solve_into: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
    ):
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = np.dtype(dtype)
        self.matvec = matvec
        self._matvec_into = matvec_into
        self._matvec_into_and_dot = matvec_into_and_dot
        self._solve_into = solve_into

    def __call__(self, vector: np.ndarray) -> np.ndarray:
        return self.matvec(vector)


def _restrict_2x2_into(array: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Conservatively sum 2x2 spatial blocks of ``(layers, rows, cols)`` into ``out``."""
    layers, rows, cols = array.shape
    coarse_rows = (rows + 1) // 2
    coarse_cols = (cols + 1) // 2
    even_rows = (rows // 2) * 2
    even_cols = (cols // 2) * 2

    if rows == even_rows:
        row_sum = array[:, 0::2, :] + array[:, 1::2, :]
    else:
        row_sum = np.empty((layers, coarse_rows, cols), dtype=array.dtype)
        if even_rows > 0:
            row_sum[:, :-1, :] = (
                array[:, 0:even_rows:2, :] + array[:, 1:even_rows:2, :]
            )
        row_sum[:, -1, :] = array[:, -1, :]

    if cols == even_cols:
        np.add(row_sum[:, :, 0::2], row_sum[:, :, 1::2], out=out)
        return out
    if even_cols > 0:
        np.add(
            row_sum[:, :, 0:even_cols:2],
            row_sum[:, :, 1:even_cols:2],
            out=out[:, :, :-1],
        )
    out[:, :, -1] = row_sum[:, :, -1]
    return out


def _restrict_2x2(array: np.ndarray, dtype=None) -> np.ndarray:
    """Conservatively sum 2x2 spatial blocks on a ``(layers, rows, cols)`` array."""
    layers, rows, cols = array.shape
    out_dtype = array.dtype if dtype is None else dtype
    out = np.empty(
        (layers, (rows + 1) // 2, (cols + 1) // 2),
        dtype=out_dtype,
    )
    return _restrict_2x2_into(array, out)


def _coarsen_structured_operator(
    operator: "StructuredThermalOperator",
    dtype=np.float64,
) -> "StructuredThermalOperator":
    """Return the exact Galerkin 2x2 spatial coarsening ``P^T K P``."""
    layers = operator.layer_count
    rows = operator.rows
    cols = operator.cols
    coarse_rows = (rows + 1) // 2
    coarse_cols = (cols + 1) // 2
    even_rows = (rows // 2) * 2
    even_cols = (cols // 2) * 2

    if coarse_cols > 1:
        gx_odd = operator.gx[:, :, 1::2]
        if rows == even_rows:
            gx_c = gx_odd[:, 0::2, :] + gx_odd[:, 1::2, :]
        else:
            gx_c = np.empty((layers, coarse_rows, coarse_cols - 1), dtype=dtype)
            if even_rows > 0:
                gx_c[:, :-1, :] = (
                    gx_odd[:, 0:even_rows:2, :] + gx_odd[:, 1:even_rows:2, :]
                )
            gx_c[:, -1, :] = gx_odd[:, -1, :]
    else:
        gx_c = np.empty((layers, coarse_rows, 0), dtype=dtype)

    if coarse_rows > 1:
        gy_odd = operator.gy[:, 1::2, :]
        if cols == even_cols:
            gy_c = gy_odd[:, :, 0::2] + gy_odd[:, :, 1::2]
        else:
            gy_c = np.empty((layers, coarse_rows - 1, coarse_cols), dtype=dtype)
            if even_cols > 0:
                gy_c[:, :, :-1] = (
                    gy_odd[:, :, 0:even_cols:2] + gy_odd[:, :, 1:even_cols:2]
                )
            gy_c[:, :, -1] = gy_odd[:, :, -1]
    else:
        gy_c = np.empty((layers, 0, coarse_cols), dtype=dtype)

    if layers > 1 and operator.gz.size:
        gz_c = _restrict_2x2(operator.gz, dtype=dtype)
    else:
        gz_c = np.empty((0, coarse_rows, coarse_cols), dtype=dtype)

    boundary_c = _restrict_2x2(
        operator.boundary_diag.reshape(layers, rows, cols),
        dtype=dtype,
    ).reshape(-1)
    diagonal_view = np.array(
        boundary_c.reshape(layers, coarse_rows, coarse_cols),
        dtype=dtype,
        copy=True,
    )
    if coarse_cols > 1:
        diagonal_view[:, :, :-1] += gx_c
        diagonal_view[:, :, 1:] += gx_c
    if coarse_rows > 1:
        diagonal_view[:, :-1, :] += gy_c
        diagonal_view[:, 1:, :] += gy_c
    if layers > 1 and gz_c.size:
        diagonal_view[:-1, :, :] += gz_c
        diagonal_view[1:, :, :] += gz_c

    return StructuredThermalOperator(
        layer_count=layers,
        rows=coarse_rows,
        cols=coarse_cols,
        gx=np.ascontiguousarray(gx_c, dtype=dtype),
        gy=np.ascontiguousarray(gy_c, dtype=dtype),
        gz=np.ascontiguousarray(gz_c, dtype=dtype),
        boundary_diag=np.ascontiguousarray(boundary_c, dtype=dtype),
        stiffness_diag=np.ascontiguousarray(diagonal_view.reshape(-1), dtype=dtype),
    )


def _adjust_multigrid_spacing(coarse):
    """Approximate the doubled in-plane spacing on a PCG auxiliary grid.

    Piecewise-constant Galerkin aggregation sums the crossing face widths.
    For a smooth temperature field the coarse cell centres are also twice
    as far apart. Account for that distance once per level, leaving all
    through-plane and surface terms intact. Rebuild the diagonal from
    positive terms so high copper contrast cannot cause cancellation.
    """
    coarse.gx *= .5
    coarse.gy *= .5
    diag = coarse.stiffness_diag.reshape(coarse.layer_count, coarse.rows, coarse.cols)
    diag[:] = coarse.boundary_diag.reshape(diag.shape)
    diag[:, :, :-1] += coarse.gx
    diag[:, :, 1:] += coarse.gx
    diag[:, :-1] += coarse.gy
    diag[:, 1:] += coarse.gy
    if coarse.gz.size:
        diag[:-1] += coarse.gz
        diag[1:] += coarse.gz


def _assemble_structured_dense(
    operator: "StructuredThermalOperator",
    scaled_capacity: np.ndarray,
) -> np.ndarray:
    """Assemble ``K + diag(scaled_capacity)`` as a dense float64 matrix on a coarse grid."""
    layers = operator.layer_count
    rows = operator.rows
    cols = operator.cols
    plane_cells = rows * cols
    node_count = layers * plane_cells
    diagonal = operator.stiffness_diag.astype(np.float64, copy=False) + np.asarray(
        scaled_capacity, dtype=np.float64
    )
    matrix = np.zeros((node_count, node_count), dtype=np.float64)
    np.fill_diagonal(matrix, diagonal)

    if cols > 1:
        layer_base = np.arange(layers, dtype=np.int64)[:, None, None] * plane_cells
        row_base = np.arange(rows, dtype=np.int64)[None, :, None] * cols
        col_base = np.arange(cols - 1, dtype=np.int64)[None, None, :]
        left = (layer_base + row_base + col_base).reshape(-1)
        right = left + 1
        conductance = -operator.gx.astype(np.float64, copy=False).reshape(-1)
        matrix[left, right] += conductance
        matrix[right, left] += conductance

    if rows > 1:
        layer_base = np.arange(layers, dtype=np.int64)[:, None, None] * plane_cells
        row_base = np.arange(rows - 1, dtype=np.int64)[None, :, None] * cols
        col_base = np.arange(cols, dtype=np.int64)[None, None, :]
        upper = (layer_base + row_base + col_base).reshape(-1)
        lower = upper + cols
        conductance = -operator.gy.astype(np.float64, copy=False).reshape(-1)
        matrix[upper, lower] += conductance
        matrix[lower, upper] += conductance

    if layers > 1 and operator.gz.size:
        plane_idx = np.arange(plane_cells, dtype=np.int64)[None, :]
        top = (
            np.arange(layers - 1, dtype=np.int64)[:, None] * plane_cells + plane_idx
        ).reshape(-1)
        bottom = top + plane_cells
        conductance = -operator.gz.astype(np.float64, copy=False).reshape(-1)
        matrix[top, bottom] += conductance
        matrix[bottom, top] += conductance

    return matrix


def _apply_with_diagonal_f32_into(
    layer_count: int,
    rows: int,
    cols: int,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    diag_mass: np.ndarray,
    vec: np.ndarray,
    out: np.ndarray,
) -> np.ndarray:
    """In-place float32 structured matvec into ``out``."""
    values = vec.reshape(layer_count, rows, cols)
    res = out.reshape(layer_count, rows, cols)
    np.multiply(diag_mass.reshape(values.shape), values, out=res)
    if cols > 1:
        diff = values[:, :, :-1] - values[:, :, 1:]
        diff *= gx
        res[:, :, :-1] += diff
        res[:, :, 1:] -= diff
    if rows > 1:
        diff = values[:, :-1, :] - values[:, 1:, :]
        diff *= gy
        res[:, :-1, :] += diff
        res[:, 1:, :] -= diff
    if layer_count > 1 and gz.size:
        diff = values[:-1, :, :] - values[1:, :, :]
        diff *= gz
        res[:-1, :, :] += diff
        res[1:, :, :] -= diff
    return out


def _smooth_f32(
    layer_count: int,
    rows: int,
    cols: int,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    diag_mass: np.ndarray,
    omega_inv: Optional[np.ndarray],
    rhs: np.ndarray,
    x: np.ndarray,
    scratch: Optional[np.ndarray],
    iterations: int,
    zero_init: bool,
    reverse: bool = False,
) -> np.ndarray:
    """Run float32 smoothing (v5 Red-Black Z-line or v3 damped Jacobi) in-place on ``x``."""
    if _can_use_zline_structured():
        native_out = rbgs_zline_f32_native(
            layer_count,
            rows,
            cols,
            gx,
            gy,
            gz,
            diag_mass,
            rhs,
            x,
            steps=iterations,
            zero_init=zero_init,
            reverse=reverse,
        )
        if native_out is not None:
            if native_out is not x:
                np.copyto(x, native_out)
            return x

    if damped_jacobi_f32_native is not None:
        native_out = damped_jacobi_f32_native(
            layer_count,
            rows,
            cols,
            gx,
            gy,
            gz,
            diag_mass,
            omega_inv,
            rhs,
            x,
            iterations,
            zero_init=zero_init,
            scratch=scratch,
        )
        if native_out is not None:
            if native_out is not x:
                np.copyto(x, native_out)
            return x

    if zero_init:
        np.multiply(omega_inv, rhs, out=x)
        remaining = max(0, iterations - 1)
    else:
        remaining = iterations
    for _ in range(remaining):
        _apply_with_diagonal_f32_into(
            layer_count, rows, cols, gx, gy, gz, diag_mass, x, scratch
        )
        np.subtract(rhs, scratch, out=scratch)
        scratch *= omega_inv
        x += scratch
    return x


def _residual_restrict_2x2_f32(
    layer_count: int,
    rows: int,
    cols: int,
    gx: np.ndarray,
    gy: np.ndarray,
    gz: np.ndarray,
    diag_mass: np.ndarray,
    rhs: np.ndarray,
    x: np.ndarray,
    scratch: Optional[np.ndarray],
    coarse_rhs: np.ndarray,
) -> np.ndarray:
    """Compute float32 residual ``rhs - A*x`` and 2x2-restrict into ``coarse_rhs``."""
    if residual_restrict_2x2_f32_native is not None:
        native_out = residual_restrict_2x2_f32_native(
            layer_count,
            rows,
            cols,
            gx,
            gy,
            gz,
            diag_mass,
            rhs,
            x,
            out=coarse_rhs,
        )
        if native_out is not None:
            if native_out is not coarse_rhs:
                np.copyto(coarse_rhs, native_out)
            return coarse_rhs

    if scratch is None:
        scratch = np.empty_like(x)
    _apply_with_diagonal_f32_into(
        layer_count, rows, cols, gx, gy, gz, diag_mass, x, scratch
    )
    np.subtract(rhs, scratch, out=scratch)
    _restrict_2x2_into(
        scratch.reshape(layer_count, rows, cols),
        coarse_rhs.reshape(layer_count, (rows + 1) // 2, (cols + 1) // 2),
    )
    return coarse_rhs


def _prolong_add_2x2_f32(
    layer_count: int,
    rows: int,
    cols: int,
    coarse_x: np.ndarray,
    fine_x: np.ndarray,
) -> None:
    """In-place add float32 piecewise-constant 2x2 prolongation into ``fine_x``."""
    if prolong_add_2x2_f32_native is not None and prolong_add_2x2_f32_native(
        layer_count, rows, cols, coarse_x, fine_x
    ):
        return
    coarse_rows = (rows + 1) // 2
    coarse_cols = (cols + 1) // 2
    coarse_view = coarse_x.reshape(layer_count, coarse_rows, coarse_cols)
    fine_view = fine_x.reshape(layer_count, rows, cols)
    fine_view[:, 0::2, 0::2] += coarse_view
    if cols > 1:
        fine_view[:, 0::2, 1::2] += coarse_view[:, :, : cols // 2]
    if rows > 1:
        fine_view[:, 1::2, 0::2] += coarse_view[:, : rows // 2, :]
    if rows > 1 and cols > 1:
        fine_view[:, 1::2, 1::2] += coarse_view[:, : rows // 2, : cols // 2]


def _build_coarse_solver(
    coarsest_op: "StructuredThermalOperator",
    scaled_capacity: np.ndarray,
):
    """Assemble and factorize the coarsest float64 dense system using pure NumPy."""
    scaled_cap_f64 = np.asarray(scaled_capacity, dtype=np.float64)
    coarse_matrix = _assemble_structured_dense(coarsest_op, scaled_cap_f64)
    n = coarse_matrix.shape[0]
    if n == 0:
        return lambda rhs: np.empty(0, dtype=np.float64)

    diag = np.diag(coarse_matrix)
    if np.all(diag > 1e-30):
        try:
            inv_sqrt_d = 1.0 / np.sqrt(diag)
            scaled = (coarse_matrix * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
            chol_l = np.linalg.cholesky(scaled)
            chol_l_inv = np.linalg.solve(chol_l, np.eye(n, dtype=np.float64))
            if np.all(np.isfinite(chol_l_inv)):
                def _solve_cholesky(rhs, _l_inv=chol_l_inv, _inv_sqrt_d=inv_sqrt_d):
                    vec = _inv_sqrt_d * np.asarray(rhs, dtype=np.float64).reshape(-1)
                    return _inv_sqrt_d * (_l_inv.T @ (_l_inv @ vec))

                return _solve_cholesky
        except np.linalg.LinAlgError:
            pass

    try:
        coarse_inv_mat = np.linalg.solve(coarse_matrix, np.eye(n, dtype=np.float64))
        if np.all(np.isfinite(coarse_inv_mat)):
            return lambda rhs, _inv_mat=coarse_inv_mat: _inv_mat @ np.asarray(
                rhs, dtype=np.float64
            ).reshape(-1)
    except np.linalg.LinAlgError:
        pass

    coarse_diag = (
        coarsest_op.stiffness_diag.astype(np.float64, copy=False) + scaled_cap_f64
    )
    coarse_inv = np.divide(
        1.0,
        coarse_diag,
        out=np.zeros_like(coarse_diag),
        where=np.abs(coarse_diag) > 1e-30,
    )
    return lambda rhs, _inv=coarse_inv: _inv * np.asarray(rhs, dtype=np.float64).reshape(-1)


class _BaseGeometricMultigrid:
    """Shared float64 <-> float32 V-cycle entrypoints for multigrid preconditioners."""

    def _init_level0_workspace_state(self, level0_size: int) -> None:
        self._level0_size = int(level0_size)
        self._bound_ap = None
        self._bound_z = None
        self._bound_views = None
        self._owned_level0_bufs = None

    def _bind_level0_workspaces(self, buf_ap: np.ndarray, buf_z: np.ndarray) -> None:
        """Share caller float64 PCG workspaces ``(ap, z)`` as Level-0 float32 buffers."""
        n = self._level0_size
        ap_f32 = np.asarray(buf_ap).view(np.float32).reshape(-1)
        z_f32 = np.asarray(buf_z).view(np.float32).reshape(-1)
        if ap_f32.size >= 2 * n and z_f32.size >= n:
            self._bound_ap = buf_ap
            self._bound_z = buf_z
            self._bound_views = (ap_f32[:n], ap_f32[n : 2 * n], z_f32[:n])
            self._owned_level0_bufs = None
        else:
            self._unbind_level0_workspaces()

    def _unbind_level0_workspaces(self) -> None:
        """Detach borrowed Level-0 workspace views so caller buffers can be freed."""
        self._bound_ap = None
        self._bound_z = None
        self._bound_views = None
        if self._owned_level0_bufs is not None:
            self._rhs_bufs[0], self._x_bufs[0], owned_scratch = self._owned_level0_bufs
            if self._scratch_bufs:
                self._scratch_bufs[0] = owned_scratch
        else:
            self._rhs_bufs[0] = None
            self._x_bufs[0] = None
            if self._scratch_bufs:
                self._scratch_bufs[0] = None

    def _needs_level0_scratch(self) -> bool:
        return True

    def _ensure_scratch(self, level: int) -> np.ndarray:
        buf = self._scratch_bufs[level]
        if buf is None:
            size = self._level0_size if level == 0 else self._rhs_bufs[level].size
            buf = np.empty(size, dtype=np.float32)
            self._scratch_bufs[level] = buf
            if level == 0 and self._owned_level0_bufs is not None:
                self._owned_level0_bufs = (
                    self._owned_level0_bufs[0],
                    self._owned_level0_bufs[1],
                    buf,
                )
        return buf

    def _ensure_level0_bufs(self, rhs=None, out=None) -> None:
        if (
            self._bound_views is not None
            and (rhs is None or not np.shares_memory(rhs, self._bound_ap))
            and (out is None or not np.shares_memory(out, self._bound_ap))
        ):
            rhs0, x0, scratch0 = self._bound_views
            self._rhs_bufs[0] = rhs0
            self._x_bufs[0] = x0
            if self._scratch_bufs:
                self._scratch_bufs[0] = scratch0
            return
        if self._owned_level0_bufs is None:
            n = self._level0_size
            need_l0_scratch = bool(self._scratch_bufs) and self._needs_level0_scratch()
            self._owned_level0_bufs = (
                np.empty(n, dtype=np.float32),
                np.empty(n, dtype=np.float32),
                np.empty(n, dtype=np.float32) if need_l0_scratch else None,
            )
        self._rhs_bufs[0], self._x_bufs[0], owned_scratch = self._owned_level0_bufs
        if self._scratch_bufs:
            self._scratch_bufs[0] = owned_scratch

    def _prepare_rhs(self, rhs: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        rhs_arr = _as_1d_contiguous_f64(rhs)
        self._ensure_level0_bufs(rhs=rhs_arr, out=out)
        if not (
            HAS_NATIVE_PCG
            and f64_to_f32_native is not None
            and f64_to_f32_native(rhs_arr, self._rhs_bufs[0])
        ):
            np.copyto(self._rhs_bufs[0], rhs_arr, casting="unsafe")
        return rhs_arr

    def solve_into(self, rhs: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Apply one symmetric V-cycle into preallocated float64 buffer ``out``."""
        self._prepare_rhs(rhs, out=out)
        self._cycle(0)
        np.copyto(out, self._x_bufs[0])
        return out

    def solve_direction(self, rhs, direction, previous):
        """Use the V-cycle workspace directly without writing a float64 copy."""
        residual = self._prepare_rhs(rhs, out=direction)
        self._cycle(0)
        return pcg_direction_native(self._x_bufs[0], residual, direction, previous)

    def solve_into_and_dot(self, rhs_f64: np.ndarray, out_f64: np.ndarray) -> float:
        """Apply one V-cycle into ``out_f64`` and return ``dot(rhs_f64, out_f64)``."""
        rhs_arr = self._prepare_rhs(rhs_f64, out=out_f64)
        self._cycle(0)
        x0_f32 = self._x_bufs[0]
        if HAS_NATIVE_PCG and f32_to_f64_dot_native is not None:
            dot_val = f32_to_f64_dot_native(x0_f32, rhs_arr, out_f64)
            if dot_val is not None:
                return float(dot_val)
        np.copyto(out_f64, x0_f32)
        return _dot_f64(rhs_arr, out_f64.reshape(-1))

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Apply one symmetric V-cycle and return a fresh float64 array."""
        out = np.empty(self._level0_size, dtype=np.float64)
        return self.solve_into(rhs, out)

    def fmg_initial_guess(self, rhs_f64: np.ndarray, out_f64: np.ndarray) -> np.ndarray:
        """Compute a Full-Multigrid initial guess into preallocated ``out_f64``."""
        num_levels = len(self._rhs_bufs)
        self._prepare_rhs(rhs_f64, out=out_f64)
        if num_levels < 2:
            self._cycle(0)
            np.copyto(out_f64.reshape(-1), self._x_bufs[0])
            return out_f64
        for level in range(num_levels - 1):
            layers, rows, cols = self._level_shape(level)
            _restrict_2x2_into(
                self._rhs_bufs[level].reshape(layers, rows, cols),
                self._rhs_bufs[level + 1].reshape(layers, (rows + 1) // 2, (cols + 1) // 2),
            )
        coarsest = num_levels - 1
        sol = self.coarse_solver(self._rhs_bufs[coarsest].astype(np.float64, copy=False))
        np.copyto(self._x_bufs[coarsest], np.asarray(sol, dtype=np.float64).reshape(-1), casting="unsafe")
        for level in range(coarsest - 1, -1, -1):
            layers, rows, cols = self._level_shape(level)
            self._x_bufs[level].fill(0.0)
            _prolong_add_2x2_f32(layers, rows, cols, self._x_bufs[level + 1], self._x_bufs[level])
            self._cycle(level, zero_init=False)
        np.copyto(out_f64.reshape(-1), self._x_bufs[0])
        return out_f64


class _StructuredGeometricMultigrid(_BaseGeometricMultigrid):
    """Mixed-precision float32 V-cycle geometric multigrid preconditioner."""

    def __init__(
        self,
        operators: List["StructuredThermalOperator"],
        capacity: np.ndarray,
        derivative_scale: float,
        omega: float = 0.72,
        smooth_steps: Optional[int] = None,
    ):
        self.operators = operators
        self.omega = float(omega)
        use_zline = _can_use_zline_structured()
        self.smooth_steps = (
            int(smooth_steps)
            if smooth_steps is not None
            else (1 if use_zline else 2)
        )
        self.gxs: List[np.ndarray] = []
        self.gys: List[np.ndarray] = []
        self.gzs: List[np.ndarray] = []
        self.diag_masses: List[np.ndarray] = []
        self.omega_inv_diags: List[Optional[np.ndarray]] = []

        scaled_cap_f64 = np.ascontiguousarray(
            float(derivative_scale) * capacity, dtype=np.float64
        ).reshape(-1)
        scaled_cap_f32: Optional[np.ndarray] = None

        for level_idx, level_op in enumerate(self.operators):
            if level_idx == 0:
                diag_mass_f64 = level_op.boundary_diag + scaled_cap_f64
                diag_mass = np.ascontiguousarray(diag_mass_f64, dtype=np.float32)
                if use_zline:
                    omega_inv = None
                else:
                    diagonal_f64 = level_op.stiffness_diag + scaled_cap_f64
                    inv_diag = np.divide(
                        1.0,
                        diagonal_f64,
                        out=np.zeros_like(diagonal_f64),
                        where=np.abs(diagonal_f64) > 1e-30,
                    )
                    omega_inv = np.ascontiguousarray(
                        self.omega * inv_diag, dtype=np.float32
                    )
                scaled_cap_f32 = scaled_cap_f64.astype(np.float32)
            else:
                prev_op = self.operators[level_idx - 1]
                scaled_cap_f32 = np.ascontiguousarray(
                    _restrict_2x2(
                        scaled_cap_f32.reshape(
                            prev_op.layer_count, prev_op.rows, prev_op.cols
                        ),
                        dtype=np.float32,
                    ).reshape(-1),
                    dtype=np.float32,
                )
                diag_mass = np.ascontiguousarray(
                    level_op.boundary_diag.astype(np.float32, copy=False)
                    + scaled_cap_f32,
                    dtype=np.float32,
                )
                if use_zline:
                    omega_inv = None
                else:
                    diagonal = (
                        level_op.stiffness_diag.astype(np.float32, copy=False)
                        + scaled_cap_f32
                    )
                    inv_diag = np.divide(
                        np.float32(1.0),
                        diagonal,
                        out=np.zeros_like(diagonal),
                        where=np.abs(diagonal) > np.float32(1e-30),
                    )
                    omega_inv = np.ascontiguousarray(
                        np.float32(self.omega) * inv_diag, dtype=np.float32
                    )

            self.gxs.append(np.ascontiguousarray(level_op.gx, dtype=np.float32))
            self.gys.append(np.ascontiguousarray(level_op.gy, dtype=np.float32))
            self.gzs.append(np.ascontiguousarray(level_op.gz, dtype=np.float32))
            self.diag_masses.append(diag_mass)
            self.omega_inv_diags.append(omega_inv)

        coarsest_cap = scaled_cap_f64 if len(self.operators) == 1 else scaled_cap_f32
        self.coarse_solver = _build_coarse_solver(self.operators[-1], coarsest_cap)

        self._init_level0_workspace_state(self.operators[0].shape[0])
        self._rhs_bufs = [None] + [
            np.empty(op.shape[0], dtype=np.float32) for op in self.operators[1:]
        ]
        self._x_bufs = [None] + [
            np.empty(op.shape[0], dtype=np.float32) for op in self.operators[1:]
        ]
        if len(self.operators) > 1:
            if use_zline and residual_restrict_2x2_f32_native is not None:
                self._scratch_bufs = [None] * (len(self.operators) - 1)
            else:
                self._scratch_bufs = [None] + [
                    np.empty(op.shape[0], dtype=np.float32) for op in self.operators[1:-1]
                ]
        else:
            self._scratch_bufs = []

    def _needs_level0_scratch(self) -> bool:
        return not (_can_use_zline_structured() and residual_restrict_2x2_f32_native is not None)

    def _get_omega_inv_diag(self, level: int) -> np.ndarray:
        omega_inv = self.omega_inv_diags[level]
        if omega_inv is None:
            op = self.operators[level]
            b_f32 = op.boundary_diag.astype(np.float32, copy=False)
            s_f32 = op.stiffness_diag.astype(np.float32, copy=False)
            diagonal = s_f32 + (self.diag_masses[level] - b_f32)
            inv_diag = np.divide(
                np.float32(1.0),
                diagonal,
                out=np.zeros_like(diagonal),
                where=np.abs(diagonal) > np.float32(1e-30),
            )
            omega_inv = np.ascontiguousarray(
                np.float32(self.omega) * inv_diag, dtype=np.float32
            )
            self.omega_inv_diags[level] = omega_inv
        return omega_inv

    def _level_shape(self, level: int):
        op = self.operators[level]
        return op.layer_count, op.rows, op.cols

    def _cycle(self, level: int, zero_init: bool = True) -> None:
        if level == len(self.operators) - 1:
            sol = self.coarse_solver(
                self._rhs_bufs[level].astype(np.float64, copy=False)
            )
            np.copyto(self._x_bufs[level], np.asarray(sol, dtype=np.float64).reshape(-1), casting="unsafe")
            return

        op = self.operators[level]
        gx = self.gxs[level]
        gy = self.gys[level]
        gz = self.gzs[level]
        diag_mass = self.diag_masses[level]
        rhs = self._rhs_bufs[level]
        x = self._x_bufs[level]
        use_zline = _can_use_zline_structured()
        omega_inv = None if use_zline else self._get_omega_inv_diag(level)
        scratch = None if use_zline else self._ensure_scratch(level)

        _smooth_f32(
            op.layer_count,
            op.rows,
            op.cols,
            gx,
            gy,
            gz,
            diag_mass,
            omega_inv,
            rhs,
            x,
            scratch,
            self.smooth_steps,
            zero_init=zero_init,
            reverse=False,
        )
        restrict_scratch = (
            None
            if residual_restrict_2x2_f32_native is not None
            else self._ensure_scratch(level)
        )
        _residual_restrict_2x2_f32(
            op.layer_count,
            op.rows,
            op.cols,
            gx,
            gy,
            gz,
            diag_mass,
            rhs,
            x,
            restrict_scratch,
            self._rhs_bufs[level + 1],
        )
        self._cycle(level + 1)
        _prolong_add_2x2_f32(
            op.layer_count,
            op.rows,
            op.cols,
            self._x_bufs[level + 1],
            x,
        )
        use_zline_post = _can_use_zline_structured()
        _smooth_f32(
            op.layer_count,
            op.rows,
            op.cols,
            gx,
            gy,
            gz,
            diag_mass,
            None if use_zline_post else self._get_omega_inv_diag(level),
            rhs,
            x,
            None if use_zline_post else self._ensure_scratch(level),
            self.smooth_steps,
            zero_init=False,
            reverse=True,
        )


def _capacity_cache_key(capacity: Optional[np.ndarray]):
    """Build a weakref-backed identity+shape+sample key without copying capacity."""
    if capacity is None:
        return None
    size = capacity.size
    if size == 0:
        samples = ()
    elif size <= 8:
        samples = tuple(float(capacity[i]) for i in range(size))
    else:
        step = (size - 1) // 7
        indices = tuple(range(0, size - 1, step))[:7] + (size - 1,)
        samples = tuple(float(capacity[i]) for i in indices)
    return (
        weakref.ref(capacity),
        capacity.shape,
        str(capacity.dtype),
        samples,
    )


@dataclass
class StructuredThermalOperator:
    """Matrix-free thermal operator for the regular multilayer grid."""

    layer_count: int
    rows: int
    cols: int
    gx: np.ndarray
    gy: np.ndarray
    gz: np.ndarray
    boundary_diag: np.ndarray
    stiffness_diag: np.ndarray

    def __post_init__(self):
        self._coarse_operators = None
        self._preconditioner_cache = {}

    @property
    def shape(self):
        """Return the equivalent square matrix shape."""
        node_count = self.layer_count * self.rows * self.cols
        return node_count, node_count

    @property
    def nnz_estimate(self):
        """Return the non-zero count of the equivalent assembled matrix."""
        edge_count = self.gx.size + self.gy.size + self.gz.size
        return int(self.shape[0] + 2 * edge_count)

    @property
    def nnz(self) -> int:
        """Compatibility alias returning the non-zero count estimate."""
        return self.nnz_estimate

    def diagonal(self) -> np.ndarray:
        """Return the stiffness diagonal as a 1D float64 copy."""
        return self.stiffness_diag.astype(np.float64, copy=True)

    def toarray(self) -> np.ndarray:
        """Assemble the dense float64 stiffness matrix (intended for small test grids)."""
        return _assemble_structured_dense(self, np.zeros(self.shape[0], dtype=np.float64))

    def clear_caches(self):
        """Release cached coarse operator hierarchies and preconditioners."""
        self._preconditioner_cache.clear()
        self._coarse_operators = None

    def _apply_with_diagonal(self, diag_mass: np.ndarray, vector) -> np.ndarray:
        """Apply conduction fluxes plus an arbitrary diagonal mass term."""
        if (
            isinstance(vector, np.ndarray)
            and vector.dtype == np.float64
            and vector.ndim == 1
            and vector.flags.c_contiguous
        ):
            flat_vector = vector
        else:
            flat_vector = np.ascontiguousarray(vector, dtype=np.float64).reshape(-1)

        if HAS_NATIVE_CORE:
            native_result = apply_structured_native(
                self.layer_count,
                self.rows,
                self.cols,
                self.gx,
                self.gy,
                self.gz,
                diag_mass,
                flat_vector,
            )
            if native_result is not None:
                return native_result

        values = flat_vector.reshape(self.layer_count, self.rows, self.cols)
        result = diag_mass.reshape(values.shape) * values

        if self.cols > 1:
            difference = values[:, :, :-1] - values[:, :, 1:]
            flux = self.gx * difference
            result[:, :, :-1] += flux
            result[:, :, 1:] -= flux
        if self.rows > 1:
            difference = values[:, :-1, :] - values[:, 1:, :]
            flux = self.gy * difference
            result[:, :-1, :] += flux
            result[:, 1:, :] -= flux
        if self.layer_count > 1 and self.gz.size:
            difference = values[:-1, :, :] - values[1:, :, :]
            flux = self.gz * difference
            result[:-1, :, :] += flux
            result[1:, :, :] -= flux
        return result.reshape(-1)

    def dot(self, vector):
        """Apply the stiffness operator without assembling a sparse matrix."""
        return self._apply_with_diagonal(self.boundary_diag, vector)

    def _get_multigrid_operators(
        self, coarse_max_nodes: int = 256, max_levels: int = 12
    ) -> List["StructuredThermalOperator"]:
        """Build and cache the float32 coarsened stiffness operator hierarchy."""
        if self._coarse_operators is not None:
            return self._coarse_operators
        levels = [self]
        current = self
        for level_idx in range(max_levels - 1):
            if level_idx > 0 and current.shape[0] <= coarse_max_nodes:
                break
            if current.rows <= 2 and current.cols <= 2:
                break
            current = _coarsen_structured_operator(current, dtype=np.float32)
            _adjust_multigrid_spacing(current)
            levels.append(current)
        self._coarse_operators = levels
        return levels

    def implicit_linear_operator(self, capacity, derivative_scale):
        """Return ``K + derivative_scale * C`` as a ``_LinearOperator`` and MG preconditioner."""
        if (
            isinstance(capacity, np.ndarray)
            and capacity.dtype == np.float64
            and capacity.ndim == 1
            and capacity.flags.c_contiguous
        ):
            cap_arr = capacity
        else:
            cap_arr = np.ascontiguousarray(capacity, dtype=np.float64).reshape(-1)
        scale = float(derivative_scale)
        scaled_capacity = scale * cap_arr
        diag_mass = np.ascontiguousarray(
            self.boundary_diag + scaled_capacity, dtype=np.float64
        )
        shape = self.shape

        def matvec(vector):
            return self._apply_with_diagonal(diag_mass, vector)

        operator = _LinearOperator(shape, matvec=matvec, dtype=np.float64)

        if self.rows < 8 or self.cols < 8:
            diagonal = self.stiffness_diag + scaled_capacity
            inverse_diagonal = np.divide(
                1.0,
                diagonal,
                out=np.zeros_like(diagonal),
                where=np.abs(diagonal) > 1e-30,
            )
            preconditioner = _LinearOperator(
                shape,
                matvec=lambda vector: inverse_diagonal * vector,
                dtype=np.float64,
                solve_into=lambda v, out: np.multiply(inverse_diagonal, v, out=out),
            )
            return operator, preconditioner

        cap_key = _capacity_cache_key(cap_arr)
        cached = self._preconditioner_cache.get(scale)
        if cached is not None and cached[0] == cap_key:
            multigrid = cached[1]
        else:
            self._preconditioner_cache.clear()
            multigrid = _StructuredGeometricMultigrid(
                self._get_multigrid_operators(),
                cap_arr,
                scale,
            )
            self._preconditioner_cache[scale] = (cap_key, multigrid)

        preconditioner = _LinearOperator(
            shape,
            matvec=multigrid.solve,
            dtype=np.float64,
            solve_into=multigrid.solve_into,
        )
        if HAS_NATIVE_DIRECTION and HAS_NATIVE_PCG:
            preconditioner._solve_direction = multigrid.solve_direction
        preconditioner._solve_into_and_dot = multigrid.solve_into_and_dot
        preconditioner._fmg_initial_guess = multigrid.fmg_initial_guess
        preconditioner._bind_level0_workspaces = multigrid._bind_level0_workspaces
        preconditioner._unbind_level0_workspaces = multigrid._unbind_level0_workspaces
        return operator, preconditioner


def _harmonic_sheet_conductance(s_a, s_b):
    """Exact finite-volume harmonic mean of neighboring cell sheet conductances."""
    s_sum = s_a + s_b
    return np.divide(2.0 * s_a * s_b, s_sum, out=np.zeros_like(s_sum), where=s_sum > 0.0)


def _layer_sheet_conductance(
    mask: np.ndarray,
    k_cu: float,
    k_fr4: float,
    t_cu_l: float,
    t_fr4_l: float,
) -> np.ndarray:
    """Compute per-cell sheet conductance ``s = k * t`` (Cu cells include parallel FR4)."""
    s_fr4 = float(k_fr4) * float(t_fr4_l)
    s_cu = float(k_cu) * float(t_cu_l) + s_fr4
    return s_fr4 + np.asarray(mask, dtype=np.float64) * (s_cu - s_fr4)


def _compute_layer_luts(
    layer_count: int,
    t_cu: np.ndarray,
    t_fr4_eff: np.ndarray,
    k_cu: float,
    k_fr4: float,
    dx: float,
    dy: float,
    gap_m: List[float],
    rho_cu: float = 8960.0,
    cp_cu: float = 385.0,
    rho_fr4: float = 1850.0,
    cp_fr4: float = 1100.0,
    pad_cap_areal: float = 0.0,
):
    """Precompute compact 3-value edge conductance and 2-value capacity LUTs."""
    pixel_area = float(dx) * float(dy)
    k0 = float(k_fr4)
    k1 = float(k_cu)
    gx_lut = np.empty((layer_count, 3), dtype=np.float64)
    gy_lut = np.empty((layer_count, 3), dtype=np.float64)
    cap_lut = np.empty((layer_count, 2), dtype=np.float64)

    for layer_idx in range(layer_count):
        t0 = float(t_fr4_eff[layer_idx])
        t1 = float(t_cu[layer_idx])
        s_fr4 = k0 * t0
        s_cu = k1 * t1 + s_fr4
        s_01 = (2.0 * s_fr4 * s_cu) / (s_fr4 + s_cu) if (s_fr4 + s_cu) > 0.0 else 0.0
        s_pair = (s_fr4, s_01, s_cu)
        for m in range(3):
            gx_lut[layer_idx, m] = s_pair[m] * dy / dx
            gy_lut[layer_idx, m] = s_pair[m] * dx / dy
        cap_fr4 = float(rho_fr4) * float(cp_fr4) * pixel_area * t0
        cap_cu = float(rho_cu) * float(cp_cu) * pixel_area * t1
        cap_lut[layer_idx, 0] = cap_fr4
        cap_lut[layer_idx, 1] = cap_cu + cap_fr4

    if layer_count > 1 and gap_m:
        gz_scale = np.empty(layer_count - 1, dtype=np.float64)
        for layer_idx in range(layer_count - 1):
            gap_value = max(float(gap_m[layer_idx]), 1e-6)
            gz_scale[layer_idx] = k0 * pixel_area / gap_value
    else:
        gz_scale = np.empty(0, dtype=np.float64)

    pad_cap_cell = float(pad_cap_areal) * pixel_area
    return gx_lut, gy_lut, gz_scale, cap_lut, pad_cap_cell


def _coarsen_compact_to_f32_numpy(op: "CompactStructuredThermalOperator"):
    """Pure-NumPy layer-by-layer Level-0 -> Level-1 Galerkin coarsening in float32."""
    layers = op.layer_count
    rows = op.rows
    cols = op.cols
    c_rows = (rows + 1) // 2
    c_cols = (cols + 1) // 2
    even_rows = (rows // 2) * 2
    even_cols = (cols // 2) * 2
    hs_bool = op.heatsink_mask.astype(bool, copy=False)

    gx_c = np.empty((layers, c_rows, max(c_cols - 1, 0)), dtype=np.float32)
    gy_c = np.empty((layers, max(c_rows - 1, 0), c_cols), dtype=np.float32)
    gz_c = np.empty((max(layers - 1, 0), c_rows, c_cols), dtype=np.float32)
    boundary_c = np.empty((layers, c_rows, c_cols), dtype=np.float32)
    cap_c = np.empty((layers, c_rows, c_cols), dtype=np.float32)

    for layer_idx in range(layers):
        mask_l = op.copper_mask[layer_idx]
        if c_cols > 1:
            idx_x = (mask_l[:, :-1] + mask_l[:, 1:])[:, 1::2]
            gx_odd = op.gx_lut[layer_idx][idx_x]
            if rows == even_rows:
                gx_c[layer_idx] = (gx_odd[0::2, :] + gx_odd[1::2, :]).astype(np.float32)
            else:
                if even_rows > 0:
                    gx_c[layer_idx, :-1, :] = (
                        gx_odd[0:even_rows:2, :] + gx_odd[1:even_rows:2, :]
                    ).astype(np.float32)
                gx_c[layer_idx, -1, :] = gx_odd[-1, :].astype(np.float32)

        if c_rows > 1:
            idx_y = (mask_l[:-1, :] + mask_l[1:, :])[1::2, :]
            gy_odd = op.gy_lut[layer_idx][idx_y]
            if cols == even_cols:
                gy_c[layer_idx] = (gy_odd[:, 0::2] + gy_odd[:, 1::2]).astype(np.float32)
            else:
                if even_cols > 0:
                    gy_c[layer_idx, :, :-1] = (
                        gy_odd[:, 0:even_cols:2] + gy_odd[:, 1:even_cols:2]
                    ).astype(np.float32)
                gy_c[layer_idx, :, -1] = gy_odd[:, -1].astype(np.float32)

        cap_l = np.where(mask_l, op.cap_lut[layer_idx, 1], op.cap_lut[layer_idx, 0])
        if layer_idx == layers - 1 and op.pad_cap_cell != 0.0:
            cap_l[hs_bool] += op.pad_cap_cell
        _restrict_2x2_into(cap_l[None, :, :], cap_c[layer_idx : layer_idx + 1])

        b_l = np.zeros((rows, cols), dtype=np.float64)
        if layer_idx == 0:
            b_l += op.top_diag
        if layer_idx == layers - 1:
            b_l += np.where(hs_bool, op.bot_pad_diag, op.bot_air_diag)
        _restrict_2x2_into(b_l[None, :, :], boundary_c[layer_idx : layer_idx + 1])

    if layers > 1 and op.gz_scale.size:
        via_f64 = op.via_enh.astype(np.float64)
        for layer_idx in range(layers - 1):
            gz_l = op.gz_scale[layer_idx] * via_f64
            _restrict_2x2_into(gz_l[None, :, :], gz_c[layer_idx : layer_idx + 1])

    stiffness_view = np.array(boundary_c, dtype=np.float64, copy=True)
    if c_cols > 1:
        stiffness_view[:, :, :-1] += gx_c
        stiffness_view[:, :, 1:] += gx_c
    if c_rows > 1:
        stiffness_view[:, :-1, :] += gy_c
        stiffness_view[:, 1:, :] += gy_c
    if layers > 1 and gz_c.size:
        stiffness_view[:-1, :, :] += gz_c
        stiffness_view[1:, :, :] += gz_c

    return (
        np.ascontiguousarray(gx_c, dtype=np.float32),
        np.ascontiguousarray(gy_c, dtype=np.float32),
        np.ascontiguousarray(gz_c, dtype=np.float32),
        np.ascontiguousarray(boundary_c.reshape(-1), dtype=np.float32),
        np.ascontiguousarray(stiffness_view.reshape(-1), dtype=np.float32),
        np.ascontiguousarray(cap_c.reshape(-1), dtype=np.float32),
    )


def _compact_layer_full_diag(
    op: "CompactStructuredThermalOperator",
    layer_idx: int,
    scale: float,
    hs_bool: np.ndarray,
) -> np.ndarray:
    """Compute Level-0 ``K_ii + scale * C_i`` for a single 2D layer."""
    mask_l = op.copper_mask[layer_idx]
    diag = np.zeros((op.rows, op.cols), dtype=np.float64)
    if scale != 0.0:
        cap_l = np.where(mask_l, op.cap_lut[layer_idx, 1], op.cap_lut[layer_idx, 0])
        if layer_idx == op.layer_count - 1 and op.pad_cap_cell != 0.0:
            cap_l[hs_bool] += op.pad_cap_cell
        diag += scale * cap_l
    if layer_idx == 0:
        diag += op.top_diag
    if layer_idx == op.layer_count - 1:
        diag += np.where(hs_bool, op.bot_pad_diag, op.bot_air_diag)
    if op.cols > 1:
        gx_l = op.gx_lut[layer_idx][mask_l[:, :-1] + mask_l[:, 1:]]
        diag[:, :-1] += gx_l
        diag[:, 1:] += gx_l
    if op.rows > 1:
        gy_l = op.gy_lut[layer_idx][mask_l[:-1, :] + mask_l[1:, :]]
        diag[:-1, :] += gy_l
        diag[1:, :] += gy_l
    if op.layer_count > 1 and op.gz_scale.size:
        via_f64 = op.via_enh.astype(np.float64)
        if layer_idx > 0:
            diag += op.gz_scale[layer_idx - 1] * via_f64
        if layer_idx < op.layer_count - 1:
            diag += op.gz_scale[layer_idx] * via_f64
    return diag


def _compact_apply_f32_into(
    op: "CompactStructuredThermalOperator",
    scale: float,
    x_f32: np.ndarray,
    out_f32: np.ndarray,
) -> np.ndarray:
    """Layer-by-layer pure-NumPy Level-0 ``(K + scale*C) * x`` in float32."""
    layers, rows, cols = op.layer_count, op.rows, op.cols
    x_view = x_f32.reshape(layers, rows, cols)
    out_view = out_f32.reshape(layers, rows, cols)
    hs_bool = op.heatsink_mask.astype(bool, copy=False)
    via_f32 = op.via_enh if (layers > 1 and op.gz_scale.size) else None

    for l in range(layers):
        mask_l = op.copper_mask[l]
        x_l = x_view[l]
        r_l = out_view[l]
        diag_2d = np.zeros((rows, cols), dtype=np.float64)
        if scale != 0.0:
            c_l = np.where(mask_l, op.cap_lut[l, 1], op.cap_lut[l, 0])
            if l == layers - 1 and op.pad_cap_cell != 0.0:
                c_l[hs_bool] += op.pad_cap_cell
            diag_2d += scale * c_l
        if l == 0:
            diag_2d += op.top_diag
        if l == layers - 1:
            diag_2d += np.where(hs_bool, op.bot_pad_diag, op.bot_air_diag)
        np.multiply(diag_2d.astype(np.float32), x_l, out=r_l)

        if cols > 1:
            gx_l = op.gx_lut[l].astype(np.float32)[mask_l[:, :-1] + mask_l[:, 1:]]
            flux_x = gx_l * (x_l[:, :-1] - x_l[:, 1:])
            r_l[:, :-1] += flux_x
            r_l[:, 1:] -= flux_x
        if rows > 1:
            gy_l = op.gy_lut[l].astype(np.float32)[mask_l[:-1, :] + mask_l[1:, :]]
            flux_y = gy_l * (x_l[:-1, :] - x_l[1:, :])
            r_l[:-1, :] += flux_y
            r_l[1:, :] -= flux_y

    if via_f32 is not None:
        for l in range(layers - 1):
            gz_l = np.float32(op.gz_scale[l]) * via_f32
            flux_z = gz_l * (x_view[l] - x_view[l + 1])
            out_view[l] += flux_z
            out_view[l + 1] -= flux_z
    return out_f32


class _CompactGeometricMultigrid(_BaseGeometricMultigrid):
    """Zero-Level-0-materialization mixed-precision V-cycle preconditioner."""

    def __init__(
        self,
        compact_op: "CompactStructuredThermalOperator",
        coarse_operators: List["StructuredThermalOperator"],
        level1_cap_f32: np.ndarray,
        derivative_scale: float,
        omega: float = 0.72,
        smooth_steps: Optional[int] = None,
    ):
        # The operator owns the cached hierarchy. Avoid a cycle that would
        # retain its workspaces until the next Python garbage collection.
        self.compact_op = weakref.proxy(compact_op)
        self.coarse_operators = coarse_operators
        self.omega = float(omega)
        use_zline = _can_use_zline_compact()
        self.smooth_steps = (
            int(smooth_steps)
            if smooth_steps is not None
            else (1 if use_zline else 2)
        )
        self.scale = float(derivative_scale)

        self.gxs: List[np.ndarray] = []
        self.gys: List[np.ndarray] = []
        self.gzs: List[np.ndarray] = []
        self.diag_masses: List[np.ndarray] = []
        self.omega_inv_diags: List[Optional[np.ndarray]] = []

        scaled_cap_f32 = np.ascontiguousarray(
            np.float32(self.scale) * level1_cap_f32, dtype=np.float32
        ).reshape(-1)

        for idx, level_op in enumerate(self.coarse_operators):
            if idx > 0:
                prev_op = self.coarse_operators[idx - 1]
                scaled_cap_f32 = np.ascontiguousarray(
                    _restrict_2x2(
                        scaled_cap_f32.reshape(
                            prev_op.layer_count, prev_op.rows, prev_op.cols
                        ),
                        dtype=np.float32,
                    ).reshape(-1),
                    dtype=np.float32,
                )
            diag_mass = np.ascontiguousarray(
                level_op.boundary_diag.astype(np.float32, copy=False) + scaled_cap_f32,
                dtype=np.float32,
            )
            if use_zline:
                omega_inv = None
            else:
                diagonal = (
                    level_op.stiffness_diag.astype(np.float32, copy=False)
                    + scaled_cap_f32
                )
                inv_diag = np.divide(
                    np.float32(1.0),
                    diagonal,
                    out=np.zeros_like(diagonal),
                    where=np.abs(diagonal) > np.float32(1e-30),
                )
                omega_inv = np.ascontiguousarray(
                    np.float32(self.omega) * inv_diag, dtype=np.float32
                )
            self.gxs.append(np.ascontiguousarray(level_op.gx, dtype=np.float32))
            self.gys.append(np.ascontiguousarray(level_op.gy, dtype=np.float32))
            self.gzs.append(np.ascontiguousarray(level_op.gz, dtype=np.float32))
            self.diag_masses.append(diag_mass)
            self.omega_inv_diags.append(omega_inv)

        self.coarse_solver = _build_coarse_solver(
            self.coarse_operators[-1], scaled_cap_f32
        )

        # Level 0 is lazily allocated or borrowed from PCG workspaces; allocate coarse levels (1..num_coarse)
        self._init_level0_workspace_state(compact_op.shape[0])
        self._rhs_bufs = [None] + [
            np.empty(op.shape[0], dtype=np.float32) for op in self.coarse_operators
        ]
        self._x_bufs = [None] + [
            np.empty(op.shape[0], dtype=np.float32) for op in self.coarse_operators
        ]
        if (
            use_zline
            and residual_restrict_2x2_compact_f32_native is not None
            and residual_restrict_2x2_f32_native is not None
        ):
            self._scratch_bufs = [None] * len(self.coarse_operators)
        else:
            self._scratch_bufs = [None] + [
                np.empty(op.shape[0], dtype=np.float32)
                for op in self.coarse_operators[:-1]
            ]

    def _needs_level0_scratch(self) -> bool:
        return not (
            _can_use_zline_compact()
            and residual_restrict_2x2_compact_f32_native is not None
        )

    def _get_omega_inv_diag(self, c_idx: int) -> np.ndarray:
        omega_inv = self.omega_inv_diags[c_idx]
        if omega_inv is None:
            op = self.coarse_operators[c_idx]
            b_f32 = op.boundary_diag.astype(np.float32, copy=False)
            s_f32 = op.stiffness_diag.astype(np.float32, copy=False)
            diagonal = s_f32 + (self.diag_masses[c_idx] - b_f32)
            inv_diag = np.divide(
                np.float32(1.0),
                diagonal,
                out=np.zeros_like(diagonal),
                where=np.abs(diagonal) > np.float32(1e-30),
            )
            omega_inv = np.ascontiguousarray(
                np.float32(self.omega) * inv_diag, dtype=np.float32
            )
            self.omega_inv_diags[c_idx] = omega_inv
        return omega_inv

    def _smooth_level0(self, zero_init: bool, reverse: bool = False) -> None:
        op = self.compact_op
        rhs = self._rhs_bufs[0]
        x = self._x_bufs[0]
        if isinstance(op, IndexedGrid):
            return op.smooth(self.scale, rhs, x, self.smooth_steps, zero_init, reverse)
        if _can_use_zline_compact():
            native_out = rbgs_zline_compact_f32_native(
                op.layer_count,
                op.rows,
                op.cols,
                op.copper_mask,
                op.via_enh,
                op.heatsink_mask,
                op.gx_lut,
                op.gy_lut,
                op.gz_scale,
                op.cap_lut,
                op.pad_cap_cell,
                op.top_diag,
                op.bot_air_diag,
                op.bot_pad_diag,
                self.scale,
                rhs,
                x,
                steps=self.smooth_steps,
                zero_init=zero_init,
                reverse=reverse,
            )
            if native_out is not None:
                if native_out is not x:
                    np.copyto(x, native_out)
                return

        scratch = self._ensure_scratch(0)
        if damped_jacobi_compact_f32_native is not None:
            native_out = damped_jacobi_compact_f32_native(
                op.layer_count,
                op.rows,
                op.cols,
                op.copper_mask,
                op.via_enh,
                op.heatsink_mask,
                op.gx_lut,
                op.gy_lut,
                op.gz_scale,
                op.cap_lut,
                op.pad_cap_cell,
                op.top_diag,
                op.bot_air_diag,
                op.bot_pad_diag,
                self.scale,
                self.omega,
                rhs,
                x,
                self.smooth_steps,
                zero_init=zero_init,
                scratch=scratch,
            )
            if native_out is not None:
                if native_out is not x:
                    np.copyto(x, native_out)
                return

        hs_bool = op.heatsink_mask.astype(bool, copy=False)
        x_view = x.reshape(op.layer_count, op.rows, op.cols)
        rhs_view = rhs.reshape(op.layer_count, op.rows, op.cols)
        scratch_view = scratch.reshape(op.layer_count, op.rows, op.cols)

        def apply_omega_inv(src_view, dst_view, add_to_dst: bool):
            for l in range(op.layer_count):
                full_diag = _compact_layer_full_diag(op, l, self.scale, hs_bool)
                inv_d = np.divide(
                    self.omega,
                    full_diag,
                    out=np.zeros_like(full_diag),
                    where=np.abs(full_diag) > 1e-30,
                ).astype(np.float32)
                if add_to_dst:
                    dst_view[l] += inv_d * src_view[l]
                else:
                    np.multiply(inv_d, src_view[l], out=dst_view[l])

        if zero_init:
            apply_omega_inv(rhs_view, x_view, add_to_dst=False)
            remaining = max(0, self.smooth_steps - 1)
        else:
            remaining = self.smooth_steps

        for _ in range(remaining):
            _compact_apply_f32_into(op, self.scale, x, scratch)
            np.subtract(rhs, scratch, out=scratch)
            apply_omega_inv(scratch_view, x_view, add_to_dst=True)

    def _residual_restrict_level0(self) -> None:
        op = self.compact_op
        rhs = self._rhs_bufs[0]
        x = self._x_bufs[0]
        coarse_rhs = self._rhs_bufs[1]
        if isinstance(op, IndexedGrid):
            return op.restrict(self.scale, rhs, x, coarse_rhs)
        if residual_restrict_2x2_compact_f32_native is not None:
            native_out = residual_restrict_2x2_compact_f32_native(
                op.layer_count,
                op.rows,
                op.cols,
                op.copper_mask,
                op.via_enh,
                op.heatsink_mask,
                op.gx_lut,
                op.gy_lut,
                op.gz_scale,
                op.cap_lut,
                op.pad_cap_cell,
                op.top_diag,
                op.bot_air_diag,
                op.bot_pad_diag,
                self.scale,
                rhs,
                x,
                out=coarse_rhs,
            )
            if native_out is not None:
                if native_out is not coarse_rhs:
                    np.copyto(coarse_rhs, native_out)
                return

        scratch = self._ensure_scratch(0)
        _compact_apply_f32_into(op, self.scale, x, scratch)
        np.subtract(rhs, scratch, out=scratch)
        _restrict_2x2_into(
            scratch.reshape(op.layer_count, op.rows, op.cols),
            coarse_rhs.reshape(
                op.layer_count, (op.rows + 1) // 2, (op.cols + 1) // 2
            ),
        )

    def _level_shape(self, level: int):
        op = self.compact_op if level == 0 else self.coarse_operators[level - 1]
        return op.layer_count, op.rows, op.cols

    def _cycle(self, level: int, zero_init: bool = True) -> None:
        num_total_levels = 1 + len(self.coarse_operators)
        if level == num_total_levels - 1:
            sol = self.coarse_solver(
                self._rhs_bufs[level].astype(np.float64, copy=False)
            )
            np.copyto(
                self._x_bufs[level],
                np.asarray(sol, dtype=np.float64).reshape(-1),
                casting="unsafe",
            )
            return

        if level == 0:
            op = self.compact_op
            self._smooth_level0(zero_init=zero_init, reverse=False)
            self._residual_restrict_level0()
            self._cycle(1)
            _prolong_add_2x2_f32(
                op.layer_count,
                op.rows,
                op.cols,
                self._x_bufs[1],
                self._x_bufs[0],
            )
            self._smooth_level0(zero_init=False, reverse=True)
            return

        c_idx = level - 1
        op = self.coarse_operators[c_idx]
        gx = self.gxs[c_idx]
        gy = self.gys[c_idx]
        gz = self.gzs[c_idx]
        diag_mass = self.diag_masses[c_idx]
        rhs = self._rhs_bufs[level]
        x = self._x_bufs[level]
        use_zline = _can_use_zline_structured()

        _smooth_f32(
            op.layer_count,
            op.rows,
            op.cols,
            gx,
            gy,
            gz,
            diag_mass,
            None if use_zline else self._get_omega_inv_diag(c_idx),
            rhs,
            x,
            None if use_zline else self._ensure_scratch(level),
            self.smooth_steps,
            zero_init=zero_init,
            reverse=False,
        )
        restrict_scratch = (
            None
            if residual_restrict_2x2_f32_native is not None
            else self._ensure_scratch(level)
        )
        _residual_restrict_2x2_f32(
            op.layer_count,
            op.rows,
            op.cols,
            gx,
            gy,
            gz,
            diag_mass,
            rhs,
            x,
            restrict_scratch,
            self._rhs_bufs[level + 1],
        )
        self._cycle(level + 1)
        _prolong_add_2x2_f32(
            op.layer_count,
            op.rows,
            op.cols,
            self._x_bufs[level + 1],
            x,
        )
        use_zline_post = _can_use_zline_structured()
        _smooth_f32(
            op.layer_count,
            op.rows,
            op.cols,
            gx,
            gy,
            gz,
            diag_mass,
            None if use_zline_post else self._get_omega_inv_diag(c_idx),
            rhs,
            x,
            None if use_zline_post else self._ensure_scratch(level),
            self.smooth_steps,
            zero_init=False,
            reverse=True,
        )


class _CompactBase:
    """Shared multigrid hierarchy and solver interface for compressed grids."""

    @property
    def shape(self):
        """Return the equivalent square matrix shape."""
        node_count = self.layer_count * self.rows * self.cols
        return node_count, node_count

    @property
    def nnz_estimate(self):
        """Return the non-zero count of the equivalent assembled matrix."""
        x_edges = self.layer_count * self.rows * max(self.cols - 1, 0)
        y_edges = self.layer_count * max(self.rows - 1, 0) * self.cols
        z_edges = (
            (self.layer_count - 1) * self.rows * self.cols
            if self.layer_count > 1
            else 0
        )
        return int(self.shape[0] + 2 * (x_edges + y_edges + z_edges))

    @property
    def nnz(self) -> int:
        """Compatibility alias returning the non-zero count estimate."""
        return self.nnz_estimate

    def clear_caches(self):
        """Release cached coarse operator hierarchies and preconditioners."""
        self._preconditioner_cache.clear()
        self._coarse_operators = None

    def _get_coarse_operators(
        self, coarse_max_nodes: int = 256, max_levels: int = 12
    ):
        """Build and cache float32 coarse operators (Levels >= 1) and Level-1 capacity."""
        if self._coarse_operators is not None:
            return self._coarse_operators

        coarsened = None
        if isinstance(self, IndexedGrid):
            coarsened = self.coarsen()
        elif HAS_NATIVE_COMPACT and coarsen_compact_to_f32_native is not None:
            coarsened = coarsen_compact_to_f32_native(
                self.layer_count,
                self.rows,
                self.cols,
                self.copper_mask,
                self.via_enh,
                self.heatsink_mask,
                self.gx_lut,
                self.gy_lut,
                self.gz_scale,
                self.cap_lut,
                self.pad_cap_cell,
                self.top_diag,
                self.bot_air_diag,
                self.bot_pad_diag,
            )
        if coarsened is None:
            coarsened = _coarsen_compact_to_f32_numpy(self)

        gx_c, gy_c, gz_c, boundary_c, stiffness_diag_c, level1_cap_f32 = coarsened
        c_rows = (self.rows + 1) // 2
        c_cols = (self.cols + 1) // 2
        level1_op = StructuredThermalOperator(
            layer_count=self.layer_count,
            rows=c_rows,
            cols=c_cols,
            gx=np.ascontiguousarray(gx_c, dtype=np.float32),
            gy=np.ascontiguousarray(gy_c, dtype=np.float32),
            gz=np.ascontiguousarray(gz_c, dtype=np.float32),
            boundary_diag=np.ascontiguousarray(boundary_c, dtype=np.float32),
            stiffness_diag=np.ascontiguousarray(stiffness_diag_c, dtype=np.float32),
        )
        _adjust_multigrid_spacing(level1_op)
        coarse_levels = [level1_op]
        current = level1_op
        for _ in range(1, max_levels - 1):
            if current.shape[0] <= coarse_max_nodes:
                break
            if current.rows <= 2 and current.cols <= 2:
                break
            current = _coarsen_structured_operator(current, dtype=np.float32)
            _adjust_multigrid_spacing(current)
            coarse_levels.append(current)

        self._coarse_operators = (
            coarse_levels,
            np.ascontiguousarray(level1_cap_f32, dtype=np.float32).reshape(-1),
        )
        return self._coarse_operators

    def implicit_linear_operator(self, capacity, derivative_scale):
        """Return ``K + derivative_scale * C`` as a ``_LinearOperator`` and MG preconditioner."""
        scale = float(derivative_scale)
        shape = self.shape

        def matvec(vector):
            return self._apply_with_scale(scale, vector)

        operator = _LinearOperator(
            shape,
            matvec=matvec,
            dtype=np.float64,
            matvec_into=lambda vector, out: self._apply_with_scale(
                scale, vector, out=out
            ),
            matvec_into_and_dot=lambda v, out: self._apply_with_scale_and_dot(
                scale, v, out
            ),
        )

        if self.rows < 8 or self.cols < 8:
            if isinstance(self, IndexedGrid):
                diag = self.diagonal(slice(None), scale)
                inv_diag = np.divide(1., diag, out=np.zeros_like(diag), where=np.abs(diag) > 1e-30)
            else:
                hs_bool = self.heatsink_mask.astype(bool, copy=False)
                inv_diag = np.empty(shape[0], dtype=np.float64)
                inv_view = inv_diag.reshape(self.layer_count, self.rows, self.cols)
                for l in range(self.layer_count):
                    full_diag = _compact_layer_full_diag(self, l, scale, hs_bool)
                    np.divide(
                        1.0,
                        full_diag,
                        out=inv_view[l],
                        where=np.abs(full_diag) > 1e-30,
                    )
            preconditioner = _LinearOperator(
                shape,
                matvec=lambda vector: inv_diag * vector,
                dtype=np.float64,
                solve_into=lambda v, out: np.multiply(inv_diag, v, out=out),
            )
            return operator, preconditioner

        cap_key = _capacity_cache_key(capacity)
        cached = self._preconditioner_cache.get(scale)
        if cached is not None and cached[0] == cap_key:
            multigrid = cached[1]
        else:
            # Evict stale preconditioner BEFORE allocating 1+ GiB of new MG buffers
            self._preconditioner_cache.clear()
            coarse_levels, level1_cap_f32 = self._get_coarse_operators()
            if capacity is not None:
                cap_arr = np.asarray(capacity, dtype=np.float64).reshape(
                    self.layer_count, self.rows, self.cols
                )
                level1_cap_used = _restrict_2x2(
                    cap_arr, dtype=np.float32
                ).reshape(-1)
            else:
                level1_cap_used = level1_cap_f32
            multigrid = _CompactGeometricMultigrid(
                self,
                coarse_levels,
                level1_cap_used,
                scale,
            )
            self._preconditioner_cache[scale] = (cap_key, multigrid)

        preconditioner = _LinearOperator(
            shape,
            matvec=multigrid.solve,
            dtype=np.float64,
            solve_into=multigrid.solve_into,
        )
        # A caller may retain the preconditioner after dropping the matvec.
        preconditioner._owner = self
        if HAS_NATIVE_DIRECTION and HAS_NATIVE_PCG:
            preconditioner._solve_direction = multigrid.solve_direction
        preconditioner._solve_into_and_dot = multigrid.solve_into_and_dot
        preconditioner._fmg_initial_guess = multigrid.fmg_initial_guess
        preconditioner._bind_level0_workspaces = multigrid._bind_level0_workspaces
        preconditioner._unbind_level0_workspaces = multigrid._unbind_level0_workspaces
        return operator, preconditioner


class IndexedThermalOperator(IndexedGrid, _CompactBase):
    """General physical coefficients with lossless fine-grid compression."""

    def clear_caches(self):
        super().clear_caches()
        self._factor_scale = None
        self._factors = None


@dataclass
class CompactStructuredThermalOperator(_CompactBase):
    """Ultra-compact matrix-free operator storing only masks, 2D via map, and LUTs."""

    layer_count: int
    rows: int
    cols: int
    copper_mask: np.ndarray
    via_enh: np.ndarray
    heatsink_mask: np.ndarray
    gx_lut: np.ndarray
    gy_lut: np.ndarray
    gz_scale: np.ndarray
    cap_lut: np.ndarray
    pad_cap_cell: float
    top_diag: float
    bot_air_diag: float
    bot_pad_diag: float
    top_rhs: float
    bot_air_rhs: float
    bot_pad_rhs: float
    top_ha: float
    bot_air_ha: float
    bot_pad_ha: float
    heatsink_mode_active: bool
    environment_mode: str = "open_air"

    def __post_init__(self):
        self.copper_mask = np.ascontiguousarray(
            np.asarray(self.copper_mask, dtype=bool), dtype=np.uint8
        )
        self.via_enh = np.ascontiguousarray(self.via_enh, dtype=np.float32)
        self.heatsink_mask = np.ascontiguousarray(
            np.asarray(self.heatsink_mask, dtype=bool), dtype=np.uint8
        )
        self.gx_lut = np.ascontiguousarray(self.gx_lut, dtype=np.float64)
        self.gy_lut = np.ascontiguousarray(self.gy_lut, dtype=np.float64)
        self.gz_scale = np.ascontiguousarray(self.gz_scale, dtype=np.float64)
        self.cap_lut = np.ascontiguousarray(self.cap_lut, dtype=np.float64)
        self._coarse_operators = None
        self._preconditioner_cache = {}

    def _apply_with_scale(
        self, scale: float, vector, out: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Apply ``(K + scale * C) * vector`` without materializing 3D conductance arrays."""
        flat_vector = _as_1d_contiguous_f64(vector)

        if out is None:
            out = np.empty(self.shape[0], dtype=np.float64)

        if HAS_NATIVE_COMPACT and apply_compact_native is not None:
            native_result = apply_compact_native(
                self.layer_count,
                self.rows,
                self.cols,
                self.copper_mask,
                self.via_enh,
                self.heatsink_mask,
                self.gx_lut,
                self.gy_lut,
                self.gz_scale,
                self.cap_lut,
                self.pad_cap_cell,
                self.top_diag,
                self.bot_air_diag,
                self.bot_pad_diag,
                float(scale),
                flat_vector,
                out=out,
            )
            if native_result is not None:
                if native_result is not out:
                    np.copyto(out, native_result)
                return out

        layers, rows, cols = self.layer_count, self.rows, self.cols
        values = flat_vector.reshape(layers, rows, cols)
        res_view = out.reshape(layers, rows, cols)
        hs_bool = self.heatsink_mask.astype(bool, copy=False)
        scale_f = float(scale)

        for l in range(layers):
            mask_l = self.copper_mask[l]
            v_l = values[l]
            r_l = res_view[l]
            if scale_f != 0.0:
                diag_2d = np.where(mask_l, self.cap_lut[l, 1], self.cap_lut[l, 0])
                if l == layers - 1 and self.pad_cap_cell != 0.0:
                    diag_2d[hs_bool] += self.pad_cap_cell
                diag_2d *= scale_f
            else:
                diag_2d = np.zeros((rows, cols), dtype=np.float64)
            if l == 0:
                diag_2d += self.top_diag
            if l == layers - 1:
                diag_2d += np.where(hs_bool, self.bot_pad_diag, self.bot_air_diag)
            np.multiply(diag_2d, v_l, out=r_l)

            if cols > 1:
                gx_l = self.gx_lut[l][mask_l[:, :-1] + mask_l[:, 1:]]
                flux_x = gx_l * (v_l[:, :-1] - v_l[:, 1:])
                r_l[:, :-1] += flux_x
                r_l[:, 1:] -= flux_x
            if rows > 1:
                gy_l = self.gy_lut[l][mask_l[:-1, :] + mask_l[1:, :]]
                flux_y = gy_l * (v_l[:-1, :] - v_l[1:, :])
                r_l[:-1, :] += flux_y
                r_l[1:, :] -= flux_y

        if layers > 1 and self.gz_scale.size:
            via_f64 = self.via_enh.astype(np.float64)
            for l in range(layers - 1):
                gz_l = self.gz_scale[l] * via_f64
                flux_z = gz_l * (values[l] - values[l + 1])
                res_view[l] += flux_z
                res_view[l + 1] -= flux_z
        return out

    def _apply_with_scale_and_dot(
        self, scale: float, vector, out: np.ndarray
    ) -> float:
        """Apply ``(K + scale * C) * vector`` into ``out`` and return ``dot(vector, out)``."""
        flat_vector = _as_1d_contiguous_f64(vector)
        if HAS_NATIVE_COMPACT and HAS_NATIVE_PCG and apply_compact_dot_native is not None:
            native_result = apply_compact_dot_native(
                self.layer_count,
                self.rows,
                self.cols,
                self.copper_mask,
                self.via_enh,
                self.heatsink_mask,
                self.gx_lut,
                self.gy_lut,
                self.gz_scale,
                self.cap_lut,
                self.pad_cap_cell,
                self.top_diag,
                self.bot_air_diag,
                self.bot_pad_diag,
                float(scale),
                flat_vector,
                out=out,
            )
            if native_result is not None:
                res_arr, dot_val = native_result
                if res_arr is not out:
                    np.copyto(out, res_arr)
                return float(dot_val)

        self._apply_with_scale(scale, flat_vector, out=out)
        return _dot_f64(flat_vector, out.reshape(-1))

    def dot(self, vector):
        """Apply the stiffness operator ``K * vector``."""
        return self._apply_with_scale(0.0, vector)

    def add_boundary_rhs(self, out: np.ndarray) -> np.ndarray:
        """Add boundary condition RHS ``b`` in-place (only touches layers 0 and L-1)."""
        plane_size = self.rows * self.cols
        out[:plane_size] += self.top_rhs
        if self.bot_air_rhs != 0.0 or self.bot_pad_rhs != 0.0:
            hs_bool = self.heatsink_mask.reshape(-1).astype(bool, copy=False)
            out[-plane_size:] += np.where(hs_bool, self.bot_pad_rhs, self.bot_air_rhs)
        return out

    def add_scaled_capacity(
        self, out: np.ndarray, vec: np.ndarray, scale: float
    ) -> np.ndarray:
        """Accumulate ``scale * C * vec`` into ``out`` layer-by-layer without a 3D C array."""
        scale_f = float(scale)
        if scale_f == 0.0:
            return out
        plane_size = self.rows * self.cols
        out_layers = out.reshape(self.layer_count, plane_size)
        vec_layers = np.asarray(vec, dtype=np.float64).reshape(
            self.layer_count, plane_size
        )
        hs_bool = self.heatsink_mask.reshape(-1).astype(bool, copy=False)
        for l in range(self.layer_count):
            c0 = self.cap_lut[l, 0] * scale_f
            c1 = self.cap_lut[l, 1] * scale_f
            cap_scaled = np.where(self.copper_mask[l].reshape(-1), c1, c0)
            if l == self.layer_count - 1 and self.pad_cap_cell != 0.0:
                cap_scaled[hs_bool] += self.pad_cap_cell * scale_f
            out_layers[l] += cap_scaled * vec_layers[l]
        return out

    def divide_by_capacity(
        self, vec: np.ndarray, out: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute ``vec / C`` layer-by-layer without allocating a 3D capacity array."""
        if out is None:
            out = np.empty(self.shape[0], dtype=np.float64)
        plane_size = self.rows * self.cols
        vec_layers = np.asarray(vec, dtype=np.float64).reshape(
            self.layer_count, plane_size
        )
        out_layers = out.reshape(self.layer_count, plane_size)
        hs_bool = self.heatsink_mask.reshape(-1).astype(bool, copy=False)
        for l in range(self.layer_count):
            cap_l = np.where(
                self.copper_mask[l].reshape(-1),
                self.cap_lut[l, 1],
                self.cap_lut[l, 0],
            )
            if l == self.layer_count - 1 and self.pad_cap_cell != 0.0:
                cap_l[hs_bool] += self.pad_cap_cell
            np.divide(vec_layers[l], cap_l, out=out_layers[l])
        return out

    def thermal_energy(self, T: np.ndarray, amb: float) -> float:
        """Compute ``sum(C * (T - amb))`` layer-by-layer without a 3D C array."""
        plane_size = self.rows * self.cols
        t_layers = np.asarray(T, dtype=np.float64).reshape(
            self.layer_count, plane_size
        )
        hs_bool = self.heatsink_mask.reshape(-1).astype(bool, copy=False)
        amb_f = float(amb)
        total = 0.0
        for l in range(self.layer_count):
            cap_l = np.where(
                self.copper_mask[l].reshape(-1),
                self.cap_lut[l, 1],
                self.cap_lut[l, 0],
            )
            if l == self.layer_count - 1 and self.pad_cap_cell != 0.0:
                cap_l[hs_bool] += self.pad_cap_cell
            total += float(np.dot(cap_l, t_layers[l] - amb_f))
        return total

    def convection_power(self, T: np.ndarray, amb: float) -> float:
        """Compute true boundary heat output ``sum(hA * T - b)`` on top and bottom layers."""
        plane_size = self.rows * self.cols
        t_flat = np.asarray(T, dtype=np.float64).reshape(-1)
        amb_f = float(amb)
        total = 0.0
        if self.top_ha != 0.0:
            t_ref_top = self.top_rhs / self.top_ha
            total += self.top_ha * float(np.sum(t_flat[:plane_size] - t_ref_top))
        if self.bot_air_ha != 0.0 or self.bot_pad_ha != 0.0:
            hs_bool = self.heatsink_mask.reshape(-1).astype(bool, copy=False)
            ha_bot = np.where(hs_bool, self.bot_pad_ha, self.bot_air_ha)
            t_ref_air = (self.bot_air_rhs / self.bot_air_ha) if self.bot_air_ha != 0.0 else amb_f
            t_ref_pad = (self.bot_pad_rhs / self.bot_pad_ha) if self.bot_pad_ha != 0.0 else amb_f
            t_ref_bot = np.where(hs_bool, t_ref_pad, t_ref_air)
            total += float(np.dot(ha_bot, t_flat[-plane_size:] - t_ref_bot))
        return total

    def build_heatsink_model(
        self, settings: Dict, amb: float
    ) -> Optional[HeatsinkModel]:
        """Build a compact 2D bottom-layer (plus optional top scalar) HeatsinkModel."""
        env_mode = normalize_environment_mode(
            settings.get("environment_mode", self.environment_mode)
        )
        closed_enclosure = env_mode == "closed_enclosure"
        sink_mode = str(settings.get("pad_sink_mode", "fixed") or "fixed").strip().lower()
        if sink_mode != "heatsink":
            return None
        rth_val = settings.get("heatsink_rth_kw", 5.0)
        rth_kw = max(1e-6, float(5.0 if rth_val is None else rth_val))
        if not closed_enclosure:
            if not bool(settings.get("use_heatsink", True)):
                return None
            if not np.any(self.heatsink_mask):
                return None
            pad_conductance = (
                self.heatsink_mask.astype(np.float64).reshape(-1) * self.bot_pad_diag
            )
            return HeatsinkModel(
                pad_conductance=pad_conductance,
                rth_kw=rth_kw,
                capacity_j_k=compute_heatsink_capacity_j_k(settings),
                initial_temp_c=float(amb),
                bottom_layer_only=True,
                environment_mode="open_air",
            )
        hs_bool = self.heatsink_mask.astype(bool, copy=False).reshape(-1)
        bot_g = np.where(hs_bool, self.bot_pad_diag, self.bot_air_diag).astype(np.float64)
        top_g_scalar = max(0.0, float(self.top_diag))
        if (float(np.sum(bot_g)) + top_g_scalar * float(bot_g.size)) <= 0.0:
            return None
        return HeatsinkModel(
            pad_conductance=bot_g,
            rth_kw=rth_kw,
            capacity_j_k=compute_heatsink_capacity_j_k(settings),
            initial_temp_c=float(amb),
            bottom_layer_only=True,
            top_conductance_scalar=top_g_scalar,
            environment_mode="closed_enclosure",
            bot_air_conductance_scalar=max(0.0, float(self.bot_air_diag)),
            pad_mask_flat=self.heatsink_mask.reshape(-1),
        )


def _resolve_convection_coefficients(settings: Dict) -> tuple[float, float]:
    """Resolve non-negative top and bottom air convection coefficients (W/(m^2*K))."""
    raw_top = settings.get("h_conv", 10.0)
    h_top = max(0.0, float(10.0 if raw_top is None else raw_top))
    raw_bot = settings.get("h_conv_bottom")
    h_bot = h_top if raw_bot is None else max(0.0, float(raw_bot))
    return h_top, h_bot


def build_compact_structured_operator(
    layer_count: int,
    rows: int,
    cols: int,
    copper_mask: np.ndarray,
    t_cu: np.ndarray,
    t_fr4_eff: np.ndarray,
    k_cu: float,
    k_fr4: float,
    dx: float,
    dy: float,
    V_map: np.ndarray,
    gap_m: List[float],
    H_map: np.ndarray,
    settings: Dict,
    amb: float,
    rho_cu: float = 8960.0,
    cp_cu: float = 385.0,
    rho_fr4: float = 1850.0,
    cp_fr4: float = 1100.0,
    pad_cap_areal: float = 0.0,
) -> CompactStructuredThermalOperator:
    """Build an ultra-compact Level-0 operator from geometry masks and LUTs."""
    layer_count = int(layer_count)
    rows = int(rows)
    cols = int(cols)
    pixel_area = float(dx) * float(dy)
    gx_lut, gy_lut, gz_scale, cap_lut, pad_cap_cell = _compute_layer_luts(
        layer_count=layer_count,
        t_cu=t_cu,
        t_fr4_eff=t_fr4_eff,
        k_cu=k_cu,
        k_fr4=k_fr4,
        dx=dx,
        dy=dy,
        gap_m=gap_m,
        rho_cu=rho_cu,
        cp_cu=cp_cu,
        rho_fr4=rho_fr4,
        cp_fr4=cp_fr4,
        pad_cap_areal=pad_cap_areal,
    )

    use_heatsink = bool(settings.get("use_heatsink", True))
    if not use_heatsink:
        hs_mask_u8 = np.zeros((rows, cols), dtype=np.uint8)
        pad_cap_cell = 0.0
    else:
        hs_mask_u8 = np.ascontiguousarray(np.asarray(H_map, dtype=bool), dtype=np.uint8)
    v_arr = np.asarray(V_map, dtype=np.float32)
    if layer_count > 1 and v_arr.ndim != 2:
        raise ValueError(
            "build_compact_structured_operator requires a 2D V_map; "
            "use build_structured_operator or build_stiffness_matrix for 3D V_map."
        )
    via_enh = np.ascontiguousarray(
        np.maximum(v_arr, np.float32(1.0)),
        dtype=np.float32,
    )
    copper_u8 = np.ascontiguousarray(
        np.asarray(copper_mask, dtype=bool), dtype=np.uint8
    )

    env_mode = normalize_environment_mode(settings.get("environment_mode"))
    closed_enclosure = env_mode == "closed_enclosure"
    h_top, h_air_bot = _resolve_convection_coefficients(settings)
    top_diag = h_top * pixel_area

    pad_thick_m = max(1e-6, float(settings.get("pad_th", 1.0)) * 1e-3)
    pad_k = float(settings.get("pad_k", 3.0))
    contact_factor = max(1e-6, float(settings.get("pad_contact_factor", 0.2)))
    h_sink = (pad_k / pad_thick_m) * contact_factor
    bot_air_diag = h_air_bot * pixel_area
    bot_pad_diag = (h_sink * pixel_area) if use_heatsink else 0.0

    sink_mode = str(settings.get("pad_sink_mode", "fixed") or "fixed").strip().lower()
    has_pad = bool(use_heatsink and np.any(hs_mask_u8))
    if closed_enclosure:
        heatsink_mode_active = bool(
            sink_mode == "heatsink" and (has_pad or h_top > 0.0 or h_air_bot > 0.0)
        )
    else:
        heatsink_mode_active = bool(has_pad and sink_mode == "heatsink")

    use_amb = bool(settings.get("pad_sink_temp_use_ambient", True))
    sink_temp_raw = settings.get("pad_sink_temp_c")
    sink_temp = (
        float(amb)
        if (use_amb or sink_temp_raw is None)
        else float(sink_temp_raw)
    )

    if not closed_enclosure:
        top_rhs = top_diag * float(amb)
        top_ha = top_diag
        if not use_heatsink:
            bot_air_rhs = bot_air_diag * float(amb)
            bot_pad_rhs = 0.0
            bot_air_ha = bot_air_diag
            bot_pad_ha = 0.0
        elif heatsink_mode_active:
            bot_air_rhs = bot_air_diag * float(amb)
            bot_pad_rhs = 0.0
            bot_air_ha = bot_air_diag
            bot_pad_ha = 0.0
        else:
            bot_air_rhs = bot_air_diag * float(amb)
            bot_pad_rhs = bot_pad_diag * sink_temp
            bot_air_ha = bot_air_diag
            bot_pad_ha = bot_pad_diag
    elif heatsink_mode_active:
        top_rhs = 0.0
        top_ha = 0.0
        bot_air_rhs = 0.0
        bot_pad_rhs = 0.0
        bot_air_ha = 0.0
        bot_pad_ha = 0.0
    else:
        top_rhs = top_diag * sink_temp
        top_ha = top_diag
        bot_air_rhs = bot_air_diag * sink_temp
        bot_air_ha = bot_air_diag
        bot_pad_rhs = (bot_pad_diag * sink_temp) if use_heatsink else 0.0
        bot_pad_ha = bot_pad_diag if use_heatsink else 0.0

    return CompactStructuredThermalOperator(
        layer_count=layer_count,
        rows=rows,
        cols=cols,
        copper_mask=copper_u8,
        via_enh=via_enh,
        heatsink_mask=hs_mask_u8,
        gx_lut=gx_lut,
        gy_lut=gy_lut,
        gz_scale=gz_scale,
        cap_lut=cap_lut,
        pad_cap_cell=pad_cap_cell,
        top_diag=top_diag,
        bot_air_diag=bot_air_diag,
        bot_pad_diag=bot_pad_diag,
        top_rhs=top_rhs,
        bot_air_rhs=bot_air_rhs,
        bot_pad_rhs=bot_pad_rhs,
        top_ha=top_ha,
        bot_air_ha=bot_air_ha,
        bot_pad_ha=bot_pad_ha,
        heatsink_mode_active=heatsink_mode_active,
        environment_mode=env_mode,
    )


def _compute_bottom_boundary_terms(
    H_map: np.ndarray,
    pixel_area: float,
    settings: Dict,
    amb: float,
):
    """Compute bottom-surface diagonal conductance, RHS contribution, and hA."""
    env_mode = normalize_environment_mode(settings.get("environment_mode"))
    closed_enclosure = env_mode == "closed_enclosure"
    h_top, h_air_bot = _resolve_convection_coefficients(settings)
    pad_thick_m = max(1e-6, float(settings.get("pad_th", 1.0)) * 1e-3)
    pad_k = float(settings.get("pad_k", 3.0))
    contact_factor = max(1e-6, float(settings.get("pad_contact_factor", 0.2)))
    h_sink = (pad_k / pad_thick_m) * contact_factor

    use_heatsink = bool(settings.get("use_heatsink", True))
    h_map_arr = np.asarray(H_map, dtype=np.float64)
    if not use_heatsink:
        h_map_arr = np.zeros_like(h_map_arr)
    surface = settings.get("_board")
    g_air_bot = (((1.0 if surface is None else surface) - h_map_arr) * h_air_bot * pixel_area).ravel()
    g_pad_bot = (h_map_arr * h_sink * pixel_area).ravel()
    diag_add_bot = g_air_bot + g_pad_bot

    sink_mode = str(settings.get("pad_sink_mode", "fixed") or "fixed").strip().lower()
    use_amb = bool(settings.get("pad_sink_temp_use_ambient", True))
    sink_temp_raw = settings.get("pad_sink_temp_c")
    sink_temp = (
        float(amb)
        if (use_amb or sink_temp_raw is None)
        else float(sink_temp_raw)
    )
    has_pad = bool(use_heatsink and np.any(h_map_arr))

    if not closed_enclosure:
        if has_pad and sink_mode == "heatsink":
            b_add_bot = g_air_bot * float(amb)
            hA_add_bot = g_air_bot
        else:
            b_add_bot = g_air_bot * float(amb) + g_pad_bot * sink_temp
            hA_add_bot = diag_add_bot
    elif sink_mode == "heatsink" and (has_pad or h_top > 0.0 or h_air_bot > 0.0):
        b_add_bot = np.zeros_like(diag_add_bot)
        hA_add_bot = np.zeros_like(diag_add_bot)
    else:
        b_add_bot = diag_add_bot * sink_temp
        hA_add_bot = diag_add_bot

    return diag_add_bot, b_add_bot, hA_add_bot


def build_structured_operator(
    layer_count: int,
    rows: int,
    cols: int,
    copper_mask: np.ndarray,
    t_cu: np.ndarray,
    t_fr4_eff: np.ndarray,
    k_cu: float,
    k_fr4: float,
    dx: float,
    dy: float,
    V_map: np.ndarray,
    gap_m: List[float],
    H_map: np.ndarray,
    settings: Dict,
    amb: float,
):
    """Build the matrix-free equivalent of :func:`build_stiffness_matrix`."""
    pixel_area = dx * dy
    node_count = layer_count * rows * cols
    gx = np.empty((layer_count, rows, max(cols - 1, 0)), dtype=np.float64)
    gy = np.empty((layer_count, max(rows - 1, 0), cols), dtype=np.float64)

    for layer_idx in range(layer_count):
        s_layer = _layer_sheet_conductance(
            copper_mask[layer_idx], k_cu, settings.get("materials", {}).get("k_fr4_xy", k_fr4), t_cu[layer_idx], t_fr4_eff[layer_idx]
        )
        if cols > 1:
            gx[layer_idx] = _harmonic_sheet_conductance(s_layer[:, :-1], s_layer[:, 1:]) * (dy / dx)
        if rows > 1:
            gy[layer_idx] = _harmonic_sheet_conductance(s_layer[:-1, :], s_layer[1:, :]) * (dx / dy)

    if layer_count > 1 and gap_m:
        gz = np.empty((layer_count - 1, rows, cols), dtype=np.float64)
        via_enhancement = np.maximum(np.asarray(V_map, dtype=np.float64), 1.0)
        if via_enhancement.ndim == 3:
            if via_enhancement.shape != (layer_count - 1, rows, cols):
                raise ValueError(
                    f"3D V_map shape {via_enhancement.shape} does not match expected "
                    f"({layer_count - 1}, {rows}, {cols})."
                )
            for layer_idx in range(layer_count - 1):
                gap_value = max(gap_m[layer_idx], 1e-6)
                gz[layer_idx] = (
                    k_fr4 * pixel_area / gap_value
                ) * via_enhancement[layer_idx]
        elif via_enhancement.ndim == 2:
            for layer_idx in range(layer_count - 1):
                gap_value = max(gap_m[layer_idx], 1e-6)
                gz[layer_idx] = (
                    k_fr4 * pixel_area / gap_value
                ) * via_enhancement
        else:
            raise ValueError(f"V_map must be 2D or 3D, got ndim={via_enhancement.ndim}.")
    else:
        gz = np.empty((0, rows, cols), dtype=np.float64)

    boundary_diag = np.zeros(node_count, dtype=np.float64)
    boundary_rhs = np.zeros(node_count, dtype=np.float64)
    h_area = np.zeros(node_count, dtype=np.float64)
    plane_cells = rows * cols
    plane_indices = np.arange(plane_cells, dtype=np.int64)

    env_mode = normalize_environment_mode(settings.get("environment_mode"))
    closed_enclosure = env_mode == "closed_enclosure"
    h_top, h_air_bot = _resolve_convection_coefficients(settings)
    surface = settings.get("_board")
    barrels = settings.get("_barrels")
    if surface is not None:
        gx *= np.minimum(surface[:, 1:], surface[:, :-1])
        gy *= np.minimum(surface[1:, :], surface[:-1, :])
        gz *= surface
    if barrels is not None:
        for i, gap in enumerate(gap_m):
            active = barrels[(barrels[:, 1] <= i) & (barrels[:, 2] > i)]
            pixels = active[:, 0].astype(np.intp)
            cu, hole = active[:, 3], active[:, 4]
            height = gap + .5*(t_cu[i]+t_cu[i+1])
            base = pixel_area*k_fr4/gap
            dst = gz[i].ravel()
            dst[pixels] = base if surface is None else base*surface.ravel()[pixels]
            np.add.at(dst, pixels, cu*k_cu/height + ((hole-cu)*.026-hole*k_fr4)/gap)
            np.maximum(dst, 0.0, out=dst)
    top_addition = h_top * pixel_area
    if surface is not None:
        top_addition = top_addition * surface.ravel()
    boundary_diag[plane_indices] += top_addition
    if not closed_enclosure:
        boundary_rhs[plane_indices] += top_addition * amb
        h_area[plane_indices] += top_addition
    else:
        sink_mode = str(settings.get("pad_sink_mode", "fixed") or "fixed").strip().lower()
        use_heatsink = bool(settings.get("use_heatsink", True))
        has_pad = bool(use_heatsink and np.any(H_map))
        if sink_mode == "heatsink" and (has_pad or h_top > 0.0 or h_air_bot > 0.0):
            pass
        else:
            use_amb = bool(settings.get("pad_sink_temp_use_ambient", True))
            sink_temp_raw = settings.get("pad_sink_temp_c")
            sink_temp = (
                float(amb)
                if (use_amb or sink_temp_raw is None)
                else float(sink_temp_raw)
            )
            boundary_rhs[plane_indices] += top_addition * sink_temp
            h_area[plane_indices] += top_addition

    diag_add_bot, b_add_bot, hA_add_bot = _compute_bottom_boundary_terms(
        H_map, pixel_area, settings, amb
    )
    bottom_indices = (layer_count - 1) * plane_cells + plane_indices
    boundary_diag[bottom_indices] += diag_add_bot
    boundary_rhs[bottom_indices] += b_add_bot
    h_area[bottom_indices] += hA_add_bot

    if surface is not None:
        # Keep a rectangular SPD system. Void rows have no incident edges or
        # storage, and a zero-flux algebraic constraint T = ambient.
        void = surface == 0
        anchor = 1e-5
        for array, value in ((boundary_diag, anchor), (boundary_rhs, anchor*amb), (h_area, anchor)):
            array.reshape(layer_count,rows,cols)[:, void] = value
    diagonal_view = boundary_diag.reshape(layer_count, rows, cols).copy()
    if cols > 1:
        diagonal_view[:, :, :-1] += gx
        diagonal_view[:, :, 1:] += gx
    if rows > 1:
        diagonal_view[:, :-1, :] += gy
        diagonal_view[:, 1:, :] += gy
    if layer_count > 1 and gz.size:
        diagonal_view[:-1, :, :] += gz
        diagonal_view[1:, :, :] += gz

    operator = StructuredThermalOperator(
        layer_count=layer_count,
        rows=rows,
        cols=cols,
        gx=gx,
        gy=gy,
        gz=gz,
        boundary_diag=boundary_diag,
        stiffness_diag=diagonal_view.reshape(-1),
    )
    return operator, boundary_rhs, h_area, boundary_diag


def build_stiffness_matrix(
    layer_count: int,
    rows: int,
    cols: int,
    copper_mask: np.ndarray,
    t_cu: np.ndarray,
    t_fr4_eff: np.ndarray,
    k_cu: float,
    k_fr4: float,
    dx: float,
    dy: float,
    V_map: np.ndarray,
    gap_m: List[float],
    H_map: np.ndarray,
    settings: Dict,
    amb: float
):
    """Build the matrix-free structured thermal operator and boundary vectors."""
    return build_structured_operator(
        layer_count=layer_count,
        rows=rows,
        cols=cols,
        copper_mask=copper_mask,
        t_cu=t_cu,
        t_fr4_eff=t_fr4_eff,
        k_cu=k_cu,
        k_fr4=k_fr4,
        dx=dx,
        dy=dy,
        V_map=V_map,
        gap_m=gap_m,
        H_map=H_map,
        settings=settings,
        amb=amb,
    )


class _CancelledIterativeSolve(RuntimeError):
    """Internal signal used to stop iterative PCG from its callback."""


_OPENBLAS_THREAD_SYMBOLS = (
    ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
    ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
    ("openblas_get_num_threads64_", "openblas_set_num_threads64_"),
    ("openblas_get_num_threads", "openblas_set_num_threads"),
)


@contextlib.contextmanager
def _limit_blas_threads(max_threads: int = 1):
    """Temporarily cap BLAS worker threads to avoid OpenMP spin-barrier contention.

    Uses ``threadpoolctl`` when available, otherwise scans ``/proc/self/maps``
    on Linux for already-loaded OpenBLAS shared libraries and restores their
    original thread counts on exit. Silently no-ops on unsupported platforms.
    """
    limit = max(1, int(max_threads))
    tpc_ctx = None
    try:
        import threadpoolctl

        tpc_ctx = threadpoolctl.threadpool_limits(limits=limit, user_api="blas")
        tpc_ctx.__enter__()
    except Exception:
        tpc_ctx = None

    if tpc_ctx is not None:
        try:
            yield
        finally:
            try:
                tpc_ctx.__exit__(None, None, None)
            except Exception:
                pass
        return

    restorers = []
    if sys.platform.startswith("linux"):
        try:
            seen_paths = set()
            with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    if "openblas" not in line.lower() or ".so" not in line:
                        continue
                    parts = line.strip().split()
                    if not parts:
                        continue
                    lib_path = parts[-1]
                    if (
                        not lib_path.startswith("/")
                        or "openblas" not in lib_path.lower()
                        or lib_path in seen_paths
                    ):
                        continue
                    seen_paths.add(lib_path)
                    try:
                        lib = ctypes.CDLL(lib_path)
                    except OSError:
                        continue
                    for get_name, set_name in _OPENBLAS_THREAD_SYMBOLS:
                        get_fn = getattr(lib, get_name, None)
                        set_fn = getattr(lib, set_name, None)
                        if get_fn is None or set_fn is None:
                            continue
                        try:
                            get_fn.argtypes = []
                            get_fn.restype = ctypes.c_int
                            set_fn.argtypes = [ctypes.c_int]
                            set_fn.restype = None
                            previous = int(get_fn())
                            if previous > limit:
                                set_fn(limit)
                                restorers.append((set_fn, previous))
                        except Exception:
                            pass
                        break
        except Exception:
            pass

    try:
        yield
    finally:
        for set_fn, previous in restorers:
            try:
                set_fn(previous)
            except Exception:
                pass


def _solve_pcg(
    operator,
    preconditioner,
    rhs,
    initial,
    cancel_check=None,
    relative_tolerance=1e-6,
    maxiter=100,
    retry_maxiter=200,
    out=None,
    workspaces=None,
    iteration_callback: Optional[Callable[[int, float, float], None]] = None,
):
    """Solve one implicit step with preconditioned conjugate gradients."""
    rhs_arr = _as_1d_contiguous_f64(rhs)
    n = rhs_arr.shape[0]
    if workspaces is None:
        r = np.empty(n, dtype=np.float64)
        z = np.empty(n, dtype=np.float64)
        p = np.empty(n, dtype=np.float64)
        ap = np.empty(n, dtype=np.float64)
    else:
        r, z, p, ap = workspaces

    if out is None:
        x = np.array(initial, dtype=np.float64, copy=True).reshape(-1)
    else:
        x = out
        if x is not initial:
            np.copyto(x, np.asarray(initial, dtype=np.float64).reshape(-1))

    bnorm = _norm_f64(rhs_arr)
    if bnorm == 0.0:
        x.fill(0.0)
        return x, 0, False, 0.0

    tol = float(relative_tolerance) * bnorm
    matvec_into = getattr(operator, "_matvec_into", None)
    apply_a_and_dot = getattr(operator, "_matvec_into_and_dot", None)
    solve_into = getattr(preconditioner, "_solve_into", None)
    apply_m_and_dot = getattr(preconditioner, "_solve_into_and_dot", None)
    solve_direction = getattr(preconditioner, "_solve_direction", None)

    def apply_a(vec, dst):
        if matvec_into is not None:
            matvec_into(vec, dst)
        else:
            np.copyto(dst, operator.matvec(vec))

    def apply_m(vec, dst):
        if solve_into is not None:
            solve_into(vec, dst)
        else:
            np.copyto(dst, preconditioner.matvec(vec))

    apply_a(x, ap)
    np.subtract(rhs_arr, ap, out=r)
    rnorm = _norm_f64(r)
    if rnorm <= tol:
        return x, 0, False, rnorm / bnorm

    in_place_rhs = r is rhs_arr
    iterations = 0
    retried = False
    converged = False

    for attempt, limit in ((False, int(maxiter)), (True, int(retry_maxiter))):
        if attempt:
            retried = True
            if not in_place_rhs:
                apply_a(x, ap)
                np.subtract(rhs_arr, ap, out=r)
                rnorm = _norm_f64(r)
            if rnorm <= tol:
                converged = True
                break

        rz_old = 0.0
        for it in range(limit):
            if solve_direction is not None:
                rz_new = solve_direction(r, p, rz_old)
            else:
                if apply_m_and_dot is not None:
                    rz_new = float(apply_m_and_dot(r, z))
                else:
                    apply_m(r, z)
                    rz_new = _dot_f64(r, z)
                if it == 0:
                    np.copyto(p, z)
                else:
                    beta = rz_new / rz_old
                    if not (
                        HAS_NATIVE_PCG
                        and pcg_update_p_native is not None
                        and pcg_update_p_native(p, z, beta)
                    ):
                        np.multiply(p, beta, out=p)
                        np.add(p, z, out=p)
            if rz_new < 0.0:
                raise RuntimeError("PCG failed with solver status -1.")
            if rz_new == 0.0:
                break

            if apply_a_and_dot is not None:
                p_ap = float(apply_a_and_dot(p, ap))
            else:
                apply_a(p, ap)
                p_ap = _dot_f64(p, ap)
            if p_ap <= 0.0:
                raise RuntimeError("PCG failed with solver status -1.")
            alpha = rz_new / p_ap

            r_norm2 = (
                pcg_update_xr_norm2_native(x, r, p, ap, alpha)
                if (HAS_NATIVE_PCG and pcg_update_xr_norm2_native is not None)
                else None
            )
            if r_norm2 is None:
                np.multiply(p, alpha, out=z)
                np.add(x, z, out=x)
                np.multiply(ap, alpha, out=z)
                np.subtract(r, z, out=r)
                r_norm2 = _dot_f64(r, r)
            rnorm = math.sqrt(r_norm2) if not (r_norm2 < 0.0) else 0.0

            rz_old = rz_new
            iterations += 1
            if cancel_check and cancel_check():
                raise _CancelledIterativeSolve()
            if iteration_callback is not None:
                iteration_callback(
                    iterations, rnorm / max(bnorm, 1e-30), relative_tolerance
                )

            if rnorm <= tol:
                converged = True
                break

        if converged:
            break

    if not converged:
        raise RuntimeError(
            f"PCG did not converge after {iterations} iterations "
            f"(relative tolerance {relative_tolerance:g})."
        )

    if in_place_rhs:
        relative_residual = rnorm / max(bnorm, 1e-30)
    else:
        apply_a(x, ap)
        np.subtract(rhs_arr, ap, out=r)
        relative_residual = _norm_f64(r) / max(bnorm, 1e-30)
    return x, iterations, retried, relative_residual


@dataclass
class _HeatsinkPhaseState:
    """Cached Sherman-Morrison rank-1 coupling state for one linear operator."""

    g: np.ndarray
    g_sum: float
    g_hs_amb: float
    c_hs: float
    alpha_hs: float
    u: np.ndarray
    delta: float
    bottom_layer_only: bool = False
    top_g_scalar: float = 0.0

    def dot_g(self, vec: np.ndarray) -> float:
        """Compute ``dot(g, vec)`` supporting 3D, bottom-only, and closed-enclosure g."""
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if self.bottom_layer_only:
            val = float(np.dot(self.g, v[-self.g.size :]))
            if self.top_g_scalar > 0.0:
                val += self.top_g_scalar * float(np.sum(v[: self.g.size]))
            return val
        return float(np.dot(self.g, v))

    def add_scaled_g(self, out: np.ndarray, coeff: float) -> np.ndarray:
        """Add ``coeff * g`` in-place into ``out``."""
        if self.bottom_layer_only:
            out[-self.g.size :] += coeff * self.g
            if self.top_g_scalar > 0.0:
                out[: self.g.size] += coeff * self.top_g_scalar
        else:
            out += coeff * self.g
        return out

    @classmethod
    def from_u(
        cls,
        heatsink_model: HeatsinkModel,
        gamma: float,
        u: np.ndarray,
    ) -> "_HeatsinkPhaseState":
        bottom_only = bool(getattr(heatsink_model, "bottom_layer_only", False))
        top_g_scalar = (
            max(0.0, float(getattr(heatsink_model, "top_conductance_scalar", 0.0) or 0.0))
            if bottom_only
            else 0.0
        )
        g = heatsink_model.pad_conductance
        g_sum = float(np.sum(g)) + (top_g_scalar * float(g.size) if bottom_only else 0.0)
        g_hs_amb = heatsink_model.g_hs_amb
        c_hs = max(0.0, float(heatsink_model.capacity_j_k))
        alpha_hs = (gamma * c_hs if c_hs > 0.0 else 0.0) + g_hs_amb + g_sum
        u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
        if bottom_only:
            one_minus_u_dot_g = float(np.dot(g, 1.0 - u_vec[-g.size :]))
            if top_g_scalar > 0.0:
                one_minus_u_dot_g += top_g_scalar * float(np.sum(1.0 - u_vec[: g.size]))
        else:
            one_minus_u_dot_g = float(np.dot(g, 1.0 - u_vec))
        delta = (gamma * c_hs if c_hs > 0.0 else 0.0) + g_hs_amb + one_minus_u_dot_g
        if delta <= 1e-18:
            raise RuntimeError(
                f"Sherman-Morrison heatsink denominator is non-positive ({delta:.3e})."
            )
        return cls(
            g=g,
            g_sum=g_sum,
            g_hs_amb=g_hs_amb,
            c_hs=c_hs,
            alpha_hs=alpha_hs,
            u=u_vec,
            delta=delta,
            bottom_layer_only=bottom_only,
            top_g_scalar=top_g_scalar,
        )

    @classmethod
    def prepare_direct(
        cls,
        heatsink_model: HeatsinkModel,
        gamma: float,
        solve_fn: Callable[[np.ndarray], np.ndarray],
        node_count: Optional[int] = None,
    ) -> "_HeatsinkPhaseState":
        g = heatsink_model.pad_conductance
        if getattr(heatsink_model, "bottom_layer_only", False):
            if node_count is None:
                raise ValueError("node_count is required for bottom_layer_only heatsink.")
            g_rhs = np.zeros(node_count, dtype=np.float64)
            g_rhs[-g.size :] += g
            top_g_scalar = max(
                0.0, float(getattr(heatsink_model, "top_conductance_scalar", 0.0) or 0.0)
            )
            if top_g_scalar > 0.0:
                g_rhs[: g.size] += top_g_scalar
            u = solve_fn(g_rhs)
        else:
            u = solve_fn(g)
        return cls.from_u(heatsink_model, gamma, u)

    @classmethod
    def prepare_pcg(
        cls,
        heatsink_model: HeatsinkModel,
        gamma: float,
        operator,
        preconditioner,
        cancel_check=None,
        rtol: float = 1e-8,
        workspaces=None,
        iteration_callback: Optional[Callable[[int, float, float], None]] = None,
    ):
        g = heatsink_model.pad_conductance
        node_count = operator.shape[0]
        if getattr(heatsink_model, "bottom_layer_only", False):
            if workspaces is not None and workspaces[0].size == node_count:
                g_rhs = workspaces[0]
                g_rhs.fill(0.0)
            else:
                g_rhs = np.zeros(node_count, dtype=np.float64)
            g_rhs[-g.size :] += g
            top_g_scalar = max(
                0.0, float(getattr(heatsink_model, "top_conductance_scalar", 0.0) or 0.0)
            )
            if top_g_scalar > 0.0:
                g_rhs[: g.size] += top_g_scalar
        else:
            g_rhs = g
        is_closed_ss = (
            float(gamma) == 0.0
            and normalize_environment_mode(getattr(heatsink_model, "environment_mode", "open_air"))
            == "closed_enclosure"
        )
        if is_closed_ss:
            # In closed-enclosure steady state, K * 1 == g identically; starting
            # at u = 1 converges in 0 iterations with zero cancellation error.
            u = np.ones(node_count, dtype=np.float64)
        else:
            u = np.zeros(node_count, dtype=np.float64)
            fmg_fn = getattr(preconditioner, "_fmg_initial_guess", None)
            if fmg_fn is not None:
                fmg_fn(g_rhs, u)
        _, _, _, rel_res = _solve_pcg(
            operator,
            preconditioner,
            g_rhs,
            u,
            cancel_check=cancel_check,
            relative_tolerance=rtol,
            maxiter=300,
            retry_maxiter=600,
            out=u,
            workspaces=workspaces,
            iteration_callback=iteration_callback,
        )
        return cls.from_u(heatsink_model, gamma, u), rel_res

    def scalar_rhs(
        self,
        amb: float,
        t_hs_n: float = 0.0,
        t_hs_nm1: float = 0.0,
        dt: float = 0.0,
        bdf2: bool = False,
    ) -> float:
        r_hs = self.g_hs_amb * float(amb)
        if self.c_hs > 0.0 and dt > 0.0:
            d_hs = self.c_hs / dt
            if bdf2:
                r_hs += 2.0 * d_hs * t_hs_n - 0.5 * d_hs * t_hs_nm1
            else:
                r_hs += d_hs * t_hs_n
        return float(r_hs)

    def modified_rhs(
        self, pcb_rhs: np.ndarray, r_hs: float, out: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if out is None:
            dst = np.array(pcb_rhs, dtype=np.float64, copy=True)
        else:
            dst = out
            if dst is not pcb_rhs:
                np.copyto(dst, pcb_rhs)
        return self.add_scaled_g(dst, r_hs / self.alpha_hs)

    def warm_start_x1(
        self,
        t_guess: np.ndarray,
        out: Optional[np.ndarray] = None,
        scratch: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        coeff = self.dot_g(t_guess) / self.alpha_hs
        if out is None:
            return t_guess - coeff * self.u
        if out is t_guess:
            if scratch is not None:
                np.multiply(self.u, -coeff, out=scratch)
                out += scratch
            else:
                out -= coeff * self.u
            return out
        np.multiply(self.u, -coeff, out=out)
        np.add(t_guess, out, out=out)
        return out

    def recover(
        self,
        x1: np.ndarray,
        r_hs: float,
        out: Optional[np.ndarray] = None,
        scratch: Optional[np.ndarray] = None,
    ):
        x1_vec = np.asarray(x1, dtype=np.float64).reshape(-1)
        g_dot_x1 = self.dot_g(x1_vec)
        scale = g_dot_x1 / self.delta
        if out is None:
            t_new = x1_vec + scale * self.u
        elif scratch is not None:
            np.multiply(self.u, scale, out=scratch)
            np.add(x1_vec, scratch, out=out)
            t_new = out
        else:
            t_new = out
            if t_new is not x1_vec:
                np.multiply(self.u, scale, out=t_new)
                np.add(x1_vec, t_new, out=t_new)
            else:
                t_new += scale * self.u
        t_hs_new = (r_hs + self.dot_g(t_new)) / self.alpha_hs
        return t_new, float(t_hs_new)


def _validate_heatsink_model(
    heatsink_model: Optional[HeatsinkModel],
    node_count: int,
    plane_size: Optional[int] = None,
) -> bool:
    """Return True if heatsink_model is active, validating vector shape."""
    if heatsink_model is None or not heatsink_model.is_active:
        return False
    if getattr(heatsink_model, "bottom_layer_only", False):
        expected = (plane_size,) if plane_size is not None else None
        if expected is not None and heatsink_model.pad_conductance.shape != expected:
            raise ValueError(
                f"heatsink_model.pad_conductance shape {heatsink_model.pad_conductance.shape} "
                f"does not match bottom layer size {expected}."
            )
        if heatsink_model.pad_conductance.size > node_count:
            raise ValueError(
                f"heatsink_model.pad_conductance size {heatsink_model.pad_conductance.size} "
                f"exceeds node count ({node_count})."
            )
        return True
    if heatsink_model.pad_conductance.shape != (node_count,):
        raise ValueError(
            f"heatsink_model.pad_conductance shape {heatsink_model.pad_conductance.shape} "
            f"does not match node count ({node_count},)."
        )
    return True


def _heatsink_diagnostics(
    heatsink_model: Optional[HeatsinkModel],
    T_flat: np.ndarray,
    t_hs: float,
    hA: Optional[np.ndarray],
    amb: float,
    operator: Optional[Any] = None,
    b: Optional[np.ndarray] = None,
):
    """Compute total heat output (W) and heatsink metadata for k_norm_info."""
    if hA is None and operator is not None and hasattr(operator, "convection_power"):
        p_pcb_air = float(operator.convection_power(T_flat, amb))
    else:
        h_eff = hA
        if h_eff is None and operator is not None and hasattr(operator, "boundary_diag"):
            h_eff = operator.boundary_diag
        if h_eff is None:
            p_pcb_air = 0.0
        elif b is not None:
            p_pcb_air = float(np.dot(h_eff, T_flat - amb) - np.sum(b - h_eff * amb))
        else:
            p_pcb_air = float(np.dot(h_eff, T_flat - amb))
    if heatsink_model is None or not heatsink_model.is_active:
        return p_pcb_air, {}
    g = heatsink_model.pad_conductance
    g_hs_amb = heatsink_model.g_hs_amb
    c_hs = max(0.0, float(heatsink_model.capacity_j_k))
    p_hs_amb = float(g_hs_amb * (t_hs - amb))
    env_mode = normalize_environment_mode(getattr(heatsink_model, "environment_mode", "open_air"))
    bottom_only = bool(getattr(heatsink_model, "bottom_layer_only", False))
    top_g_scalar = max(0.0, float(getattr(heatsink_model, "top_conductance_scalar", 0.0) or 0.0))
    bot_air_g_scalar = max(
        0.0, float(getattr(heatsink_model, "bot_air_conductance_scalar", 0.0) or 0.0)
    )
    pad_mask_flat = getattr(heatsink_model, "pad_mask_flat", None)

    p_top_to_hs = 0.0
    p_bot_air_to_hs = 0.0
    if bottom_only:
        plane_size = g.size
        t_bot = T_flat[-plane_size:]
        t_top = T_flat[:plane_size]
        if env_mode == "closed_enclosure":
            if top_g_scalar > 0.0:
                p_top_to_hs = float(top_g_scalar * np.sum(t_top - t_hs))
            if pad_mask_flat is not None and pad_mask_flat.size == plane_size:
                hs_bool = pad_mask_flat.astype(bool, copy=False)
                p_pad_to_hs = float(np.dot(g[hs_bool], t_bot[hs_bool] - t_hs))
                p_bot_air_to_hs = float(np.dot(g[~hs_bool], t_bot[~hs_bool] - t_hs))
            else:
                p_pad_to_hs = float(np.dot(g, t_bot - t_hs))
            p_pcb_to_hs = p_pad_to_hs + p_top_to_hs + p_bot_air_to_hs
        else:
            p_pad_to_hs = float(np.dot(g, t_bot - t_hs))
            p_pcb_to_hs = p_pad_to_hs
    else:
        p_pcb_to_hs = float(np.dot(g, T_flat - t_hs))
        if env_mode == "closed_enclosure" and pad_mask_flat is not None and pad_mask_flat.size > 0:
            plane_size = pad_mask_flat.size
            t_top = T_flat[:plane_size]
            t_bot = T_flat[-plane_size:]
            surface = heatsink_model.surface_fraction
            surface = 1. if surface is None else surface.ravel()
            contact = heatsink_model.contact_fraction
            if contact is None:
                contact = pad_mask_flat.astype(float)
            p_top_to_hs = float(top_g_scalar * np.sum((t_top-t_hs)*surface))
            p_bot_air_to_hs = float(bot_air_g_scalar * np.sum((t_bot-t_hs)*(surface-contact)))
            p_pad_to_hs = p_pcb_to_hs - p_top_to_hs - p_bot_air_to_hs
        else:
            p_pad_to_hs = p_pcb_to_hs

    p_total = p_pcb_air + p_hs_amb
    hs_frac = float(p_hs_amb / p_total) if p_total > 1e-12 else 0.0
    return p_total, {
        "environment_mode": env_mode,
        "heatsink_enabled": True,
        "heatsink_mode": str(heatsink_model.mode or "heatsink"),
        "heatsink_temp_c": float(t_hs),
        "heatsink_temp_rise_c": float(t_hs - amb),
        "heatsink_rth_kw": float(heatsink_model.rth_kw),
        "heatsink_capacity_j_k": float(c_hs),
        "heatsink_tau_s": float(heatsink_model.tau_s),
        "heatsink_power_w": p_hs_amb,
        "heatsink_pad_flux_w": float(p_pad_to_hs),
        "heatsink_total_flux_w": float(p_pcb_to_hs),
        "enclosure_convection_top_w": float(p_top_to_hs),
        "enclosure_convection_bottom_w": float(p_bot_air_to_hs),
        "enclosure_convection_total_w": float(p_top_to_hs + p_bot_air_to_hs),
        "pcb_convection_power_w": p_pcb_air,
        "heatsink_power_fraction": hs_frac,
    }


def _power_sum(source) -> float:
    """Return total power (W) for either a SparsePowerVector or dense ndarray."""
    if source is None:
        return 0.0
    if isinstance(source, SparsePowerVector):
        return source.total_power()
    return float(np.sum(source))


def _add_source_to(dst: np.ndarray, q_src) -> None:
    """Accumulate ``q_src`` (SparsePowerVector or dense array) into ``dst``."""
    if isinstance(q_src, SparsePowerVector):
        q_src.add_to(dst)
    elif q_src is not None:
        dst += q_src


def _evaluate_step_power(Q_func, static_Q, t0: float, t1: float):
    """Evaluate step-averaged power over ``[t0, t1]`` for ``Q_func`` or constant ``static_Q``."""
    if Q_func is None:
        return static_Q
    step_avg = getattr(Q_func, "step_average", None)
    if callable(step_avg):
        return step_avg(t0, t1)
    if t1 <= t0:
        return Q_func(t1)
    q0 = Q_func(t0)
    q1 = Q_func(t1)
    if isinstance(q0, SparsePowerVector) or isinstance(q1, SparsePowerVector):
        arr0 = q0.to_dense() if isinstance(q0, SparsePowerVector) else np.asarray(q0, dtype=np.float64)
        arr1 = q1.to_dense() if isinstance(q1, SparsePowerVector) else np.asarray(q1, dtype=np.float64)
        return 0.5 * (arr0 + arr1)
    return 0.5 * (np.asarray(q0, dtype=np.float64) + np.asarray(q1, dtype=np.float64))


def _build_pwl_phase_plan(config: SolverConfig, node_count: int, Q_func):
    """Build a breakpoint-aligned phase plan when ``Q_func`` exposes ``.breakpoints``."""
    raw_bps = getattr(Q_func, "breakpoints", None) if Q_func is not None else None
    sim_time = float(config.sim_time)
    if not raw_bps or sim_time <= 0.0:
        return _build_phase_plan(config, node_count)

    tol = 1e-9 * max(1.0, sim_time)
    interior = sorted(
        float(t) for t in raw_bps
        if tol < float(t) < sim_time - tol
    )
    merged_bps = []
    for bp in interior:
        if not merged_bps or (bp - merged_bps[-1]) > tol:
            merged_bps.append(bp)

    if not merged_bps:
        return _build_phase_plan(config, node_count)

    dt_base = max(float(config.dt_base), 1e-12)
    if len(merged_bps) > 256:
        step_count = max(int(config.steps_target), int(math.ceil(sim_time / dt_base)))
        phase_dt = sim_time / step_count
        pdef = {"name": "pwl_uniform", "frac": 1.0, "dt_scale": phase_dt / dt_base}
        return "uniform", [(pdef, sim_time, step_count, phase_dt)]

    edges = [0.0] + merged_bps + [sim_time]
    plan = []
    for idx, (t_start, t_end) in enumerate(zip(edges[:-1], edges[1:])):
        dur = t_end - t_start
        if dur <= 0.02 * dt_base:
            step_count = 1
        elif dur <= dt_base:
            step_count = max(4, min(10, int(math.ceil(dur / (0.125 * dt_base)))))
        else:
            step_count = max(1, int(math.ceil(dur / dt_base)))
        phase_dt = dur / step_count
        pdef = {
            "name": f"PWL_{idx + 1}",
            "frac": dur / sim_time,
            "dt_scale": phase_dt / dt_base,
        }
        plan.append((pdef, dur, step_count, phase_dt))
    return "pwl_breakpoints", plan


def _normalize_junction_couplings(
    junction_couplings: Optional[Sequence[Any]],
    node_count: int,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """Validate and normalize 0D junction couplings to ``(indices, weights, G_w_k)``."""
    if not junction_couplings:
        return []
    normalized: List[Tuple[np.ndarray, np.ndarray, float]] = []
    for item in junction_couplings:
        if isinstance(item, dict):
            raw_idx = item.get("indices")
            raw_w = item.get("weights")
            raw_rth = item.get("rth_jc_k_w")
        else:
            raw_idx = getattr(item, "indices", None)
            raw_w = getattr(item, "weights", None)
            raw_rth = getattr(item, "rth_jc_k_w", None)
        if raw_idx is None or raw_w is None or raw_rth is None:
            continue
        rth_val = float(raw_rth)
        if not math.isfinite(rth_val) or rth_val < 0.0:
            raise ValueError(f"JunctionCoupling rth_jc_k_w must be finite and >= 0, got {raw_rth!r}.")
        idx_arr = np.asarray(raw_idx, dtype=np.int64).reshape(-1)
        w_arr = np.asarray(raw_w, dtype=np.float64).reshape(-1)
        if idx_arr.size != w_arr.size or idx_arr.size <= 1:
            continue
        valid = (idx_arr >= 0) & (idx_arr < node_count) & np.isfinite(w_arr) & (w_arr > 0.0)
        if not np.all(valid):
            idx_arr = idx_arr[valid]
            w_arr = w_arr[valid]
        if idx_arr.size <= 1:
            continue
        uniq_idx, inv = np.unique(idx_arr, return_inverse=True)
        if uniq_idx.size != idx_arr.size:
            merged_w = np.zeros(uniq_idx.size, dtype=np.float64)
            np.add.at(merged_w, inv, w_arr)
            idx_arr = uniq_idx
            w_arr = merged_w
        if idx_arr.size <= 1:
            continue
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0.0:
            continue
        w_norm = np.ascontiguousarray(w_arr / w_sum, dtype=np.float64)
        g_total = 1.0 / max(rth_val, MIN_JUNCTION_COUPLING_RTH_K_W)
        normalized.append((np.ascontiguousarray(idx_arr, dtype=np.int64), w_norm, float(g_total)))
    return normalized


def _extract_operator_diagonal_subset(
    operator: Any,
    capacity: Optional[np.ndarray],
    scale: float,
    indices: np.ndarray,
) -> np.ndarray:
    """Extract Level-0 diagonal entries of ``K + scale * C`` only at ``indices``."""
    idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx_arr.size == 0:
        return np.empty(0, dtype=np.float64)
    scale_f = float(scale)
    if isinstance(operator, IndexedGrid):
        return operator.diagonal(idx_arr, scale_f)
    if isinstance(operator, CompactStructuredThermalOperator):
        plane_size = operator.rows * operator.cols
        layers = idx_arr // plane_size
        pos_2d = idx_arr % plane_size
        hs_bool = operator.heatsink_mask.astype(bool, copy=False)
        diag_out = np.empty(idx_arr.size, dtype=np.float64)
        for layer_idx in np.unique(layers):
            mask = layers == layer_idx
            layer_diag = _compact_layer_full_diag(
                operator, int(layer_idx), scale_f, hs_bool
            ).reshape(-1)
            diag_out[mask] = layer_diag[pos_2d[mask]]
        return diag_out
    if hasattr(operator, "stiffness_diag"):
        diag_out = np.asarray(operator.stiffness_diag, dtype=np.float64)[idx_arr].copy()
        if capacity is not None and scale_f != 0.0:
            diag_out += scale_f * np.asarray(capacity, dtype=np.float64)[idx_arr]
        return diag_out
    return np.ones(idx_arr.size, dtype=np.float64)


class _JunctionPreconditioner:
    """Unconditionally-SPD mode-preserving congruence preconditioner ``T * M0 * T^T``."""

    def __init__(
        self,
        base_precond: Any,
        all_idx: np.ndarray,
        pad_transforms: List[Tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self._base = base_precond
        self._all_idx = np.ascontiguousarray(all_idx, dtype=np.int64)
        self._pad_transforms = pad_transforms
        self._saved_buf = np.empty(self._all_idx.size, dtype=np.float64)

    def _apply_transform(self, vec: np.ndarray, *, reverse: bool) -> None:
        seq = reversed(self._pad_transforms) if reverse else self._pad_transforms
        for idx, s_m in seq:
            sub = vec[idx]
            mean_v = float(np.mean(sub))
            diff = sub - mean_v
            s_diff = s_m * diff
            vec[idx] = mean_v + (s_diff - float(np.mean(s_diff)))

    def matvec(self, vec: np.ndarray) -> np.ndarray:
        r_tmp = np.array(vec, dtype=np.float64, copy=True).reshape(-1)
        self._apply_transform(r_tmp, reverse=True)
        z = np.asarray(self._base.matvec(r_tmp), dtype=np.float64).reshape(-1)
        self._apply_transform(z, reverse=False)
        return z

    def _solve_into(self, vec: np.ndarray, dst: np.ndarray) -> np.ndarray:
        base_solve_into = getattr(self._base, "_solve_into", None)
        if vec is dst:
            self._apply_transform(vec, reverse=True)
            if base_solve_into is not None:
                base_solve_into(vec, dst)
            else:
                np.copyto(dst, self._base.matvec(vec))
            self._apply_transform(dst, reverse=False)
            return dst

        np.take(vec, self._all_idx, out=self._saved_buf)
        try:
            self._apply_transform(vec, reverse=True)
            if base_solve_into is not None:
                base_solve_into(vec, dst)
            else:
                np.copyto(dst, self._base.matvec(vec))
        finally:
            vec[self._all_idx] = self._saved_buf
        self._apply_transform(dst, reverse=False)
        return dst

    def _bind_level0_workspaces(self, buf_ap: np.ndarray, buf_z: np.ndarray) -> None:
        bind_fn = getattr(self._base, "_bind_level0_workspaces", None)
        if bind_fn is not None:
            bind_fn(buf_ap, buf_z)

    def _unbind_level0_workspaces(self) -> None:
        unbind_fn = getattr(self._base, "_unbind_level0_workspaces", None)
        if unbind_fn is not None:
            unbind_fn()


def _wrap_with_junction_couplings(
    operator: Any,
    capacity: Optional[np.ndarray],
    scale: float,
    base_op: Any,
    base_precond: Any,
    normalized_couplings: Sequence[Tuple[np.ndarray, np.ndarray, float]],
):
    """Wrap ``(base_op, base_precond)`` with exact 0D junction Schur-complement coupling."""
    if not normalized_couplings:
        return base_op, base_precond

    def matvec(vec: np.ndarray) -> np.ndarray:
        y = base_op.matvec(vec)
        for idx, w, g_total in normalized_couplings:
            sub = vec[idx]
            y[idx] += g_total * w * (sub - float(np.dot(w, sub)))
        return y

    base_matvec_into = getattr(base_op, "_matvec_into", None)
    matvec_into = None
    if base_matvec_into is not None:

        def matvec_into(vec: np.ndarray, out: np.ndarray) -> np.ndarray:
            base_matvec_into(vec, out)
            for idx, w, g_total in normalized_couplings:
                sub = vec[idx]
                out[idx] += g_total * w * (sub - float(np.dot(w, sub)))
            return out

    wrapped_op = _LinearOperator(base_op.shape, matvec, matvec_into=matvec_into)

    all_idx = np.unique(np.concatenate([idx for idx, _, _ in normalized_couplings]))
    d_base_all = _extract_operator_diagonal_subset(operator, capacity, scale, all_idx)
    d_base_all = np.maximum(d_base_all, 1e-30)

    dj_all = np.zeros(all_idx.size, dtype=np.float64)
    pad_transforms: List[Tuple[np.ndarray, np.ndarray]] = []
    pos_list: List[np.ndarray] = []
    for idx, w, g_total in normalized_couplings:
        pos = np.searchsorted(all_idx, idx)
        pos_list.append(pos)
        dj_all[pos] += g_total * w

    for (idx, _, _), pos in zip(normalized_couplings, pos_list):
        d_b = d_base_all[pos]
        s_m = np.sqrt(d_b / (d_b + dj_all[pos]))
        pad_transforms.append((idx, np.ascontiguousarray(s_m, dtype=np.float64)))

    wrapped_precond = _JunctionPreconditioner(base_precond, all_idx, pad_transforms)
    return wrapped_op, wrapped_precond


def run_steady_state(
    config: SolverConfig,
    K: Any,
    Q: np.ndarray,
    b: Optional[np.ndarray],
    hA: Optional[np.ndarray],
    layer_count: int,
    rows: int,
    cols: int,
    progress_callback: Optional[Callable[[int, int], bool]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    heatsink_model: Optional[HeatsinkModel] = None,
    junction_couplings: Optional[Sequence[JunctionCoupling]] = None,
) -> SolverResult:
    """Solve the steady-state thermal system ``K * T = Q + b`` via unified matrix-free PCG."""
    if isinstance(K, (StructuredThermalOperator, _CompactBase)):
        return run_steady_state_matrix_free(
            config=config,
            operator=K,
            C=None,
            Q=Q,
            b=b,
            hA=hA,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            heatsink_model=heatsink_model,
            junction_couplings=junction_couplings,
        )
    raise TypeError(
        "K must be a structured, compact or indexed thermal operator."
    )


def _progress_callback_accepts_message(progress_callback) -> bool:
    """Return True if ``progress_callback`` accepts 3 positional arguments."""
    try:
        sig = inspect.signature(progress_callback)
    except (TypeError, ValueError):
        return False
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= 3


def run_steady_state_matrix_free(
    config: SolverConfig,
    operator: StructuredThermalOperator,
    C: Optional[np.ndarray],
    Q,
    b: Optional[np.ndarray],
    hA: Optional[np.ndarray],
    progress_callback: Optional[Callable[..., bool]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    heatsink_model: Optional[HeatsinkModel] = None,
    consume_q: bool = False,
    pad_probes: Optional[List[Any]] = None,
    junction_couplings: Optional[Sequence[JunctionCoupling]] = None,
) -> SolverResult:
    """Solve ``K * T = Q + b`` directly using a matrix-free operator."""
    layer_count = operator.layer_count
    rows = operator.rows
    cols = operator.cols
    node_count = operator.shape[0]
    is_compact = isinstance(operator, _CompactBase)
    amb = config.amb
    pin = _power_sum(Q)
    active_junction_couplings = _normalize_junction_couplings(junction_couplings, node_count)
    hs_active = _validate_heatsink_model(
        heatsink_model, node_count, plane_size=rows * cols
    )
    t_hs = (
        float(amb if heatsink_model.initial_temp_c is None else heatsink_model.initial_temp_c)
        if hs_active
        else float(amb)
    )
    backend_name = "Native-MatrixFree-PCG" if HAS_NATIVE_CORE else "MatrixFree-PCG"

    if cancel_check and cancel_check():
        T_abort = np.full((layer_count, rows, cols), amb, dtype=np.float64)
        _, hs_info = _heatsink_diagnostics(
            heatsink_model if hs_active else None,
            T_abort.reshape(-1),
            t_hs,
            hA,
            amb,
            operator=operator,
            b=b,
        )
        k_norm_info = {
            "strategy": "direct_steady_state",
            "backend": backend_name,
            "multi_phase": False,
            "time_stepping": "steady_state",
            "N": node_count,
            "nnz_K": operator.nnz_estimate,
            "dt_base": config.dt_base,
            "steps_target": 1,
            "steps_total": 0,
            "factorization_s": 0.0,
            "factorizations": 0,
            "factorization_cache_hit": False,
            "avg_solve_s": 0.0,
            "avg_pcg_iterations": 0.0,
            "pcg_retry_count": 0,
            "pcg_relative_residual_max": 0.0,
            "pin_w": pin,
            "pout_final_w": 0.0,
            "steady_rel_diff": None,
            "steady_state": True,
            "early_steady_state_stop": False,
        }
        k_norm_info.update(hs_info)
        return SolverResult(
            T=T_abort,
            aborted=True,
            step_counter=0,
            total_solve_time=0.0,
            total_factor_time=0.0,
            factor_count=0,
            snapshot_stats=[],
            snapshot_files=[],
            phase_metrics=[],
            balance_history=[],
            k_norm_info=k_norm_info,
        )

    capacity = (
        None
        if (C is None and is_compact)
        else (
            np.zeros(node_count, dtype=np.float64)
            if C is None
            else np.asarray(C, dtype=np.float64)
        )
    )
    can_reuse_q_as_rhs = (
        bool(consume_q)
        and isinstance(Q, np.ndarray)
        and Q.dtype == np.float64
        and Q.ndim == 1
        and Q.flags.c_contiguous
        and Q.size == node_count
    )

    def _populate_rhs(dst: np.ndarray) -> None:
        if not can_reuse_q_as_rhs:
            dst.fill(0.0)
            if isinstance(Q, SparsePowerVector):
                Q.add_to(dst)
            elif Q is not None:
                dst += np.asarray(Q, dtype=np.float64)
        if b is not None:
            dst += np.asarray(b, dtype=np.float64)
        elif is_compact:
            operator.add_boundary_rhs(dst)

    if can_reuse_q_as_rhs:
        rhs = Q
        if hs_active:
            rhs_for_hs_prepare = np.empty(node_count, dtype=np.float64)
        else:
            rhs_for_hs_prepare = None
    else:
        rhs = np.empty(node_count, dtype=np.float64)
        rhs_for_hs_prepare = rhs

    sol_buf = np.empty(node_count, dtype=np.float64)
    z_buf = np.empty(node_count, dtype=np.float64)
    p_buf = np.empty(node_count, dtype=np.float64)
    ap_buf = np.empty(node_count, dtype=np.float64)

    setup_start = time.perf_counter()
    aborted = False
    step_counter = 0
    iterations = 0
    retried = False
    relative_residual = 0.0
    solve_time = 0.0
    setup_time = 0.0
    temperature = sol_buf
    use_blas_limit = (
        HAS_NATIVE_CORE
        and not bool(getattr(operator, "prefer_derivative_start", False))
    )
    blas_guard = (
        _limit_blas_threads(1) if use_blas_limit else contextlib.nullcontext()
    )

    accepts_message = (
        _progress_callback_accepts_message(progress_callback)
        if progress_callback is not None
        else False
    )
    last_reported = 0

    def _emit_progress(current: int, total: int, message: str) -> bool:
        if progress_callback is None:
            return True
        if accepts_message:
            res = progress_callback(current, total, message)
        else:
            res = progress_callback(current, total)
        return not (res is not None and not res)

    def _make_pcg_callback(start_pct: int, end_pct: int, label: str):
        if progress_callback is None:
            return None
        state = {"r0": None, "last_emit": None}
        span = max(0, end_pct - start_pct)

        def _on_iter(it: int, rel_res: float, target: float) -> None:
            nonlocal last_reported
            if state["r0"] is None:
                state["r0"] = rel_res
            now = time.monotonic()
            last_emit = state["last_emit"]
            if last_emit is not None and (now - last_emit) < 0.04:
                return
            state["last_emit"] = now
            target_safe = max(float(target), 1e-30)
            r0_ref = max(float(state["r0"]), target_safe * 10.0)
            res_clamped = max(float(rel_res), target_safe)
            denom = max(math.log10(r0_ref / target_safe), 1e-6)
            frac = max(0.0, min(0.98, math.log10(r0_ref / res_clamped) / denom))
            pct = min(end_pct, start_pct + int(round(span * frac)))
            if pct < last_reported:
                pct = last_reported
            else:
                last_reported = pct
            msg = f"{label} (PCG iter {it}, residual {rel_res:.1e} -> {target:.0e})..."
            if not _emit_progress(pct, 100, msg):
                raise _CancelledIterativeSolve()

        return _on_iter

    with blas_guard:
        steady_operator, steady_preconditioner = operator.implicit_linear_operator(
            capacity, 0.0
        )
        steady_operator, steady_preconditioner = _wrap_with_junction_couplings(
            operator,
            capacity,
            0.0,
            steady_operator,
            steady_preconditioner,
            active_junction_couplings,
        )
        bind_fn = getattr(steady_preconditioner, "_bind_level0_workspaces", None)
        unbind_fn = getattr(steady_preconditioner, "_unbind_level0_workspaces", None)
        if bind_fn is not None:
            bind_fn(ap_buf, z_buf)
        phase_hs = None
        u_rel_res = 0.0
        try:
            if hs_active:
                hs_r_buf = sol_buf if rhs_for_hs_prepare is None else rhs_for_hs_prepare
                hs_iter_cb = _make_pcg_callback(
                    0, 45, "Solving steady-state heatsink coupling"
                )
                phase_hs, u_rel_res = _HeatsinkPhaseState.prepare_pcg(
                    heatsink_model,
                    0.0,
                    steady_operator,
                    steady_preconditioner,
                    cancel_check=cancel_check,
                    rtol=1e-8,
                    workspaces=(hs_r_buf, z_buf, p_buf, ap_buf),
                    iteration_callback=hs_iter_cb,
                )
            rhs_for_hs_prepare = None
            _populate_rhs(rhs)
            setup_time = time.perf_counter() - setup_start

            solve_start = time.perf_counter()
            sol_buf.fill(amb)
            if phase_hs is not None:
                r_hs = phase_hs.scalar_rhs(amb)
                phase_hs.modified_rhs(rhs, r_hs, out=rhs)
                phase_hs.warm_start_x1(sol_buf, out=sol_buf, scratch=z_buf)
            else:
                r_hs = 0.0
            fmg_fn = getattr(steady_preconditioner, "_fmg_initial_guess", None)
            # PCG initializes p on its first step. Reuse it for the initial
            # guess so the direct float32 update can leave z uncommitted.
            if fmg_fn is not None:
                matvec_into = getattr(steady_operator, "_matvec_into", None)
                if matvec_into is not None:
                    matvec_into(sol_buf, p_buf)
                else:
                    np.copyto(p_buf, steady_operator.matvec(sol_buf))
                np.subtract(rhs, p_buf, out=p_buf)
                fmg_fn(p_buf, p_buf)
                np.add(sol_buf, p_buf, out=sol_buf)
            main_iter_cb = _make_pcg_callback(
                45 if hs_active else 0, 99, "Solving steady-state"
            )
            solution, iterations, retried, relative_residual = _solve_pcg(
                steady_operator,
                steady_preconditioner,
                rhs,
                sol_buf,
                cancel_check=cancel_check,
                relative_tolerance=1e-7,
                maxiter=250,
                retry_maxiter=500,
                out=sol_buf,
                workspaces=(rhs, z_buf, p_buf, ap_buf),
                iteration_callback=main_iter_cb,
            )
            if phase_hs is not None:
                temperature, t_hs = phase_hs.recover(
                    solution, r_hs, out=sol_buf, scratch=z_buf
                )
                phase_hs = None
                relative_residual = max(relative_residual, u_rel_res)
            else:
                temperature = solution
            solve_time = time.perf_counter() - solve_start
            step_counter = 1
        except _CancelledIterativeSolve:
            solve_time = time.perf_counter() - setup_start
            aborted = True
        finally:
            if unbind_fn is not None:
                unbind_fn()
            phase_hs = None
            rhs_for_hs_prepare = None
            rhs = None
            z_buf = None
            p_buf = None
            ap_buf = None

    if not aborted and progress_callback is not None:
        if not _emit_progress(100, 100, "Steady-state solved."):
            aborted = True

    final_view = temperature.reshape(layer_count, rows, cols)
    pout_final, hs_info = _heatsink_diagnostics(
        heatsink_model if hs_active else None,
        temperature,
        t_hs,
        hA,
        amb,
        operator=operator,
        b=b,
    )
    steady_rel_diff = (
        abs(pin - pout_final) / max(abs(pin), 1e-9) if step_counter > 0 else None
    )

    phase_metrics = [{
        "phase": "steady_state",
        "dt": 0.0,
        "steps": step_counter,
        "assembly_s": setup_time,
        "factorization_s": 0.0,
        "avg_solve_s": solve_time,
        "avg_pcg_iterations": float(iterations),
        "backend": backend_name,
    }]
    k_norm_info = {
        "strategy": "direct_steady_state",
        "backend": backend_name,
        "multi_phase": False,
        "time_stepping": "steady_state",
        "N": node_count,
        "nnz_K": operator.nnz_estimate,
        "dt_base": config.dt_base,
        "steps_target": 1,
        "steps_total": step_counter,
        "factorization_s": 0.0,
        "factorizations": 0,
        "factorization_cache_hit": False,
        "avg_solve_s": solve_time,
        "avg_pcg_iterations": float(iterations),
        "pcg_retry_count": int(retried),
        "pcg_relative_residual_max": relative_residual,
        "pin_w": pin,
        "pout_final_w": pout_final,
        "steady_rel_diff": steady_rel_diff,
        "steady_state": True,
        "early_steady_state_stop": False,
    }
    if active_junction_couplings:
        k_norm_info["junction_coupled_sources"] = len(active_junction_couplings)
    k_norm_info.update(hs_info)
    return SolverResult(
        T=final_view,
        aborted=aborted,
        step_counter=step_counter,
        total_solve_time=solve_time,
        total_factor_time=0.0,
        factor_count=0,
        snapshot_stats=[],
        snapshot_files=[],
        phase_metrics=phase_metrics,
        balance_history=[],
        k_norm_info=k_norm_info,
    )


def run_simulation_matrix_free(
    config: SolverConfig,
    operator: StructuredThermalOperator,
    C: Optional[np.ndarray],
    Q,
    b: Optional[np.ndarray],
    hA: Optional[np.ndarray],
    progress_callback: Optional[Callable[[int, int], bool]] = None,
    snapshot_callback: Optional[Callable[[np.ndarray, float, int], str]] = None,
    Q_func: Optional[Callable[[float], np.ndarray]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    heatsink_model: Optional[HeatsinkModel] = None,
    consume_q: bool = False,
    pad_probes: Optional[List[Any]] = None,
    junction_couplings: Optional[Sequence[JunctionCoupling]] = None,
) -> SolverResult:
    """Run BDF2 using a matrix-free structured operator and iterative solves."""
    if config.steady_state and Q_func is None:
        return run_steady_state_matrix_free(
            config=config,
            operator=operator,
            C=C,
            Q=Q,
            b=b,
            hA=hA,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            heatsink_model=heatsink_model,
            consume_q=consume_q,
            junction_couplings=junction_couplings,
        )

    layer_count = operator.layer_count
    rows = operator.rows
    cols = operator.cols
    node_count = operator.shape[0]
    active_junction_couplings = _normalize_junction_couplings(junction_couplings, node_count)
    is_compact = isinstance(operator, _CompactBase)
    if C is None and not is_compact:
        raise ValueError("C cannot be None unless the operator stores its own heat capacity.")
    ambient = config.amb
    hs_active = _validate_heatsink_model(
        heatsink_model, node_count, plane_size=rows * cols
    )
    c_hs = max(0.0, float(heatsink_model.capacity_j_k)) if hs_active else 0.0
    t_hs = (
        float(ambient if heatsink_model.initial_temp_c is None else heatsink_model.initial_temp_c)
        if hs_active
        else float(ambient)
    )
    t_hs_prev = t_hs
    temperature = np.full(node_count, ambient, dtype=np.float64)
    previous_temperature = temperature.copy()
    next_temperature = np.empty(node_count, dtype=np.float64)
    guess_workspace = np.empty(node_count, dtype=np.float64)
    rhs_workspace = np.empty(node_count, dtype=np.float64)
    pcg_workspaces = (
        np.empty(node_count, dtype=np.float64),
        np.empty(node_count, dtype=np.float64),
        np.empty(node_count, dtype=np.float64),
        np.empty(node_count, dtype=np.float64),
    )

    b_offset = (
        float(np.sum(b - hA * ambient))
        if (b is not None and hA is not None)
        else 0.0
    )

    junctions = config.junctions or []
    dynamic = [j for j in junctions if j.c]

    def with_die_mass(base, scale):
        # Eliminating Tj adds a positive rank-one term to the static junction.
        if not dynamic:
            return base
        terms = [(j, scale*j.c / (1 + scale*j.c*j.r)) for j in dynamic]
        base_into = getattr(base, "_matvec_into", None)
        base_into_dot = getattr(base, "_matvec_into_and_dot", None)

        def apply(vec):
            out = base.matvec(vec)
            for j, g in terms:
                out[j.idx] += (g * float(np.dot(j.w, vec[j.idx]))) * j.w
            return out

        def apply_into(vec, dst):
            if base_into is not None:
                base_into(vec, dst)
            else:
                np.copyto(dst, base.matvec(vec))
            for j, g in terms:
                dst[j.idx] += (g * float(np.dot(j.w, vec[j.idx]))) * j.w
            return dst

        def apply_into_and_dot(vec, dst):
            if base_into_dot is not None:
                dot_val = float(base_into_dot(vec, dst))
            else:
                apply_into(vec, dst)
                return _dot_f64(vec, dst)
            for j, g in terms:
                proj = float(np.dot(j.w, vec[j.idx]))
                dst[j.idx] += (g * proj) * j.w
                dot_val += g * proj * proj
            return dot_val

        return _LinearOperator(
            base.shape,
            apply,
            matvec_into=apply_into,
            matvec_into_and_dot=apply_into_and_dot,
        )

    def compute_energy(temp_vec: np.ndarray) -> float:
        if C is None and is_compact:
            pcb_energy = operator.thermal_energy(temp_vec, ambient)
        else:
            np.subtract(temp_vec, ambient, out=pcg_workspaces[0])
            pcb_energy = float(np.dot(C, pcg_workspaces[0]))
        pcb_energy += sum(j.c * (j.t - ambient) for j in dynamic)
        return pcb_energy + (c_hs * (t_hs - ambient) if hs_active else 0.0)

    def compute_pout(temp_vec: np.ndarray) -> float:
        if hA is None and is_compact:
            pcb_pout = operator.convection_power(temp_vec, ambient)
        else:
            np.subtract(temp_vec, ambient, out=pcg_workspaces[0])
            pcb_pout = float(np.dot(hA, pcg_workspaces[0])) - b_offset
        return pcb_pout + (
            heatsink_model.g_hs_amb * (t_hs - ambient) if hs_active else 0.0
        )

    def add_b(dst: np.ndarray) -> None:
        if b is not None:
            dst += b
        elif is_compact:
            operator.add_boundary_rhs(dst)

    def add_q(dst: np.ndarray, q_src) -> None:
        _add_source_to(dst, q_src)

    initial_energy = compute_energy(temperature)
    current_time = 0.0
    step_counter = 0
    aborted = False
    early_stopped = False
    total_solve_time = 0.0
    total_iterations = 0
    retry_count = 0
    max_relative_residual = 0.0
    snapshot_stats = []
    snapshot_files = []
    phase_metrics = []
    balance_history = []
    previous_snapshot_time = 0.0
    previous_snapshot_energy = initial_energy
    energy_in_j = 0.0
    interval_out = 0.0
    energy_out_j = 0.0
    balance_integral = 0.0
    pout_step = compute_pout(temperature)
    source = Q_func(0.0) if Q_func is not None else Q
    pin = _power_sum(source)
    next_snapshot_idx = 0
    snapshot_number = 1
    peak_board_c = float(np.max(temperature))
    peak_board_time_s = 0.0
    peak_heatsink_c = float(t_hs) if hs_active else None
    peak_heatsink_time_s = 0.0 if hs_active else None
    t_peak = temperature.copy() if node_count <= 5_000_000 or config.track_component_peaks else None
    backend_name = "Native-MatrixFree-PCG" if HAS_NATIVE_CORE else "MatrixFree-PCG"

    normalized_probes = []
    if pad_probes:
        for probe in pad_probes:
            if not isinstance(probe, (list, tuple)) or len(probe) < 2:
                continue
            p_name = str(probe[0])
            p_obj = probe[1]
            if hasattr(p_obj, "indices"):
                raw_idx = np.asarray(p_obj.indices, dtype=np.int64)
                raw_w = (
                    np.asarray(p_obj.weights, dtype=np.float64)
                    if hasattr(p_obj, "weights") and p_obj.weights is not None
                    else np.ones(raw_idx.shape, dtype=np.float64)
                )
            else:
                raw_idx = np.asarray(p_obj, dtype=np.int64)
                raw_w = (
                    np.asarray(probe[2], dtype=np.float64)
                    if len(probe) >= 3 and probe[2] is not None
                    else np.ones(raw_idx.shape, dtype=np.float64)
                )
            if raw_idx.size == 0:
                continue
            valid_mask = (raw_idx >= 0) & (raw_idx < node_count)
            if not np.all(valid_mask):
                raw_idx = raw_idx[valid_mask]
                if raw_w.size == valid_mask.size:
                    raw_w = raw_w[valid_mask]
            if raw_idx.size == 0:
                continue
            if raw_w.size != raw_idx.size:
                raw_w = np.ones(raw_idx.shape, dtype=np.float64)
            w_sum = float(np.sum(raw_w))
            normalized_probes.append((p_name, raw_idx, raw_w, w_sum))

    pad_probe_times: List[float] = []
    pad_probe_max: List[List[float]] = [[] for _ in normalized_probes]
    pad_probe_avg: List[List[float]] = [[] for _ in normalized_probes]

    def record_pad_probes(t_val: float) -> None:
        if not normalized_probes:
            return
        pad_probe_times.append(float(t_val))
        for p_i, (_, p_idx, p_w, p_wsum) in enumerate(normalized_probes):
            vals = temperature[p_idx]
            pad_probe_max[p_i].append(float(np.max(vals)))
            t_avg = float(np.dot(vals, p_w) / p_wsum) if p_wsum > 0.0 else float(np.mean(vals))
            pad_probe_avg[p_i].append(t_avg)
            if p_i < len(junctions):
                junctions[p_i].record(t_val, t_avg)

    record_pad_probes(0.0)

    if (
        config.time_stepping in ("auto", "geometric")
        and Q_func is None
        and config.use_multi_phase
        and config.sim_time > 0
        and config.steps_target > 60
    ):
        time_stepping_used, phase_plan = _build_geometric_phase_plan(config)
    elif Q_func is not None and hasattr(Q_func, "breakpoints"):
        time_stepping_used, phase_plan = _build_pwl_phase_plan(
            config, node_count, Q_func
        )
    else:
        time_stepping_used, phase_plan = _build_phase_plan(config, node_count)
    snap_tol = 1e-9 * max(1.0, float(config.sim_time))
    total_steps = sum(item[2] for item in phase_plan)
    update_interval = max(1, total_steps // 100)

    def should_early_stop():
        if (
            not config.early_stop
            or Q_func is not None
            or step_counter < 5
            or pin <= 1e-12
        ):
            return False
        if config.snapshots_enabled and next_snapshot_idx < len(config.snap_times):
            return False
        if abs(pin - pout_step) / pin >= 1e-4:
            return False
        np.subtract(temperature, previous_temperature, out=pcg_workspaces[0])
        np.abs(pcg_workspaces[0], out=pcg_workspaces[0])
        max_delta = float(np.max(pcg_workspaces[0]))
        if hs_active:
            max_delta = max(max_delta, abs(t_hs - t_hs_prev))
        return max_delta < 1e-4

    def record_snapshot(t_elapsed):
        nonlocal previous_snapshot_time, previous_snapshot_energy, snapshot_number
        view = temperature.reshape(layer_count, rows, cols)
        energy = compute_energy(temperature)
        energy_delta = energy - initial_energy
        absolute_error = abs(energy_delta - balance_integral)
        energy_scale = max(energy_in_j, abs(energy_out_j), abs(energy_delta), 1e-12)
        relative_error = absolute_error / energy_scale
        interval = t_elapsed - previous_snapshot_time
        if interval > 0.0:
            balance_history.append({
                "delta_t": interval,
                "dE": energy - previous_snapshot_energy,
            })
        previous_snapshot_time = t_elapsed
        previous_snapshot_energy = energy
        snap_entry = {
            "t": t_elapsed,
            "max_top": float(np.max(view[0])),
            "max_bottom": float(np.max(view[-1])),
            "energy": energy,
            "pin": pin,
            "pout": pout_step,
            "energy_in_j": energy_in_j,
            "energy_out_j": energy_out_j,
            "eps_abs": absolute_error,
            "eps_rel": relative_error,
            "energy_warn": relative_error > 0.01 or absolute_error > 0.01,
        }
        if hs_active:
            snap_entry["heatsink_temp_c"] = float(t_hs)
        snapshot_stats.append(snap_entry)
        if snapshot_callback:
            path = snapshot_callback(view, t_elapsed, snapshot_number)
            if path:
                snapshot_files.append((t_elapsed, path))
        snapshot_number += 1

    def advance(
        rhs,
        implicit_operator,
        preconditioner,
        dt_value,
        extrapolate=False,
        phase_hs: Optional[_HeatsinkPhaseState] = None,
        bdf2_hs: bool = False,
    ):
        nonlocal temperature, previous_temperature, next_temperature, t_hs, t_hs_prev
        nonlocal current_time, step_counter
        nonlocal total_solve_time, total_iterations, retry_count
        nonlocal max_relative_residual, pout_step, balance_integral
        nonlocal energy_in_j, energy_out_j
        nonlocal peak_board_c, peak_board_time_s, peak_heatsink_c, peak_heatsink_time_s
        if extrapolate:
            np.multiply(2.0, temperature, out=guess_workspace)
            np.subtract(guess_workspace, previous_temperature, out=guess_workspace)
            t_guess = guess_workspace
        else:
            t_guess = temperature
        if phase_hs is not None:
            r_hs = phase_hs.scalar_rhs(
                ambient, t_hs, t_hs_prev, dt_value, bdf2=bdf2_hs
            )
            solve_rhs = phase_hs.modified_rhs(rhs, r_hs, out=rhs)
            initial_guess = phase_hs.warm_start_x1(t_guess, out=next_temperature)
        else:
            r_hs = 0.0
            solve_rhs = rhs
            initial_guess = t_guess
        solve_started = time.perf_counter()
        solution, iterations, retried, relative_residual = _solve_pcg(
            implicit_operator,
            preconditioner,
            solve_rhs,
            initial_guess,
            cancel_check=cancel_check,
            out=next_temperature,
            workspaces=pcg_workspaces,
        )
        elapsed = time.perf_counter() - solve_started
        if phase_hs is not None:
            solution, t_hs_new = phase_hs.recover(
                solution, r_hs, out=solution, scratch=pcg_workspaces[1]
            )
            t_hs_prev, t_hs = t_hs, t_hs_new
        old_prev = previous_temperature
        previous_temperature = temperature
        temperature = solution
        if solution is next_temperature:
            next_temperature = old_prev
        current_time += dt_value
        step_counter += 1
        step_max_c = float(np.max(temperature))
        if step_max_c > peak_board_c:
            peak_board_c = step_max_c
            peak_board_time_s = current_time
        if t_peak is not None:
            np.maximum(t_peak, temperature, out=t_peak)
        if hs_active and (peak_heatsink_c is None or t_hs > peak_heatsink_c):
            peak_heatsink_c = float(t_hs)
            peak_heatsink_time_s = current_time
        total_solve_time += elapsed
        total_iterations += iterations
        retry_count += int(retried)
        max_relative_residual = max(max_relative_residual, relative_residual)
        pout_step = compute_pout(temperature)
        energy_in_j += dt_value * pin
        nonlocal interval_out
        interval_out = (pout_step + .5 * interval_out) / 1.5 if bdf2_hs else pout_step
        energy_out_j += dt_value * interval_out
        balance_integral = energy_in_j - energy_out_j
        record_pad_probes(current_time)
        return elapsed, iterations

    use_blas_limit = HAS_NATIVE_CORE
    blas_guard = (
        _limit_blas_threads(1) if use_blas_limit else contextlib.nullcontext()
    )

    with blas_guard:
        for phase_definition, _, phase_steps, phase_dt in phase_plan:
            if phase_steps <= 0 or aborted or early_stopped:
                continue
            phase_started = time.perf_counter()
            inv_dt = 1.0 / phase_dt
            phase_solve_time = 0.0
            phase_iterations = 0
            phase_steps_done = 0

            def build_be_rhs(q_src):
                if C is None and is_compact:
                    rhs_workspace.fill(0.0)
                    operator.add_scaled_capacity(rhs_workspace, temperature, inv_dt)
                else:
                    np.multiply(C, inv_dt, out=rhs_workspace)
                    np.multiply(rhs_workspace, temperature, out=rhs_workspace)
                add_q(rhs_workspace, q_src)
                add_b(rhs_workspace)
                return rhs_workspace

            def build_bdf2_rhs(q_src):
                if C is None and is_compact:
                    rhs_workspace.fill(0.0)
                    operator.add_scaled_capacity(rhs_workspace, temperature, 2.0 * inv_dt)
                    operator.add_scaled_capacity(
                        rhs_workspace, previous_temperature, -0.5 * inv_dt
                    )
                else:
                    np.multiply(temperature, 2.0 * inv_dt, out=rhs_workspace)
                    np.multiply(previous_temperature, -0.5 * inv_dt, out=pcg_workspaces[0])
                    np.add(rhs_workspace, pcg_workspaces[0], out=rhs_workspace)
                    np.multiply(rhs_workspace, C, out=rhs_workspace)
                add_q(rhs_workspace, q_src)
                add_b(rhs_workspace)
                return rhs_workspace

            active_preconditioner = None
            try:
                be_operator, be_preconditioner = operator.implicit_linear_operator(
                    C, 1.0 / phase_dt
                )
                be_operator, be_preconditioner = _wrap_with_junction_couplings(
                    operator,
                    C,
                    1.0 / phase_dt,
                    be_operator,
                    be_preconditioner,
                    active_junction_couplings,
                )
                be_operator = with_die_mass(be_operator, inv_dt)
                active_preconditioner = be_preconditioner
                bind_be = getattr(be_preconditioner, "_bind_level0_workspaces", None)
                if bind_be is not None:
                    bind_be(pcg_workspaces[3], pcg_workspaces[1])
                phase_hs_be = None
                if hs_active:
                    phase_hs_be, u_rel = _HeatsinkPhaseState.prepare_pcg(
                        heatsink_model,
                        1.0 / phase_dt,
                        be_operator,
                        be_preconditioner,
                        cancel_check=cancel_check,
                        rtol=1e-8,
                        workspaces=pcg_workspaces,
                    )
                    max_relative_residual = max(max_relative_residual, u_rel)
                if Q_func is not None:
                    source = _evaluate_step_power(
                        Q_func, Q, current_time, current_time + phase_dt
                    )
                    pin = _power_sum(source)
                elif config.feedback:
                    source = Q
                if config.feedback:
                    source = source + config.feedback.update(temperature.reshape(layer_count, rows, cols))
                    pin = _power_sum(source)
                rhs = build_be_rhs(source)
                for j in dynamic:
                    j.prepare(rhs, current_time, phase_dt, False)
                elapsed, iterations = advance(
                    rhs,
                    be_operator,
                    be_preconditioner,
                    phase_dt,
                    extrapolate=False,
                    phase_hs=phase_hs_be,
                    bdf2_hs=False,
                )
                unbind_be = getattr(be_preconditioner, "_unbind_level0_workspaces", None)
                if unbind_be is not None:
                    unbind_be()
                active_preconditioner = None
                be_operator = None
                be_preconditioner = None
                phase_hs_be = None

                phase_solve_time += elapsed
                phase_iterations += iterations
                phase_steps_done += 1
                if step_counter % update_interval == 0 or step_counter == total_steps:
                    if progress_callback and not progress_callback(step_counter, total_steps):
                        aborted = True
                if config.snapshots_enabled:
                    while (
                        next_snapshot_idx < len(config.snap_times)
                        and current_time + snap_tol >= config.snap_times[next_snapshot_idx]
                    ):
                        record_snapshot(config.snap_times[next_snapshot_idx])
                        next_snapshot_idx += 1
                if not aborted and should_early_stop():
                    early_stopped = True

                bdf_operator = None
                bdf_preconditioner = None
                phase_hs_bdf = None
                if phase_steps > 1 and not aborted and not early_stopped:
                    bdf_operator, bdf_preconditioner = operator.implicit_linear_operator(
                        C, 1.5 / phase_dt
                    )
                    bdf_operator, bdf_preconditioner = _wrap_with_junction_couplings(
                        operator,
                        C,
                        1.5 / phase_dt,
                        bdf_operator,
                        bdf_preconditioner,
                        active_junction_couplings,
                    )
                    bdf_operator = with_die_mass(bdf_operator, 1.5 * inv_dt)
                    active_preconditioner = bdf_preconditioner
                    bind_bdf = getattr(bdf_preconditioner, "_bind_level0_workspaces", None)
                    if bind_bdf is not None:
                        bind_bdf(pcg_workspaces[3], pcg_workspaces[1])
                    if hs_active:
                        phase_hs_bdf, u_rel = _HeatsinkPhaseState.prepare_pcg(
                            heatsink_model,
                            1.5 / phase_dt,
                            bdf_operator,
                            bdf_preconditioner,
                            cancel_check=cancel_check,
                            rtol=1e-8,
                            workspaces=pcg_workspaces,
                        )
                        max_relative_residual = max(max_relative_residual, u_rel)

                while phase_steps_done < phase_steps and not aborted and not early_stopped:
                    if cancel_check and cancel_check():
                        aborted = True
                        break
                    previous_source = source
                    if Q_func is not None:
                        source = _evaluate_step_power(
                            Q_func, Q, current_time, current_time + phase_dt
                        )
                        pin = _power_sum(source)
                    if config.feedback:
                        base_heat = Q if Q_func is None else source
                        source = base_heat + config.feedback.update(temperature.reshape(layer_count, rows, cols))
                        pin = _power_sum(source)
                    # Apply the BDF2 derivative to the cumulative injected energy.
                    rhs = build_bdf2_rhs(source)
                    if Q_func is not None or config.feedback:
                        rhs += .5 * (source - previous_source)
                    for j in dynamic:
                        j.prepare(rhs, current_time, phase_dt, True)
                    elapsed, iterations = advance(
                        rhs,
                        bdf_operator,
                        bdf_preconditioner,
                        phase_dt,
                        extrapolate=(phase_steps_done >= 1),
                        phase_hs=phase_hs_bdf,
                        bdf2_hs=True,
                    )
                    phase_solve_time += elapsed
                    phase_iterations += iterations
                    phase_steps_done += 1

                    if step_counter % update_interval == 0 or step_counter == total_steps:
                        if progress_callback and not progress_callback(step_counter, total_steps):
                            aborted = True
                            break
                    if config.snapshots_enabled:
                        while (
                            next_snapshot_idx < len(config.snap_times)
                            and current_time + snap_tol >= config.snap_times[next_snapshot_idx]
                        ):
                            record_snapshot(config.snap_times[next_snapshot_idx])
                            next_snapshot_idx += 1
                    if should_early_stop():
                        early_stopped = True
                        break
            except _CancelledIterativeSolve:
                aborted = True
            finally:
                if active_preconditioner is not None:
                    unbind_fn = getattr(active_preconditioner, "_unbind_level0_workspaces", None)
                    if unbind_fn is not None:
                        unbind_fn()
                active_preconditioner = None

            phase_metrics.append({
                "phase": phase_definition["name"],
                "dt": phase_dt,
                "steps": phase_steps_done,
                "assembly_s": time.perf_counter() - phase_started - phase_solve_time,
                "factorization_s": 0.0,
                "avg_solve_s": phase_solve_time / max(phase_steps_done, 1),
                "avg_pcg_iterations": phase_iterations / max(phase_steps_done, 1),
                "startup": "backward_euler",
                "backend": backend_name,
            })

    final_view = temperature.reshape(layer_count, rows, cols)
    pout_final, hs_info = _heatsink_diagnostics(
        heatsink_model if hs_active else None,
        temperature,
        t_hs,
        hA,
        ambient,
        operator=operator,
        b=b,
    )
    average_solve = total_solve_time / max(step_counter, 1)
    pin_report_w = (
        (energy_in_j / current_time)
        if (Q_func is not None and current_time > 0.0)
        else pin
    )
    steady_rel_diff = (
        abs(pin - pout_final) / max(abs(pin), 1e-9) if early_stopped else None
    )
    k_norm_info = {
        "strategy": "matrix_free_implicit_fvm_bdf2",
        "backend": backend_name,
        "steady_state": False,
        "multi_phase": time_stepping_used != "uniform",
        "time_stepping": time_stepping_used,
        "N": node_count,
        "nnz_K": operator.nnz_estimate,
        "dt_base": config.dt_base,
        "steps_target": config.steps_target,
        "steps_total": step_counter,
        "factorization_s": 0.0,
        "factorizations": 0,
        "factorization_cache_hit": False,
        "avg_solve_s": average_solve,
        "avg_pcg_iterations": total_iterations / max(step_counter, 1),
        "pcg_retry_count": retry_count,
        "pcg_relative_residual_max": max_relative_residual,
        "pin_w": pin_report_w,
        "pout_final_w": pout_final,
        "energy_in_j": energy_in_j,
        "energy_out_j": energy_out_j,
        "steady_rel_diff": steady_rel_diff,
        "early_steady_state_stop": early_stopped,
        "peak_board_c": peak_board_c,
        "peak_board_time_s": peak_board_time_s,
    }
    if active_junction_couplings:
        k_norm_info["junction_coupled_sources"] = len(active_junction_couplings)
    k_norm_info.update(hs_info)
    if hs_active:
        k_norm_info["peak_heatsink_c"] = peak_heatsink_c
        k_norm_info["peak_heatsink_time_s"] = peak_heatsink_time_s

    pad_transient_history = None
    if normalized_probes and len(pad_probe_times) >= 2:
        n_pts = len(pad_probe_times)
        if n_pts > 300:
            keep = set(int(round(i)) for i in np.linspace(0, n_pts - 1, 300))
            keep.add(0)
            keep.add(n_pts - 1)
            for p_max in pad_probe_max:
                if p_max:
                    keep.add(int(np.argmax(p_max)))
            for j in junctions:
                if j.history:
                    keep.add(int(np.argmax(j.history)))
            keep_indices = sorted(keep)
        else:
            keep_indices = list(range(n_pts))
        pad_transient_history = {
            "times_s": [float(pad_probe_times[k]) for k in keep_indices],
            "pads": [
                {
                    "name": p_name,
                    "max_c": [round(float(pad_probe_max[p_i][k]), 3) for k in keep_indices],
                    "avg_c": [round(float(pad_probe_avg[p_i][k]), 3) for k in keep_indices],
                }
                for p_i, (p_name, _, _, _) in enumerate(normalized_probes)
            ],
        }

    if pad_transient_history:
        for probe, j in zip(pad_transient_history["pads"], junctions):
            if j.history:
                probe.update(tj_c=[j.history[k] for k in keep_indices],
                             junction_capacity_j_k=j.c, rth_jc_k_w=j.r)
    return SolverResult(
        T=final_view,
        aborted=aborted,
        step_counter=step_counter,
        total_solve_time=total_solve_time,
        total_factor_time=0.0,
        factor_count=0,
        snapshot_stats=snapshot_stats,
        snapshot_files=snapshot_files,
        phase_metrics=phase_metrics,
        balance_history=balance_history,
        k_norm_info=k_norm_info,
        T_peak=(t_peak.reshape(layer_count, rows, cols) if t_peak is not None else None),
        pad_transient_history=pad_transient_history,
    )


def run_simulation(
    config: SolverConfig,
    K: Any,
    C: Optional[np.ndarray],
    Q: np.ndarray,
    b: Optional[np.ndarray],
    hA: Optional[np.ndarray],
    layer_count: int,
    rows: int,
    cols: int,
    progress_callback: Optional[Callable[[int, int], bool]] = None,
    snapshot_callback: Optional[Callable[[np.ndarray, float, int], str]] = None,
    Q_func: Optional[Callable[[float], np.ndarray]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    factorization_cache: Optional[Any] = None,
    factorization_cache_key: Optional[str] = None,
    heatsink_model: Optional[HeatsinkModel] = None,
    junction_couplings: Optional[Sequence[JunctionCoupling]] = None,
) -> SolverResult:
    """Run thermal simulation via the unified matrix-free solver."""
    _ = (factorization_cache, factorization_cache_key)
    if config.steady_state and Q_func is None:
        return run_steady_state(
            config=config,
            K=K,
            Q=Q,
            b=b,
            hA=hA,
            layer_count=layer_count,
            rows=rows,
            cols=cols,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
            heatsink_model=heatsink_model,
            junction_couplings=junction_couplings,
        )
    if isinstance(K, (StructuredThermalOperator, _CompactBase)):
        return run_simulation_matrix_free(
            config=config,
            operator=K,
            C=C,
            Q=Q,
            b=b,
            hA=hA,
            progress_callback=progress_callback,
            snapshot_callback=snapshot_callback,
            Q_func=Q_func,
            cancel_check=cancel_check,
            heatsink_model=heatsink_model,
            junction_couplings=junction_couplings,
        )
    raise TypeError(
        "K must be a structured, compact or indexed thermal operator."
    )
