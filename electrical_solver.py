"""
Electrical DC solver for trace and copper-area Joule heating.

This module builds a net-isolated resistor network on the thermal grid. It
solves the copper potential for configured pad currents and converts the edge
losses into a thermal heat-source vector.
"""

import concurrent.futures
from dataclasses import dataclass, field
import gc
import math
import os
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import warnings

import numpy as np

try:
    from .native_core import (
        HAS_NATIVE_PCG,
        pcg_update_xr_norm2_native,
        pcg_update_p_native,
        f64_to_f32_native,
        f32_to_f64_dot_native,
        dot_f64_native,
    )
except ImportError:
    HAS_NATIVE_PCG = False
    pcg_update_xr_norm2_native = None
    pcg_update_p_native = None
    f64_to_f32_native = None
    f32_to_f64_dot_native = None
    dot_f64_native = None

try:
    from .native_core import (
        HAS_NATIVE_CSR,
        csr_connected_components_native,
        csr_spmv_f64_native,
        csr_spmv_f32_native,
        csr_jacobi_smooth_f32_native,
        csr_galerkin_coarsen_f32_native,
    )
except ImportError:
    HAS_NATIVE_CSR = False
    csr_connected_components_native = None
    csr_spmv_f64_native = None
    csr_spmv_f32_native = None
    csr_jacobi_smooth_f32_native = None
    csr_galerkin_coarsen_f32_native = None

import pcbnew

from .geometry_mapper import (
    GeometryCancelledError,
    _ProgressEmitter,
    _arc_parameters,
    _extract_pth_drill_mm,
    _extract_via_drill_mm,
    _fill_zone_mask_polygons,
    _is_rule_or_keepout_zone,
    _mark_centerline_points,
    _pad_orientation_radians,
    _pad_shape_center_mm,
    compute_via_copper_area_m2,
    get_pad_copper_layer_indices,
    get_pad_grid_mask,
    get_pad_primary_layer_id,
    normalize_via_fill,
    select_via_grid_cells,
)
from .stackup_parser import parse_stackup_from_board_file

_ELECTRICAL_ITERATIVE_NODE_THRESHOLD = 1_501
_ELECTRICAL_DIRECT_MAX_NODES = 1_500
_ELECTRICAL_ITERATIVE_RTOL = 1e-6
_ELECTRICAL_ITERATIVE_RELAXED_RTOL = 1e-4
_ELECTRICAL_ITERATIVE_MAXITER = 4000
_ELECTRICAL_MG_MAXITER = 500
_ELECTRICAL_MG_MAX_LEVELS = 12
_ELECTRICAL_MG_COARSEST_MAX_NODES = 1_500
_ELECTRICAL_MG_DENSE_MAX_NODES = 1_500


@dataclass
class CSRMatrix:
    """Lightweight Compressed Sparse Row (CSR) matrix (zero-SciPy)."""

    shape: Tuple[int, int]
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray
    format: str = "csr"

    @property
    def dtype(self) -> np.dtype:
        """Return the scalar dtype of ``data``."""
        return self.data.dtype

    @property
    def nnz(self) -> int:
        """Return the number of stored non-zero entries."""
        return int(self.data.size)

    def tocsr(self) -> "CSRMatrix":
        """Return self for compatibility with CSR matrix callers."""
        return self

    def diagonal(self) -> np.ndarray:
        """Return the main diagonal as a 1D ndarray."""
        return _csr_diagonal(self)

    def dot(self, x: np.ndarray) -> np.ndarray:
        """Compute matrix-vector product ``A @ x``."""
        return _csr_spmv(self, x)

    def to_dense(self) -> np.ndarray:
        """Convert this CSR matrix into a dense 2D ndarray."""
        n_rows, n_cols = int(self.shape[0]), int(self.shape[1])
        dense = np.zeros((n_rows, n_cols), dtype=self.data.dtype)
        if n_rows == 0 or self.data.size == 0:
            return dense
        row_lens = self.indptr[1:n_rows + 1] - self.indptr[:n_rows]
        rows = np.repeat(np.arange(n_rows, dtype=np.int32), row_lens)
        nnz_used = int(self.indptr[n_rows])
        np.add.at(dense, (rows, self.indices[:nnz_used]), self.data[:nnz_used])
        return dense

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        """Compute matrix-vector product ``A @ other``."""
        return self.dot(other)


def _dot_f64(a: np.ndarray, b: np.ndarray) -> float:
    """Return float64 dot product using native OpenMP v4 kernel when available."""
    a_c = np.ascontiguousarray(a, dtype=np.float64).reshape(-1)
    b_c = np.ascontiguousarray(b, dtype=np.float64).reshape(-1)
    if HAS_NATIVE_PCG and dot_f64_native is not None:
        val = dot_f64_native(a_c, b_c)
        if val is not None:
            return float(val)
    return float(np.dot(a_c, b_c))


def _coo_to_csr(
    rows: np.ndarray,
    cols: np.ndarray,
    data: np.ndarray,
    shape: Tuple[int, int],
    dtype: Any = np.float64,
) -> CSRMatrix:
    """Build a canonical CSRMatrix from COO arrays, summing duplicates and sorting columns."""
    n_rows, n_cols = int(shape[0]), int(shape[1])
    rows_arr = np.asarray(rows, dtype=np.int64).reshape(-1)
    cols_arr = np.asarray(cols, dtype=np.int64).reshape(-1)
    data_arr = np.asarray(data, dtype=dtype).reshape(-1)
    if rows_arr.size == 0 or n_rows == 0 or n_cols == 0:
        return CSRMatrix(
            shape=(n_rows, n_cols),
            indptr=np.zeros(n_rows + 1, dtype=np.int32),
            indices=np.empty(0, dtype=np.int32),
            data=np.empty(0, dtype=dtype),
        )

    use_packed = n_rows * n_cols < (1 << 62)
    if use_packed:
        keys = rows_arr * np.int64(n_cols) + cols_arr
        order = np.argsort(keys, kind="quicksort")
        sorted_keys = keys[order]
        sorted_data = data_arr[order]
        del keys, order

        is_new = np.empty(sorted_keys.size, dtype=bool)
        is_new[0] = True
        if sorted_keys.size > 1:
            np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=is_new[1:])
        if np.all(is_new):
            uniq_keys = sorted_keys
            uniq_data = sorted_data
        else:
            group_starts = np.flatnonzero(is_new)
            uniq_keys = sorted_keys[group_starts]
            uniq_data = np.add.reduceat(sorted_data, group_starts)
        uniq_rows = (uniq_keys // np.int64(n_cols)).astype(np.int32)
        uniq_cols = (uniq_keys % np.int64(n_cols)).astype(np.int32)
    else:
        order = np.lexsort((cols_arr, rows_arr))
        s_rows = rows_arr[order]
        s_cols = cols_arr[order]
        s_data = data_arr[order]
        is_new = np.empty(s_rows.size, dtype=bool)
        is_new[0] = True
        if s_rows.size > 1:
            is_new[1:] = (s_rows[1:] != s_rows[:-1]) | (s_cols[1:] != s_cols[:-1])
        if np.all(is_new):
            uniq_rows = s_rows.astype(np.int32)
            uniq_cols = s_cols.astype(np.int32)
            uniq_data = s_data
        else:
            group_starts = np.flatnonzero(is_new)
            uniq_rows = s_rows[group_starts].astype(np.int32)
            uniq_cols = s_cols[group_starts].astype(np.int32)
            uniq_data = np.add.reduceat(s_data, group_starts)

    row_counts = np.bincount(uniq_rows, minlength=n_rows)
    indptr = np.empty(n_rows + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(row_counts, out=indptr[1:])
    return CSRMatrix(
        shape=(n_rows, n_cols),
        indptr=indptr,
        indices=np.ascontiguousarray(uniq_cols, dtype=np.int32),
        data=np.ascontiguousarray(uniq_data, dtype=dtype),
    )


def _csr_diagonal(mat: CSRMatrix) -> np.ndarray:
    """Return the main diagonal of a CSRMatrix."""
    n = min(int(mat.shape[0]), int(mat.shape[1]))
    diag = np.zeros(n, dtype=mat.data.dtype)
    if n == 0 or mat.data.size == 0:
        return diag
    row_lens = mat.indptr[1:n + 1] - mat.indptr[:n]
    rows = np.repeat(np.arange(n, dtype=np.int32), row_lens)
    nnz_used = int(mat.indptr[n])
    is_diag = mat.indices[:nnz_used] == rows
    if np.any(is_diag):
        np.add.at(diag, rows[is_diag], mat.data[:nnz_used][is_diag])
    return diag


def _csr_spmv(
    mat: CSRMatrix,
    x: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute ``y = mat @ x`` using native v6 OpenMP CSR SpMV or pure-NumPy fallback."""
    n_rows = int(mat.shape[0])
    dtype = mat.data.dtype
    x_arr = np.ascontiguousarray(x, dtype=dtype).reshape(-1)
    if n_rows == 0 or mat.data.size == 0:
        if out is not None:
            out.fill(0.0)
            return out
        return np.zeros(n_rows, dtype=dtype)

    if out is None:
        y = np.empty(n_rows, dtype=dtype)
    else:
        y = out

    if HAS_NATIVE_CSR and y.dtype == dtype and y.flags.c_contiguous:
        if dtype == np.float64 and csr_spmv_f64_native is not None:
            res = csr_spmv_f64_native(
                n_rows, mat.indptr, mat.indices, mat.data, x_arr, out=y
            )
            if res is not None:
                return res
        elif dtype == np.float32 and csr_spmv_f32_native is not None:
            res = csr_spmv_f32_native(
                n_rows, mat.indptr, mat.indices, mat.data, x_arr, out=y
            )
            if res is not None:
                return res

    prod = mat.data * x_arr[mat.indices]
    row_starts = mat.indptr[:-1]
    row_lens = mat.indptr[1:] - row_starts
    non_empty = row_lens > 0
    y.fill(0.0)
    if np.any(non_empty):
        y[non_empty] = np.add.reduceat(prod, row_starts[non_empty])
    return y


def _csr_jacobi_smooth_f32(
    mat_f32: CSRMatrix,
    omega_inv_diag_f32: np.ndarray,
    rhs_f32: np.ndarray,
    x_f32: np.ndarray,
    scratch_f32: np.ndarray,
    *,
    steps: int,
    zero_init: bool,
) -> None:
    """Run ``steps`` damped-Jacobi sweeps in float32 using v6 native CSR kernel or NumPy."""
    if steps <= 0:
        if zero_init:
            x_f32.fill(0.0)
        return
    if HAS_NATIVE_CSR and csr_jacobi_smooth_f32_native is not None:
        n_nodes = int(mat_f32.shape[0])
        res = csr_jacobi_smooth_f32_native(
            n_nodes,
            mat_f32.indptr,
            mat_f32.indices,
            mat_f32.data,
            omega_inv_diag_f32,
            rhs_f32,
            x_f32,
            steps=steps,
            zero_init=zero_init,
            scratch=scratch_f32,
        )
        if res is not None:
            return

    if zero_init:
        np.multiply(omega_inv_diag_f32, rhs_f32, out=x_f32)
        steps_left = steps - 1
    else:
        steps_left = steps
    for _ in range(steps_left):
        _csr_spmv(mat_f32, x_f32, out=scratch_f32)
        np.subtract(rhs_f32, scratch_f32, out=scratch_f32)
        scratch_f32 *= omega_inv_diag_f32
        x_f32 += scratch_f32


def _csr_galerkin_coarsen_f32(
    mat_f32: CSRMatrix,
    agg32: np.ndarray,
    n_coarse: int,
) -> CSRMatrix:
    """Compute Galerkin coarse CSR matrix ``R @ A @ P`` in float32."""
    n_fine = int(mat_f32.shape[0])
    if n_fine == 0 or n_coarse == 0 or mat_f32.data.size == 0:
        return CSRMatrix(
            shape=(n_coarse, n_coarse),
            indptr=np.zeros(n_coarse + 1, dtype=np.int32),
            indices=np.empty(0, dtype=np.int32),
            data=np.empty(0, dtype=np.float32),
        )
    if HAS_NATIVE_CSR and csr_galerkin_coarsen_f32_native is not None:
        res = csr_galerkin_coarsen_f32_native(
            n_fine,
            n_coarse,
            mat_f32.indptr,
            mat_f32.indices,
            mat_f32.data,
            agg32,
        )
        if res is not None:
            c_indptr, c_indices, c_data = res
            return CSRMatrix(
                shape=(n_coarse, n_coarse),
                indptr=c_indptr,
                indices=c_indices,
                data=c_data,
            )

    row_lens = mat_f32.indptr[1:] - mat_f32.indptr[:-1]
    fine_rows = np.repeat(np.arange(n_fine, dtype=np.int32), row_lens)
    c_rows = agg32[fine_rows]
    c_cols = agg32[mat_f32.indices]
    return _coo_to_csr(
        c_rows,
        c_cols,
        mat_f32.data,
        shape=(n_coarse, n_coarse),
        dtype=np.float32,
    )


def _csr_connected_components(
    n: int,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
) -> Tuple[int, np.ndarray]:
    """Compute connected components on undirected graph ``(edge_i, edge_j)``."""
    if n == 0:
        return 0, np.empty(0, dtype=np.int32)
    if edge_i.size == 0:
        return n, np.arange(n, dtype=np.int32)

    u = np.concatenate([edge_i, edge_j]).astype(np.int32, copy=False)
    v = np.concatenate([edge_j, edge_i]).astype(np.int32, copy=False)
    deg = np.bincount(u, minlength=n)
    indptr = np.empty(n + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(deg, out=indptr[1:])
    order = np.argsort(u, kind="quicksort")
    indices = np.ascontiguousarray(v[order], dtype=np.int32)
    del u, v, deg, order

    if HAS_NATIVE_CSR and csr_connected_components_native is not None:
        res = csr_connected_components_native(n, indptr, indices)
        if res is not None:
            return res

    indptr_list = indptr.tolist()
    indices_list = indices.tolist()
    labels_list = [-1] * n
    comp_id = 0
    for start in range(n):
        if labels_list[start] != -1:
            continue
        labels_list[start] = comp_id
        stack = [start]
        while stack:
            node = stack.pop()
            for idx in range(indptr_list[node], indptr_list[node + 1]):
                nbr = indices_list[idx]
                if labels_list[nbr] == -1:
                    labels_list[nbr] = comp_id
                    stack.append(nbr)
        comp_id += 1
    return comp_id, np.asarray(labels_list, dtype=np.int32)


def _csr_principal_submatrix(mat: CSRMatrix, keep_nodes: np.ndarray) -> CSRMatrix:
    """Extract principal submatrix ``mat[keep_nodes][:, keep_nodes]`` as CSRMatrix."""
    n = int(mat.shape[0])
    nodes = np.asarray(keep_nodes, dtype=np.int32).reshape(-1)
    m = int(nodes.size)
    if m == 0:
        return CSRMatrix(
            shape=(0, 0),
            indptr=np.zeros(1, dtype=np.int32),
            indices=np.empty(0, dtype=np.int32),
            data=np.empty(0, dtype=mat.data.dtype),
        )
    new_id = np.full(n, -1, dtype=np.int32)
    new_id[nodes] = np.arange(m, dtype=np.int32)

    row_starts = mat.indptr[nodes].astype(np.int64, copy=False)
    row_ends = mat.indptr[nodes + 1].astype(np.int64, copy=False)
    row_lens = row_ends - row_starts
    total_row_nnz = int(np.sum(row_lens))
    if total_row_nnz == 0:
        return CSRMatrix(
            shape=(m, m),
            indptr=np.zeros(m + 1, dtype=np.int32),
            indices=np.empty(0, dtype=np.int32),
            data=np.empty(0, dtype=mat.data.dtype),
        )

    new_rows_all = np.repeat(np.arange(m, dtype=np.int32), row_lens)
    cum_lens = np.empty(m, dtype=np.int64)
    cum_lens[0] = 0
    if m > 1:
        np.cumsum(row_lens[:-1], out=cum_lens[1:])
    offsets = np.arange(total_row_nnz, dtype=np.int64) - np.repeat(cum_lens, row_lens)
    src_idx = np.repeat(row_starts, row_lens) + offsets

    mapped_cols = new_id[mat.indices[src_idx]]
    keep = mapped_cols >= 0

    kept_rows = new_rows_all[keep]
    kept_cols = mapped_cols[keep]
    kept_data = mat.data[src_idx[keep]]

    if m <= 1 or bool(np.all(nodes[1:] > nodes[:-1])):
        counts = np.bincount(kept_rows, minlength=m)
        out_indptr = np.empty(m + 1, dtype=np.int32)
        out_indptr[0] = 0
        np.cumsum(counts, out=out_indptr[1:])
        return CSRMatrix(
            shape=(m, m),
            indptr=out_indptr,
            indices=np.ascontiguousarray(kept_cols, dtype=np.int32),
            data=np.ascontiguousarray(kept_data, dtype=mat.data.dtype),
        )
    return _coo_to_csr(
        kept_rows,
        kept_cols,
        kept_data,
        shape=(m, m),
        dtype=mat.data.dtype,
    )


def _solve_dense_csr(mat_csr: CSRMatrix, rhs: np.ndarray) -> np.ndarray:
    """Solve small SPD CSR linear system ``A x = b`` via dense NumPy LAPACK."""
    a_dense = np.asarray(mat_csr.to_dense(), dtype=np.float64)
    b_vec = np.asarray(rhs, dtype=np.float64).reshape(-1)
    return np.asarray(np.linalg.solve(a_dense, b_vec), dtype=np.float64).reshape(-1)


@dataclass
class CurrentTerminal:
    """
    Current injection or extraction terminal on a PCB pad.

    Parameters
    ----------
    pad : object
        KiCad pad object.
    name : str
        Human-readable pad name.
    net_name : str
        KiCad net name.
    net_code : int
        KiCad net code.
    current_a : float
        Current in amperes. Positive injects into the PCB, negative extracts.
    """

    pad: Any
    name: str
    net_name: str
    net_code: int
    current_a: float


@dataclass
class EquipotentialBus:
    """
    Multi-pad equipotential bus group sharing current naturally by copper resistance.

    Parameters
    ----------
    name : str
        Human-readable bus group name.
    net_name : str
        KiCad net name.
    net_code : int
        KiCad net code.
    pads : list of (object, str)
        List of ``(kicad_pad_obj, pad_display_name)`` belonging to the bus.
    total_current_a : float
        Total bus current in amperes. Positive enters PCB, negative leaves PCB.
    """

    name: str
    net_name: str
    net_code: int
    pads: List[Tuple[Any, str]]
    total_current_a: float


@dataclass
class ElectricalConfig:
    """
    Geometry and material settings for the electrical solve.

    Parameters
    ----------
    copper_ids : list of int
        Copper layer IDs in stackup order.
    rows, cols : int
        Thermal/electrical grid dimensions.
    x_min, y_min : float
        Grid origin in millimeters.
    res : float
        Grid resolution in millimeters.
    t_cu : np.ndarray
        Copper thickness per copper layer in meters.
    rho_cu : float
        Copper resistivity in ohm-meters.
    via_resistance_ohm : float
        Approximate adjacent-layer via resistance for one occupied grid cell.
    balance_abs_tol : float
        Absolute current-balance tolerance in amperes.
    balance_rel_tol : float
        Relative current-balance tolerance.
    layer_names : dict, optional
        Optional mapping from KiCad layer ID to display name.
    via_plating_um : float, optional
        Via/PTH barrel copper plating thickness in micrometers (default 25.0).
    via_fill : str, optional
        Via fill type (``'plated'`` or ``'copper'``, default ``'plated'``).
    ambient_c : float, optional
        Reference ambient temperature in Celsius for copper TCR (default 20.0).
    gap_m : sequence of float, optional
        Dielectric thicknesses between adjacent copper layers in meters.
    equipotential_pads : bool, optional
        Contract all copper cells of each single pad into an equipotential supernode (default True).
    """

    copper_ids: List[int]
    rows: int
    cols: int
    x_min: float
    y_min: float
    res: float
    t_cu: np.ndarray
    rho_cu: float = 1.724e-8
    via_resistance_ohm: float = 1.0e-3
    balance_abs_tol: float = 1.0e-9
    balance_rel_tol: float = 1.0e-6
    layer_names: Optional[Dict[int, str]] = None
    via_plating_um: float = 25.0
    via_fill: str = "plated"
    ambient_c: float = 20.0
    gap_m: Optional[Any] = None
    equipotential_pads: bool = True
    board_mask: Optional[np.ndarray] = None


def _effective_rho_cu(config: ElectricalConfig) -> float:
    """Return temperature-adjusted copper resistivity ``rho(ambient_c)`` (ohm*m)."""
    rho_eff = float(config.rho_cu) * (
        1.0 + 0.00393 * (float(config.ambient_c) - 20.0)
    )
    return max(rho_eff, 1e-20)


def _resolve_gap_m(board: Any, config: ElectricalConfig) -> List[float]:
    """Resolve adjacent-layer dielectric gaps in meters."""
    layer_count = len(config.copper_ids)
    if layer_count <= 1:
        return []
    num_gaps = layer_count - 1
    if config.gap_m is not None:
        try:
            gaps = [max(float(g), 1e-6) for g in config.gap_m]
            if len(gaps) == num_gaps:
                return gaps
            if gaps:
                return (gaps + [gaps[-1]] * num_gaps)[:num_gaps]
        except Exception:
            pass
    try:
        stack = parse_stackup_from_board_file(board)
        if isinstance(stack, dict) and not stack.get("error"):
            raw_gaps = stack.get("dielectric_gaps_mm") or []
            if len(raw_gaps) == num_gaps and all(
                isinstance(g, (int, float)) and g > 0 for g in raw_gaps
            ):
                return [max(float(g) * 1e-3, 1e-6) for g in raw_gaps]
            total_mm = stack.get("board_thickness_mm")
            if isinstance(total_mm, (int, float)) and total_mm > 0:
                fb = max(float(total_mm) * 1e-3 / num_gaps, 1e-6)
                return [fb] * num_gaps
    except Exception:
        pass
    fb = 1.6e-3 / num_gaps
    return [fb] * num_gaps


@dataclass
class ElectricalTerminalDiagnostics:
    """Diagnostics for one current terminal."""

    name: str
    net_name: str
    current_a: float
    layer: str
    x_mm: float
    y_mm: float
    bbox_mm: Tuple[float, float, float, float]
    cell_count: int
    component_ids: List[int] = field(default_factory=list)
    mean_potential_v: Optional[float] = None
    bus_name: Optional[str] = None
    share_pct: Optional[float] = None


@dataclass
class ElectricalViaDiagnostics:
    """Solved current and Joule-power diagnostics for one physical via."""

    net_name: str
    x_mm: float
    y_mm: float
    drill_mm: float
    layers: str
    current_a: float
    power_w: float
    current_density_a_mm2: float = 0.0
    peak_gap: str = ""


@dataclass
class ElectricalLayerDiagnostics:
    """Per-layer in-plane and vertical-via Joule loss and current-density summary."""

    layer: str
    loss_w: float
    loss_share_pct: float
    p99_current_density_a_mm2: float
    max_current_density_a_mm2: float
    copper_cell_count: int
    is_via_vertical: bool = False


@dataclass
class _ViaRecord:
    """Internal per-via grid footprint and reference barrel conductances."""

    x_mm: float
    y_mm: float
    drill_mm: float
    layers: str
    rs: int
    re: int
    cs: int
    ce: int
    mask_v: np.ndarray
    min_l: int
    max_l: int
    g_per_gap: Tuple[float, ...]
    a_cu_eff: float = 0.0


@dataclass
class ElectricalPrimitiveDiagnostics:
    """Geometry primitive summary for one active net and layer/type."""

    net_name: str
    primitive_type: str
    layer: str
    count: int = 0
    track_length_mm: float = 0.0
    track_width_min_mm: Optional[float] = None
    track_width_avg_mm: Optional[float] = None
    track_width_max_mm: Optional[float] = None
    bbox_area_mm2: float = 0.0
    mapped_cell_count: int = 0


@dataclass
class ElectricalNetSummary:
    """Summary diagnostics for one solved electrical net."""

    net_key: str
    net_name: str
    terminal_count: int
    total_current_a: float
    total_abs_current_a: float
    total_loss_w: float
    max_node_power_w: float
    connected_component_count: int
    source_current_a: float = 0.0
    sink_current_a: float = 0.0
    current_balance_a: float = 0.0
    effective_resistance_ohm: Optional[float] = None
    equivalent_voltage_drop_v: Optional[float] = None
    copper_cell_count: int = 0
    edge_count: int = 0
    via_edge_count: int = 0
    pad_voltage_drop_v: Optional[float] = None
    pad_resistance_ohm: Optional[float] = None
    pad_iv_power_w: Optional[float] = None
    source_pad_potential_v: Optional[float] = None
    sink_pad_potential_v: Optional[float] = None
    terminal_diagnostics: List[ElectricalTerminalDiagnostics] = field(default_factory=list)
    primitive_diagnostics: List[ElectricalPrimitiveDiagnostics] = field(default_factory=list)
    top_vias: List[ElectricalViaDiagnostics] = field(default_factory=list)
    max_via_current_a: float = 0.0
    current_density_a_mm2: Optional[np.ndarray] = None
    max_current_density_a_mm2: float = 0.0
    p99_current_density_a_mm2: float = 0.0
    layer_diagnostics: List[ElectricalLayerDiagnostics] = field(default_factory=list)


@dataclass
class ElectricalGeometryBundle:
    """Reusable rasterized electrical geometry and via conductance maps for active nets."""

    net_masks: Dict[str, np.ndarray]
    via_masks: Dict[str, np.ndarray]
    via_g_maps: Dict[str, Optional[np.ndarray]]
    width_scales: Dict[str, np.ndarray]
    planar_masks: Dict[str, np.ndarray]
    via_owner_maps: Dict[str, np.ndarray]
    via_records: Dict[str, List[_ViaRecord]]
    primitive_summaries: Dict[str, List[ElectricalPrimitiveDiagnostics]]
    collision_count: int
    relevant_nets: Set[str]


@dataclass
class ElectricalResult:
    """
    Result of the electrical Joule-heating solve.

    Attributes
    ----------
    q_joule : np.ndarray
        Heat source vector in watts per thermal node.
    net_summaries : list of ElectricalNetSummary
        Per-net diagnostics.
    warnings : list of str
        Non-blocking diagnostics.
    errors : list of str
        Blocking validation failures.
    current_density_map : np.ndarray or None
        Maximum current density (A/mm^2) across solved nets with shape ``(L, R, C)``.
    prepared_bundle : ElectricalGeometryBundle or None
        Cached rasterized net geometry bundle for reuse across coupling passes.
    potentials_by_net : dict of str to np.ndarray or None
        Solved supernode potential vectors keyed by net key for iterative warm-starts.
    """

    q_joule: np.ndarray
    net_summaries: List[ElectricalNetSummary]
    warnings: List[str]
    errors: List[str]
    current_density_map: Optional[np.ndarray] = None
    prepared_bundle: Optional[ElectricalGeometryBundle] = None
    potentials_by_net: Optional[Dict[str, np.ndarray]] = None

    @property
    def valid(self) -> bool:
        """Return True when no blocking validation errors occurred."""
        return not self.errors

    @property
    def total_loss_w(self) -> float:
        """Return total Joule loss over all solved nets."""
        if self.q_joule is None or self.q_joule.size == 0:
            return float(sum(float(item.total_loss_w) for item in self.net_summaries))
        return float(np.sum(self.q_joule))


def net_key_from_values(net_code: Optional[int], net_name: Optional[str]) -> str:
    """
    Build a stable net key from KiCad net identifiers.

    Parameters
    ----------
    net_code : int or None
        KiCad net code.
    net_name : str or None
        KiCad net name.

    Returns
    -------
    str
        Stable key used for grouping.
    """
    try:
        code = int(net_code)
    except Exception:
        code = 0
    name = (net_name or "").strip()
    if code > 0:
        return f"C:{code}"
    if name:
        return f"N:{name}"
    return "NO_NET"


def net_key_from_obj(obj: Any) -> Tuple[str, str, int]:
    """
    Extract a stable net key, display name, and net code from a KiCad object.

    Parameters
    ----------
    obj : object
        KiCad item with optional net methods.

    Returns
    -------
    tuple
        (net_key, net_name, net_code).
    """
    net_name = ""
    net_code = 0
    try:
        net_code = int(obj.GetNetCode())
    except Exception:
        net_code = 0
    try:
        net_name = obj.GetNetname() or ""
    except Exception:
        try:
            net = obj.GetNet()
            net_name = net.GetNetname() or ""
            if not net_code:
                net_code = int(net.GetNetCode())
        except Exception:
            net_name = ""
    return net_key_from_values(net_code, net_name), net_name, net_code


def solve_electrical_heating(
    board: Any,
    terminals: List[CurrentTerminal],
    config: ElectricalConfig,
    progress_callback: Optional[Callable[[int, int, str], Optional[bool]]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    equipotential_buses: Optional[List[EquipotentialBus]] = None,
    temperature_field: Optional[np.ndarray] = None,
    prepared_bundle: Optional[ElectricalGeometryBundle] = None,
    initial_potentials: Optional[Dict[str, np.ndarray]] = None,
    max_workers: Optional[int] = None,
    keep_bundle: Optional[bool] = None,
) -> ElectricalResult:
    """
    Solve electrical DC current flow and return Joule heat per thermal node.

    Parameters
    ----------
    board : pcbnew.BOARD
        Active KiCad board.
    terminals : list of CurrentTerminal
        Pad currents to solve.
    config : ElectricalConfig
        Geometry and material settings.
    progress_callback : callable, optional
        Callback ``(done, total, message) -> Optional[bool]``. Returning False cancels.
    cancel_check : callable, optional
        Callable returning True to cancel.
    equipotential_buses : list of EquipotentialBus, optional
        Multi-pad equipotential bus groups sharing current naturally by copper resistance.
    temperature_field : np.ndarray, optional
        Optional 3D ``(L, R, C)`` board temperature field in Celsius for local copper TCR.
    prepared_bundle : ElectricalGeometryBundle, optional
        Cached geometry bundle from a previous solve to skip geometry rasterization.
    initial_potentials : dict of str to np.ndarray, optional
        Per-net supernode potential warm-starts from a previous coupling pass.
    max_workers : int, optional
        Optional thread pool size override for solving multiple independent nets.

    Returns
    -------
    ElectricalResult
        Electrical diagnostics and the Joule heat vector.
    """
    tracker = _ProgressEmitter(progress_callback, cancel_check)
    tracker.check_cancel(force=True)

    layer_count = len(config.copper_ids)
    total_nodes = layer_count * config.rows * config.cols
    q_total = np.zeros(total_nodes, dtype=np.float64)
    errors: List[str] = []
    warnings: List[str] = []
    summaries: List[ElectricalNetSummary] = []

    t_arr: Optional[np.ndarray] = None
    if temperature_field is not None:
        t_arr = np.asarray(temperature_field, dtype=np.float64)
        if t_arr.ndim == 1 and t_arr.size == total_nodes:
            t_arr = t_arr.reshape((layer_count, config.rows, config.cols))
        elif t_arr.shape != (layer_count, config.rows, config.cols):
            raise ValueError(
                f"temperature_field shape {t_arr.shape} does not match expected "
                f"{(layer_count, config.rows, config.cols)}."
            )

    active_terms = [t for t in terminals if abs(float(t.current_a)) > 0.0]
    active_buses = [b for b in (equipotential_buses or []) if abs(float(b.total_current_a)) > 0.0]
    if not active_terms and not active_buses:
        return ElectricalResult(q_total, summaries, warnings, errors)

    terms_by_net: Dict[str, List[CurrentTerminal]] = {}
    buses_by_net: Dict[str, List[EquipotentialBus]] = {}
    net_display: Dict[str, str] = {}
    for term in active_terms:
        key = net_key_from_values(term.net_code, term.net_name)
        terms_by_net.setdefault(key, []).append(term)
        net_display[key] = term.net_name or key
        if key == "NO_NET":
            errors.append(f"{term.name}: current terminal has no KiCad net.")
    for bus in active_buses:
        key = net_key_from_values(bus.net_code, bus.net_name)
        buses_by_net.setdefault(key, []).append(bus)
        net_display.setdefault(key, bus.net_name or key)
        if bus.net_name and net_display.get(key) == key:
            net_display[key] = bus.net_name
        if key == "NO_NET":
            errors.append(f"{bus.name}: equipotential bus has no KiCad net.")
        if not bus.pads:
            errors.append(f"{bus.name}: equipotential bus has no pads.")

    relevant_nets = set(terms_by_net) | set(buses_by_net)
    for key in relevant_nets:
        terms = terms_by_net.get(key, [])
        buses = buses_by_net.get(key, [])
        total = float(sum(t.current_a for t in terms) + sum(b.total_current_a for b in buses))
        total_abs = float(sum(abs(t.current_a) for t in terms) + sum(abs(b.total_current_a) for b in buses))
        tol = max(config.balance_abs_tol, config.balance_rel_tol * total_abs)
        if abs(total) > tol:
            errors.append(
                f"Net {net_display.get(key, key)} is not current-balanced: "
                f"sum(I)={total:.9g} A, tolerance={tol:.3g} A."
            )

    # Copper pixels can meet across a real gap. Check native connectivity
    # before discretization, joining islands only through explicit external buses.
    if prepared_bundle is None and hasattr(board, "GetConnectivity"):
        try:
            if hasattr(board, "BuildConnectivity"):
                board.BuildConnectivity()
            graph = board.GetConnectivity()
            for key in relevant_nets:
                groups = [[term.pad] for term in terms_by_net.get(key, [])]
                groups += [[pad for pad, _ in bus.pads] for bus in buses_by_net.get(key, [])]
                def uid(item):
                    u = getattr(item, "m_Uuid", None)
                    return u.AsString() if u is not None and hasattr(u, "AsString") else id(item)
                if not groups or not groups[0]:
                    continue
                seen = set()
                pending = [groups[0][0]]
                while pending:
                    pad = pending.pop()
                    if uid(pad) in seen:
                        continue
                    seen.add(uid(pad))
                    seen.update(uid(item) for item in graph.GetConnectedItems(pad))
                    for group in groups:
                        if any(uid(p) in seen for p in group):
                            pending.extend(p for p in group if uid(p) not in seen)
                if any(uid(p) not in seen for group in groups for p in group):
                    errors.append(f"Net {net_display[key]}: current pads are not electrically connected in KiCad. Check gaps or refill zones.")
        except AttributeError:
            pass
    if errors:
        return ElectricalResult(q_total, summaries, warnings, errors)

    if (
        prepared_bundle is not None
        and relevant_nets.issubset(prepared_bundle.relevant_nets)
    ):
        bundle = prepared_bundle
        tracker.emit(50, 100, "Reusing cached electrical geometry...", force=True)
    else:
        mask_progress_cb = None
        if progress_callback is not None:
            def _mask_progress(done, total, msg):
                scaled = int(50 * done / max(1, total))
                tracker.emit(scaled, 100, msg, force=True)
            mask_progress_cb = _mask_progress

        (
            net_masks,
            via_masks,
            via_g_maps,
            width_scales,
            via_records,
            primitive_summaries,
            collision_count,
            planar_masks,
            via_owner_maps,
        ) = _build_relevant_net_bundle(
            board,
            config,
            relevant_nets,
            progress_callback=mask_progress_cb,
            cancel_check=cancel_check,
            compute_via_conductance=True,
        )
        if config.board_mask is not None:
            for mask in net_masks.values():
                mask &= config.board_mask
        bundle = ElectricalGeometryBundle(
            net_masks=net_masks,
            via_masks=via_masks,
            via_g_maps=via_g_maps,
            width_scales=width_scales,
            planar_masks=planar_masks,
            via_owner_maps=via_owner_maps,
            via_records=via_records,
            primitive_summaries=primitive_summaries,
            collision_count=collision_count,
            relevant_nets=set(relevant_nets),
        )

    if bundle.collision_count:
        errors.append(
            "Copper cells from multiple active nets overlap at the current "
            f"resolution ({bundle.collision_count} grid cells). Use a finer resolution."
        )
        return ElectricalResult(q_total, summaries, warnings, errors)

    ordered_nets = list(dict.fromkeys(list(terms_by_net.keys()) + list(buses_by_net.keys())))
    total_nets = max(1, len(ordered_nets))
    retain_bundle = (total_nodes < 10_000_000) if keep_bundle is None else bool(keep_bundle)
    full_board_per_net = total_nodes < 2_000_000
    current_density_map: Optional[np.ndarray] = None
    potentials_by_net: Optional[Dict[str, np.ndarray]] = {} if retain_bundle else None
    grid_shape = (layer_count, config.rows, config.cols)

    def _solve_net_for_key(net_key: str) -> ElectricalResult:
        return _solve_one_net(
            net_key,
            net_display.get(net_key, net_key),
            bundle.net_masks[net_key],
            bundle.via_masks.get(net_key),
            terms_by_net.get(net_key, []),
            config,
            bundle.primitive_summaries.get(net_key, []),
            cancel_check=cancel_check,
            via_g_map=bundle.via_g_maps.get(net_key),
            buses=buses_by_net.get(net_key, []),
            width_scale=bundle.width_scales.get(net_key),
            via_records=bundle.via_records.get(net_key, []),
            sigma_grid=None,
            temperature_field=t_arr,
            planar_mask=bundle.planar_masks.get(net_key),
            via_owner=bundle.via_owner_maps.get(net_key),
            initial_potentials=(
                initial_potentials.get(net_key)
                if initial_potentials is not None
                else None
            ),
            full_board_outputs=full_board_per_net,
        )

    def _release_net_bundle_arrays(net_key: str) -> None:
        if retain_bundle or bundle is prepared_bundle:
            return
        bundle.net_masks.pop(net_key, None)
        bundle.via_masks.pop(net_key, None)
        bundle.via_g_maps.pop(net_key, None)
        bundle.width_scales.pop(net_key, None)
        bundle.planar_masks.pop(net_key, None)
        bundle.via_owner_maps.pop(net_key, None)

    def _merge_net_result(net_key: str, res_obj: ElectricalResult) -> None:
        nonlocal current_density_map
        q_sparse = getattr(res_obj, "_q_sparse", None)
        if q_sparse is not None:
            g_idx, q_vals = q_sparse
            if g_idx.size:
                q_total[g_idx] += q_vals
            res_obj._q_sparse = None
        elif res_obj.q_joule is not None and res_obj.q_joule.size == total_nodes:
            np.add(q_total, res_obj.q_joule, out=q_total)
            res_obj.q_joule = np.empty(0, dtype=np.float64)

        j_crop = getattr(res_obj, "_j_crop", None)
        if j_crop is not None:
            r0_j, r1_j, c0_j, c1_j, j_sub = j_crop
            if j_sub.size and np.any(j_sub):
                if current_density_map is None:
                    current_density_map = np.zeros(grid_shape, dtype=np.float32)
                np.maximum(
                    current_density_map[:, r0_j:r1_j, c0_j:c1_j],
                    j_sub,
                    out=current_density_map[:, r0_j:r1_j, c0_j:c1_j],
                )
            res_obj._j_crop = None
        elif res_obj.current_density_map is not None:
            if current_density_map is None:
                current_density_map = res_obj.current_density_map.copy()
            else:
                np.maximum(
                    current_density_map,
                    res_obj.current_density_map,
                    out=current_density_map,
                )
            res_obj.current_density_map = None

        if potentials_by_net is not None and res_obj.potentials_by_net:
            potentials_by_net.update(res_obj.potentials_by_net)
        res_obj.potentials_by_net = None

    if max_workers is None:
        workers = min(len(ordered_nets), os.cpu_count() or 1, 8)
    else:
        workers = min(len(ordered_nets), max(1, int(max_workers)))

    if workers > 1:
        active_net_cells = [
            int(np.count_nonzero(bundle.net_masks[key]))
            for key in ordered_nets
            if bundle.net_masks.get(key) is not None
        ]
        max_net_cells = max(active_net_cells, default=0)
        total_net_cells = sum(active_net_cells)
        if max_net_cells >= 500_000 or total_net_cells >= 2_000_000:
            workers = 1
        elif max_net_cells >= 150_000 or total_net_cells >= 600_000:
            workers = min(workers, 2)

    results_by_key: Dict[str, ElectricalResult] = {}
    if len(ordered_nets) <= 1 or workers <= 1:
        for net_idx, key in enumerate(ordered_nets):
            net_label = net_display.get(key, key)
            tracker.emit(
                50 + int(50 * net_idx / total_nets),
                100,
                f"Solving electrical net {net_idx + 1} / {total_nets} ({net_label})...",
                force=True,
            )
            copper_mask = bundle.net_masks.get(key)
            if copper_mask is None or not np.any(copper_mask):
                _release_net_bundle_arrays(key)
                continue
            net_res = _solve_net_for_key(key)
            _release_net_bundle_arrays(key)
            _merge_net_result(key, net_res)
            results_by_key[key] = net_res
    else:
        tracker.emit(
            50,
            100,
            f"Solving electrical nets ({total_nets} nets, {workers} workers)...",
            force=True,
        )
        completed_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_info: Dict[concurrent.futures.Future, Tuple[str, str]] = {}
            for key in ordered_nets:
                net_label = net_display.get(key, key)
                copper_mask = bundle.net_masks.get(key)
                if copper_mask is None or not np.any(copper_mask):
                    completed_count += 1
                    _release_net_bundle_arrays(key)
                    continue
                fut = executor.submit(_solve_net_for_key, key)
                future_to_info[fut] = (key, net_label)
            try:
                for fut in concurrent.futures.as_completed(future_to_info):
                    key, net_label = future_to_info[fut]
                    net_res = fut.result()
                    _release_net_bundle_arrays(key)
                    results_by_key[key] = net_res
                    completed_count += 1
                    tracker.emit(
                        50 + int(50 * completed_count / total_nets),
                        100,
                        f"Solving electrical net {completed_count} / {total_nets} ({net_label})...",
                        force=True,
                    )
            except Exception:
                for pending in future_to_info:
                    pending.cancel()
                raise
        for key in ordered_nets:
            net_res = results_by_key.get(key)
            if net_res is not None:
                _merge_net_result(key, net_res)

    for key in ordered_nets:
        result = results_by_key.get(key)
        if result is None:
            net_label = net_display.get(key, key)
            errors.append(f"Net {net_label} has no mapped copper.")
            continue
        summaries.extend(result.net_summaries)
        warnings.extend(result.warnings)
        errors.extend(result.errors)

    if not retain_bundle and total_nodes >= 10_000_000:
        gc.collect()

    tracker.emit(100, 100, "Electrical solve complete.", force=True)
    return ElectricalResult(
        q_total,
        summaries,
        warnings,
        errors,
        current_density_map=current_density_map,
        prepared_bundle=bundle if retain_bundle else None,
        potentials_by_net=potentials_by_net,
    )


def _merge_duplicate_terminals(terms: List[CurrentTerminal]) -> List[CurrentTerminal]:
    """Merge multiple CurrentTerminal entries targeting the same pad object by summing currents."""
    merged: Dict[int, CurrentTerminal] = {}
    order: List[int] = []
    for term in terms:
        pid = id(term.pad)
        if pid not in merged:
            merged[pid] = CurrentTerminal(
                pad=term.pad,
                name=term.name,
                net_name=term.net_name,
                net_code=term.net_code,
                current_a=float(term.current_a),
            )
            order.append(pid)
        else:
            merged[pid].current_a += float(term.current_a)
    return [merged[pid] for pid in order]


def _solve_one_net(
    net_key: str,
    net_name: str,
    copper_mask: np.ndarray,
    via_mask: Optional[np.ndarray],
    terms: List[CurrentTerminal],
    config: ElectricalConfig,
    primitive_diagnostics: Optional[List[ElectricalPrimitiveDiagnostics]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    via_g_map: Optional[np.ndarray] = None,
    buses: Optional[List[EquipotentialBus]] = None,
    width_scale: Optional[np.ndarray] = None,
    via_records: Optional[List[_ViaRecord]] = None,
    sigma_grid: Optional[np.ndarray] = None,
    planar_mask: Optional[np.ndarray] = None,
    via_owner: Optional[np.ndarray] = None,
    initial_potentials: Optional[np.ndarray] = None,
    full_board_outputs: bool = True,
    temperature_field: Optional[np.ndarray] = None,
) -> ElectricalResult:
    """Solve one isolated net and return a full-size (or cropped) heat vector."""
    layer_count = len(config.copper_ids)
    rc = config.rows * config.cols
    total_nodes = layer_count * rc
    q_full = np.zeros(total_nodes, dtype=np.float64) if full_board_outputs else np.empty(0, dtype=np.float64)
    errors: List[str] = []
    warnings: List[str] = []

    any_copper_2d = np.any(copper_mask, axis=0)
    if not np.any(any_copper_2d):
        errors.append(f"Net {net_name} has no active copper nodes.")
        return ElectricalResult(q_full, [], warnings, errors)

    r_idx = np.flatnonzero(np.any(any_copper_2d, axis=1))
    c_idx = np.flatnonzero(np.any(any_copper_2d, axis=0))
    r0 = int(r_idx[0])
    r1 = int(r_idx[-1]) + 1
    c0 = int(c_idx[0])
    c1 = int(c_idx[-1]) + 1

    copper_sub = copper_mask[:, r0:r1, c0:c1]
    via_sub = via_mask[r0:r1, c0:c1] if via_mask is not None else None
    via_g_sub = via_g_map[:, r0:r1, c0:c1] if via_g_map is not None else None
    width_sub = width_scale[:, r0:r1, c0:c1] if width_scale is not None else None
    planar_sub = planar_mask[:, r0:r1, c0:c1] if planar_mask is not None else None
    via_owner_sub = via_owner[:, r0:r1, c0:c1] if via_owner is not None else None
    if sigma_grid is not None:
        sigma_sub = sigma_grid[:, r0:r1, c0:c1]
    elif temperature_field is not None:
        t_sub = temperature_field[:, r0:r1, c0:c1]
        sigma_sub = 1.0 / np.maximum(
            float(config.rho_cu) * (1.0 + 0.00393 * (t_sub - 20.0)),
            1e-20,
        )
    else:
        sigma_sub = None

    sub_rows = r1 - r0
    sub_cols = c1 - c0
    sub_rc = sub_rows * sub_cols
    flat_sub = copper_sub.reshape(-1)
    local_indices = np.flatnonzero(flat_sub)
    node_count = int(local_indices.size)
    if node_count == 0:
        errors.append(f"Net {net_name} has no active copper nodes.")
        return ElectricalResult(q_full, [], warnings, errors)

    l_sub = local_indices // sub_rc
    rem_sub = local_indices % sub_rc
    r_sub = rem_sub // sub_cols
    c_sub = rem_sub % sub_cols
    global_indices = (l_sub * config.rows + (r_sub + r0)) * config.cols + (c_sub + c0)

    node_ids_sub = np.full(flat_sub.shape, -1, dtype=np.int64)
    node_ids_sub[local_indices] = np.arange(node_count, dtype=np.int64)
    node_ids_sub = node_ids_sub.reshape(copper_sub.shape)

    edge_i, edge_j, edge_g, edge_axis, via_edge_count = _build_net_edges_detailed(
        copper_sub,
        via_sub,
        node_ids_sub,
        config,
        via_g_map=via_g_sub,
        width_scale=width_sub,
        sigma_grid=sigma_sub,
        planar_mask=planar_sub,
        via_owner=via_owner_sub,
    )

    merged_terms = _merge_duplicate_terminals(terms)
    active_buses = list(buses or [])

    parent = np.arange(node_count, dtype=np.int64)
    touched_nodes: set = set()

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def _union_nodes(nodes: np.ndarray) -> None:
        if nodes.size == 0:
            return
        for item in nodes:
            touched_nodes.add(int(item))
        if nodes.size == 1:
            return
        r0 = _find(int(nodes[0]))
        for item in nodes[1:]:
            rk = _find(int(item))
            if rk != r0:
                parent[rk] = r0

    term_entries: List[Tuple[CurrentTerminal, np.ndarray]] = []
    for term in merged_terms:
        pad_nodes = _pad_node_indices(term.pad, node_ids_sub, config, row_offset=r0, col_offset=c0)
        if pad_nodes.size == 0:
            errors.append(f"{term.name}: no copper cell found for current injection on net {net_name}.")
            continue
        unique_pad_nodes = np.unique(pad_nodes)
        if config.equipotential_pads:
            _union_nodes(unique_pad_nodes)
        term_entries.append((term, unique_pad_nodes))

    bus_entries: List[Tuple[EquipotentialBus, List[Tuple[Any, str, np.ndarray]], np.ndarray]] = []
    for bus in active_buses:
        pad_list: List[Tuple[Any, str, np.ndarray]] = []
        all_nodes_parts: List[np.ndarray] = []
        for pad_obj, pad_label in bus.pads:
            pad_nodes = _pad_node_indices(pad_obj, node_ids_sub, config, row_offset=r0, col_offset=c0)
            if pad_nodes.size == 0:
                errors.append(
                    f"{pad_label}: no copper cell found for equipotential bus "
                    f"{bus.name} on net {net_name}."
                )
                continue
            unique_pad_nodes = np.unique(pad_nodes)
            pad_list.append((pad_obj, str(pad_label), unique_pad_nodes))
            all_nodes_parts.append(unique_pad_nodes)
        if not all_nodes_parts:
            continue
        all_bus_nodes = np.unique(np.concatenate(all_nodes_parts))
        _union_nodes(all_bus_nodes)
        bus_entries.append((bus, pad_list, all_bus_nodes))

    if errors:
        return ElectricalResult(q_full, [], warnings, errors)

    roots = np.arange(node_count, dtype=np.int64)
    for node in touched_nodes:
        roots[node] = _find(node)
    _, first_node_idx, supernode_of = np.unique(roots, return_index=True, return_inverse=True)
    super_count = int(np.max(supernode_of)) + 1 if node_count > 0 else 0
    super_l = l_sub[first_node_idx]
    super_r = r_sub[first_node_idx]
    super_c = c_sub[first_node_idx]

    if edge_i.size:
        su = supernode_of[edge_i]
        sv = supernode_of[edge_j]
        keep = su != sv
        c_i = su[keep]
        c_j = sv[keep]
        c_g = edge_g[keep]
    else:
        c_i = np.empty(0, dtype=np.int64)
        c_j = np.empty(0, dtype=np.int64)
        c_g = np.empty(0, dtype=np.float64)

    if c_i.size:
        comp_count, labels = _csr_connected_components(super_count, c_i, c_j)
    else:
        comp_count = super_count
        labels = np.arange(super_count, dtype=np.int32)

    rhs_super = np.zeros(super_count, dtype=np.float64)
    terminal_components = set()
    terminal_component_current: Dict[int, float] = {}
    terminal_records: List[Tuple[CurrentTerminal, np.ndarray, List[int]]] = []

    for term, unique_pad_nodes in term_entries:
        current = float(term.current_a)
        s_nodes = supernode_of[unique_pad_nodes]
        if config.equipotential_pads:
            s_id = int(s_nodes[0])
            rhs_super[s_id] += current
            comps = {int(labels[s_id])}
            terminal_components.update(comps)
            terminal_component_current[int(labels[s_id])] = (
                terminal_component_current.get(int(labels[s_id]), 0.0) + current
            )
        else:
            np.add.at(rhs_super, s_nodes, current / float(unique_pad_nodes.size))
            comps = {int(labels[int(sn)]) for sn in s_nodes}
            terminal_components.update(comps)
            for comp in comps:
                in_comp = labels[s_nodes] == comp
                terminal_component_current[comp] = terminal_component_current.get(comp, 0.0) + (
                    current * float(np.count_nonzero(in_comp)) / float(unique_pad_nodes.size)
                )
        terminal_records.append((term, unique_pad_nodes, sorted(comps)))

    bus_records: List[Tuple[EquipotentialBus, List[Tuple[Any, str, np.ndarray, List[int]]], np.ndarray]] = []
    for bus, pad_list, all_bus_nodes in bus_entries:
        bus_current = float(bus.total_current_a)
        s_bus = int(supernode_of[all_bus_nodes[0]])
        rhs_super[s_bus] += bus_current
        bus_comp = int(labels[s_bus])
        terminal_components.add(bus_comp)
        terminal_component_current[bus_comp] = (
            terminal_component_current.get(bus_comp, 0.0) + bus_current
        )
        pad_recs = []
        for pad_obj, pad_label, unique_pad_nodes in pad_list:
            p_comps = sorted({int(labels[int(supernode_of[n])]) for n in unique_pad_nodes})
            pad_recs.append((pad_obj, pad_label, unique_pad_nodes, p_comps))
        bus_records.append((bus, pad_recs, all_bus_nodes))

    if len(terminal_components) > 1:
        errors.append(
            f"Current pads on net {net_name} are not electrically connected "
            f"({len(terminal_components)} separate copper islands)."
        )

    total_abs = float(
        sum(abs(float(t.current_a)) for t in terms)
        + sum(abs(float(b.total_current_a)) for b in active_buses)
    )
    tol = max(config.balance_abs_tol, config.balance_rel_tol * total_abs)
    for comp, comp_current in terminal_component_current.items():
        if abs(comp_current) > tol:
            errors.append(
                f"Net {net_name} copper island is not current-balanced: "
                f"sum(I)={comp_current:.9g} A."
            )

    if errors:
        return ElectricalResult(q_full, [], warnings, errors)

    if c_i.size:
        diag_super = np.zeros(super_count, dtype=np.float64)
        np.add.at(diag_super, c_i, c_g)
        np.add.at(diag_super, c_j, c_g)
        diag_nodes = np.arange(super_count, dtype=np.int64)
        rows = np.concatenate([diag_nodes, c_i, c_j])
        cols = np.concatenate([diag_nodes, c_j, c_i])
        data = np.concatenate([diag_super, -c_g, -c_g])
        lap = _coo_to_csr(rows, cols, data, shape=(super_count, super_count), dtype=np.float64)
        del diag_super, diag_nodes, rows, cols, data
    else:
        lap = _coo_to_csr(
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            shape=(super_count, super_count),
            dtype=np.float64,
        )

    potentials_super = np.zeros(super_count, dtype=np.float64)
    init_pots: Optional[np.ndarray] = None
    if initial_potentials is not None:
        init_arr = np.asarray(initial_potentials, dtype=np.float64).reshape(-1)
        if init_arr.shape == (super_count,) and np.all(np.isfinite(init_arr)):
            init_pots = init_arr

    active_nodes = np.flatnonzero(np.abs(rhs_super) > 0.0)
    active_components = sorted({int(labels[node]) for node in active_nodes})

    for comp in active_components:
        if cancel_check is not None and cancel_check():
            raise GeometryCancelledError("Electrical solve cancelled.")
        comp_nodes = np.flatnonzero(labels == comp)
        if comp_nodes.size <= 1:
            continue
        ref = int(comp_nodes[0])
        solve_nodes = comp_nodes[comp_nodes != ref]
        try:
            sub_lap = _csr_principal_submatrix(lap, solve_nodes)
            sub_rhs = rhs_super[solve_nodes]
            x0_sub = (init_pots[solve_nodes] - init_pots[ref]) if init_pots is not None else None
            node_coords_sub = (
                super_l[solve_nodes],
                super_r[solve_nodes],
                super_c[solve_nodes],
            )
            potentials_super[solve_nodes] = _solve_electrical_system(
                sub_lap,
                sub_rhs,
                node_coords=node_coords_sub,
                x0=x0_sub,
            )
        except Exception as exc:
            errors.append(f"Electrical solve failed for net {net_name}: {exc}")
            return ElectricalResult(q_full, [], warnings, errors)

    potentials = potentials_super[supernode_of]

    q_nodes = np.zeros(node_count, dtype=np.float64)
    edge_current = np.empty(0, dtype=np.float64)
    p_edge = np.empty(0, dtype=np.float64)
    if edge_i.size:
        dv = potentials[edge_i] - potentials[edge_j]
        edge_current = edge_g * dv
        p_edge = edge_current * dv
        np.add.at(q_nodes, edge_i, 0.5 * p_edge)
        np.add.at(q_nodes, edge_j, 0.5 * p_edge)

    if full_board_outputs:
        q_full[global_indices] = q_nodes
    total_loss = float(np.sum(q_nodes))

    # Euclidean current density (A/mm^2) from separate in-plane X and Y edge components
    i_x_sum = np.zeros(node_count, dtype=np.float64)
    i_y_sum = np.zeros(node_count, dtype=np.float64)
    if edge_i.size:
        abs_i = np.abs(edge_current)
        x_mask = edge_axis == 0
        if np.any(x_mask):
            half_ix = 0.5 * abs_i[x_mask]
            np.add.at(i_x_sum, edge_i[x_mask], half_ix)
            np.add.at(i_x_sum, edge_j[x_mask], half_ix)
        y_mask = edge_axis == 1
        if np.any(y_mask):
            half_iy = 0.5 * abs_i[y_mask]
            np.add.at(i_y_sum, edge_i[y_mask], half_iy)
            np.add.at(i_y_sum, edge_j[y_mask], half_iy)
    i_mag = np.hypot(i_x_sum, i_y_sum)

    if width_sub is not None:
        ws_flat = np.maximum(width_sub.reshape(-1)[local_indices].astype(np.float64), 1e-6)
    else:
        ws_flat = np.ones(node_count, dtype=np.float64)
    layer_of_node = l_sub
    t_cu_mm_of_node = np.asarray(config.t_cu, dtype=np.float64)[layer_of_node] * 1e3
    area_mm2 = np.maximum(float(config.res) * ws_flat * t_cu_mm_of_node, 1e-18)
    j_nodes = (i_mag / area_mm2).astype(np.float32)
    current_density_sub = np.zeros(copper_sub.shape, dtype=np.float32)
    current_density_sub.reshape(-1)[local_indices] = j_nodes
    if full_board_outputs:
        current_density_a_mm2 = np.zeros(copper_mask.shape, dtype=np.float32)
        current_density_a_mm2[:, r0:r1, c0:c1] = current_density_sub
    else:
        current_density_a_mm2 = None
    max_current_density_a_mm2 = float(np.max(j_nodes)) if j_nodes.size else 0.0
    j_nonzero = j_nodes[j_nodes > 0.0]
    p99_current_density_a_mm2 = (
        float(np.percentile(j_nonzero, 99.0)) if j_nonzero.size else 0.0
    )

    merged_abs = float(
        sum(abs(float(t.current_a)) for t in merged_terms)
        + sum(abs(float(b.total_current_a)) for b in active_buses)
    )
    source_current = float(
        sum(max(float(t.current_a), 0.0) for t in merged_terms)
        + sum(max(float(b.total_current_a), 0.0) for b in active_buses)
    )
    sink_current = float(
        -sum(min(float(t.current_a), 0.0) for t in merged_terms)
        - sum(min(float(b.total_current_a), 0.0) for b in active_buses)
    )
    current_balance = float(
        sum(float(t.current_a) for t in merged_terms)
        + sum(float(b.total_current_a) for b in active_buses)
    )
    effective_current = source_current if source_current > 0.0 else 0.5 * merged_abs
    effective_resistance = (
        total_loss / (effective_current * effective_current)
        if effective_current > 0.0 else None
    )
    equivalent_voltage = (
        total_loss / effective_current
        if effective_current > 0.0 else None
    )

    terminal_diagnostics = []
    for term, pad_nodes, comps in terminal_records:
        mean_potential = float(np.mean(potentials[pad_nodes])) if pad_nodes.size else None
        x_mm, y_mm = _pad_center_mm(term.pad)
        terminal_diagnostics.append(ElectricalTerminalDiagnostics(
            name=str(term.name),
            net_name=str(net_name),
            current_a=float(term.current_a),
            layer=_pad_layer_label(term.pad, config),
            x_mm=x_mm,
            y_mm=y_mm,
            bbox_mm=_bbox_mm(term.pad.GetBoundingBox()),
            cell_count=int(pad_nodes.size),
            component_ids=[int(comp) for comp in comps],
            mean_potential_v=mean_potential,
            bus_name=None,
        ))

    for bus, pad_recs, all_bus_nodes in bus_records:
        bus_node_out = np.zeros(node_count, dtype=np.float64)
        if edge_i.size:
            in_bus = np.zeros(node_count, dtype=bool)
            in_bus[all_bus_nodes] = True
            out_mask = in_bus[edge_i] & (~in_bus[edge_j])
            in_mask = (~in_bus[edge_i]) & in_bus[edge_j]
            if np.any(out_mask):
                np.add.at(bus_node_out, edge_i[out_mask], edge_current[out_mask])
            if np.any(in_mask):
                np.add.at(bus_node_out, edge_j[in_mask], -edge_current[in_mask])

        assigned_nodes: set = set()
        bus_total_abs = abs(float(bus.total_current_a))
        for pad_obj, pad_label, unique_pad_nodes, p_comps in pad_recs:
            owned = np.array(
                [int(n) for n in unique_pad_nodes if int(n) not in assigned_nodes],
                dtype=np.int64,
            )
            assigned_nodes.update(int(n) for n in owned)
            actual_current_a = float(np.sum(bus_node_out[owned])) if owned.size else 0.0
            share_pct = (
                100.0 * abs(actual_current_a) / bus_total_abs
                if bus_total_abs > 0.0
                else None
            )
            mean_potential = float(np.mean(potentials[unique_pad_nodes])) if unique_pad_nodes.size else None
            x_mm, y_mm = _pad_center_mm(pad_obj)
            terminal_diagnostics.append(ElectricalTerminalDiagnostics(
                name=str(pad_label),
                net_name=str(net_name),
                current_a=actual_current_a,
                layer=_pad_layer_label(pad_obj, config),
                x_mm=x_mm,
                y_mm=y_mm,
                bbox_mm=_bbox_mm(pad_obj.GetBoundingBox()),
                cell_count=int(unique_pad_nodes.size),
                component_ids=[int(comp) for comp in p_comps],
                mean_potential_v=mean_potential,
                bus_name=str(bus.name),
                share_pct=share_pct,
            ))

    # Via current & Joule power diagnostics
    via_diagnostics: List[ElectricalViaDiagnostics] = []
    if via_records:
        sigma_ref = 1.0 / _effective_rho_cu(config)
        for vr in via_records:
            gap_currents: List[float] = []
            gap_labels: List[str] = []
            total_via_power = 0.0
            v_rs = max(vr.rs, r0)
            v_re = min(vr.re, r1)
            v_cs = max(vr.cs, c0)
            v_ce = min(vr.ce, c1)
            if v_rs < v_re and v_cs < v_ce:
                mask_v_clip = vr.mask_v[
                    (v_rs - vr.rs):(v_re - vr.rs),
                    (v_cs - vr.cs):(v_ce - vr.cs),
                ]
                sub_rs = v_rs - r0
                sub_re = v_re - r0
                sub_cs = v_cs - c0
                sub_ce = v_ce - c0
                if np.any(mask_v_clip):
                    for gap_offset, g_idx in enumerate(range(vr.min_l, vr.max_l)):
                        g_ref = vr.g_per_gap[gap_offset]
                        u_ids = node_ids_sub[g_idx, sub_rs:sub_re, sub_cs:sub_ce][mask_v_clip]
                        v_ids = node_ids_sub[g_idx + 1, sub_rs:sub_re, sub_cs:sub_ce][mask_v_clip]
                        valid = (u_ids >= 0) & (v_ids >= 0)
                        if not np.any(valid):
                            continue
                        u_v = u_ids[valid]
                        v_v = v_ids[valid]
                        dv = potentials[u_v] - potentials[v_v]
                        if sigma_sub is not None:
                            s_g = sigma_sub[g_idx, sub_rs:sub_re, sub_cs:sub_ce][mask_v_clip][valid]
                            s_g1 = sigma_sub[g_idx + 1, sub_rs:sub_re, sub_cs:sub_ce][mask_v_clip][valid]
                            s_gap = (2.0 * s_g * s_g1) / np.maximum(s_g + s_g1, 1e-30)
                            g_pix = g_ref * (s_gap / sigma_ref)
                        else:
                            g_pix = g_ref
                        i_gap = float(np.sum(g_pix * dv))
                        p_gap = float(np.sum(g_pix * dv * dv))
                        gap_currents.append(abs(i_gap))
                        l0 = _layer_label(config.copper_ids[g_idx], config)
                        l1 = _layer_label(config.copper_ids[g_idx + 1], config)
                        gap_labels.append(f"{l0} -> {l1}")
                        total_via_power += p_gap
            via_current = max(gap_currents) if gap_currents else 0.0
            via_noise_tol = max(1e-12, 1e-11 * merged_abs)
            if gap_currents and via_current > via_noise_tol:
                peak_gap = gap_labels[int(np.argmax(gap_currents))]
            else:
                peak_gap = ""
            via_j_a_mm2 = float(via_current) / max(float(vr.a_cu_eff) * 1e6, 1e-12)
            via_diagnostics.append(ElectricalViaDiagnostics(
                net_name=str(net_name),
                x_mm=float(vr.x_mm),
                y_mm=float(vr.y_mm),
                drill_mm=float(vr.drill_mm),
                layers=str(vr.layers),
                current_a=float(via_current),
                power_w=float(total_via_power),
                current_density_a_mm2=via_j_a_mm2,
                peak_gap=peak_gap,
            ))
        via_diagnostics.sort(key=lambda item: (-item.current_a, -item.power_w))
    top_vias = via_diagnostics[:15]
    max_via_current_a = float(top_vias[0].current_a) if top_vias else 0.0

    # Per-layer in-plane Joule loss + vertical via loss diagnostics
    layer_loss_w = np.zeros(layer_count, dtype=np.float64)
    via_vertical_loss_w = 0.0
    if edge_i.size:
        inplane_mask = (edge_axis == 0) | (edge_axis == 1)
        if np.any(inplane_mask):
            np.add.at(layer_loss_w, layer_of_node[edge_i[inplane_mask]], p_edge[inplane_mask])
        via_axis_mask = edge_axis == 2
        if np.any(via_axis_mask):
            via_vertical_loss_w = float(np.sum(p_edge[via_axis_mask]))

    layer_diagnostics: List[ElectricalLayerDiagnostics] = []
    for l_idx in range(layer_count):
        l_loss = float(layer_loss_w[l_idx])
        l_share = (100.0 * l_loss / total_loss) if total_loss > 0.0 else 0.0
        j_layer = current_density_sub[l_idx]
        l_max_j = float(np.max(j_layer)) if j_layer.size else 0.0
        j_layer_nz = j_layer[j_layer > 0.0]
        l_p99_j = float(np.percentile(j_layer_nz, 99.0)) if j_layer_nz.size else 0.0
        l_cells = int(
            np.count_nonzero(planar_sub[l_idx])
            if planar_sub is not None
            else np.count_nonzero(copper_sub[l_idx])
        )
        layer_diagnostics.append(ElectricalLayerDiagnostics(
            layer=_layer_label(config.copper_ids[l_idx], config),
            loss_w=l_loss,
            loss_share_pct=l_share,
            p99_current_density_a_mm2=l_p99_j,
            max_current_density_a_mm2=l_max_j,
            copper_cell_count=l_cells,
            is_via_vertical=False,
        ))
    if via_edge_count > 0 or via_vertical_loss_w > 0.0:
        via_j_vals = [float(v.current_density_a_mm2) for v in via_diagnostics if v.current_density_a_mm2 > 0.0]
        via_max_j = max(via_j_vals) if via_j_vals else 0.0
        via_p99_j = float(np.percentile(via_j_vals, 99.0)) if via_j_vals else 0.0
        layer_diagnostics.append(ElectricalLayerDiagnostics(
            layer="Vias (vertical)",
            loss_w=float(via_vertical_loss_w),
            loss_share_pct=(
                100.0 * float(via_vertical_loss_w) / total_loss
                if total_loss > 0.0 else 0.0
            ),
            p99_current_density_a_mm2=via_p99_j,
            max_current_density_a_mm2=via_max_j,
            copper_cell_count=int(via_edge_count),
            is_via_vertical=True,
        ))

    pad_voltage = None
    pad_resistance = None
    pad_iv_power = None
    source_pad_potential = None
    sink_pad_potential = None
    source_terms = [item for item in terminal_diagnostics if item.current_a > 0.0]
    sink_terms = [item for item in terminal_diagnostics if item.current_a < 0.0]
    if len(source_terms) == 1 and len(sink_terms) == 1:
        src = source_terms[0]
        sink = sink_terms[0]
        if src.mean_potential_v is not None and sink.mean_potential_v is not None:
            source_pad_potential = src.mean_potential_v
            sink_pad_potential = sink.mean_potential_v
            pad_voltage = abs(src.mean_potential_v - sink.mean_potential_v)
            current_mag = abs(src.current_a)
            if current_mag > 0.0:
                pad_resistance = pad_voltage / current_mag
                pad_iv_power = pad_voltage * current_mag

    primitives = []
    for item in primitive_diagnostics or []:
        primitives.append(ElectricalPrimitiveDiagnostics(
            net_name=net_name,
            primitive_type=item.primitive_type,
            layer=item.layer,
            count=item.count,
            track_length_mm=item.track_length_mm,
            track_width_min_mm=item.track_width_min_mm,
            track_width_avg_mm=item.track_width_avg_mm,
            track_width_max_mm=item.track_width_max_mm,
            bbox_area_mm2=item.bbox_area_mm2,
            mapped_cell_count=item.mapped_cell_count,
        ))

    summary = ElectricalNetSummary(
        net_key=net_key,
        net_name=net_name,
        terminal_count=len(terminal_diagnostics),
        total_current_a=current_balance,
        total_abs_current_a=merged_abs,
        total_loss_w=total_loss,
        max_node_power_w=float(np.max(q_nodes)) if q_nodes.size else 0.0,
        connected_component_count=int(comp_count),
        source_current_a=source_current,
        sink_current_a=sink_current,
        current_balance_a=current_balance,
        effective_resistance_ohm=effective_resistance,
        equivalent_voltage_drop_v=equivalent_voltage,
        copper_cell_count=int(node_count),
        edge_count=int(edge_i.size),
        via_edge_count=int(via_edge_count),
        pad_voltage_drop_v=pad_voltage,
        pad_resistance_ohm=pad_resistance,
        pad_iv_power_w=pad_iv_power,
        source_pad_potential_v=source_pad_potential,
        sink_pad_potential_v=sink_pad_potential,
        terminal_diagnostics=terminal_diagnostics,
        primitive_diagnostics=primitives,
        top_vias=top_vias,
        max_via_current_a=max_via_current_a,
        current_density_a_mm2=current_density_a_mm2,
        max_current_density_a_mm2=max_current_density_a_mm2,
        p99_current_density_a_mm2=p99_current_density_a_mm2,
        layer_diagnostics=layer_diagnostics,
    )
    if comp_count > 1:
        warnings.append(
            f"Net {net_name} has {comp_count} mapped copper islands; "
            "only islands with current terminals affect Joule heating."
        )
    res_obj = ElectricalResult(
        q_full,
        [summary],
        warnings,
        errors,
        current_density_map=current_density_a_mm2,
        potentials_by_net={net_key: potentials_super},
    )
    if not full_board_outputs:
        res_obj._q_sparse = (global_indices, q_nodes)
        res_obj._j_crop = (r0, r1, c0, c1, current_density_sub)
    return res_obj


def _relative_residual(
    matrix: CSRMatrix,
    solution: np.ndarray,
    rhs: np.ndarray,
    rhs_norm: Optional[float] = None,
) -> float:
    """Compute the relative 2-norm residual ``||A x - b|| / ||b||``."""
    norm_b = float(np.linalg.norm(rhs)) if rhs_norm is None else float(rhs_norm)
    if norm_b <= 0.0:
        return 0.0
    residual = _csr_spmv(matrix, solution) - rhs
    return float(np.linalg.norm(residual) / max(norm_b, 1e-30))


class _ElectricalMgPreconditioner:
    """Mixed-precision float32 Geometric-Aggregation Galerkin MG V-cycle preconditioner."""

    def __init__(
        self,
        shape: Tuple[int, int],
        levels: List[Tuple[CSRMatrix, np.ndarray, np.ndarray, int]],
        coarsest_a: CSRMatrix,
        coarsest_chol_inv: Optional[np.ndarray],
        coarse_cur_a_f64: Optional[CSRMatrix],
        coarse_inv_diag_f64: Optional[np.ndarray],
        coarse_omega_inv_diag_f64: Optional[np.ndarray],
    ) -> None:
        self.shape = shape
        self.dtype = np.dtype(np.float64)
        self._levels = levels
        self._coarsest_a = coarsest_a
        self._coarsest_chol_inv = coarsest_chol_inv
        self._coarse_cur_a_f64 = coarse_cur_a_f64
        self._coarse_inv_diag_f64 = coarse_inv_diag_f64
        self._coarse_omega_inv_diag_f64 = coarse_omega_inv_diag_f64

        sizes = [int(lv[0].shape[0]) for lv in levels] + [int(coarsest_a.shape[0])]
        self._x_bufs = [np.empty(sz, dtype=np.float32) for sz in sizes]
        self._rhs_bufs = [np.empty(sz, dtype=np.float32) for sz in sizes]
        self._res_bufs = [np.empty(sz, dtype=np.float32) for sz in sizes]
        self._scratch_bufs = [np.empty(sz, dtype=np.float32) for sz in sizes]

    def _solve_coarsest(self, b_f32: np.ndarray) -> np.ndarray:
        if self._coarsest_chol_inv is not None:
            b_f64 = np.asarray(b_f32, dtype=np.float64)
            y = self._coarsest_chol_inv @ b_f64
            return np.asarray(self._coarsest_chol_inv.T @ y, dtype=np.float32)
        if not np.any(b_f32):
            return np.zeros_like(b_f32, dtype=np.float32)
        assert self._coarse_cur_a_f64 is not None
        assert self._coarse_inv_diag_f64 is not None
        assert self._coarse_omega_inv_diag_f64 is not None
        b_f64 = np.asarray(b_f32, dtype=np.float64)
        n_coarse = int(self._coarse_cur_a_f64.shape[0])
        coarse_maxiter = min(500, max(64, n_coarse)) if n_coarse <= 25_000 else 64
        coarse_rtol = 1e-5 if n_coarse <= 25_000 else 1e-3
        inv_d = self._coarse_inv_diag_f64
        try:
            sol_c, _ = _run_cg(
                self._coarse_cur_a_f64,
                b_f64,
                lambda vec: inv_d * vec,
                rtol=coarse_rtol,
                maxiter=coarse_maxiter,
            )
            if sol_c.shape == b_f64.shape and np.all(np.isfinite(sol_c)):
                return sol_c.astype(np.float32)
        except Exception:
            pass
        w_inv_d = self._coarse_omega_inv_diag_f64
        x_c = w_inv_d * b_f64
        for _ in range(15):
            x_c += w_inv_d * (b_f64 - _csr_spmv(self._coarse_cur_a_f64, x_c))
        return x_c.astype(np.float32)

    def _v_cycle(self, lv_idx: int) -> None:
        if lv_idx >= len(self._levels):
            self._x_bufs[lv_idx][...] = self._solve_coarsest(self._rhs_bufs[lv_idx])
            return
        mat_f32, w_inv_d_f32, agg32, nc = self._levels[lv_idx]
        b_vec = self._rhs_bufs[lv_idx]
        x_vec = self._x_bufs[lv_idx]
        res_vec = self._res_bufs[lv_idx]
        scr_vec = self._scratch_bufs[lv_idx]

        _csr_jacobi_smooth_f32(
            mat_f32,
            w_inv_d_f32,
            b_vec,
            x_vec,
            scr_vec,
            steps=2,
            zero_init=True,
        )
        _csr_spmv(mat_f32, x_vec, out=res_vec)
        np.subtract(b_vec, res_vec, out=res_vec)
        bc = np.bincount(agg32, weights=res_vec, minlength=nc)
        np.copyto(self._rhs_bufs[lv_idx + 1], bc, casting="unsafe")
        self._v_cycle(lv_idx + 1)
        np.take(self._x_bufs[lv_idx + 1], agg32, out=scr_vec)
        x_vec += scr_vec
        _csr_jacobi_smooth_f32(
            mat_f32,
            w_inv_d_f32,
            b_vec,
            x_vec,
            scr_vec,
            steps=2,
            zero_init=False,
        )

    def solve_into_and_dot(self, rhs_f64: np.ndarray, out_f64: np.ndarray) -> float:
        """Apply one float32 V-cycle into ``out_f64`` and return ``dot(rhs_f64, out_f64)``."""
        rhs_arr = np.ascontiguousarray(rhs_f64, dtype=np.float64).reshape(-1)
        if not (
            HAS_NATIVE_PCG
            and f64_to_f32_native is not None
            and f64_to_f32_native(rhs_arr, self._rhs_bufs[0])
        ):
            np.copyto(self._rhs_bufs[0], rhs_arr, casting="unsafe")
        self._v_cycle(0)
        x0_f32 = self._x_bufs[0]
        if HAS_NATIVE_PCG and f32_to_f64_dot_native is not None:
            dot_val = f32_to_f64_dot_native(x0_f32, rhs_arr, out_f64)
            if dot_val is not None:
                return float(dot_val)
        np.copyto(out_f64, x0_f32)
        return _dot_f64(rhs_arr, out_f64)

    def matvec(self, vec: np.ndarray) -> np.ndarray:
        """Apply one V-cycle to ``vec`` and return a fresh float64 array."""
        rhs_arr = np.ascontiguousarray(vec, dtype=np.float64).reshape(-1)
        out = np.empty(int(self.shape[0]), dtype=np.float64)
        if not (
            HAS_NATIVE_PCG
            and f64_to_f32_native is not None
            and f64_to_f32_native(rhs_arr, self._rhs_bufs[0])
        ):
            np.copyto(self._rhs_bufs[0], rhs_arr, casting="unsafe")
        self._v_cycle(0)
        np.copyto(out, self._x_bufs[0])
        return out


def _build_mg_preconditioner(
    a_csr: CSRMatrix,
    node_l: np.ndarray,
    node_r: np.ndarray,
    node_c: np.ndarray,
) -> _ElectricalMgPreconditioner:
    """Build a symmetric float32 Geometric-Aggregation Galerkin Multigrid V-cycle preconditioner."""
    levels: List[Tuple[CSRMatrix, np.ndarray, np.ndarray, int]] = []
    cur_A = CSRMatrix(
        shape=a_csr.shape,
        indptr=np.ascontiguousarray(a_csr.indptr, dtype=np.int32),
        indices=np.ascontiguousarray(a_csr.indices, dtype=np.int32),
        data=np.ascontiguousarray(a_csr.data, dtype=np.float32),
    )
    cur_l = np.asarray(node_l, dtype=np.int64).reshape(-1)
    cur_r = np.asarray(node_r, dtype=np.int64).reshape(-1)
    cur_c = np.asarray(node_c, dtype=np.int64).reshape(-1)
    omega = np.float32(0.67)

    for lv in range(_ELECTRICAL_MG_MAX_LEVELS):
        n = int(cur_A.shape[0])
        if n <= _ELECTRICAL_MG_COARSEST_MAX_NODES:
            break
        cr = cur_r >> 1
        cc = cur_c >> 1
        cl = (cur_l >> 1) if (lv >= 1 and int(cur_l.max()) > 0) else cur_l

        max_r = np.int64(int(cr.max()) + 1)
        max_c = np.int64(int(cc.max()) + 1)
        keys = (cl * max_r + cr) * max_c + cc
        uniq_keys, agg = np.unique(keys, return_inverse=True)
        agg32 = agg.astype(np.int32)
        nc = int(uniq_keys.size)
        if nc >= 0.88 * n:
            break

        diag = _csr_diagonal(cur_A)
        omega_inv_diag = np.divide(
            omega,
            diag,
            out=np.zeros_like(diag),
            where=np.abs(diag) > np.float32(1e-30),
        )
        del diag
        next_A = _csr_galerkin_coarsen_f32(cur_A, agg32, nc)

        levels.append((cur_A, omega_inv_diag, agg32, nc))
        cur_A = next_A
        cur_c = uniq_keys % max_c
        tmp = uniq_keys // max_c
        cur_r = tmp % max_r
        cur_l = tmp // max_r
        del keys, agg, uniq_keys, tmp

    n_coarse = int(cur_A.shape[0])
    coarsest_chol_inv: Optional[np.ndarray] = None
    if n_coarse <= _ELECTRICAL_MG_DENSE_MAX_NODES and n_coarse > 0:
        try:
            a_dense = np.asarray(cur_A.to_dense(), dtype=np.float64)
            chol_l = np.linalg.cholesky(a_dense)
            coarsest_chol_inv = np.linalg.solve(chol_l, np.eye(n_coarse, dtype=np.float64))
            del a_dense, chol_l
        except (np.linalg.LinAlgError, MemoryError, ValueError):
            coarsest_chol_inv = None

    coarse_cur_a_f64: Optional[CSRMatrix] = None
    coarse_inv_diag_f64: Optional[np.ndarray] = None
    coarse_omega_inv_diag_f64: Optional[np.ndarray] = None
    if coarsest_chol_inv is None:
        coarse_cur_a_f64 = CSRMatrix(
            shape=cur_A.shape,
            indptr=cur_A.indptr,
            indices=cur_A.indices,
            data=np.ascontiguousarray(cur_A.data, dtype=np.float64),
        )
        coarse_diag = _csr_diagonal(coarse_cur_a_f64)
        coarse_inv_diag_f64 = np.divide(
            1.0,
            coarse_diag,
            out=np.zeros_like(coarse_diag),
            where=np.abs(coarse_diag) > 1e-30,
        )
        coarse_omega_inv_diag_f64 = 0.67 * coarse_inv_diag_f64

    return _ElectricalMgPreconditioner(
        shape=a_csr.shape,
        levels=levels,
        coarsest_a=cur_A,
        coarsest_chol_inv=coarsest_chol_inv,
        coarse_cur_a_f64=coarse_cur_a_f64,
        coarse_inv_diag_f64=coarse_inv_diag_f64,
        coarse_omega_inv_diag_f64=coarse_omega_inv_diag_f64,
    )


def _run_cg(
    matrix: CSRMatrix,
    rhs: np.ndarray,
    preconditioner: Any,
    *,
    rtol: float,
    maxiter: int,
    x0: Optional[np.ndarray] = None,
    callback: Optional[Callable[[np.ndarray], None]] = None,
) -> Tuple[np.ndarray, int]:
    """Run float64 Preconditioned Conjugate Gradients using v4/v6 native kernels or NumPy."""
    n = int(matrix.shape[0])
    b = np.ascontiguousarray(rhs, dtype=np.float64).reshape(-1)
    if n == 0:
        return np.empty(0, dtype=np.float64), 0

    b_norm2 = _dot_f64(b, b)
    if b_norm2 == 0.0:
        return np.zeros(n, dtype=np.float64), 0
    tol2 = (float(rtol) ** 2) * b_norm2

    if x0 is not None:
        x = np.ascontiguousarray(x0, dtype=np.float64).copy().reshape(-1)
        ap = np.empty(n, dtype=np.float64)
        _csr_spmv(matrix, x, out=ap)
        r = np.ascontiguousarray(b - ap, dtype=np.float64)
    else:
        x = np.zeros(n, dtype=np.float64)
        r = b.copy()
        ap = np.empty(n, dtype=np.float64)

    r_norm2 = _dot_f64(r, r)
    if r_norm2 <= tol2:
        return x, 0

    solve_into_and_dot = getattr(preconditioner, "solve_into_and_dot", None)
    matvec_fn = getattr(preconditioner, "matvec", None)
    z = np.empty(n, dtype=np.float64)

    def _apply_precond() -> float:
        if solve_into_and_dot is not None:
            return float(solve_into_and_dot(r, z))
        if matvec_fn is not None:
            np.copyto(z, np.asarray(matvec_fn(r), dtype=np.float64).reshape(-1))
            return _dot_f64(r, z)
        if callable(preconditioner):
            np.copyto(z, np.asarray(preconditioner(r), dtype=np.float64).reshape(-1))
            return _dot_f64(r, z)
        np.copyto(z, r)
        return _dot_f64(r, z)

    rz = _apply_precond()
    if not np.isfinite(rz) or rz <= 0.0:
        return x, 1

    p = z.copy()
    use_native_xr = bool(HAS_NATIVE_PCG and pcg_update_xr_norm2_native is not None)
    use_native_p = bool(HAS_NATIVE_PCG and pcg_update_p_native is not None)

    for it in range(1, int(maxiter) + 1):
        _csr_spmv(matrix, p, out=ap)
        p_ap = _dot_f64(p, ap)
        if not np.isfinite(p_ap) or p_ap <= 0.0:
            return x, it
        alpha = rz / p_ap

        r_norm2_next = (
            pcg_update_xr_norm2_native(x, r, p, ap, alpha)
            if use_native_xr
            else None
        )
        if r_norm2_next is None:
            x += alpha * p
            r -= alpha * ap
            r_norm2_next = float(np.dot(r, r))
        if callback is not None:
            callback(x)
        if not np.isfinite(r_norm2_next):
            return x, it
        if r_norm2_next <= tol2:
            return x, 0

        rz_new = _apply_precond()
        if not np.isfinite(rz_new) or rz_new <= 0.0:
            return x, it
        beta = rz_new / rz
        if not (use_native_p and pcg_update_p_native(p, z, beta)):
            p *= beta
            p += z
        rz = rz_new

    return x, int(maxiter)


def _solve_electrical_iterative(
    sub_lap_csr: CSRMatrix,
    rhs: np.ndarray,
    *,
    rhs_norm: float,
    node_coords: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    x0: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], float]:
    """Run MG-PCG, continuation MG-PCG, and warm-started Jacobi-CG passes."""
    n_nodes = int(sub_lap_csr.shape[0])
    best_x: Optional[np.ndarray] = None
    best_rel: float = float("inf")

    def _record_candidate(candidate: np.ndarray) -> None:
        nonlocal best_x, best_rel
        if candidate.shape == (n_nodes,) and np.all(np.isfinite(candidate)):
            cand_rel = _relative_residual(sub_lap_csr, candidate, rhs, rhs_norm)
            if np.isfinite(cand_rel) and cand_rel < best_rel:
                best_x = candidate
                best_rel = cand_rel

    if node_coords is not None:
        m_mg: Optional[_ElectricalMgPreconditioner] = None
        try:
            node_l, node_r, node_c = node_coords
            cur_l = np.asarray(node_l, dtype=np.int64).reshape(-1)
            cur_r = np.asarray(node_r, dtype=np.int64).reshape(-1)
            cur_c = np.asarray(node_c, dtype=np.int64).reshape(-1)
            if (
                cur_l.shape == (n_nodes,)
                and cur_r.shape == (n_nodes,)
                and cur_c.shape == (n_nodes,)
            ):
                m_mg = _build_mg_preconditioner(sub_lap_csr, cur_l, cur_r, cur_c)
                solution, _ = _run_cg(
                    sub_lap_csr,
                    rhs,
                    m_mg,
                    rtol=1e-7,
                    maxiter=_ELECTRICAL_MG_MAXITER,
                    x0=x0,
                )
                _record_candidate(solution)
                if best_rel <= _ELECTRICAL_ITERATIVE_RTOL:
                    return best_x, best_rel

                if best_x is not None:
                    cont_solution, _ = _run_cg(
                        sub_lap_csr,
                        rhs,
                        m_mg,
                        rtol=1e-7,
                        maxiter=_ELECTRICAL_MG_MAXITER,
                        x0=best_x,
                    )
                    _record_candidate(cont_solution)
                    if best_rel <= _ELECTRICAL_ITERATIVE_RTOL:
                        return best_x, best_rel
        except Exception:
            pass
        finally:
            m_mg = None

    try:
        diag = _csr_diagonal(sub_lap_csr).astype(np.float64, copy=False)
        inv_diag = np.divide(
            1.0,
            diag,
            out=np.zeros_like(diag),
            where=np.abs(diag) > 1e-30,
        )
        jacobi_x0 = best_x if best_x is not None else x0
        solution, _ = _run_cg(
            sub_lap_csr,
            rhs,
            lambda vec: inv_diag * vec,
            rtol=1e-7,
            maxiter=_ELECTRICAL_ITERATIVE_MAXITER,
            x0=jacobi_x0,
        )
        _record_candidate(solution)
    except Exception:
        pass

    return best_x, best_rel


def _solve_electrical_system(
    sub_lap: CSRMatrix,
    sub_rhs: np.ndarray,
    *,
    iterative_threshold: Optional[int] = None,
    node_coords: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    x0: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve one grounded connected-component Laplacian system ``A x = b``.

    The grounded copper-network Laplacian is symmetric positive definite.
    Solver selection order:
    1. For systems ``N >= iterative_threshold`` with ``node_coords``,
       float32 Geometric-Aggregation Galerkin Multigrid-preconditioned
       float64 Conjugate Gradients (``MG-PCG``) plus one warm-started
       continuation pass, verified by relative residual (``<= 1e-6``).
    2. Warm-started Jacobi-preconditioned Conjugate Gradients verified
       against the relative residual tolerance as fallback.
    3. Direct dense NumPy LAPACK solve (``_solve_dense_csr``) ONLY when
       ``N <= _ELECTRICAL_DIRECT_MAX_NODES`` (1,500 nodes, with fallback to
       iterative); nets above ``_ELECTRICAL_DIRECT_MAX_NODES`` never allocate
       a dense matrix.
    """
    rhs = np.asarray(sub_rhs, dtype=np.float64).reshape(-1)
    n_nodes = int(sub_lap.shape[0])
    if n_nodes == 0:
        return np.empty(0, dtype=np.float64)

    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm == 0.0:
        return np.zeros(n_nodes, dtype=np.float64)

    sub_lap_csr = (
        sub_lap if isinstance(sub_lap, CSRMatrix) else sub_lap.tocsr()
    )

    valid_x0: Optional[np.ndarray] = None
    if x0 is not None:
        x0_arr = np.asarray(x0, dtype=np.float64).reshape(-1)
        if x0_arr.shape == (n_nodes,) and np.all(np.isfinite(x0_arr)):
            valid_x0 = x0_arr

    threshold = (
        _ELECTRICAL_ITERATIVE_NODE_THRESHOLD
        if iterative_threshold is None
        else int(iterative_threshold)
    )
    best_x: Optional[np.ndarray] = None
    best_rel: float = float("inf")

    if n_nodes >= threshold:
        best_x, best_rel = _solve_electrical_iterative(
            sub_lap_csr,
            rhs,
            rhs_norm=rhs_norm,
            node_coords=node_coords,
            x0=valid_x0,
        )
        if best_x is not None and best_rel <= _ELECTRICAL_ITERATIVE_RTOL:
            return best_x

    if n_nodes > _ELECTRICAL_DIRECT_MAX_NODES:
        if best_x is None:
            best_x, best_rel = _solve_electrical_iterative(
                sub_lap_csr,
                rhs,
                rhs_norm=rhs_norm,
                node_coords=node_coords,
                x0=valid_x0,
            )
            if best_x is not None and best_rel <= _ELECTRICAL_ITERATIVE_RTOL:
                return best_x
        if best_x is not None and best_rel <= _ELECTRICAL_ITERATIVE_RELAXED_RTOL:
            warnings.warn(
                f"Electrical iterative solver reached relaxed relative residual "
                f"{best_rel:.2e} for {n_nodes}-node system (dense direct solve skipped "
                f"above {_ELECTRICAL_DIRECT_MAX_NODES:,} nodes to prevent OOM).",
                RuntimeWarning,
                stacklevel=2,
            )
            return best_x
        raise RuntimeError(
            f"Electrical iterative solver did not converge for {n_nodes}-node system "
            f"(best relative residual={best_rel:.3e}); dense direct solve is "
            f"disabled above {_ELECTRICAL_DIRECT_MAX_NODES:,} nodes to avoid out-of-memory failure."
        )

    try:
        return _solve_dense_csr(sub_lap_csr, rhs)
    except (MemoryError, RuntimeError, np.linalg.LinAlgError) as exc:
        if n_nodes < threshold:
            best_x, best_rel = _solve_electrical_iterative(
                sub_lap_csr,
                rhs,
                rhs_norm=rhs_norm,
                node_coords=node_coords,
                x0=valid_x0,
            )
            if best_x is not None and best_rel <= _ELECTRICAL_ITERATIVE_RTOL:
                return best_x
        if best_x is not None and best_rel <= _ELECTRICAL_ITERATIVE_RELAXED_RTOL:
            warnings.warn(
                f"Direct dense electrical solve failed ({exc}); accepting iterative "
                f"solution with relative residual {best_rel:.2e} for {n_nodes}-node system.",
                RuntimeWarning,
                stacklevel=2,
            )
            return best_x
        raise RuntimeError(
            f"Electrical solve failed for {n_nodes}-node system: direct solver error "
            f"({exc}) and iterative fallback best relative residual={best_rel:.3e}."
        ) from exc


def _build_relevant_net_masks(
    board: Any,
    config: ElectricalConfig,
    relevant_nets: set,
    progress_callback: Optional[Callable[[int, int, str], Optional[bool]]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, List[ElectricalPrimitiveDiagnostics]],
    int,
]:
    """Rasterize copper geometry for only the active current nets."""
    net_masks, via_masks, _, primitive_summaries, collision_count = _build_relevant_net_data(
        board,
        config,
        relevant_nets,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        compute_via_conductance=False,
    )
    return net_masks, via_masks, primitive_summaries, collision_count


def _build_relevant_net_data(
    board: Any,
    config: ElectricalConfig,
    relevant_nets: set,
    progress_callback: Optional[Callable[[int, int, str], Optional[bool]]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    compute_via_conductance: bool = True,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, Optional[np.ndarray]],
    Dict[str, List[ElectricalPrimitiveDiagnostics]],
    int,
]:
    """Rasterize copper geometry and physical via conductances for active nets."""
    (
        net_masks,
        via_masks,
        via_g_maps,
        _width_scales,
        _via_records,
        primitive_summaries,
        collision_count,
        _planar_masks,
        _via_owner_maps,
    ) = _build_relevant_net_bundle(
        board,
        config,
        relevant_nets,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        compute_via_conductance=compute_via_conductance,
    )
    return net_masks, via_masks, via_g_maps, primitive_summaries, collision_count


def _build_relevant_net_bundle(
    board: Any,
    config: ElectricalConfig,
    relevant_nets: set,
    progress_callback: Optional[Callable[[int, int, str], Optional[bool]]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    compute_via_conductance: bool = True,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, Optional[np.ndarray]],
    Dict[str, np.ndarray],
    Dict[str, List[_ViaRecord]],
    Dict[str, List[ElectricalPrimitiveDiagnostics]],
    int,
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
]:
    """Rasterize copper geometry, planar/via masks, width scales, via records, and conductances for active nets."""
    tracker = _ProgressEmitter(progress_callback, cancel_check)
    tracker.check_cancel(force=True)

    layer_count = len(config.copper_ids)
    shape = (layer_count, config.rows, config.cols)
    net_masks = {key: np.zeros(shape, dtype=bool) for key in relevant_nets}
    planar_masks = {key: np.zeros(shape, dtype=bool) for key in relevant_nets}
    via_owner_maps = {key: np.zeros(shape, dtype=np.int32) for key in relevant_nets}
    next_via_id: Dict[str, int] = {key: 1 for key in relevant_nets}
    via_masks = {key: np.zeros((config.rows, config.cols), dtype=bool) for key in relevant_nets}
    via_g_maps: Dict[str, Optional[np.ndarray]] = {key: None for key in relevant_nets}
    width_scales: Dict[str, np.ndarray] = {
        key: np.zeros(shape, dtype=np.float32) for key in relevant_nets
    }
    via_records: Dict[str, List[_ViaRecord]] = {key: [] for key in relevant_nets}
    primitive_stats: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {
        key: {} for key in relevant_nets
    }
    lid_to_idx = {lid: idx for idx, lid in enumerate(config.copper_ids)}
    gap_m = _resolve_gap_m(board, config) if (compute_via_conductance and layer_count > 1) else []
    rho_cu_eff = _effective_rho_cu(config)
    via_plating_um = max(0.0, float(config.via_plating_um))
    via_fill = normalize_via_fill(config.via_fill)

    def accumulate_via_conductance(
        key: str,
        layer_indices: List[int],
        cx_mm: float,
        cy_mm: float,
        spread_radius_mm: float,
        a_cu_eff: float,
        mark_masks: bool = False,
        drill_mm: float = 0.0,
        layers_label: str = "",
        record_via: bool = False,
    ) -> int:
        if layer_count <= 1 or len(layer_indices) < 2:
            return 0
        rs_v, re_v, cs_v, ce_v, mask_v, n_pix = select_via_grid_cells(
            config.rows,
            config.cols,
            config.x_min,
            config.y_min,
            config.res,
            cx_mm,
            cy_mm,
            spread_radius_mm,
        )
        if n_pix <= 0:
            return 0
        added_cells = 0
        if mark_masks:
            via_slice = via_masks[key][rs_v:re_v, cs_v:ce_v]
            before_via = int(np.count_nonzero(via_slice))
            via_slice |= mask_v
            added_cells += int(np.count_nonzero(via_slice)) - before_via
        for l_idx in layer_indices:
            layer_slice = net_masks[key][l_idx, rs_v:re_v, cs_v:ce_v]
            before = int(np.count_nonzero(layer_slice))
            layer_slice |= mask_v
            width_scales[key][l_idx, rs_v:re_v, cs_v:ce_v][mask_v] = np.float32(1.0)
            if mark_masks:
                added_cells += int(np.count_nonzero(layer_slice)) - before

        if record_via or mark_masks:
            via_id = next_via_id[key]
            next_via_id[key] = via_id + 1
            for l_idx in layer_indices:
                owner_slice = via_owner_maps[key][l_idx, rs_v:re_v, cs_v:ce_v]
                assign_mask = mask_v & (owner_slice == 0)
                if np.any(assign_mask):
                    owner_slice[assign_mask] = via_id

        if compute_via_conductance and a_cu_eff > 0.0:
            min_l = min(layer_indices)
            max_l = max(layer_indices)
            if min_l < max_l:
                g_map = via_g_maps[key]
                if g_map is None:
                    g_map = np.zeros(
                        (layer_count - 1, config.rows, config.cols),
                        dtype=np.float64,
                    )
                    via_g_maps[key] = g_map
                g_per_gap: List[float] = []
                for g in range(min_l, max_l):
                    h_eff = gap_m[g] + 0.5 * (float(config.t_cu[g]) + float(config.t_cu[g + 1]))
                    g_cell = a_cu_eff / (rho_cu_eff * h_eff * n_pix)
                    g_map[g, rs_v:re_v, cs_v:ce_v][mask_v] += g_cell
                    g_per_gap.append(float(g_cell))
                if record_via:
                    via_records[key].append(_ViaRecord(
                        x_mm=float(cx_mm),
                        y_mm=float(cy_mm),
                        drill_mm=float(drill_mm),
                        layers=str(layers_label),
                        rs=int(rs_v),
                        re=int(re_v),
                        cs=int(cs_v),
                        ce=int(ce_v),
                        mask_v=mask_v.copy(),
                        min_l=int(min_l),
                        max_l=int(max_l),
                        g_per_gap=tuple(g_per_gap),
                        a_cu_eff=float(a_cu_eff),
                    ))
        return added_cells

    def record_primitive(
        key: str,
        primitive_type: str,
        layer: str,
        bbox: Optional[Any],
        mapped_cells: int = 0,
        track_length_mm: float = 0.0,
        track_width_mm: Optional[float] = None,
    ):
        stats = primitive_stats.setdefault(key, {}).setdefault(
            (primitive_type, layer),
            {
                "count": 0,
                "track_length_mm": 0.0,
                "widths": [],
                "bbox_area_mm2": 0.0,
                "mapped_cell_count": 0,
            },
        )
        stats["count"] += 1
        stats["track_length_mm"] += float(track_length_mm or 0.0)
        if track_width_mm is not None:
            stats["widths"].append(float(track_width_mm))
        stats["bbox_area_mm2"] += _bbox_area_mm2(bbox) if bbox is not None else 0.0
        stats["mapped_cell_count"] += int(mapped_cells)

    def fill_for_obj(
        obj: Any,
        layer_ids: List[int],
        bbox=None,
        as_via=False,
        use_track_shape=False,
        mark_planar: Optional[bool] = None,
    ):
        key, _, _ = net_key_from_obj(obj)
        if key not in net_masks:
            return 0
        bbox_obj = bbox if bbox is not None else obj.GetBoundingBox()
        rs, re, cs, ce = _bbox_indices(bbox_obj, config)
        if rs >= re or cs >= ce:
            return 0
        mapped_cells = 0
        set_planar = (not as_via) if mark_planar is None else bool(mark_planar)
        p_mask = planar_masks[key] if set_planar else None
        if as_via:
            via_slice = via_masks[key][rs:re, cs:ce]
            before_via = int(np.count_nonzero(via_slice))
            _fill_bbox_2d(via_masks[key], bbox_obj, config)
            mapped_cells += int(np.count_nonzero(via_slice)) - before_via
            for lid in layer_ids:
                layer_idx = lid_to_idx.get(lid)
                if layer_idx is not None:
                    layer_slice = net_masks[key][layer_idx, rs:re, cs:ce]
                    before = int(np.count_nonzero(layer_slice))
                    _fill_bbox_3d(
                        net_masks[key],
                        layer_idx,
                        bbox_obj,
                        config,
                        width_scale=width_scales[key],
                        planar_mask=p_mask,
                    )
                    mapped_cells += int(np.count_nonzero(layer_slice)) - before
            return mapped_cells
        for lid in layer_ids:
            layer_idx = lid_to_idx.get(lid)
            if layer_idx is None:
                continue
            layer_slice = net_masks[key][layer_idx, rs:re, cs:ce]
            before = int(np.count_nonzero(layer_slice))
            if use_track_shape:
                _fill_track(
                    net_masks[key],
                    layer_idx,
                    obj,
                    config,
                    width_scale=width_scales[key],
                    planar_mask=p_mask,
                )
            else:
                _fill_bbox_3d(
                    net_masks[key],
                    layer_idx,
                    bbox_obj,
                    config,
                    width_scale=width_scales[key],
                    planar_mask=p_mask,
                )
            mapped_cells += int(np.count_nonzero(layer_slice)) - before
        return mapped_cells

    try:
        footprints = list(board.Footprints() if hasattr(board, "Footprints") else board.GetFootprints())
    except Exception:
        footprints = []
    try:
        tracks = list(board.Tracks() if hasattr(board, "Tracks") else board.GetTracks())
    except Exception:
        tracks = []
    try:
        zones = list(board.Zones() if hasattr(board, "Zones") else board.GetZones())
    except Exception:
        zones = []

    total_fps = len(footprints)
    total_tracks = len(tracks)
    total_zones = len(zones)
    total_items = max(1, total_fps + total_tracks + total_zones)
    completed = 0

    for fp_idx, fp in enumerate(footprints):
        tracker.emit(
            completed + fp_idx,
            total_items,
            f"Mapping electrical pads ({fp_idx + 1} / {total_fps})...",
            force=(fp_idx == 0),
        )
        for pad in fp.Pads():
            key, _, _ = net_key_from_obj(pad)
            if key not in net_masks:
                continue
            bbox = pad.GetBoundingBox()
            pad_layer_indices = get_pad_copper_layer_indices(pad, config.copper_ids, lid_to_idx)
            has_pad_shape = hasattr(pad, "GetSize") and hasattr(pad, "GetShape")
            if _is_pth_pad(pad):
                target_indices = (
                    pad_layer_indices
                    if pad_layer_indices
                    else list(range(len(config.copper_ids)))
                )
                if has_pad_shape:
                    mapped_cells = 0
                    first_lid = (
                        config.copper_ids[target_indices[0]]
                        if target_indices and 0 <= target_indices[0] < len(config.copper_ids)
                        else None
                    )
                    rs, re, cs, ce, via_pad_mask = get_pad_grid_mask(
                        pad,
                        config.rows,
                        config.cols,
                        config.x_min,
                        config.y_min,
                        config.res,
                        layer_id=first_lid,
                    )
                    if rs < re and cs < ce and np.any(via_pad_mask):
                        via_slice = via_masks[key][rs:re, cs:ce]
                        before_via = int(np.count_nonzero(via_slice))
                        via_slice |= via_pad_mask
                        mapped_cells += int(np.count_nonzero(via_slice)) - before_via
                    for layer_idx in target_indices:
                        lid = config.copper_ids[layer_idx]
                        rs_l, re_l, cs_l, ce_l, pad_mask = get_pad_grid_mask(
                            pad,
                            config.rows,
                            config.cols,
                            config.x_min,
                            config.y_min,
                            config.res,
                            layer_id=lid,
                        )
                        if rs_l < re_l and cs_l < ce_l and np.any(pad_mask):
                            layer_slice = net_masks[key][layer_idx, rs_l:re_l, cs_l:ce_l]
                            before = int(np.count_nonzero(layer_slice))
                            layer_slice |= pad_mask
                            planar_masks[key][layer_idx, rs_l:re_l, cs_l:ce_l] |= pad_mask
                            width_scales[key][layer_idx, rs_l:re_l, cs_l:ce_l][pad_mask] = np.float32(1.0)
                            mapped_cells += int(np.count_nonzero(layer_slice)) - before
                else:
                    target_lids = [config.copper_ids[idx] for idx in target_indices]
                    mapped_cells = fill_for_obj(
                        pad, target_lids, bbox=bbox, as_via=True, mark_planar=True
                    )
                if compute_via_conductance and layer_count > 1 and len(target_indices) >= 2:
                    if has_pad_shape:
                        try:
                            size = pad.GetSize()
                            outer_d_mm = min(float(size.x), float(size.y)) * 1e-6
                            cx_mm, cy_mm = _pad_shape_center_mm(pad)
                        except Exception:
                            outer_d_mm = min(
                                float(bbox.GetWidth()), float(bbox.GetHeight())
                            ) * 1e-6
                            cx_mm = (float(bbox.GetX()) + 0.5 * float(bbox.GetWidth())) * 1e-6
                            cy_mm = (float(bbox.GetY()) + 0.5 * float(bbox.GetHeight())) * 1e-6
                    else:
                        outer_d_mm = min(
                            float(bbox.GetWidth()), float(bbox.GetHeight())
                        ) * 1e-6
                        cx_mm = (float(bbox.GetX()) + 0.5 * float(bbox.GetWidth())) * 1e-6
                        cy_mm = (float(bbox.GetY()) + 0.5 * float(bbox.GetHeight())) * 1e-6
                    dx_mm, dy_mm = _extract_pth_drill_mm(pad, outer_d_mm)
                    a_cu_eff = compute_via_copper_area_m2(
                        dx_mm * 1e-3,
                        dy_mm * 1e-3,
                        plating_um=via_plating_um,
                        via_fill=via_fill,
                    )
                    spread_radius_mm = max(
                        0.5 * max(outer_d_mm, 0.0),
                        0.5 * max(dx_mm, dy_mm) + via_plating_um * 1e-3,
                    )
                    accumulate_via_conductance(
                        key,
                        target_indices,
                        cx_mm,
                        cy_mm,
                        spread_radius_mm,
                        a_cu_eff,
                        mark_masks=False,
                    )
                record_primitive(
                    key, "Pad", "All copper", bbox,
                    mapped_cells=max(0, mapped_cells)
                )
                record_primitive(
                    key, "Via/PTH", "All copper", bbox,
                    mapped_cells=max(0, mapped_cells)
                )
            else:
                for layer_idx in pad_layer_indices:
                    layer_id = config.copper_ids[layer_idx]
                    if has_pad_shape:
                        rs, re, cs, ce, pad_mask = get_pad_grid_mask(
                            pad,
                            config.rows,
                            config.cols,
                            config.x_min,
                            config.y_min,
                            config.res,
                            layer_id=layer_id,
                        )
                        if rs < re and cs < ce and np.any(pad_mask):
                            layer_slice = net_masks[key][layer_idx, rs:re, cs:ce]
                            before = int(np.count_nonzero(layer_slice))
                            layer_slice |= pad_mask
                            planar_masks[key][layer_idx, rs:re, cs:ce] |= pad_mask
                            width_scales[key][layer_idx, rs:re, cs:ce][pad_mask] = np.float32(1.0)
                            mapped_cells = int(np.count_nonzero(layer_slice)) - before
                        else:
                            mapped_cells = 0
                    else:
                        mapped_cells = fill_for_obj(pad, [layer_id], bbox=bbox)
                    record_primitive(
                        key, "Pad", _layer_label(layer_id, config), bbox,
                        mapped_cells=max(0, mapped_cells)
                    )
    completed += total_fps

    for tr_idx, track in enumerate(tracks):
        tracker.emit(
            completed + tr_idx,
            total_items,
            f"Mapping electrical tracks ({tr_idx + 1} / {total_tracks})...",
            force=(tr_idx == 0),
        )
        key, _, _ = net_key_from_obj(track)
        if key not in net_masks:
            continue
        bbox = track.GetBoundingBox()
        is_via = "VIA" in str(type(track)).upper()
        if is_via:
            layer_ids = _via_layer_ids(track, config.copper_ids)
            layer_indices = sorted(
                lid_to_idx[lid] for lid in layer_ids if lid in lid_to_idx
            )
            has_pos = hasattr(track, "GetPosition")
            if has_pos:
                via_layer_id = (
                    config.copper_ids[layer_indices[0]]
                    if layer_indices and config.copper_ids
                    else None
                )
                try:
                    if via_layer_id is not None:
                        try:
                            width_iu = track.GetWidth(int(via_layer_id))
                        except TypeError:
                            width_iu = track.GetWidth()
                    else:
                        width_iu = track.GetWidth()
                    outer_d_mm = float(width_iu) * 1e-6
                    pos = track.GetPosition()
                    cx_mm = float(pos.x) * 1e-6
                    cy_mm = float(pos.y) * 1e-6
                except Exception:
                    has_pos = False
            if not has_pos:
                outer_d_mm = max(
                    float(bbox.GetWidth()), float(bbox.GetHeight())
                ) * 1e-6
                cx_mm = (float(bbox.GetX()) + 0.5 * float(bbox.GetWidth())) * 1e-6
                cy_mm = (float(bbox.GetY()) + 0.5 * float(bbox.GetHeight())) * 1e-6
                mapped_cells = fill_for_obj(track, layer_ids, bbox=bbox, as_via=True)
            drill_mm = _extract_via_drill_mm(track, outer_d_mm)
            a_cu_eff = compute_via_copper_area_m2(
                drill_mm * 1e-3,
                plating_um=via_plating_um,
                via_fill=via_fill,
            )
            spread_radius_mm = max(
                0.5 * max(outer_d_mm, 0.0),
                0.5 * drill_mm + via_plating_um * 1e-3,
            )
            layers_lbl = _layers_label(layer_ids, config)
            if has_pos:
                mapped_cells = accumulate_via_conductance(
                    key,
                    layer_indices,
                    cx_mm,
                    cy_mm,
                    spread_radius_mm,
                    a_cu_eff,
                    mark_masks=True,
                    drill_mm=drill_mm,
                    layers_label=layers_lbl,
                    record_via=True,
                )
            elif compute_via_conductance:
                accumulate_via_conductance(
                    key,
                    layer_indices,
                    cx_mm,
                    cy_mm,
                    spread_radius_mm,
                    a_cu_eff,
                    mark_masks=False,
                    drill_mm=drill_mm,
                    layers_label=layers_lbl,
                    record_via=True,
                )
            record_primitive(
                key, "Via/PTH", layers_lbl, bbox,
                mapped_cells=max(0, mapped_cells)
            )
        else:
            layer_id = track.GetLayer()
            mapped_cells = fill_for_obj(track, [layer_id], bbox=bbox, use_track_shape=True)
            record_primitive(
                key,
                "Track",
                _layer_label(layer_id, config),
                bbox,
                mapped_cells=max(0, mapped_cells),
                track_length_mm=_track_length_mm(track),
                track_width_mm=_track_width_mm(track),
            )
    completed += total_tracks

    for z_idx, zone in enumerate(zones):
        tracker.emit(
            completed + z_idx,
            total_items,
            f"Rasterizing electrical zone {z_idx + 1} / {total_zones}...",
            force=(z_idx == 0),
        )
        if _is_rule_or_keepout_zone(zone):
            continue
        key, _, _ = net_key_from_obj(zone)
        if key not in net_masks:
            continue
        if hasattr(zone, "IsFilled") and not zone.IsFilled():
            continue
        bbox = zone.GetBoundingBox()
        rs, re, cs, ce = _bbox_indices(bbox, config)
        has_bbox_overlap = rs < re and cs < ce
        zone_progress_cb = None
        if progress_callback is not None:
            def _zone_sub_progress(
                _sub_done,
                _sub_total,
                sub_msg,
                _z_i=z_idx,
                _z_base=completed + z_idx,
            ):
                tracker.emit(
                    _z_base,
                    total_items,
                    f"Rasterizing electrical zone {_z_i + 1} / {total_zones}: {sub_msg}",
                    force=True,
                )
            zone_progress_cb = _zone_sub_progress
        for lid in _zone_layer_ids(zone, config.copper_ids):
            layer_idx = lid_to_idx.get(lid)
            if layer_idx is not None:
                if has_bbox_overlap:
                    layer_slice = net_masks[key][layer_idx, rs:re, cs:ce]
                    before = int(np.count_nonzero(layer_slice))
                    _fill_zone(
                        net_masks[key],
                        layer_idx,
                        lid,
                        zone,
                        config,
                        progress_callback=zone_progress_cb,
                        cancel_check=cancel_check,
                        width_scale=width_scales[key],
                        planar_mask=planar_masks[key],
                    )
                    mapped_cells = int(np.count_nonzero(layer_slice)) - before
                else:
                    mapped_cells = 0
                record_primitive(
                    key, "Zone", _layer_label(lid, config), bbox,
                    mapped_cells=max(0, mapped_cells)
                )

    collision_count = 0
    if len(net_masks) > 1:
        occupancy = np.zeros(shape, dtype=np.uint8)
        for mask in net_masks.values():
            occupancy += mask.astype(np.uint8)
        collision_count = int(np.count_nonzero(occupancy > 1))

    primitive_summaries: Dict[str, List[ElectricalPrimitiveDiagnostics]] = {}
    for key, stats_by_key in primitive_stats.items():
        summaries = []
        for (primitive_type, layer), stats in sorted(stats_by_key.items()):
            widths = stats["widths"]
            summaries.append(ElectricalPrimitiveDiagnostics(
                net_name=key,
                primitive_type=primitive_type,
                layer=layer,
                count=int(stats["count"]),
                track_length_mm=float(stats["track_length_mm"]),
                track_width_min_mm=min(widths) if widths else None,
                track_width_avg_mm=(sum(widths) / len(widths)) if widths else None,
                track_width_max_mm=max(widths) if widths else None,
                bbox_area_mm2=float(stats["bbox_area_mm2"]),
                mapped_cell_count=int(stats["mapped_cell_count"]),
            ))
        primitive_summaries[key] = summaries

    return (
        net_masks,
        via_masks,
        via_g_maps,
        width_scales,
        via_records,
        primitive_summaries,
        collision_count,
        planar_masks,
        via_owner_maps,
    )


def _build_net_edges_detailed(
    mask: np.ndarray,
    via_mask: Optional[np.ndarray],
    node_ids: np.ndarray,
    config: ElectricalConfig,
    via_g_map: Optional[np.ndarray] = None,
    width_scale: Optional[np.ndarray] = None,
    sigma_grid: Optional[np.ndarray] = None,
    planar_mask: Optional[np.ndarray] = None,
    via_owner: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build graph edges, conductances, and axis tags (0=X, 1=Y, 2=Z/via) for one net."""
    edge_i = []
    edge_j = []
    edge_g = []
    edge_axis = []
    via_edge_count = 0
    dx = config.res * 1e-3
    dy = dx
    sigma_ref = 1.0 / _effective_rho_cu(config)

    for layer_idx in range(mask.shape[0]):
        t_layer = float(config.t_cu[layer_idx])
        if sigma_grid is not None:
            sig_layer = sigma_grid[layer_idx]
        else:
            sig_layer = sigma_ref
        if width_scale is not None:
            ws_layer = np.maximum(width_scale[layer_idx].astype(np.float64), 1e-6)
        else:
            ws_layer = 1.0

        g_cell = sig_layer * t_layer * ws_layer
        uniform_cell = np.ndim(g_cell) == 0

        both = mask[layer_idx, :, :-1] & mask[layer_idx, :, 1:]
        if planar_mask is not None:
            x_conn = planar_mask[layer_idx, :, :-1] & planar_mask[layer_idx, :, 1:]
            if via_owner is not None:
                x_conn = x_conn | (
                    (via_owner[layer_idx, :, :-1] > 0)
                    & (via_owner[layer_idx, :, :-1] == via_owner[layer_idx, :, 1:])
                )
            both = both & x_conn
        if np.any(both):
            i_idx = node_ids[layer_idx, :, :-1][both]
            j_idx = node_ids[layer_idx, :, 1:][both]
            edge_i.append(i_idx)
            edge_j.append(j_idx)
            if uniform_cell:
                gx = float(g_cell) * (dy / dx)
                edge_g.append(np.full(i_idx.shape, gx, dtype=np.float64))
            else:
                gi = g_cell[:, :-1][both]
                gj = g_cell[:, 1:][both]
                gx_arr = (2.0 * gi * gj / np.maximum(gi + gj, 1e-30)) * (dy / dx)
                edge_g.append(gx_arr)
            edge_axis.append(np.zeros(i_idx.shape, dtype=np.int8))

        both = mask[layer_idx, :-1, :] & mask[layer_idx, 1:, :]
        if planar_mask is not None:
            y_conn = planar_mask[layer_idx, :-1, :] & planar_mask[layer_idx, 1:, :]
            if via_owner is not None:
                y_conn = y_conn | (
                    (via_owner[layer_idx, :-1, :] > 0)
                    & (via_owner[layer_idx, :-1, :] == via_owner[layer_idx, 1:, :])
                )
            both = both & y_conn
        if np.any(both):
            i_idx = node_ids[layer_idx, :-1, :][both]
            j_idx = node_ids[layer_idx, 1:, :][both]
            edge_i.append(i_idx)
            edge_j.append(j_idx)
            if uniform_cell:
                gy = float(g_cell) * (dx / dy)
                edge_g.append(np.full(i_idx.shape, gy, dtype=np.float64))
            else:
                gi = g_cell[:-1, :][both]
                gj = g_cell[1:, :][both]
                gy_arr = (2.0 * gi * gj / np.maximum(gi + gj, 1e-30)) * (dx / dy)
                edge_g.append(gy_arr)
            edge_axis.append(np.ones(i_idx.shape, dtype=np.int8))

    if mask.shape[0] > 1:
        if via_g_map is not None:
            for layer_idx in range(mask.shape[0] - 1):
                g_layer = via_g_map[layer_idx]
                both = (g_layer > 0.0) & mask[layer_idx] & mask[layer_idx + 1]
                if np.any(both):
                    i_idx = node_ids[layer_idx][both]
                    j_idx = node_ids[layer_idx + 1][both]
                    edge_i.append(i_idx)
                    edge_j.append(j_idx)
                    g_vals = g_layer[both]
                    if sigma_grid is not None:
                        s_0 = sigma_grid[layer_idx][both]
                        s_1 = sigma_grid[layer_idx + 1][both]
                        s_gap = (2.0 * s_0 * s_1) / np.maximum(s_0 + s_1, 1e-30)
                        g_vals = g_vals * (s_gap / sigma_ref)
                    edge_g.append(g_vals)
                    edge_axis.append(np.full(i_idx.shape, 2, dtype=np.int8))
                    via_edge_count += int(i_idx.size)
        elif via_mask is not None and np.any(via_mask):
            gz = 1.0 / max(float(config.via_resistance_ohm), 1e-12)
            for layer_idx in range(mask.shape[0] - 1):
                both = via_mask & mask[layer_idx] & mask[layer_idx + 1]
                if np.any(both):
                    i_idx = node_ids[layer_idx][both]
                    j_idx = node_ids[layer_idx + 1][both]
                    edge_i.append(i_idx)
                    edge_j.append(j_idx)
                    if sigma_grid is not None:
                        s_0 = sigma_grid[layer_idx][both]
                        s_1 = sigma_grid[layer_idx + 1][both]
                        s_gap = (2.0 * s_0 * s_1) / np.maximum(s_0 + s_1, 1e-30)
                        g_vals = gz * (s_gap / sigma_ref)
                    else:
                        g_vals = np.full(i_idx.shape, gz, dtype=np.float64)
                    edge_g.append(g_vals)
                    edge_axis.append(np.full(i_idx.shape, 2, dtype=np.int8))
                    via_edge_count += int(i_idx.size)

    if not edge_i:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
            0,
        )
    return (
        np.concatenate(edge_i).astype(np.int64, copy=False),
        np.concatenate(edge_j).astype(np.int64, copy=False),
        np.concatenate(edge_g).astype(np.float64, copy=False),
        np.concatenate(edge_axis).astype(np.int8, copy=False),
        via_edge_count,
    )


def _build_net_edges(
    mask: np.ndarray,
    via_mask: Optional[np.ndarray],
    node_ids: np.ndarray,
    config: ElectricalConfig,
    via_g_map: Optional[np.ndarray] = None,
    width_scale: Optional[np.ndarray] = None,
    sigma_grid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Build graph edges and conductances for one net mask."""
    edge_i, edge_j, edge_g, _, via_edge_count = _build_net_edges_detailed(
        mask,
        via_mask,
        node_ids,
        config,
        via_g_map=via_g_map,
        width_scale=width_scale,
        sigma_grid=sigma_grid,
    )
    return edge_i, edge_j, edge_g, via_edge_count


def _pad_node_indices(
    pad: Any,
    node_ids: np.ndarray,
    config: ElectricalConfig,
    row_offset: int = 0,
    col_offset: int = 0,
) -> np.ndarray:
    """Return electrical node IDs under a pad, clipped to an optional 2D bbox sub-grid."""
    lid_to_idx = {lid: idx for idx, lid in enumerate(config.copper_ids)}
    layers = get_pad_copper_layer_indices(pad, config.copper_ids, lid_to_idx)
    if not layers:
        return np.empty(0, dtype=np.int64)

    sub_rows = int(node_ids.shape[1])
    sub_cols = int(node_ids.shape[2])
    r_bound = row_offset + sub_rows
    c_bound = col_offset + sub_cols

    nodes = []
    if hasattr(pad, "GetSize") and hasattr(pad, "GetShape"):
        for layer_idx in layers:
            lid = config.copper_ids[layer_idx]
            rs, re, cs, ce, mask_2d = get_pad_grid_mask(
                pad,
                config.rows,
                config.cols,
                config.x_min,
                config.y_min,
                config.res,
                layer_id=lid,
            )
            rs_clip = max(rs, row_offset)
            re_clip = min(re, r_bound)
            cs_clip = max(cs, col_offset)
            ce_clip = min(ce, c_bound)
            if rs_clip < re_clip and cs_clip < ce_clip:
                mask_clip = mask_2d[
                    (rs_clip - rs):(re_clip - rs),
                    (cs_clip - cs):(ce_clip - cs),
                ]
                if np.any(mask_clip):
                    sub = node_ids[
                        layer_idx,
                        (rs_clip - row_offset):(re_clip - row_offset),
                        (cs_clip - col_offset):(ce_clip - col_offset),
                    ][mask_clip]
                    valid = sub[sub >= 0]
                    if valid.size:
                        nodes.append(valid.reshape(-1))
    else:
        rs, re, cs, ce = _bbox_indices(pad.GetBoundingBox(), config)
        rs_clip = max(rs, row_offset)
        re_clip = min(re, r_bound)
        cs_clip = max(cs, col_offset)
        ce_clip = min(ce, c_bound)
        if rs_clip >= re_clip or cs_clip >= ce_clip:
            return np.empty(0, dtype=np.int64)
        for layer_idx in layers:
            sub = node_ids[
                layer_idx,
                (rs_clip - row_offset):(re_clip - row_offset),
                (cs_clip - col_offset):(ce_clip - col_offset),
            ]
            valid = sub[sub >= 0]
            if valid.size:
                nodes.append(valid.reshape(-1))

    if not nodes:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(nodes))


def _pad_center_mm(pad: Any) -> Tuple[float, float]:
    """Return the pad center in millimeters."""
    try:
        angle = _pad_orientation_radians(pad)
        return _pad_shape_center_mm(pad, angle_rad=angle)
    except Exception:
        bbox = pad.GetBoundingBox()
        x, y, w, h = _bbox_mm(bbox)
        return x + 0.5 * w, y + 0.5 * h


def _bbox_mm(bbox: Any) -> Tuple[float, float, float, float]:
    """Return a KiCad bounding box as (x, y, w, h) in millimeters."""
    return (
        float(bbox.GetX()) * 1e-6,
        float(bbox.GetY()) * 1e-6,
        float(bbox.GetWidth()) * 1e-6,
        float(bbox.GetHeight()) * 1e-6,
    )


def _bbox_area_mm2(bbox: Optional[Any]) -> float:
    """Return the bounding-box area in square millimeters."""
    if bbox is None:
        return 0.0
    _, _, w, h = _bbox_mm(bbox)
    return max(0.0, w) * max(0.0, h)


def _track_length_mm(track: Any) -> float:
    """Return track centerline length in millimeters (true arc length for PCB_ARC)."""
    try:
        start = track.GetStart()
        end = track.GetEnd()
        if hasattr(track, "GetMid"):
            try:
                middle = track.GetMid()
                if middle is not None:
                    arc = _arc_parameters(start, middle, end)
                    if arc is not None:
                        _, _, radius, _, signed_span = arc
                        return float(radius * abs(signed_span))
            except Exception:
                pass
        return float(np.hypot(end.x - start.x, end.y - start.y)) * 1e-6
    except Exception:
        bbox = track.GetBoundingBox()
        return max(float(bbox.GetWidth()), float(bbox.GetHeight())) * 1e-6


def _track_width_mm(track: Any) -> Optional[float]:
    """Return track width in millimeters where available."""
    try:
        return float(track.GetWidth()) * 1e-6
    except Exception:
        return None


def _layer_label(layer_id: int, config: ElectricalConfig) -> str:
    """Return a user-facing layer label."""
    if config.layer_names and layer_id in config.layer_names:
        return str(config.layer_names[layer_id])
    known = {}
    for attr in ("F_Cu", "B_Cu", "In1_Cu", "In2_Cu", "In3_Cu", "In4_Cu"):
        if hasattr(pcbnew, attr):
            known[getattr(pcbnew, attr)] = attr.replace("_", ".")
    return known.get(layer_id, f"Layer {layer_id}")


def _layers_label(layer_ids: List[int], config: ElectricalConfig) -> str:
    """Return a compact label for a group of layers."""
    if not layer_ids:
        return "n/a"
    labels = [_layer_label(lid, config) for lid in layer_ids]
    if len(labels) <= 2:
        return " -> ".join(labels)
    return f"{labels[0]} -> {labels[-1]} ({len(labels)} layers)"


def _pad_layer_label(pad: Any, config: ElectricalConfig) -> str:
    """Return the current terminal layer label."""
    if _is_pth_pad(pad):
        return "All copper (PTH)"
    try:
        return _layer_label(get_pad_primary_layer_id(pad, config.copper_ids), config)
    except Exception:
        return "n/a"


def _bbox_indices(bbox: Any, config: ElectricalConfig) -> Tuple[int, int, int, int]:
    """Convert a KiCad bounding box to grid slice indices."""
    x0 = bbox.GetX() * 1e-6
    y0 = bbox.GetY() * 1e-6
    w = bbox.GetWidth() * 1e-6
    h = bbox.GetHeight() * 1e-6
    cs = max(0, int((x0 - config.x_min) / config.res))
    rs = max(0, int((y0 - config.y_min) / config.res))
    ce = min(config.cols, int((x0 + w - config.x_min) / config.res) + 1)
    re = min(config.rows, int((y0 + h - config.y_min) / config.res) + 1)
    return rs, re, cs, ce


def _fill_bbox_3d(
    mask: np.ndarray,
    layer_idx: int,
    bbox: Any,
    config: ElectricalConfig,
    width_scale: Optional[np.ndarray] = None,
    planar_mask: Optional[np.ndarray] = None,
):
    """Fill a rectangular region on one layer."""
    rs, re, cs, ce = _bbox_indices(bbox, config)
    if rs < re and cs < ce:
        mask[layer_idx, rs:re, cs:ce] = True
        if planar_mask is not None:
            planar_mask[layer_idx, rs:re, cs:ce] = True
        if width_scale is not None:
            width_scale[layer_idx, rs:re, cs:ce] = np.float32(1.0)


def _fill_bbox_2d(mask: np.ndarray, bbox: Any, config: ElectricalConfig):
    """Fill a rectangular region in a 2D mask."""
    rs, re, cs, ce = _bbox_indices(bbox, config)
    if rs < re and cs < ce:
        mask[rs:re, cs:ce] = True


def _apply_track_patch(
    mask: np.ndarray,
    layer_idx: int,
    config: ElectricalConfig,
    rs: int,
    re: int,
    cs: int,
    ce: int,
    local_hit: np.ndarray,
    xs: Optional[np.ndarray],
    ys: Optional[np.ndarray],
    track_scale: float,
    width_scale: Optional[np.ndarray],
    planar_mask: Optional[np.ndarray] = None,
):
    """Commit rasterized track cells + 4-connected centerline and update width_scale."""
    rs_p, re_p, cs_p, ce_p = rs, re, cs, ce
    has_cl = xs is not None and ys is not None and xs.size > 0 and config.res > 0.0
    if has_cl:
        grid_x_max = config.x_min + config.cols * config.res
        grid_y_max = config.y_min + config.rows * config.res
        inb = (
            (xs >= config.x_min)
            & (xs <= grid_x_max)
            & (ys >= config.y_min)
            & (ys <= grid_y_max)
        )
        if np.any(inb):
            c_min = max(0, min(config.cols - 1, int(math.floor((float(np.min(xs[inb])) - config.x_min) / config.res))))
            c_max = max(0, min(config.cols - 1, int(math.floor((float(np.max(xs[inb])) - config.x_min) / config.res))))
            r_min = max(0, min(config.rows - 1, int(math.floor((float(np.min(ys[inb])) - config.y_min) / config.res))))
            r_max = max(0, min(config.rows - 1, int(math.floor((float(np.max(ys[inb])) - config.y_min) / config.res))))
            cs_p = min(cs_p, c_min)
            ce_p = min(config.cols, max(ce_p, c_max + 2))
            rs_p = min(rs_p, r_min)
            re_p = min(config.rows, max(re_p, r_max + 2))
    if rs_p >= re_p or cs_p >= ce_p:
        return
    patch = np.zeros((re_p - rs_p, ce_p - cs_p), dtype=bool)
    if rs < re and cs < ce and np.any(local_hit):
        patch[(rs - rs_p):(re - rs_p), (cs - cs_p):(ce - cs_p)] |= local_hit
    if has_cl:
        _mark_centerline_points(
            patch,
            re_p - rs_p,
            ce_p - cs_p,
            config.x_min + cs_p * config.res,
            config.y_min + rs_p * config.res,
            config.res,
            xs,
            ys,
        )
    if np.any(patch):
        mask[layer_idx, rs_p:re_p, cs_p:ce_p] |= patch
        if planar_mask is not None:
            planar_mask[layer_idx, rs_p:re_p, cs_p:ce_p] |= patch
        if width_scale is not None:
            ws_slice = width_scale[layer_idx, rs_p:re_p, cs_p:ce_p]
            ws_slice[patch] = np.maximum(ws_slice[patch], np.float32(track_scale))


def _fill_track(
    mask: np.ndarray,
    layer_idx: int,
    track: Any,
    config: ElectricalConfig,
    width_scale: Optional[np.ndarray] = None,
    planar_mask: Optional[np.ndarray] = None,
):
    """Rasterize a straight track or circular PCB_ARC, falling back to its bounding box."""
    if not all(hasattr(track, attr) for attr in ("GetStart", "GetEnd", "GetWidth")):
        _fill_bbox_3d(
            mask,
            layer_idx,
            track.GetBoundingBox(),
            config,
            width_scale=width_scale,
            planar_mask=planar_mask,
        )
        return
    try:
        start = track.GetStart()
        end = track.GetEnd()
        raw_width_mm = float(track.GetWidth()) * 1e-6
    except Exception:
        _fill_bbox_3d(
            mask,
            layer_idx,
            track.GetBoundingBox(),
            config,
            width_scale=width_scale,
            planar_mask=planar_mask,
        )
        return

    if 0.0 < raw_width_mm < config.res and config.res > 0.0:
        track_scale = min(1.0, raw_width_mm / config.res)
        radius = 0.5 * raw_width_mm
    else:
        track_scale = 1.0
        radius = 0.5 * max(raw_width_mm, config.res)

    bbox = track.GetBoundingBox()
    rs, re, cs, ce = _bbox_indices(bbox, config)

    arc = None
    if hasattr(track, "GetMid"):
        try:
            middle = track.GetMid()
            if middle is not None:
                arc = _arc_parameters(start, middle, end)
        except Exception:
            arc = None

    if rs < re and cs < ce:
        y = config.y_min + (np.arange(rs, re, dtype=np.float64) + 0.5) * config.res
        x = config.x_min + (np.arange(cs, ce, dtype=np.float64) + 0.5) * config.res
        xx, yy = np.meshgrid(x, y)
    else:
        xx = np.empty((0, 0), dtype=np.float64)
        yy = np.empty((0, 0), dtype=np.float64)

    if arc is not None:
        cx, cy, arc_radius, start_angle, signed_span = arc
        if xx.size:
            dx = xx - cx
            dy = yy - cy
            radial = np.abs(np.hypot(dx, dy) - arc_radius) <= radius
            angles = np.arctan2(dy, dx)
            tau = 2.0 * np.pi
            if signed_span >= 0.0:
                angular = np.mod(angles - start_angle, tau) <= signed_span
            else:
                angular = np.mod(start_angle - angles, tau) <= (-signed_span)
            sx, sy = float(start.x) * 1e-6, float(start.y) * 1e-6
            ex, ey = float(end.x) * 1e-6, float(end.y) * 1e-6
            endcaps = (np.hypot(xx - sx, yy - sy) <= radius) | (np.hypot(xx - ex, yy - ey) <= radius)
            local_hit = (radial & angular) | endcaps
        else:
            local_hit = np.zeros((0, 0), dtype=bool)
        xs = ys = None
        if config.res > 0.0:
            arc_len = arc_radius * abs(signed_span)
            n_steps = max(1, int(math.ceil(arc_len / (0.4 * config.res))))
            theta = start_angle + np.linspace(0.0, signed_span, n_steps + 1)
            xs = cx + arc_radius * np.cos(theta)
            ys = cy + arc_radius * np.sin(theta)
        _apply_track_patch(
            mask,
            layer_idx,
            config,
            rs,
            re,
            cs,
            ce,
            local_hit,
            xs,
            ys,
            track_scale,
            width_scale,
            planar_mask=planar_mask,
        )
        return

    sx, sy = float(start.x) * 1e-6, float(start.y) * 1e-6
    ex, ey = float(end.x) * 1e-6, float(end.y) * 1e-6
    vx, vy = ex - sx, ey - sy
    seg_len_sq = vx * vx + vy * vy

    if xx.size:
        if seg_len_sq <= 1e-24:
            dist = np.hypot(xx - sx, yy - sy)
        else:
            t = ((xx - sx) * vx + (yy - sy) * vy) / seg_len_sq
            t = np.clip(t, 0.0, 1.0)
            px = sx + t * vx
            py = sy + t * vy
            dist = np.hypot(xx - px, yy - py)
        local_hit = dist <= radius
    else:
        local_hit = np.zeros((0, 0), dtype=bool)
    xs = ys = None
    if config.res > 0.0:
        seg_len = math.sqrt(seg_len_sq)
        n_steps = max(1, int(math.ceil(seg_len / (0.4 * config.res))))
        t_vals = np.linspace(0.0, 1.0, n_steps + 1)
        xs = sx + t_vals * vx
        ys = sy + t_vals * vy
    _apply_track_patch(
        mask,
        layer_idx,
        config,
        rs,
        re,
        cs,
        ce,
        local_hit,
        xs,
        ys,
        track_scale,
        width_scale,
        planar_mask=planar_mask,
    )


def _fill_zone(
    mask: np.ndarray,
    layer_idx: int,
    lid: int,
    zone: Any,
    config: ElectricalConfig,
    progress_callback: Optional[Callable[[int, int, str], Optional[bool]]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    width_scale: Optional[np.ndarray] = None,
    planar_mask: Optional[np.ndarray] = None,
):
    """Rasterize a filled copper zone with KiCad hit-testing where available."""
    bbox = zone.GetBoundingBox()
    rs, re, cs, ce = _bbox_indices(bbox, config)
    if rs >= re or cs >= ce:
        return

    x_values = np.asarray(
        (
            config.x_min
            + (np.arange(cs, ce, dtype=np.float64) + 0.5) * config.res
        ) * 1e6,
        dtype=np.int64,
    )
    y_values = np.asarray(
        (
            config.y_min
            + (np.arange(rs, re, dtype=np.float64) + 0.5) * config.res
        ) * 1e6,
        dtype=np.int64,
    )
    zone_mask = np.zeros((re - rs, ce - cs), dtype=bool)
    if _fill_zone_mask_polygons(
        zone_mask,
        None,
        x_values,
        y_values,
        lid,
        zone,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
    ):
        mask[layer_idx, rs:re, cs:ce] |= zone_mask
        if planar_mask is not None:
            planar_mask[layer_idx, rs:re, cs:ce] |= zone_mask
        if width_scale is not None and np.any(zone_mask):
            width_scale[layer_idx, rs:re, cs:ce][zone_mask] = np.float32(1.0)
        return

    has_hit = hasattr(zone, "HitTestFilledArea")
    tracker = _ProgressEmitter(progress_callback, cancel_check)
    total_rows = max(1, re - rs)
    for r in range(rs, re):
        tracker.emit(
            r - rs,
            total_rows,
            f"Hit-testing electrical zone row {r - rs + 1} / {total_rows}...",
            force=(r == rs),
        )
        y_mm = config.y_min + (r + 0.5) * config.res
        y_iu = _to_iu(y_mm)
        for c in range(cs, ce):
            if not has_hit:
                mask[layer_idx, r, c] = True
                if planar_mask is not None:
                    planar_mask[layer_idx, r, c] = True
                if width_scale is not None:
                    width_scale[layer_idx, r, c] = np.float32(1.0)
                continue
            x_mm = config.x_min + (c + 0.5) * config.res
            pos = pcbnew.VECTOR2I(_to_iu(x_mm), y_iu)
            try:
                if zone.HitTestFilledArea(lid, pos, 1):
                    mask[layer_idx, r, c] = True
                    if planar_mask is not None:
                        planar_mask[layer_idx, r, c] = True
                    if width_scale is not None:
                        width_scale[layer_idx, r, c] = np.float32(1.0)
            except TypeError:
                if zone.HitTestFilledArea(lid, pos):
                    mask[layer_idx, r, c] = True
                    if planar_mask is not None:
                        planar_mask[layer_idx, r, c] = True
                    if width_scale is not None:
                        width_scale[layer_idx, r, c] = np.float32(1.0)


def _zone_layer_ids(zone: Any, copper_ids: List[int]) -> List[int]:
    """Return copper layer IDs occupied by a zone."""
    layer_ids = []
    if hasattr(zone, "IsOnLayer"):
        for lid in copper_ids:
            try:
                if zone.IsOnLayer(lid):
                    layer_ids.append(lid)
            except Exception:
                pass
    if not layer_ids:
        try:
            layer_ids = list(zone.GetLayerSet().IntSeq())
        except Exception:
            layer_ids = []
    if not layer_ids:
        try:
            layer_ids = [zone.GetLayer()]
        except Exception:
            layer_ids = []
    return [lid for lid in layer_ids if lid in copper_ids]


def _via_layer_ids(via: Any, copper_ids: List[int]) -> List[int]:
    """Return layer IDs connected by a via-like object (KiCad 9/10 safe)."""
    if hasattr(via, "GetLayerSet"):
        try:
            layer_set = via.GetLayerSet()
        except Exception:
            layer_set = None
        if layer_set is not None:
            if hasattr(layer_set, "Contains"):
                try:
                    ids = [lid for lid in copper_ids if layer_set.Contains(lid)]
                    if ids:
                        return ids
                except Exception:
                    pass
            if hasattr(layer_set, "CuStack"):
                try:
                    cu_stack = {int(lid) for lid in layer_set.CuStack()}
                    ids = [lid for lid in copper_ids if lid in cu_stack]
                    if ids:
                        return ids
                except Exception:
                    pass
    if hasattr(via, "_layers"):
        return [lid for lid in getattr(via, "_layers") if lid in copper_ids]
    if hasattr(via, "GetLayerPair"):
        try:
            ids = list(via.GetLayerPair())
            if ids:
                return [lid for lid in copper_ids if min(ids) <= lid <= max(ids)]
        except Exception:
            pass
    return list(copper_ids)


def _is_pth_pad(pad: Any) -> bool:
    """Return True for plated-through-hole pads."""
    try:
        return pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH
    except Exception:
        return False


def _to_iu(value_mm: float) -> int:
    """Convert millimeters to KiCad internal units."""
    try:
        return pcbnew.FromMM(value_mm)
    except Exception:
        return int(value_mm * 1e6)
