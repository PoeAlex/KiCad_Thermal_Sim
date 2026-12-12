"""Lossless per-strip dictionaries for fractional PCB grids.

The fine operator stores one integer per vertical column. A dictionary row contains
the six outgoing conductances, boundary diagonal and heat capacity. Separate
tables carry the fixed heat input and the boundary loss coefficient.
"""

import ctypes as ct

import numpy as np

from .native_core import NATIVE_CORE


def _array(dtype, writable=False):
    flags = ["C_CONTIGUOUS", "ALIGNED"]
    if writable:
        flags.append("WRITEABLE")
    return np.ctypeslib.ndpointer(dtype=dtype, flags=flags)


def _bind(name, result, *args):
    fn = getattr(getattr(NATIVE_CORE, "library", None), "thermalsim_" + name, None)
    if fn is not None:
        fn.argtypes = args
        fn.restype = result
    return fn


_int = ct.c_int
_d, _out = _array(np.float64), _array(np.float64, True)
_f, _work = _array(np.float32), _array(np.float32, True)
_grid = (_int, _int, _int, _array(np.uint32), _d, ct.c_double)
_index = _bind("index_columns", _int, _int, _int, _d, _array(np.uint32, True), _out)
_apply = _bind("indexed_apply", ct.c_double, *_grid, _d, _out)
_restrict = _bind("indexed_restrict", None, *_grid, _f, _f, _work)
_smooth = _bind("indexed_smooth", None, *_grid, _d, _f, _work, _int, _int, _int)
INDEXED_AVAILABLE = all((_index, _apply, _restrict, _smooth))
_STRIP_NODES = 65536


def _compile_strip(op, capacity, rhs, losses, first, last):
    shape = (op.layer_count, op.rows, op.cols)
    data = np.zeros((*shape, 10), dtype=np.float64)
    data[:, :, 1:, 0] = data[:, :, :-1, 1] = op.gx
    data[:, 1:, :, 2] = data[:, :-1, :, 3] = op.gy
    data[1:, :, :, 4] = data[:-1, :, :, 5] = op.gz
    for j, field in enumerate((op.boundary_diag, capacity, rhs, losses), 6):
        data[..., j] = field.reshape(shape)
    data = np.ascontiguousarray(data[:, first:last].transpose(1, 2, 0, 3))
    codes = np.empty(data.shape[:2], dtype=np.uint32)
    table = np.empty((codes.size, op.layer_count, 10), dtype=np.float64)
    count = _index(codes.size, op.layer_count, data, codes, table)
    if count < 0:
        raise MemoryError("Failed to allocate thermal coefficient dictionary")
    return codes, table[:count].copy()


def build_compressed_system(builder, layer_count, rows, cols, copper_mask, t_cu, t_fr4_eff,
                            k_cu, k_fr4, dx, dy, V_map, gap_m, H_map, settings, amb,
                            *, rho_cu, cp_cu, rho_fr4, cp_fr4, pad_cap_areal):
    """Return capacity, operator, boundary input and losses, including dense fallback."""
    common = (layer_count, rows, cols, copper_mask, t_cu, t_fr4_eff)
    physics = (k_cu, k_fr4, dx, dy, V_map, gap_m, H_map, settings, amb)
    op = builder(*common, *physics, rho_cu=rho_cu, cp_cu=cp_cu, rho_fr4=rho_fr4,
                 cp_fr4=cp_fr4, pad_cap_areal=pad_cap_areal)
    if op is not None:
        return None, op, None, None

    from .simulation_core import build_dense_capacity, correct_capacity
    from .thermal_solver import build_structured_operator

    material = (rho_cu, cp_cu, rho_fr4, cp_fr4)
    cap = build_dense_capacity(*common, dx*dy, *material, pad_cap_areal, H_map)
    correct_capacity(cap, settings, gap_m, t_cu, *material, dx*dy, H_map)
    op, rhs, losses, _ = build_structured_operator(*common, *physics)
    return cap, op, rhs, losses


def build_indexed_operator(layer_count, rows, cols, copper_mask, t_cu, t_fr4_eff,
                           k_cu, k_fr4, dx, dy, V_map, gap_m, H_map, settings, amb,
                           *, rho_cu, cp_cu, rho_fr4, cp_fr4, pad_cap_areal):
    """Reuse the full physics builder on bounded strips with a one-row halo."""
    from .simulation_core import build_dense_capacity, correct_capacity
    from .thermal_solver import IndexedThermalOperator, build_structured_operator

    if not INDEXED_AVAILABLE or not 1 <= layer_count <= 64 or not (
            0 < layer_count * rows * cols < 2**31 - 1):
        raise ValueError("Unsupported indexed grid")
    codes = np.empty((rows, cols), dtype=np.uint32)
    tables = []
    offset = 0
    height = max(1, _STRIP_NODES // (layer_count * cols))
    material = (rho_cu, cp_cu, rho_fr4, cp_fr4)
    for start in range(0, rows, height):
        stop = min(rows, start + height)
        lo, hi = max(0, start - 1), min(rows, stop + 1)
        cfg = dict(settings)
        board, barrels = cfg.get("_board"), cfg.get("_barrels")
        cfg["_board"] = None if board is None else board[lo:hi]
        cfg["_barrels"] = None
        if barrels is not None:
            pixels = barrels[:, 0]
            local = barrels[(pixels >= lo*cols) & (pixels < hi*cols)]
            local[:, 0] -= lo*cols
            cfg["_barrels"] = local

        args = (layer_count, hi-lo, cols, copper_mask[:, lo:hi], t_cu, t_fr4_eff)
        pad = np.asarray(H_map[lo:hi], dtype=np.float64)
        op, rhs, losses, _ = build_structured_operator(
            *args, k_cu, k_fr4, dx, dy, V_map[..., lo:hi, :], gap_m, pad, cfg, amb)
        cap = build_dense_capacity(*args, dx*dy, *material, pad_cap_areal, pad)
        correct_capacity(cap, cfg, gap_m, t_cu, *material, dx*dy, pad)
        idx, table = _compile_strip(op, cap, rhs, losses, start-lo, stop-lo)
        codes[start:stop] = idx + offset
        offset += len(table)
        # Stop early if a very irregular stackup defeats compression.
        if offset * layer_count > max(65536, layer_count * rows * cols // 12):
            return None
        tables.append(table)
    table = np.concatenate(tables)
    # Merge repeated columns across strip boundaries without keeping a full
    # grid of coefficients. Remap in-place using bounded temporary buffers.
    if len(tables) > 1:
        tables.clear()
        unique = np.empty_like(table)
        remap = np.empty(len(table), dtype=np.uint32)
        count = _index(len(table), layer_count, table, remap, unique)
        if count < 0:
            raise MemoryError("Failed to merge coefficient dictionaries")
        flat = codes.ravel()
        for start in range(0, flat.size, _STRIP_NODES):
            section = flat[start:start + _STRIP_NODES]
            section[:] = remap[section]
        table = unique[:count]
    return IndexedThermalOperator(codes, table)


class IndexedGrid:
    """Fine-grid operations used by the shared compact multigrid solver."""

    def __init__(self, codes, table):
        self.rows, self.cols = codes.shape
        self.layer_count = table.shape[1]
        self._factor_scale = None
        self.codes = codes
        self.stencil = np.ascontiguousarray(table[:, :, :8])
        self.load = table[:, :, 8].copy()
        self.losses = table[:, :, 9].copy()
        self._preconditioner_cache = {}
        self._coarse_operators = None

    def _args(self, scale, *vectors):
        if any(v.size != self.shape[0] for v in vectors):
            raise ValueError("Wrong indexed grid vector size")
        return self.layer_count, self.rows, self.cols, self.codes, self.stencil, scale

    def _apply_with_scale_and_dot(self, scale, vector, out):
        x = np.ascontiguousarray(vector, dtype=np.float64)
        if np.shares_memory(x, out):
            x = x.copy()
        return _apply(*self._args(scale, x, out), x, out)

    def _apply_with_scale(self, scale, vector, out=None):
        if out is None:
            out = np.empty(self.shape[0])
        self._apply_with_scale_and_dot(scale, vector, out)
        return out

    def dot(self, vector):
        return self._apply_with_scale(0., vector)

    def smooth(self, scale, rhs, x, steps, zero_init, reverse):
        # Factor identical vertical lines just once per BDF scale.
        if self._factor_scale != scale:
            g = self.stencil
            diag = g[:, :, :7].sum(axis=2) + scale*g[:, :, 7]
            factors = np.zeros((*diag.shape, 2), dtype=np.float64)
            for layer in range(self.layer_count):
                d = diag[:, layer]
                if layer:
                    d -= g[:, layer, 4] * factors[:, layer-1, 1]
                inv = factors[:, layer, 0]
                np.divide(1., d, out=inv, where=d > 1e-30)
                factors[:, layer, 1] = g[:, layer, 5]*inv
            self._factors = factors
            self._factor_scale = scale
        _smooth(*self._args(scale, rhs, x), self._factors, rhs, x, steps, zero_init, reverse)

    def restrict(self, scale, rhs, x, coarse):
        if coarse.size != self.layer_count * ((self.rows+1)//2) * ((self.cols+1)//2):
            raise ValueError("Wrong coarse grid vector size")
        _restrict(*self._args(scale, rhs, x), rhs, x, coarse)

    def diagonal(self, indices, scale):
        diag = self.stencil[:, :, :7].sum(axis=2) + scale*self.stencil[:, :, 7]
        if isinstance(indices, slice):
            return diag[self.codes].transpose(2, 0, 1).ravel()[indices]
        layer, pos = np.divmod(indices, self.codes.size)
        return diag[self.codes.ravel()[pos], layer]

    def _blocks(self):
        flat = self.codes.ravel()
        for start in range(0, flat.size, _STRIP_NODES):
            ids = flat[start:start + _STRIP_NODES]
            for layer in range(self.layer_count):
                offset = layer * flat.size + start
                yield slice(offset, offset + ids.size), ids, layer

    def add_boundary_rhs(self, out):
        for section, ids, layer in self._blocks():
            out[section] += self.load[ids, layer]
        return out

    def add_scaled_capacity(self, out, vec, scale):
        for section, ids, layer in self._blocks():
            out[section] += scale*self.stencil[ids, layer, 7]*vec[section]
        return out

    def thermal_energy(self, T, amb):
        return float(sum(np.sum(self.stencil[ids, l, 7]*(T[s]-amb))
                         for s, ids, l in self._blocks()))

    def convection_power(self, T, amb):
        return float(sum(np.sum(self.losses[ids, l]*T[s]-self.load[ids, l])
                         for s, ids, l in self._blocks()))

    def coarsen(self):
        """Sum crossing edges and cell terms over each (possibly partial) 2x2 block."""
        from .thermal_solver import _restrict_2x2

        n, h, w = self.layer_count, (self.rows+1)//2, (self.cols+1)//2
        gx = np.empty((n, h, w-1), np.float32)
        gy = np.empty((n, h-1, w), np.float32)
        gz = np.empty((n-1, h, w), np.float32)
        boundary = np.empty((n, h, w), np.float32)
        capacity = np.empty_like(boundary)
        ids = self.codes
        for layer in range(n):
            right = self.stencil[ids[:, 1:-1:2], layer, 1]
            gx[layer] = right[::2]
            gx[layer, :self.rows//2] += right[1::2]
            down = self.stencil[ids[1:-1:2], layer, 3]
            gy[layer] = down[:, ::2]
            gy[layer, :, :self.cols//2] += down[:, 1::2]
            for j, dst in ((5, gz), (6, boundary), (7, capacity)):
                if layer < len(dst):
                    dst[layer] = _restrict_2x2(self.stencil[ids[None], layer, j], dtype=np.float32)[0]
        diag = boundary.copy()
        diag[:, :, 1:] += gx
        diag[:, :, :-1] += gx
        diag[:, 1:] += gy
        diag[:, :-1] += gy
        diag[1:] += gz
        diag[:-1] += gz
        return gx, gy, gz, boundary.ravel(), diag.ravel(), capacity.ravel()
