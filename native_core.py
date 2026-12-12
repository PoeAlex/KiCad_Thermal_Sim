"""Optional loader for the native ThermalSim CPU core."""

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)
_FLOAT_POINTER = ctypes.POINTER(ctypes.c_float)
_INT32_POINTER = ctypes.POINTER(ctypes.c_int32)
_UINT8_POINTER = ctypes.POINTER(ctypes.c_uint8)


def _as_contiguous_f64(arr):
    """Return ``arr`` as a C-contiguous float64 array without copying when possible."""
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.float64
        and arr.flags.c_contiguous
    ):
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_contiguous_f32(arr):
    """Return ``arr`` as a C-contiguous float32 array without copying when possible."""
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.float32
        and arr.flags.c_contiguous
    ):
        return arr
    return np.ascontiguousarray(arr, dtype=np.float32)


def _as_contiguous_u8(arr):
    """Return ``arr`` as a C-contiguous uint8 array without copying when possible."""
    if isinstance(arr, np.ndarray) and arr.flags.c_contiguous:
        if arr.dtype == np.uint8:
            return arr
        if arr.dtype == np.bool_:
            return arr.view(np.uint8)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _as_contiguous_i32(arr):
    """Return ``arr`` as a C-contiguous int32 array without copying when possible."""
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.int32
        and arr.flags.c_contiguous
    ):
        return arr
    return np.ascontiguousarray(arr, dtype=np.int32)


def _library_names(platform=None):
    """Return candidate shared-library filenames for the given platform."""
    plat = sys.platform if platform is None else platform
    if plat.startswith("win") or plat in ("cygwin", "msys"):
        return ("thermalsim_core.dll",)
    if plat == "darwin":
        return ("libthermalsim_core.dylib", "thermalsim_core.dylib")
    return ("libthermalsim_core.so", "thermalsim_core.so")


class NativeCore:
    """Thin stable C-ABI wrapper around the native ``thermalsim_core`` shared library."""

    def __init__(self, path):
        self.path = str(path)
        self.library = ctypes.CDLL(self.path)
        self.library.thermalsim_core_version.argtypes = []
        self.library.thermalsim_core_version.restype = ctypes.c_int
        self.library.thermalsim_apply_structured.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            _DOUBLE_POINTER,
            _DOUBLE_POINTER,
            _DOUBLE_POINTER,
            _DOUBLE_POINTER,
            _DOUBLE_POINTER,
            _DOUBLE_POINTER,
        ]
        self.library.thermalsim_apply_structured.restype = ctypes.c_int
        self._apply_fn = self.library.thermalsim_apply_structured
        self.version = int(self.library.thermalsim_core_version())
        if self.version < 1:
            raise RuntimeError("Unsupported ThermalSim native-core version.")

        self.has_mg = False
        self.has_compact = False
        self.has_pcg = False
        self.has_zline = False
        self.has_csr = False
        self._damped_jacobi_fn = None
        self._residual_restrict_fn = None
        self._prolong_add_fn = None
        self._apply_compact_fn = None
        self._damped_jacobi_compact_f32_fn = None
        self._residual_restrict_compact_f32_fn = None
        self._coarsen_compact_to_f32_fn = None
        self._damped_jacobi_f32_fn = None
        self._residual_restrict_f32_fn = None
        self._prolong_add_f32_fn = None
        self._apply_compact_dot_fn = None
        self._pcg_update_xr_norm2_fn = None
        self._pcg_update_p_fn = None
        self._f64_to_f32_fn = None
        self._f32_to_f64_dot_fn = None
        self._dot_f64_fn = None
        self._rbgs_zline_compact_f32_fn = None
        self._rbgs_zline_f32_fn = None
        self._csr_connected_components_fn = None
        self._csr_spmv_f64_fn = None
        self._csr_spmv_f32_fn = None
        self._csr_jacobi_smooth_f32_fn = None
        self._csr_galerkin_coarsen_f32_fn = None
        self._tls = threading.local()

        if self.version >= 2:
            try:
                damped_jacobi = self.library.thermalsim_damped_jacobi
                residual_restrict = self.library.thermalsim_residual_restrict_2x2
                prolong_add = self.library.thermalsim_prolong_add_2x2
            except AttributeError:
                pass
            else:
                damped_jacobi.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                damped_jacobi.restype = ctypes.c_int

                residual_restrict.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                ]
                residual_restrict.restype = ctypes.c_int

                prolong_add.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                ]
                prolong_add.restype = ctypes.c_int

                self._damped_jacobi_fn = damped_jacobi
                self._residual_restrict_fn = residual_restrict
                self._prolong_add_fn = prolong_add
                self.has_mg = True

        if self.version >= 3:
            try:
                apply_compact = self.library.thermalsim_apply_compact
                damped_jacobi_compact_f32 = self.library.thermalsim_damped_jacobi_compact_f32
                residual_restrict_compact_f32 = (
                    self.library.thermalsim_residual_restrict_2x2_compact_f32
                )
                coarsen_compact_to_f32 = self.library.thermalsim_coarsen_compact_to_f32
                damped_jacobi_f32 = self.library.thermalsim_damped_jacobi_f32
                residual_restrict_f32 = self.library.thermalsim_residual_restrict_2x2_f32
                prolong_add_f32 = self.library.thermalsim_prolong_add_2x2_f32
            except AttributeError:
                pass
            else:
                apply_compact.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _UINT8_POINTER,
                    _FLOAT_POINTER,
                    _UINT8_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                ]
                apply_compact.restype = ctypes.c_int

                damped_jacobi_compact_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _UINT8_POINTER,
                    _FLOAT_POINTER,
                    _UINT8_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                damped_jacobi_compact_f32.restype = ctypes.c_int

                residual_restrict_compact_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _UINT8_POINTER,
                    _FLOAT_POINTER,
                    _UINT8_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                ]
                residual_restrict_compact_f32.restype = ctypes.c_int

                coarsen_compact_to_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _UINT8_POINTER,
                    _FLOAT_POINTER,
                    _UINT8_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                ]
                coarsen_compact_to_f32.restype = ctypes.c_int

                damped_jacobi_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                damped_jacobi_f32.restype = ctypes.c_int

                residual_restrict_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                ]
                residual_restrict_f32.restype = ctypes.c_int

                prolong_add_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                ]
                prolong_add_f32.restype = ctypes.c_int

                self._apply_compact_fn = apply_compact
                self._damped_jacobi_compact_f32_fn = damped_jacobi_compact_f32
                self._residual_restrict_compact_f32_fn = residual_restrict_compact_f32
                self._coarsen_compact_to_f32_fn = coarsen_compact_to_f32
                self._damped_jacobi_f32_fn = damped_jacobi_f32
                self._residual_restrict_f32_fn = residual_restrict_f32
                self._prolong_add_f32_fn = prolong_add_f32
                self.has_compact = True

        if self.version >= 4:
            try:
                apply_compact_dot = self.library.thermalsim_apply_compact_dot
                pcg_update_xr_norm2 = self.library.thermalsim_pcg_update_xr_norm2
                pcg_update_p = self.library.thermalsim_pcg_update_p
                f64_to_f32 = self.library.thermalsim_f64_to_f32
                f32_to_f64_dot = self.library.thermalsim_f32_to_f64_dot
                dot_f64 = self.library.thermalsim_dot_f64
            except AttributeError:
                pass
            else:
                apply_compact_dot.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _UINT8_POINTER,
                    _FLOAT_POINTER,
                    _UINT8_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                ]
                apply_compact_dot.restype = ctypes.c_int

                pcg_update_xr_norm2.argtypes = [
                    ctypes.c_int64,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_double,
                    _DOUBLE_POINTER,
                ]
                pcg_update_xr_norm2.restype = ctypes.c_int

                pcg_update_p.argtypes = [
                    ctypes.c_int64,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_double,
                ]
                pcg_update_p.restype = ctypes.c_int

                f64_to_f32.argtypes = [
                    ctypes.c_int64,
                    _DOUBLE_POINTER,
                    _FLOAT_POINTER,
                ]
                f64_to_f32.restype = ctypes.c_int

                f32_to_f64_dot.argtypes = [
                    ctypes.c_int64,
                    _FLOAT_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                ]
                f32_to_f64_dot.restype = ctypes.c_int

                dot_f64.argtypes = [
                    ctypes.c_int64,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                ]
                dot_f64.restype = ctypes.c_int

                self._apply_compact_dot_fn = apply_compact_dot
                self._pcg_update_xr_norm2_fn = pcg_update_xr_norm2
                self._pcg_update_p_fn = pcg_update_p
                self._f64_to_f32_fn = f64_to_f32
                self._f32_to_f64_dot_fn = f32_to_f64_dot
                self._dot_f64_fn = dot_f64
                self.has_pcg = True

        if self.version >= 5:
            try:
                rbgs_zline_compact_f32 = self.library.thermalsim_rbgs_zline_compact_f32
                rbgs_zline_f32 = self.library.thermalsim_rbgs_zline_f32
            except AttributeError:
                pass
            else:
                rbgs_zline_compact_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _UINT8_POINTER,
                    _FLOAT_POINTER,
                    _UINT8_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                rbgs_zline_compact_f32.restype = ctypes.c_int

                rbgs_zline_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                rbgs_zline_f32.restype = ctypes.c_int

                self._rbgs_zline_compact_f32_fn = rbgs_zline_compact_f32
                self._rbgs_zline_f32_fn = rbgs_zline_f32
                self.has_zline = True

        if self.version >= 6:
            try:
                csr_connected_components = self.library.thermalsim_csr_connected_components
                csr_spmv_f64 = self.library.thermalsim_csr_spmv_f64
                csr_spmv_f32 = self.library.thermalsim_csr_spmv_f32
                csr_jacobi_smooth_f32 = self.library.thermalsim_csr_jacobi_smooth_f32
                csr_galerkin_coarsen_f32 = self.library.thermalsim_csr_galerkin_coarsen_f32
            except AttributeError:
                pass
            else:
                csr_connected_components.argtypes = [
                    ctypes.c_int,
                    _INT32_POINTER,
                    _INT32_POINTER,
                    _INT32_POINTER,
                ]
                csr_connected_components.restype = ctypes.c_int

                csr_spmv_f64.argtypes = [
                    ctypes.c_int,
                    _INT32_POINTER,
                    _INT32_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                    _DOUBLE_POINTER,
                ]
                csr_spmv_f64.restype = ctypes.c_int

                csr_spmv_f32.argtypes = [
                    ctypes.c_int,
                    _INT32_POINTER,
                    _INT32_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                ]
                csr_spmv_f32.restype = ctypes.c_int

                csr_jacobi_smooth_f32.argtypes = [
                    ctypes.c_int,
                    _INT32_POINTER,
                    _INT32_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    _FLOAT_POINTER,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                csr_jacobi_smooth_f32.restype = ctypes.c_int

                csr_galerkin_coarsen_f32.argtypes = [
                    ctypes.c_int,
                    ctypes.c_int,
                    _INT32_POINTER,
                    _INT32_POINTER,
                    _FLOAT_POINTER,
                    _INT32_POINTER,
                    _INT32_POINTER,
                    _INT32_POINTER,
                    _FLOAT_POINTER,
                    ctypes.c_int,
                ]
                csr_galerkin_coarsen_f32.restype = ctypes.c_int

                self._csr_connected_components_fn = csr_connected_components
                self._csr_spmv_f64_fn = csr_spmv_f64
                self._csr_spmv_f32_fn = csr_spmv_f32
                self._csr_jacobi_smooth_f32_fn = csr_jacobi_smooth_f32
                self._csr_galerkin_coarsen_f32_fn = csr_galerkin_coarsen_f32
                self.has_csr = True

    @staticmethod
    def _pointer(array):
        if array is None or array.size == 0:
            return None
        return array.ctypes.data_as(_DOUBLE_POINTER)

    @staticmethod
    def _f32_pointer(array):
        if array is None or array.size == 0:
            return None
        return array.ctypes.data_as(_FLOAT_POINTER)

    @staticmethod
    def _u8_pointer(array):
        if array is None or array.size == 0:
            return None
        return array.ctypes.data_as(_UINT8_POINTER)

    @staticmethod
    def _i32_pointer(array):
        if array is None or array.size == 0:
            return None
        return array.ctypes.data_as(_INT32_POINTER)

    def _get_scratch(self, size):
        buf = getattr(self._tls, "jacobi_scratch", None)
        if buf is None or buf.size < size:
            buf = np.empty(size, dtype=np.float64)
            self._tls.jacobi_scratch = buf
        return buf if buf.size == size else buf[:size]

    def _get_scratch_f32(self, size):
        buf = getattr(self._tls, "jacobi_scratch_f32", None)
        if buf is None or buf.size < size:
            buf = np.empty(size, dtype=np.float32)
            self._tls.jacobi_scratch_f32 = buf
        return buf if buf.size == size else buf[:size]

    def clear_scratch(self):
        """Release any thread-local scratch buffers held on the current thread."""
        for attr in ("jacobi_scratch", "jacobi_scratch_f32"):
            if hasattr(self._tls, attr):
                delattr(self._tls, attr)

    @staticmethod
    def _validate_output_buffer(out, expected_size, dtype, shape=None):
        if out is None:
            return np.empty(expected_size if shape is None else shape, dtype=dtype)
        if (
            not isinstance(out, np.ndarray)
            or not out.flags.writeable
            or not out.flags.c_contiguous
            or out.dtype != dtype
        ):
            raise ValueError(f"out must be a writable C-contiguous {dtype} numpy.ndarray.")
        if out.size != expected_size:
            raise RuntimeError("Invalid output buffer size.")
        return out

    @staticmethod
    def _validate_scratch_buffer(scratch, min_size, dtype):
        if (
            not isinstance(scratch, np.ndarray)
            or not scratch.flags.writeable
            or not scratch.flags.c_contiguous
            or scratch.dtype != dtype
        ):
            raise ValueError(f"scratch must be a writable C-contiguous {dtype} numpy.ndarray.")
        if scratch.size < min_size:
            raise RuntimeError("Invalid scratch buffer size.")
        return scratch if scratch.size == min_size else scratch.reshape(-1)[:min_size]

    @staticmethod
    def _validate_grid_arrays(layer_count, rows, cols, gx, gy, gz, *node_arrays):
        if layer_count <= 0 or rows <= 0 or cols <= 0:
            raise RuntimeError("Invalid structured grid dimensions.")
        node_count = layer_count * rows * cols
        if cols > 1 and gx.size != layer_count * rows * (cols - 1):
            raise RuntimeError("Invalid gx array size.")
        if rows > 1 and gy.size != layer_count * (rows - 1) * cols:
            raise RuntimeError("Invalid gy array size.")
        if layer_count > 1 and gz.size != (layer_count - 1) * rows * cols:
            raise RuntimeError("Invalid gz array size.")
        for arr in node_arrays:
            if arr.size != node_count:
                raise RuntimeError("Invalid nodal array size.")
        return node_count

    @staticmethod
    def _validate_compact_arrays(
        layer_count,
        rows,
        cols,
        copper_mask,
        via_enh,
        hs_mask,
        gx_lut,
        gy_lut,
        gz_scale,
        cap_lut,
        *node_arrays,
    ):
        if layer_count <= 0 or rows <= 0 or cols <= 0:
            raise RuntimeError("Invalid structured grid dimensions.")
        plane = rows * cols
        node_count = layer_count * plane
        if copper_mask.size != node_count:
            raise RuntimeError("Invalid copper_mask array size.")
        if hs_mask.size != plane:
            raise RuntimeError("Invalid hs_mask array size.")
        if gx_lut.size != layer_count * 3:
            raise RuntimeError("Invalid gx_lut array size.")
        if gy_lut.size != layer_count * 3:
            raise RuntimeError("Invalid gy_lut array size.")
        if cap_lut.size != layer_count * 2:
            raise RuntimeError("Invalid cap_lut array size.")
        if layer_count > 1:
            if via_enh is None or via_enh.size != plane:
                raise RuntimeError("Invalid via_enh array size.")
            if gz_scale is None or gz_scale.size != layer_count - 1:
                raise RuntimeError("Invalid gz_scale array size.")
        for arr in node_arrays:
            if arr.size != node_count:
                raise RuntimeError("Invalid nodal array size.")
        return node_count

    def apply_structured(self, layer_count, rows, cols, gx, gy, gz, boundary, vector, out=None):
        """Apply the structured operator and return a contiguous float64 result array."""
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        gx_array = _as_contiguous_f64(gx)
        gy_array = _as_contiguous_f64(gy)
        gz_array = _as_contiguous_f64(gz)
        boundary_array = _as_contiguous_f64(boundary)
        vector_array = _as_contiguous_f64(vector)
        node_count = self._validate_grid_arrays(
            lc, r, c, gx_array, gy_array, gz_array, boundary_array, vector_array
        )
        result = self._validate_output_buffer(
            out, node_count, np.float64, shape=vector_array.shape
        )
        status = self._apply_fn(
            lc,
            r,
            c,
            self._pointer(gx_array),
            self._pointer(gy_array),
            self._pointer(gz_array),
            self._pointer(boundary_array),
            self._pointer(vector_array),
            self._pointer(result),
        )
        if status != 0:
            raise RuntimeError(f"Native structured operator failed ({status}).")
        return result

    def damped_jacobi(
        self,
        layer_count,
        rows,
        cols,
        gx,
        gy,
        gz,
        diag_mass,
        omega_inv_diag,
        rhs,
        value,
        iterations,
        zero_init=False,
        scratch=None,
    ):
        """Run damped Jacobi smoothing and return the updated contiguous float64 array."""
        if not self.has_mg:
            raise RuntimeError("Native multigrid kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        n_iters = int(iterations)
        z_init = 1 if zero_init else 0
        if n_iters < 0:
            raise ValueError("iterations must be non-negative.")

        gx_array = _as_contiguous_f64(gx)
        gy_array = _as_contiguous_f64(gy)
        gz_array = _as_contiguous_f64(gz)
        diag_mass_array = _as_contiguous_f64(diag_mass)
        omega_inv_array = _as_contiguous_f64(omega_inv_diag)
        rhs_array = _as_contiguous_f64(rhs)

        if value is None:
            if not z_init:
                raise ValueError("value cannot be None when zero_init is False.")
            value_array = np.empty_like(rhs_array)
        else:
            value_array = _as_contiguous_f64(value)

        node_count = self._validate_grid_arrays(
            lc,
            r,
            c,
            gx_array,
            gy_array,
            gz_array,
            diag_mass_array,
            omega_inv_array,
            rhs_array,
            value_array,
        )
        scratch_buf = (
            self._get_scratch(node_count)
            if scratch is None
            else self._validate_scratch_buffer(scratch, node_count, np.float64)
        )
        status = self._damped_jacobi_fn(
            lc,
            r,
            c,
            self._pointer(gx_array),
            self._pointer(gy_array),
            self._pointer(gz_array),
            self._pointer(diag_mass_array),
            self._pointer(omega_inv_array),
            self._pointer(rhs_array),
            self._pointer(value_array),
            self._pointer(scratch_buf),
            n_iters,
            z_init,
        )
        if status != 0:
            raise RuntimeError(f"Native damped Jacobi failed ({status}).")
        return value_array

    def residual_restrict_2x2(
        self,
        layer_count,
        rows,
        cols,
        gx,
        gy,
        gz,
        diag_mass,
        rhs,
        value,
        out=None,
    ):
        """Compute ``r = rhs - A(value)`` and 2x2-restrict into a flat float64 array."""
        if not self.has_mg:
            raise RuntimeError("Native multigrid kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        gx_array = _as_contiguous_f64(gx)
        gy_array = _as_contiguous_f64(gy)
        gz_array = _as_contiguous_f64(gz)
        diag_mass_array = _as_contiguous_f64(diag_mass)
        rhs_array = _as_contiguous_f64(rhs)
        value_array = _as_contiguous_f64(value)
        self._validate_grid_arrays(
            lc,
            r,
            c,
            gx_array,
            gy_array,
            gz_array,
            diag_mass_array,
            rhs_array,
            value_array,
        )
        coarse_size = lc * ((r + 1) // 2) * ((c + 1) // 2)
        coarse_rhs = self._validate_output_buffer(out, coarse_size, np.float64)
        status = self._residual_restrict_fn(
            lc,
            r,
            c,
            self._pointer(gx_array),
            self._pointer(gy_array),
            self._pointer(gz_array),
            self._pointer(diag_mass_array),
            self._pointer(rhs_array),
            self._pointer(value_array),
            self._pointer(coarse_rhs),
        )
        if status != 0:
            raise RuntimeError(f"Native residual restriction failed ({status}).")
        return coarse_rhs

    def prolong_add_2x2(self, layer_count, rows, cols, coarse_correction, value):
        """In-place add piecewise-constant 2x2 prolongation into ``value``."""
        if not self.has_mg:
            raise RuntimeError("Native multigrid kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        if lc <= 0 or r <= 0 or c <= 0:
            raise RuntimeError("Invalid structured grid dimensions.")
        if not isinstance(value, np.ndarray) or not value.flags.writeable:
            raise ValueError("value must be a writable numpy.ndarray.")

        coarse_array = _as_contiguous_f64(coarse_correction)
        expected_coarse = lc * ((r + 1) // 2) * ((c + 1) // 2)
        expected_fine = lc * r * c
        if coarse_array.size != expected_coarse:
            raise RuntimeError("Invalid coarse_correction array size.")
        if value.size != expected_fine:
            raise RuntimeError("Invalid fine value array size.")

        direct = value.dtype == np.float64 and value.flags.c_contiguous
        target = value if direct else np.ascontiguousarray(value, dtype=np.float64)
        status = self._prolong_add_fn(
            lc,
            r,
            c,
            self._pointer(coarse_array),
            self._pointer(target),
        )
        if status != 0:
            raise RuntimeError(f"Native prolongation failed ({status}).")
        if not direct:
            value[...] = target.reshape(value.shape)

    def apply_compact(
        self,
        layer_count,
        rows,
        cols,
        copper_mask,
        via_enh,
        hs_mask,
        gx_lut,
        gy_lut,
        gz_scale,
        cap_lut,
        pad_cap_cell,
        top_diag,
        bot_air_diag,
        bot_pad_diag,
        scale,
        vector,
        out=None,
    ):
        """Apply the compact Level-0 float64 operator and return the result array."""
        if not self.has_compact:
            raise RuntimeError("Native compact kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        cm_array = _as_contiguous_u8(copper_mask)
        ve_array = None if via_enh is None else _as_contiguous_f32(via_enh)
        hs_array = _as_contiguous_u8(hs_mask)
        gx_lut_array = _as_contiguous_f64(gx_lut)
        gy_lut_array = _as_contiguous_f64(gy_lut)
        gz_scale_array = None if gz_scale is None else _as_contiguous_f64(gz_scale)
        cap_lut_array = _as_contiguous_f64(cap_lut)
        vector_array = _as_contiguous_f64(vector)

        node_count = self._validate_compact_arrays(
            lc,
            r,
            c,
            cm_array,
            ve_array,
            hs_array,
            gx_lut_array,
            gy_lut_array,
            gz_scale_array,
            cap_lut_array,
            vector_array,
        )
        result = self._validate_output_buffer(
            out, node_count, np.float64, shape=vector_array.shape
        )
        status = self._apply_compact_fn(
            lc,
            r,
            c,
            self._u8_pointer(cm_array),
            self._f32_pointer(ve_array),
            self._u8_pointer(hs_array),
            self._pointer(gx_lut_array),
            self._pointer(gy_lut_array),
            self._pointer(gz_scale_array),
            self._pointer(cap_lut_array),
            float(pad_cap_cell),
            float(top_diag),
            float(bot_air_diag),
            float(bot_pad_diag),
            float(scale),
            self._pointer(vector_array),
            self._pointer(result),
        )
        if status != 0:
            raise RuntimeError(f"Native compact operator failed ({status}).")
        return result

    def damped_jacobi_compact_f32(
        self,
        layer_count,
        rows,
        cols,
        copper_mask,
        via_enh,
        hs_mask,
        gx_lut,
        gy_lut,
        gz_scale,
        cap_lut,
        pad_cap_cell,
        top_diag,
        bot_air_diag,
        bot_pad_diag,
        scale,
        omega,
        rhs,
        value,
        iterations,
        zero_init=False,
        scratch=None,
    ):
        """Run compact Level-0 float32 damped Jacobi smoothing."""
        if not self.has_compact:
            raise RuntimeError("Native compact kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        n_iters = int(iterations)
        z_init = 1 if zero_init else 0
        if n_iters < 0:
            raise ValueError("iterations must be non-negative.")

        cm_array = _as_contiguous_u8(copper_mask)
        ve_array = None if via_enh is None else _as_contiguous_f32(via_enh)
        hs_array = _as_contiguous_u8(hs_mask)
        gx_lut_array = _as_contiguous_f64(gx_lut)
        gy_lut_array = _as_contiguous_f64(gy_lut)
        gz_scale_array = None if gz_scale is None else _as_contiguous_f64(gz_scale)
        cap_lut_array = _as_contiguous_f64(cap_lut)
        rhs_array = _as_contiguous_f32(rhs)

        if value is None:
            if not z_init:
                raise ValueError("value cannot be None when zero_init is False.")
            value_array = np.empty_like(rhs_array)
        else:
            value_array = _as_contiguous_f32(value)
            if not value_array.flags.writeable:
                raise ValueError("value must be writable.")

        node_count = self._validate_compact_arrays(
            lc,
            r,
            c,
            cm_array,
            ve_array,
            hs_array,
            gx_lut_array,
            gy_lut_array,
            gz_scale_array,
            cap_lut_array,
            rhs_array,
            value_array,
        )
        scratch_buf = (
            self._get_scratch_f32(node_count)
            if scratch is None
            else self._validate_scratch_buffer(scratch, node_count, np.float32)
        )
        status = self._damped_jacobi_compact_f32_fn(
            lc,
            r,
            c,
            self._u8_pointer(cm_array),
            self._f32_pointer(ve_array),
            self._u8_pointer(hs_array),
            self._pointer(gx_lut_array),
            self._pointer(gy_lut_array),
            self._pointer(gz_scale_array),
            self._pointer(cap_lut_array),
            float(pad_cap_cell),
            float(top_diag),
            float(bot_air_diag),
            float(bot_pad_diag),
            float(scale),
            float(omega),
            self._f32_pointer(rhs_array),
            self._f32_pointer(value_array),
            self._f32_pointer(scratch_buf),
            n_iters,
            z_init,
        )
        if status != 0:
            raise RuntimeError(f"Native compact damped Jacobi failed ({status}).")
        return value_array

    def residual_restrict_2x2_compact_f32(
        self,
        layer_count,
        rows,
        cols,
        copper_mask,
        via_enh,
        hs_mask,
        gx_lut,
        gy_lut,
        gz_scale,
        cap_lut,
        pad_cap_cell,
        top_diag,
        bot_air_diag,
        bot_pad_diag,
        scale,
        rhs,
        value,
        out=None,
    ):
        """Compute compact Level-0 float32 residual and 2x2 restriction."""
        if not self.has_compact:
            raise RuntimeError("Native compact kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        cm_array = _as_contiguous_u8(copper_mask)
        ve_array = None if via_enh is None else _as_contiguous_f32(via_enh)
        hs_array = _as_contiguous_u8(hs_mask)
        gx_lut_array = _as_contiguous_f64(gx_lut)
        gy_lut_array = _as_contiguous_f64(gy_lut)
        gz_scale_array = None if gz_scale is None else _as_contiguous_f64(gz_scale)
        cap_lut_array = _as_contiguous_f64(cap_lut)
        rhs_array = _as_contiguous_f32(rhs)
        value_array = _as_contiguous_f32(value)

        self._validate_compact_arrays(
            lc,
            r,
            c,
            cm_array,
            ve_array,
            hs_array,
            gx_lut_array,
            gy_lut_array,
            gz_scale_array,
            cap_lut_array,
            rhs_array,
            value_array,
        )
        coarse_size = lc * ((r + 1) // 2) * ((c + 1) // 2)
        coarse_rhs = self._validate_output_buffer(out, coarse_size, np.float32)
        status = self._residual_restrict_compact_f32_fn(
            lc,
            r,
            c,
            self._u8_pointer(cm_array),
            self._f32_pointer(ve_array),
            self._u8_pointer(hs_array),
            self._pointer(gx_lut_array),
            self._pointer(gy_lut_array),
            self._pointer(gz_scale_array),
            self._pointer(cap_lut_array),
            float(pad_cap_cell),
            float(top_diag),
            float(bot_air_diag),
            float(bot_pad_diag),
            float(scale),
            self._f32_pointer(rhs_array),
            self._f32_pointer(value_array),
            self._f32_pointer(coarse_rhs),
        )
        if status != 0:
            raise RuntimeError(f"Native compact residual restriction failed ({status}).")
        return coarse_rhs

    def coarsen_compact_to_f32(
        self,
        layer_count,
        rows,
        cols,
        copper_mask,
        via_enh,
        hs_mask,
        gx_lut,
        gy_lut,
        gz_scale,
        cap_lut,
        pad_cap_cell,
        top_diag,
        bot_air_diag,
        bot_pad_diag,
    ):
        """Coarsen compact Level-0 physics directly into Level-1 float32 arrays."""
        if not self.has_compact:
            raise RuntimeError("Native compact kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        cm_array = _as_contiguous_u8(copper_mask)
        ve_array = None if via_enh is None else _as_contiguous_f32(via_enh)
        hs_array = _as_contiguous_u8(hs_mask)
        gx_lut_array = _as_contiguous_f64(gx_lut)
        gy_lut_array = _as_contiguous_f64(gy_lut)
        gz_scale_array = None if gz_scale is None else _as_contiguous_f64(gz_scale)
        cap_lut_array = _as_contiguous_f64(cap_lut)

        self._validate_compact_arrays(
            lc,
            r,
            c,
            cm_array,
            ve_array,
            hs_array,
            gx_lut_array,
            gy_lut_array,
            gz_scale_array,
            cap_lut_array,
        )
        coarse_rows = (r + 1) // 2
        coarse_cols = (c + 1) // 2
        coarse_nodes = lc * coarse_rows * coarse_cols

        gx_c = np.empty((lc, coarse_rows, max(coarse_cols - 1, 0)), dtype=np.float32)
        gy_c = np.empty((lc, max(coarse_rows - 1, 0), coarse_cols), dtype=np.float32)
        gz_c = np.empty((max(lc - 1, 0), coarse_rows, coarse_cols), dtype=np.float32)
        boundary_c = np.empty(coarse_nodes, dtype=np.float32)
        stiffness_diag_c = np.empty(coarse_nodes, dtype=np.float32)
        cap_c = np.empty(coarse_nodes, dtype=np.float32)

        status = self._coarsen_compact_to_f32_fn(
            lc,
            r,
            c,
            self._u8_pointer(cm_array),
            self._f32_pointer(ve_array),
            self._u8_pointer(hs_array),
            self._pointer(gx_lut_array),
            self._pointer(gy_lut_array),
            self._pointer(gz_scale_array),
            self._pointer(cap_lut_array),
            float(pad_cap_cell),
            float(top_diag),
            float(bot_air_diag),
            float(bot_pad_diag),
            self._f32_pointer(gx_c),
            self._f32_pointer(gy_c),
            self._f32_pointer(gz_c),
            self._f32_pointer(boundary_c),
            self._f32_pointer(stiffness_diag_c),
            self._f32_pointer(cap_c),
        )
        if status != 0:
            raise RuntimeError(f"Native compact coarsening failed ({status}).")
        return gx_c, gy_c, gz_c, boundary_c, stiffness_diag_c, cap_c

    def damped_jacobi_f32(
        self,
        layer_count,
        rows,
        cols,
        gx,
        gy,
        gz,
        diag_mass,
        omega_inv_diag,
        rhs,
        value,
        iterations,
        zero_init=False,
        scratch=None,
    ):
        """Run float32 damped Jacobi smoothing and return the updated array."""
        if not self.has_compact:
            raise RuntimeError("Native compact kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        n_iters = int(iterations)
        z_init = 1 if zero_init else 0
        if n_iters < 0:
            raise ValueError("iterations must be non-negative.")

        gx_array = _as_contiguous_f32(gx)
        gy_array = _as_contiguous_f32(gy)
        gz_array = _as_contiguous_f32(gz)
        diag_mass_array = _as_contiguous_f32(diag_mass)
        omega_inv_array = _as_contiguous_f32(omega_inv_diag)
        rhs_array = _as_contiguous_f32(rhs)

        if value is None:
            if not z_init:
                raise ValueError("value cannot be None when zero_init is False.")
            value_array = np.empty_like(rhs_array)
        else:
            value_array = _as_contiguous_f32(value)
            if not value_array.flags.writeable:
                raise ValueError("value must be writable.")

        node_count = self._validate_grid_arrays(
            lc,
            r,
            c,
            gx_array,
            gy_array,
            gz_array,
            diag_mass_array,
            omega_inv_array,
            rhs_array,
            value_array,
        )
        scratch_buf = (
            self._get_scratch_f32(node_count)
            if scratch is None
            else self._validate_scratch_buffer(scratch, node_count, np.float32)
        )
        status = self._damped_jacobi_f32_fn(
            lc,
            r,
            c,
            self._f32_pointer(gx_array),
            self._f32_pointer(gy_array),
            self._f32_pointer(gz_array),
            self._f32_pointer(diag_mass_array),
            self._f32_pointer(omega_inv_array),
            self._f32_pointer(rhs_array),
            self._f32_pointer(value_array),
            self._f32_pointer(scratch_buf),
            n_iters,
            z_init,
        )
        if status != 0:
            raise RuntimeError(f"Native float32 damped Jacobi failed ({status}).")
        return value_array

    def residual_restrict_2x2_f32(
        self,
        layer_count,
        rows,
        cols,
        gx,
        gy,
        gz,
        diag_mass,
        rhs,
        value,
        out=None,
    ):
        """Compute float32 ``r = rhs - A(value)`` and 2x2-restrict into float32."""
        if not self.has_compact:
            raise RuntimeError("Native compact kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        gx_array = _as_contiguous_f32(gx)
        gy_array = _as_contiguous_f32(gy)
        gz_array = _as_contiguous_f32(gz)
        diag_mass_array = _as_contiguous_f32(diag_mass)
        rhs_array = _as_contiguous_f32(rhs)
        value_array = _as_contiguous_f32(value)
        self._validate_grid_arrays(
            lc,
            r,
            c,
            gx_array,
            gy_array,
            gz_array,
            diag_mass_array,
            rhs_array,
            value_array,
        )
        coarse_size = lc * ((r + 1) // 2) * ((c + 1) // 2)
        coarse_rhs = self._validate_output_buffer(out, coarse_size, np.float32)
        status = self._residual_restrict_f32_fn(
            lc,
            r,
            c,
            self._f32_pointer(gx_array),
            self._f32_pointer(gy_array),
            self._f32_pointer(gz_array),
            self._f32_pointer(diag_mass_array),
            self._f32_pointer(rhs_array),
            self._f32_pointer(value_array),
            self._f32_pointer(coarse_rhs),
        )
        if status != 0:
            raise RuntimeError(f"Native float32 residual restriction failed ({status}).")
        return coarse_rhs

    def prolong_add_2x2_f32(self, layer_count, rows, cols, coarse_correction, value):
        """In-place add float32 piecewise-constant 2x2 prolongation into ``value``."""
        if not self.has_compact:
            raise RuntimeError("Native compact kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        if lc <= 0 or r <= 0 or c <= 0:
            raise RuntimeError("Invalid structured grid dimensions.")
        if not isinstance(value, np.ndarray) or not value.flags.writeable:
            raise ValueError("value must be a writable numpy.ndarray.")

        coarse_array = _as_contiguous_f32(coarse_correction)
        expected_coarse = lc * ((r + 1) // 2) * ((c + 1) // 2)
        expected_fine = lc * r * c
        if coarse_array.size != expected_coarse:
            raise RuntimeError("Invalid coarse_correction array size.")
        if value.size != expected_fine:
            raise RuntimeError("Invalid fine value array size.")

        direct = value.dtype == np.float32 and value.flags.c_contiguous
        target = value if direct else np.ascontiguousarray(value, dtype=np.float32)
        status = self._prolong_add_f32_fn(
            lc,
            r,
            c,
            self._f32_pointer(coarse_array),
            self._f32_pointer(target),
        )
        if status != 0:
            raise RuntimeError(f"Native float32 prolongation failed ({status}).")
        if not direct:
            value[...] = target.reshape(value.shape)

    @staticmethod
    def _validate_writable_c_array(arr, dtype, name):
        if (
            not isinstance(arr, np.ndarray)
            or not arr.flags.writeable
            or not arr.flags.c_contiguous
            or arr.dtype != dtype
        ):
            raise ValueError(
                f"{name} must be a writable C-contiguous {dtype} numpy.ndarray."
            )

    def apply_compact_dot(
        self,
        layer_count,
        rows,
        cols,
        copper_mask,
        via_enh,
        hs_mask,
        gx_lut,
        gy_lut,
        gz_scale,
        cap_lut,
        pad_cap_cell,
        top_diag,
        bot_air_diag,
        bot_pad_diag,
        scale,
        vector,
        out=None,
    ):
        """Apply compact Level-0 float64 operator and return ``(result, dot(vector, result))``."""
        if not self.has_pcg:
            raise RuntimeError("Native v4 PCG kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        cm_array = _as_contiguous_u8(copper_mask)
        ve_array = None if via_enh is None else _as_contiguous_f32(via_enh)
        hs_array = _as_contiguous_u8(hs_mask)
        gx_lut_array = _as_contiguous_f64(gx_lut)
        gy_lut_array = _as_contiguous_f64(gy_lut)
        gz_scale_array = None if gz_scale is None else _as_contiguous_f64(gz_scale)
        cap_lut_array = _as_contiguous_f64(cap_lut)
        vector_array = _as_contiguous_f64(vector)

        node_count = self._validate_compact_arrays(
            lc,
            r,
            c,
            cm_array,
            ve_array,
            hs_array,
            gx_lut_array,
            gy_lut_array,
            gz_scale_array,
            cap_lut_array,
            vector_array,
        )
        result = self._validate_output_buffer(
            out, node_count, np.float64, shape=vector_array.shape
        )
        dot_out = ctypes.c_double()
        status = self._apply_compact_dot_fn(
            lc,
            r,
            c,
            self._u8_pointer(cm_array),
            self._f32_pointer(ve_array),
            self._u8_pointer(hs_array),
            self._pointer(gx_lut_array),
            self._pointer(gy_lut_array),
            self._pointer(gz_scale_array),
            self._pointer(cap_lut_array),
            float(pad_cap_cell),
            float(top_diag),
            float(bot_air_diag),
            float(bot_pad_diag),
            float(scale),
            self._pointer(vector_array),
            self._pointer(result),
            ctypes.byref(dot_out),
        )
        if status != 0:
            raise RuntimeError(f"Native compact operator+dot failed ({status}).")
        return result, float(dot_out.value)

    def pcg_update_xr_norm2(self, x, r, p, ap, alpha):
        """Fused in-place ``x += alpha*p; r -= alpha*ap`` and return ``||r||_2^2``."""
        if not self.has_pcg:
            raise RuntimeError("Native v4 PCG kernels unavailable.")
        self._validate_writable_c_array(x, np.float64, "x")
        self._validate_writable_c_array(r, np.float64, "r")
        p_array = _as_contiguous_f64(p)
        ap_array = _as_contiguous_f64(ap)
        n = x.size
        if r.size != n or p_array.size != n or ap_array.size != n:
            raise RuntimeError("Vector size mismatch.")
        norm2_out = ctypes.c_double()
        status = self._pcg_update_xr_norm2_fn(
            n,
            self._pointer(x),
            self._pointer(r),
            self._pointer(p_array),
            self._pointer(ap_array),
            float(alpha),
            ctypes.byref(norm2_out),
        )
        if status != 0:
            raise RuntimeError(f"Native PCG update_xr_norm2 failed ({status}).")
        return float(norm2_out.value)

    def pcg_update_p(self, p, z, beta):
        """Fused in-place ``p = z + beta * p``."""
        if not self.has_pcg:
            raise RuntimeError("Native v4 PCG kernels unavailable.")
        self._validate_writable_c_array(p, np.float64, "p")
        z_array = _as_contiguous_f64(z)
        n = p.size
        if z_array.size != n:
            raise RuntimeError("Vector size mismatch.")
        status = self._pcg_update_p_fn(
            n,
            self._pointer(p),
            self._pointer(z_array),
            float(beta),
        )
        if status != 0:
            raise RuntimeError(f"Native PCG update_p failed ({status}).")

    def f64_to_f32(self, src, dst):
        """Parallel float64 -> float32 conversion into ``dst``."""
        if not self.has_pcg:
            raise RuntimeError("Native v4 PCG kernels unavailable.")
        self._validate_writable_c_array(dst, np.float32, "dst")
        src_array = _as_contiguous_f64(src)
        n = dst.size
        if src_array.size != n:
            raise RuntimeError("Vector size mismatch.")
        status = self._f64_to_f32_fn(
            n,
            self._pointer(src_array),
            self._f32_pointer(dst),
        )
        if status != 0:
            raise RuntimeError(f"Native f64_to_f32 failed ({status}).")

    def f32_to_f64_dot(self, src, r, dst):
        """Fused float32 -> float64 copy into ``dst`` and return ``dot(r, dst)``."""
        if not self.has_pcg:
            raise RuntimeError("Native v4 PCG kernels unavailable.")
        self._validate_writable_c_array(dst, np.float64, "dst")
        src_array = _as_contiguous_f32(src)
        r_array = _as_contiguous_f64(r)
        n = dst.size
        if src_array.size != n or r_array.size != n:
            raise RuntimeError("Vector size mismatch.")
        dot_out = ctypes.c_double()
        status = self._f32_to_f64_dot_fn(
            n,
            self._f32_pointer(src_array),
            self._pointer(r_array),
            self._pointer(dst),
            ctypes.byref(dot_out),
        )
        if status != 0:
            raise RuntimeError(f"Native f32_to_f64_dot failed ({status}).")
        return float(dot_out.value)

    def dot_f64(self, a, b):
        """Parallel float64 dot product ``dot(a, b)`` (supports ``a is b``)."""
        if not self.has_pcg:
            raise RuntimeError("Native v4 PCG kernels unavailable.")
        a_array = _as_contiguous_f64(a)
        b_array = a_array if b is a else _as_contiguous_f64(b)
        n = a_array.size
        if b_array.size != n:
            raise RuntimeError("Vector size mismatch.")
        dot_out = ctypes.c_double()
        status = self._dot_f64_fn(
            n,
            self._pointer(a_array),
            self._pointer(b_array),
            ctypes.byref(dot_out),
        )
        if status != 0:
            raise RuntimeError(f"Native dot_f64 failed ({status}).")
        return float(dot_out.value)

    def rbgs_zline_compact_f32(
        self,
        layer_count,
        rows,
        cols,
        copper_mask,
        via_enh,
        hs_mask,
        gx_lut,
        gy_lut,
        gz_scale,
        cap_lut,
        pad_cap_cell,
        top_diag,
        bot_air_diag,
        bot_pad_diag,
        scale,
        rhs,
        value,
        steps=1,
        zero_init=False,
        reverse=False,
    ):
        """Run compact Level-0 float32 symmetric Red-Black Z-line Gauss-Seidel in-place."""
        if not self.has_zline:
            raise RuntimeError("Native v5 Z-line kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        n_steps = int(steps)
        z_init = 1 if zero_init else 0
        rev_flag = 1 if reverse else 0
        if n_steps < 0:
            raise ValueError("steps must be non-negative.")

        cm_array = _as_contiguous_u8(copper_mask)
        ve_array = None if via_enh is None else _as_contiguous_f32(via_enh)
        hs_array = _as_contiguous_u8(hs_mask)
        gx_lut_array = _as_contiguous_f64(gx_lut)
        gy_lut_array = _as_contiguous_f64(gy_lut)
        gz_scale_array = None if gz_scale is None else _as_contiguous_f64(gz_scale)
        cap_lut_array = _as_contiguous_f64(cap_lut)
        rhs_array = _as_contiguous_f32(rhs)

        if value is None:
            if not z_init:
                raise ValueError("value cannot be None when zero_init is False.")
            value_array = np.empty_like(rhs_array)
        else:
            value_array = _as_contiguous_f32(value)
            if not value_array.flags.writeable:
                raise ValueError("value must be writable.")

        self._validate_compact_arrays(
            lc,
            r,
            c,
            cm_array,
            ve_array,
            hs_array,
            gx_lut_array,
            gy_lut_array,
            gz_scale_array,
            cap_lut_array,
            rhs_array,
            value_array,
        )
        status = self._rbgs_zline_compact_f32_fn(
            lc,
            r,
            c,
            self._u8_pointer(cm_array),
            self._f32_pointer(ve_array),
            self._u8_pointer(hs_array),
            self._pointer(gx_lut_array),
            self._pointer(gy_lut_array),
            self._pointer(gz_scale_array),
            self._pointer(cap_lut_array),
            float(pad_cap_cell),
            float(top_diag),
            float(bot_air_diag),
            float(bot_pad_diag),
            float(scale),
            self._f32_pointer(rhs_array),
            self._f32_pointer(value_array),
            n_steps,
            z_init,
            rev_flag,
        )
        if status != 0:
            raise RuntimeError(f"Native compact Red-Black Z-line failed ({status}).")
        return value_array

    def rbgs_zline_f32(
        self,
        layer_count,
        rows,
        cols,
        gx,
        gy,
        gz,
        diag_mass,
        rhs,
        value,
        steps=1,
        zero_init=False,
        reverse=False,
    ):
        """Run float32 structured symmetric Red-Black Z-line Gauss-Seidel in-place."""
        if not self.has_zline:
            raise RuntimeError("Native v5 Z-line kernels unavailable.")
        lc = int(layer_count)
        r = int(rows)
        c = int(cols)
        n_steps = int(steps)
        z_init = 1 if zero_init else 0
        rev_flag = 1 if reverse else 0
        if n_steps < 0:
            raise ValueError("steps must be non-negative.")

        gx_array = _as_contiguous_f32(gx)
        gy_array = _as_contiguous_f32(gy)
        gz_array = _as_contiguous_f32(gz)
        diag_mass_array = _as_contiguous_f32(diag_mass)
        rhs_array = _as_contiguous_f32(rhs)

        if value is None:
            if not z_init:
                raise ValueError("value cannot be None when zero_init is False.")
            value_array = np.empty_like(rhs_array)
        else:
            value_array = _as_contiguous_f32(value)
            if not value_array.flags.writeable:
                raise ValueError("value must be writable.")

        self._validate_grid_arrays(
            lc,
            r,
            c,
            gx_array,
            gy_array,
            gz_array,
            diag_mass_array,
            rhs_array,
            value_array,
        )
        status = self._rbgs_zline_f32_fn(
            lc,
            r,
            c,
            self._f32_pointer(gx_array),
            self._f32_pointer(gy_array),
            self._f32_pointer(gz_array),
            self._f32_pointer(diag_mass_array),
            self._f32_pointer(rhs_array),
            self._f32_pointer(value_array),
            n_steps,
            z_init,
            rev_flag,
        )
        if status != 0:
            raise RuntimeError(f"Native float32 Red-Black Z-line failed ({status}).")
        return value_array


    @staticmethod
    def _validate_csr_structure(n, indptr, indices):
        n_rows = int(n)
        if n_rows < 0:
            raise RuntimeError("Invalid CSR row count.")
        indptr_arr = _as_contiguous_i32(indptr)
        if indptr_arr.size != n_rows + 1:
            raise RuntimeError("Invalid CSR indptr array size.")
        nnz = int(indptr_arr[n_rows])
        if nnz < 0:
            raise RuntimeError("Invalid CSR nnz count.")
        indices_arr = _as_contiguous_i32(indices)
        if indices_arr.size < nnz:
            raise RuntimeError("Invalid CSR indices array size.")
        return n_rows, nnz, indptr_arr, indices_arr

    def csr_connected_components(self, n, indptr, indices, labels=None):
        """Compute undirected connected components of a CSR adjacency graph."""
        if not self.has_csr:
            raise RuntimeError("Native v6 CSR kernels unavailable.")
        n_nodes, _, indptr_arr, indices_arr = self._validate_csr_structure(
            n, indptr, indices
        )
        labels_arr = self._validate_output_buffer(labels, n_nodes, np.int32)
        comp_count = self._csr_connected_components_fn(
            n_nodes,
            self._i32_pointer(indptr_arr),
            self._i32_pointer(indices_arr),
            self._i32_pointer(labels_arr),
        )
        if comp_count < 0:
            raise RuntimeError(f"Native CSR connected components failed ({comp_count}).")
        return int(comp_count), labels_arr

    def csr_spmv_f64(self, n, indptr, indices, data, x, out=None):
        """Compute float64 CSR matrix-vector product ``y = A @ x``."""
        if not self.has_csr:
            raise RuntimeError("Native v6 CSR kernels unavailable.")
        n_rows, nnz, indptr_arr, indices_arr = self._validate_csr_structure(
            n, indptr, indices
        )
        data_arr = _as_contiguous_f64(data)
        if data_arr.size < nnz:
            raise RuntimeError("Invalid CSR data array size.")
        x_arr = _as_contiguous_f64(x)
        if nnz > 0 and x_arr.size == 0:
            raise RuntimeError("Invalid x array size.")
        if out is x or out is x_arr:
            raise ValueError("out must not alias x.")
        result = self._validate_output_buffer(out, n_rows, np.float64)
        status = self._csr_spmv_f64_fn(
            n_rows,
            self._i32_pointer(indptr_arr),
            self._i32_pointer(indices_arr),
            self._pointer(data_arr),
            self._pointer(x_arr),
            self._pointer(result),
        )
        if status != 1:
            raise RuntimeError(f"Native CSR SpMV f64 failed ({status}).")
        return result

    def csr_spmv_f32(self, n, indptr, indices, data, x, out=None):
        """Compute float32 CSR matrix-vector product ``y = A @ x``."""
        if not self.has_csr:
            raise RuntimeError("Native v6 CSR kernels unavailable.")
        n_rows, nnz, indptr_arr, indices_arr = self._validate_csr_structure(
            n, indptr, indices
        )
        data_arr = _as_contiguous_f32(data)
        if data_arr.size < nnz:
            raise RuntimeError("Invalid CSR data array size.")
        x_arr = _as_contiguous_f32(x)
        if nnz > 0 and x_arr.size == 0:
            raise RuntimeError("Invalid x array size.")
        if out is x or out is x_arr:
            raise ValueError("out must not alias x.")
        result = self._validate_output_buffer(out, n_rows, np.float32)
        status = self._csr_spmv_f32_fn(
            n_rows,
            self._i32_pointer(indptr_arr),
            self._i32_pointer(indices_arr),
            self._f32_pointer(data_arr),
            self._f32_pointer(x_arr),
            self._f32_pointer(result),
        )
        if status != 1:
            raise RuntimeError(f"Native CSR SpMV f32 failed ({status}).")
        return result

    def csr_jacobi_smooth_f32(
        self,
        n,
        indptr,
        indices,
        data,
        omega_inv_diag,
        rhs,
        x,
        steps=1,
        zero_init=False,
        scratch=None,
    ):
        """Run float32 CSR damped Jacobi smoothing in-place on ``x``."""
        if not self.has_csr:
            raise RuntimeError("Native v6 CSR kernels unavailable.")
        n_steps = int(steps)
        z_init = 1 if zero_init else 0
        if n_steps < 0:
            raise ValueError("steps must be non-negative.")
        n_nodes, nnz, indptr_arr, indices_arr = self._validate_csr_structure(
            n, indptr, indices
        )
        data_arr = _as_contiguous_f32(data)
        if data_arr.size < nnz:
            raise RuntimeError("Invalid CSR data array size.")
        omega_arr = _as_contiguous_f32(omega_inv_diag)
        rhs_arr = _as_contiguous_f32(rhs)
        if omega_arr.size != n_nodes or rhs_arr.size != n_nodes:
            raise RuntimeError("Invalid nodal array size.")

        if x is None:
            if not z_init:
                raise ValueError("x cannot be None when zero_init is False.")
            x_arr = np.empty(n_nodes, dtype=np.float32)
        else:
            x_arr = _as_contiguous_f32(x)
            if not x_arr.flags.writeable:
                raise ValueError("x must be writable.")
            if x_arr.size != n_nodes:
                raise RuntimeError("Invalid x array size.")

        scratch_buf = (
            self._get_scratch_f32(n_nodes)
            if scratch is None
            else self._validate_scratch_buffer(scratch, n_nodes, np.float32)
        )
        status = self._csr_jacobi_smooth_f32_fn(
            n_nodes,
            self._i32_pointer(indptr_arr),
            self._i32_pointer(indices_arr),
            self._f32_pointer(data_arr),
            self._f32_pointer(omega_arr),
            self._f32_pointer(rhs_arr),
            self._f32_pointer(x_arr),
            self._f32_pointer(scratch_buf),
            n_steps,
            z_init,
        )
        if status != 1:
            raise RuntimeError(f"Native CSR Jacobi smoother failed ({status}).")
        return x_arr

    def csr_galerkin_coarsen_f32(
        self,
        n_fine,
        n_coarse,
        f_indptr,
        f_indices,
        f_data,
        agg,
    ):
        """Compute Galerkin coarse CSR ``R @ A @ P`` with ``P[i, agg[i]] = 1``."""
        if not self.has_csr:
            raise RuntimeError("Native v6 CSR kernels unavailable.")
        nf, f_nnz, f_indptr_arr, f_indices_arr = self._validate_csr_structure(
            n_fine, f_indptr, f_indices
        )
        nc = int(n_coarse)
        if nc < 0:
            raise RuntimeError("Invalid coarse node count.")
        f_data_arr = _as_contiguous_f32(f_data)
        if f_data_arr.size < f_nnz:
            raise RuntimeError("Invalid fine CSR data array size.")
        agg_arr = _as_contiguous_i32(agg)
        if agg_arr.size != nf:
            raise RuntimeError("Invalid agg array size.")

        c_indptr = np.empty(nc + 1, dtype=np.int32)
        c_nnz = self._csr_galerkin_coarsen_f32_fn(
            nf,
            nc,
            self._i32_pointer(f_indptr_arr),
            self._i32_pointer(f_indices_arr),
            self._f32_pointer(f_data_arr),
            self._i32_pointer(agg_arr),
            self._i32_pointer(c_indptr),
            None,
            None,
            0,
        )
        if c_nnz < 0:
            raise RuntimeError(f"Native CSR Galerkin count pass failed ({c_nnz}).")
        if c_nnz == 0:
            return (
                c_indptr,
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
            )

        c_indices = np.empty(c_nnz, dtype=np.int32)
        c_data = np.empty(c_nnz, dtype=np.float32)
        filled_nnz = self._csr_galerkin_coarsen_f32_fn(
            nf,
            nc,
            self._i32_pointer(f_indptr_arr),
            self._i32_pointer(f_indices_arr),
            self._f32_pointer(f_data_arr),
            self._i32_pointer(agg_arr),
            self._i32_pointer(c_indptr),
            self._i32_pointer(c_indices),
            self._f32_pointer(c_data),
            int(c_nnz),
        )
        if filled_nnz != c_nnz:
            raise RuntimeError(
                f"Native CSR Galerkin fill pass failed ({filled_nnz} != {c_nnz})."
            )
        return c_indptr, c_indices, c_data


def _candidate_paths():
    override = os.environ.get("THERMALSIM_NATIVE_CORE")
    if override:
        yield Path(override)
    root = Path(__file__).resolve().parent
    names = _library_names()
    for name in names:
        yield root / name
    for name in names:
        yield root / "native" / "bin" / name


def _load_native_core():
    for path in _candidate_paths():
        if not path.is_file():
            continue
        try:
            return NativeCore(path)
        except (OSError, RuntimeError, AttributeError):
            continue
    return None


NATIVE_CORE = _load_native_core()
HAS_NATIVE_CORE = NATIVE_CORE is not None
HAS_NATIVE_MG = bool(NATIVE_CORE is not None and NATIVE_CORE.has_mg)
HAS_NATIVE_COMPACT = bool(NATIVE_CORE is not None and NATIVE_CORE.has_compact)
HAS_NATIVE_PCG = bool(NATIVE_CORE is not None and NATIVE_CORE.has_pcg)
HAS_NATIVE_ZLINE = bool(NATIVE_CORE is not None and NATIVE_CORE.has_zline)
HAS_NATIVE_CSR = bool(NATIVE_CORE is not None and NATIVE_CORE.has_csr)


# Optional extensions. Older bundled libraries continue to use NumPy or
# the existing separate PCG kernels.
_f64_in = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS,ALIGNED")
_f32_in = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS,ALIGNED")
_f64_out = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS,ALIGNED,WRITEABLE")
_mask_out = np.ctypeslib.ndpointer(np.bool_, flags="C_CONTIGUOUS,WRITEABLE")
_library = getattr(NATIVE_CORE, "library", None)
_direction_fn = getattr(_library, "thermalsim_pcg_direction_f32", None)
if _direction_fn is not None:
    _direction_fn.argtypes = [ctypes.c_int64, _f32_in, _f64_in, _f64_out, ctypes.c_double]
    _direction_fn.restype = ctypes.c_double
_polygon_fn = getattr(_library, "thermalsim_fill_polygon", None)
if _polygon_fn is not None:
    _polygon_fn.argtypes = [ctypes.c_int, ctypes.c_int, _f64_in, _f64_in,
                            ctypes.c_int, _f64_in, _mask_out, ctypes.c_int]
    _polygon_fn.restype = ctypes.c_int

HAS_NATIVE_DIRECTION = _direction_fn is not None


def pcg_direction_native(correction, residual, direction, previous):
    """Update a PCG direction from the float32 multigrid result in place."""
    if correction.size != residual.size or direction.size != residual.size:
        raise ValueError("PCG vectors have different sizes")
    return _direction_fn(residual.size, correction, residual, direction, previous)


def fill_polygon_native(target, xs, ys, vertices, value):
    """Try the active-edge scan converter on a contiguous boolean subimage."""
    if (_polygon_fn is None or target.dtype != np.bool_ or not target.flags.c_contiguous
            or target.shape != (len(ys), len(xs)) or vertices.shape != (len(vertices), 2)
            or max(len(ys), len(xs), len(vertices)) >= 2**31
            or not np.isfinite(vertices).all()):
        return False
    return _polygon_fn(len(ys), len(xs), _as_contiguous_f64(xs), _as_contiguous_f64(ys),
                       len(vertices), _as_contiguous_f64(vertices), target, bool(value)) == 0


def clear_native_scratch() -> None:
    """Release any thread-local native scratch buffers held on the current thread."""
    if NATIVE_CORE is not None:
        NATIVE_CORE.clear_scratch()


def apply_structured_native(
    layer_count, rows, cols, gx, gy, gz, boundary, vector, out=None
):
    """Return a native operator result or ``None`` when unavailable."""
    if NATIVE_CORE is None:
        return None
    try:
        return NATIVE_CORE.apply_structured(
            layer_count, rows, cols, gx, gy, gz, boundary, vector, out=out
        )
    except (OSError, RuntimeError, ValueError):
        return None


def damped_jacobi_native(
    layer_count,
    rows,
    cols,
    gx,
    gy,
    gz,
    diag_mass,
    omega_inv_diag,
    rhs,
    value,
    iterations,
    zero_init=False,
    scratch=None,
) -> Optional[np.ndarray]:
    """Run native damped Jacobi smoothing or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_mg:
        return None
    try:
        return NATIVE_CORE.damped_jacobi(
            layer_count,
            rows,
            cols,
            gx,
            gy,
            gz,
            diag_mass,
            omega_inv_diag,
            rhs,
            value,
            iterations,
            zero_init=zero_init,
            scratch=scratch,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def residual_restrict_2x2_native(
    layer_count,
    rows,
    cols,
    gx,
    gy,
    gz,
    diag_mass,
    rhs,
    value,
    out=None,
) -> Optional[np.ndarray]:
    """Compute native fused residual + 2x2 restriction or return ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_mg:
        return None
    try:
        return NATIVE_CORE.residual_restrict_2x2(
            layer_count, rows, cols, gx, gy, gz, diag_mass, rhs, value, out=out
        )
    except (OSError, RuntimeError, ValueError):
        return None


def prolong_add_2x2_native(
    layer_count,
    rows,
    cols,
    coarse_correction,
    value,
) -> bool:
    """In-place add native 2x2 prolongation into ``value``; return success flag."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_mg:
        return False
    try:
        NATIVE_CORE.prolong_add_2x2(
            layer_count, rows, cols, coarse_correction, value
        )
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def apply_compact_native(
    layer_count,
    rows,
    cols,
    copper_mask,
    via_enh,
    hs_mask,
    gx_lut,
    gy_lut,
    gz_scale,
    cap_lut,
    pad_cap_cell,
    top_diag,
    bot_air_diag,
    bot_pad_diag,
    scale,
    vector,
    out=None,
) -> Optional[np.ndarray]:
    """Apply the compact Level-0 float64 operator or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_compact:
        return None
    try:
        return NATIVE_CORE.apply_compact(
            layer_count,
            rows,
            cols,
            copper_mask,
            via_enh,
            hs_mask,
            gx_lut,
            gy_lut,
            gz_scale,
            cap_lut,
            pad_cap_cell,
            top_diag,
            bot_air_diag,
            bot_pad_diag,
            scale,
            vector,
            out=out,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def damped_jacobi_compact_f32_native(
    layer_count,
    rows,
    cols,
    copper_mask,
    via_enh,
    hs_mask,
    gx_lut,
    gy_lut,
    gz_scale,
    cap_lut,
    pad_cap_cell,
    top_diag,
    bot_air_diag,
    bot_pad_diag,
    scale,
    omega,
    rhs,
    value,
    iterations,
    zero_init=False,
    scratch=None,
) -> Optional[np.ndarray]:
    """Run compact Level-0 float32 damped Jacobi or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_compact:
        return None
    try:
        return NATIVE_CORE.damped_jacobi_compact_f32(
            layer_count,
            rows,
            cols,
            copper_mask,
            via_enh,
            hs_mask,
            gx_lut,
            gy_lut,
            gz_scale,
            cap_lut,
            pad_cap_cell,
            top_diag,
            bot_air_diag,
            bot_pad_diag,
            scale,
            omega,
            rhs,
            value,
            iterations,
            zero_init=zero_init,
            scratch=scratch,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def residual_restrict_2x2_compact_f32_native(
    layer_count,
    rows,
    cols,
    copper_mask,
    via_enh,
    hs_mask,
    gx_lut,
    gy_lut,
    gz_scale,
    cap_lut,
    pad_cap_cell,
    top_diag,
    bot_air_diag,
    bot_pad_diag,
    scale,
    rhs,
    value,
    out=None,
) -> Optional[np.ndarray]:
    """Compute compact Level-0 float32 residual + 2x2 restriction or return ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_compact:
        return None
    try:
        return NATIVE_CORE.residual_restrict_2x2_compact_f32(
            layer_count,
            rows,
            cols,
            copper_mask,
            via_enh,
            hs_mask,
            gx_lut,
            gy_lut,
            gz_scale,
            cap_lut,
            pad_cap_cell,
            top_diag,
            bot_air_diag,
            bot_pad_diag,
            scale,
            rhs,
            value,
            out=out,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def coarsen_compact_to_f32_native(
    layer_count,
    rows,
    cols,
    copper_mask,
    via_enh,
    hs_mask,
    gx_lut,
    gy_lut,
    gz_scale,
    cap_lut,
    pad_cap_cell,
    top_diag,
    bot_air_diag,
    bot_pad_diag,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Coarsen compact Level-0 physics into Level-1 float32 arrays or return ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_compact:
        return None
    try:
        return NATIVE_CORE.coarsen_compact_to_f32(
            layer_count,
            rows,
            cols,
            copper_mask,
            via_enh,
            hs_mask,
            gx_lut,
            gy_lut,
            gz_scale,
            cap_lut,
            pad_cap_cell,
            top_diag,
            bot_air_diag,
            bot_pad_diag,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def damped_jacobi_f32_native(
    layer_count,
    rows,
    cols,
    gx,
    gy,
    gz,
    diag_mass,
    omega_inv_diag,
    rhs,
    value,
    iterations,
    zero_init=False,
    scratch=None,
) -> Optional[np.ndarray]:
    """Run coarse-level float32 damped Jacobi or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_compact:
        return None
    try:
        return NATIVE_CORE.damped_jacobi_f32(
            layer_count,
            rows,
            cols,
            gx,
            gy,
            gz,
            diag_mass,
            omega_inv_diag,
            rhs,
            value,
            iterations,
            zero_init=zero_init,
            scratch=scratch,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def residual_restrict_2x2_f32_native(
    layer_count,
    rows,
    cols,
    gx,
    gy,
    gz,
    diag_mass,
    rhs,
    value,
    out=None,
) -> Optional[np.ndarray]:
    """Compute float32 residual + 2x2 restriction or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_compact:
        return None
    try:
        return NATIVE_CORE.residual_restrict_2x2_f32(
            layer_count,
            rows,
            cols,
            gx,
            gy,
            gz,
            diag_mass,
            rhs,
            value,
            out=out,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def prolong_add_2x2_f32_native(
    layer_count,
    rows,
    cols,
    coarse_correction,
    value,
) -> bool:
    """In-place add float32 2x2 prolongation into ``value``; return success flag."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_compact:
        return False
    try:
        NATIVE_CORE.prolong_add_2x2_f32(
            layer_count, rows, cols, coarse_correction, value
        )
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def apply_compact_dot_native(
    layer_count,
    rows,
    cols,
    copper_mask,
    via_enh,
    hs_mask,
    gx_lut,
    gy_lut,
    gz_scale,
    cap_lut,
    pad_cap_cell,
    top_diag,
    bot_air_diag,
    bot_pad_diag,
    scale,
    vector,
    out=None,
) -> Optional[Tuple[np.ndarray, float]]:
    """Apply compact Level-0 operator and return ``(out, dot(vector, out))`` or ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_pcg:
        return None
    try:
        return NATIVE_CORE.apply_compact_dot(
            layer_count,
            rows,
            cols,
            copper_mask,
            via_enh,
            hs_mask,
            gx_lut,
            gy_lut,
            gz_scale,
            cap_lut,
            pad_cap_cell,
            top_diag,
            bot_air_diag,
            bot_pad_diag,
            scale,
            vector,
            out=out,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def pcg_update_xr_norm2_native(x, r, p, ap, alpha) -> Optional[float]:
    """Fused in-place ``x += alpha*p; r -= alpha*ap`` and return ``||r||_2^2`` or ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_pcg:
        return None
    try:
        return NATIVE_CORE.pcg_update_xr_norm2(x, r, p, ap, alpha)
    except (OSError, RuntimeError, ValueError):
        return None


def pcg_update_p_native(p, z, beta) -> bool:
    """Fused in-place ``p = z + beta * p``; return success flag."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_pcg:
        return False
    try:
        NATIVE_CORE.pcg_update_p(p, z, beta)
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def f64_to_f32_native(src, dst) -> bool:
    """Parallel float64 -> float32 copy into ``dst``; return success flag."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_pcg:
        return False
    try:
        NATIVE_CORE.f64_to_f32(src, dst)
        return True
    except (OSError, RuntimeError, ValueError):
        return False


def f32_to_f64_dot_native(src, r, dst) -> Optional[float]:
    """Fused float32 -> float64 copy into ``dst`` and return ``dot(r, dst)`` or ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_pcg:
        return None
    try:
        return NATIVE_CORE.f32_to_f64_dot(src, r, dst)
    except (OSError, RuntimeError, ValueError):
        return None


def dot_f64_native(a, b) -> Optional[float]:
    """Parallel float64 dot product ``dot(a, b)`` or ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_pcg:
        return None
    try:
        return NATIVE_CORE.dot_f64(a, b)
    except (OSError, RuntimeError, ValueError):
        return None


def rbgs_zline_compact_f32_native(
    layer_count,
    rows,
    cols,
    copper_mask,
    via_enh,
    hs_mask,
    gx_lut,
    gy_lut,
    gz_scale,
    cap_lut,
    pad_cap_cell,
    top_diag,
    bot_air_diag,
    bot_pad_diag,
    scale,
    rhs,
    value,
    steps=1,
    zero_init=False,
    reverse=False,
) -> Optional[np.ndarray]:
    """Run compact Level-0 float32 symmetric Red-Black Z-line smoother or return ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_zline:
        return None
    try:
        return NATIVE_CORE.rbgs_zline_compact_f32(
            layer_count,
            rows,
            cols,
            copper_mask,
            via_enh,
            hs_mask,
            gx_lut,
            gy_lut,
            gz_scale,
            cap_lut,
            pad_cap_cell,
            top_diag,
            bot_air_diag,
            bot_pad_diag,
            scale,
            rhs,
            value,
            steps=steps,
            zero_init=zero_init,
            reverse=reverse,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def rbgs_zline_f32_native(
    layer_count,
    rows,
    cols,
    gx,
    gy,
    gz,
    diag_mass,
    rhs,
    value,
    steps=1,
    zero_init=False,
    reverse=False,
) -> Optional[np.ndarray]:
    """Run float32 symmetric Red-Black Z-line smoother or return ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_zline:
        return None
    try:
        return NATIVE_CORE.rbgs_zline_f32(
            layer_count,
            rows,
            cols,
            gx,
            gy,
            gz,
            diag_mass,
            rhs,
            value,
            steps=steps,
            zero_init=zero_init,
            reverse=reverse,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def csr_connected_components_native(
    n, indptr, indices, labels=None
) -> Optional[Tuple[int, np.ndarray]]:
    """Compute CSR undirected connected components or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_csr:
        return None
    try:
        return NATIVE_CORE.csr_connected_components(n, indptr, indices, labels=labels)
    except (OSError, RuntimeError, ValueError):
        return None


def csr_spmv_f64_native(
    n, indptr, indices, data, x, out=None
) -> Optional[np.ndarray]:
    """Compute float64 CSR SpMV ``A @ x`` or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_csr:
        return None
    try:
        return NATIVE_CORE.csr_spmv_f64(n, indptr, indices, data, x, out=out)
    except (OSError, RuntimeError, ValueError):
        return None


def csr_spmv_f32_native(
    n, indptr, indices, data, x, out=None
) -> Optional[np.ndarray]:
    """Compute float32 CSR SpMV ``A @ x`` or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_csr:
        return None
    try:
        return NATIVE_CORE.csr_spmv_f32(n, indptr, indices, data, x, out=out)
    except (OSError, RuntimeError, ValueError):
        return None


def csr_jacobi_smooth_f32_native(
    n,
    indptr,
    indices,
    data,
    omega_inv_diag,
    rhs,
    x,
    steps=1,
    zero_init=False,
    scratch=None,
) -> Optional[np.ndarray]:
    """Run float32 CSR damped Jacobi smoothing or return ``None`` when unavailable."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_csr:
        return None
    try:
        return NATIVE_CORE.csr_jacobi_smooth_f32(
            n,
            indptr,
            indices,
            data,
            omega_inv_diag,
            rhs,
            x,
            steps=steps,
            zero_init=zero_init,
            scratch=scratch,
        )
    except (OSError, RuntimeError, ValueError):
        return None


def csr_galerkin_coarsen_f32_native(
    n_fine,
    n_coarse,
    f_indptr,
    f_indices,
    f_data,
    agg,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute float32 CSR Galerkin coarsening ``R @ A @ P`` or return ``None``."""
    if NATIVE_CORE is None or not NATIVE_CORE.has_csr:
        return None
    try:
        return NATIVE_CORE.csr_galerkin_coarsen_f32(
            n_fine, n_coarse, f_indptr, f_indices, f_data, agg
        )
    except (OSError, RuntimeError, ValueError):
        return None
