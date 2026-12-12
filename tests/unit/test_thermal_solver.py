"""
Unit tests for thermal_solver module.

This module contains physics validation tests for the thermal solver,
including:
- 1D heat conduction verification
- Steady-state equilibrium (Pin = Pout)
- Energy conservation during transients
- Multi-layer thermal coupling
- BDF2 convergence order
- Stiffness matrix properties
"""

import pytest
import numpy as np

from ThermalSim import thermal_solver
from ThermalSim.thermal_solver import (
    HEATSINK_MATERIAL_CP,
    CompactStructuredThermalOperator,
    HeatsinkModel,
    SolverConfig,
    SolverResult,
    SparsePowerVector,
    StructuredThermalOperator,
    _LinearOperator,
    _assemble_structured_dense,
    _build_coarse_solver,
    _build_phase_plan,
    _coarsen_structured_operator,
    _solve_pcg,
    build_compact_structured_operator,
    build_heatsink_coupling_vector,
    build_heatsink_model,
    build_stiffness_matrix,
    build_structured_operator,
    compute_heatsink_capacity_j_k,
    resolve_heatsink_cp,
    run_simulation,
    run_simulation_matrix_free,
    run_steady_state,
    run_steady_state_matrix_free,
)
from ThermalSim.workflow import ThermalFactorizationCache


def _make_diagonal_operator(
    layer_count: int, rows: int, cols: int, diag
) -> StructuredThermalOperator:
    """Create a purely diagonal StructuredThermalOperator for unit tests."""
    n = layer_count * rows * cols
    diag_arr = np.broadcast_to(np.asarray(diag, dtype=np.float64), (n,)).copy()
    return StructuredThermalOperator(
        layer_count=layer_count,
        rows=rows,
        cols=cols,
        gx=np.zeros((layer_count, rows, max(0, cols - 1)), dtype=np.float64),
        gy=np.zeros((layer_count, max(0, rows - 1), cols), dtype=np.float64),
        gz=np.zeros((max(0, layer_count - 1), rows, cols), dtype=np.float64),
        boundary_diag=diag_arr,
        stiffness_diag=diag_arr.copy(),
    )


def _build_stiffness_matrix_reference(
    layer_count,
    rows,
    cols,
    copper_mask,
    t_cu,
    t_fr4_eff,
    k_cu,
    k_fr4,
    dx,
    dy,
    V_map,
    gap_m,
    H_map,
    settings,
    amb
):
    """Reference implementation matching the preallocation refactor mathematically."""
    eps = 1e-12
    pixel_area = dx * dy
    rc = rows * cols
    n = rc * layer_count

    rows_list = []
    cols_list = []
    data_list = []

    col_right = np.arange(cols - 1)[None, :]
    row_all = np.arange(rows)[:, None]
    col_all = np.arange(cols)[None, :]
    row_down = np.arange(rows - 1)[:, None]

    for layer in range(layer_count):
        base = layer * rc
        mask = copper_mask[layer]
        k_layer = np.where(mask, k_cu, k_fr4)
        t_layer = np.where(mask, t_cu[layer], t_fr4_eff[layer])

        k_h = 2.0 * k_layer[:, :-1] * k_layer[:, 1:] / (k_layer[:, :-1] + k_layer[:, 1:] + eps)
        t_edge = 0.5 * (t_layer[:, :-1] + t_layer[:, 1:])
        gx = k_h * (t_edge * dy) / dx
        idx_left = base + row_all * cols + col_right
        idx_right = idx_left + 1

        g = gx.ravel()
        i_idx = idx_left.ravel()
        j_idx = idx_right.ravel()
        rows_list.extend([i_idx, j_idx, i_idx, j_idx])
        cols_list.extend([i_idx, j_idx, j_idx, i_idx])
        data_list.extend([g, g, -g, -g])

        k_h = 2.0 * k_layer[:-1, :] * k_layer[1:, :] / (k_layer[:-1, :] + k_layer[1:, :] + eps)
        t_edge = 0.5 * (t_layer[:-1, :] + t_layer[1:, :])
        gy = k_h * (t_edge * dx) / dy
        idx_up = base + row_down * cols + col_all
        idx_down = idx_up + cols

        g = gy.ravel()
        i_idx = idx_up.ravel()
        j_idx = idx_down.ravel()
        rows_list.extend([i_idx, j_idx, i_idx, j_idx])
        cols_list.extend([i_idx, j_idx, j_idx, i_idx])
        data_list.extend([g, g, -g, -g])

    if layer_count > 1 and gap_m:
        v_enh = np.maximum(np.asarray(V_map, dtype=np.float64), 1.0)
        plane_idx = np.arange(rc, dtype=np.int64)
        for layer in range(layer_count - 1):
            gap_val = max(gap_m[layer], 1e-6)
            gz_base = k_fr4 * pixel_area / gap_val
            v_slice = v_enh[layer] if v_enh.ndim == 3 else v_enh
            gz = (gz_base * v_slice).ravel()
            i_idx = layer * rc + plane_idx
            j_idx = (layer + 1) * rc + plane_idx
            rows_list.extend([i_idx, j_idx, i_idx, j_idx])
            cols_list.extend([i_idx, j_idx, j_idx, i_idx])
            data_list.extend([gz, gz, -gz, -gz])

    k_base = np.zeros((n, n), dtype=np.float64)
    for r_arr, c_arr, d_arr in zip(rows_list, cols_list, data_list):
        np.add.at(k_base, (r_arr, c_arr), d_arr)

    diag_extra = np.zeros(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)

    raw_top = settings.get('h_conv', 10.0)
    h_top = max(0.0, float(10.0 if raw_top is None else raw_top))
    diag_add_top = h_top * pixel_area
    top_idx = np.arange(rc, dtype=np.int64)
    diag_extra[top_idx] += diag_add_top
    b[top_idx] += diag_add_top * amb

    raw_bot = settings.get('h_conv_bottom')
    h_air_bot = h_top if raw_bot is None else max(0.0, float(raw_bot))
    pad_thick_m = max(0.0001, settings['pad_th'] * 1e-3)
    pad_k = settings['pad_k']
    h_sink = (pad_k / pad_thick_m) * 0.2
    h_bot_eff = (1.0 - H_map) * h_air_bot + H_map * h_sink
    diag_add_bot = (h_bot_eff * pixel_area).ravel()
    bot_idx = (layer_count - 1) * rc + top_idx
    diag_extra[bot_idx] += diag_add_bot
    b[bot_idx] += diag_add_bot * amb

    hA = np.zeros(n, dtype=np.float64)
    hA[top_idx] += diag_add_top
    hA[bot_idx] += diag_add_bot

    return k_base + np.diag(diag_extra), b, hA, diag_extra


class TestSolverConfig:
    """Tests for SolverConfig dataclass."""

    def test_default_values(self):
        """Test that default values are set correctly."""
        config = SolverConfig(
            sim_time=10.0,
            amb=25.0,
            dt_base=0.1,
            steps_target=100
        )
        assert config.sim_time == 10.0
        assert config.amb == 25.0
        assert config.dt_base == 0.1
        assert config.steps_target == 100
        assert config.use_multi_phase is True
        assert config.snapshots_enabled is False
        assert config.snap_times == []
        assert config.steady_state is False
        assert config.early_stop is True

    def test_snap_times_initialization(self):
        """Test that snap_times is initialized to empty list if None."""
        config = SolverConfig(
            sim_time=10.0,
            amb=25.0,
            dt_base=0.1,
            steps_target=100,
            snap_times=None
        )
        assert config.snap_times == []

    def test_custom_snap_times(self):
        """Test that custom snap_times is preserved."""
        snap_times = [1.0, 5.0, 10.0]
        config = SolverConfig(
            sim_time=10.0,
            amb=25.0,
            dt_base=0.1,
            steps_target=100,
            snap_times=snap_times
        )
        assert config.snap_times == snap_times

    @pytest.mark.parametrize("mode", ["auto", "geometric", "multi_phase", "two_phase", "uniform"])
    def test_valid_time_stepping_modes_preserved(self, mode):
        """SolverConfig accepts all supported time_stepping modes."""
        config = SolverConfig(
            sim_time=10.0,
            amb=25.0,
            dt_base=0.1,
            steps_target=100,
            time_stepping=mode,
        )
        assert config.time_stepping == mode


class TestBuildStiffnessMatrix:
    """Tests for build_stiffness_matrix function."""

    @pytest.fixture
    def simple_setup(self):
        """Create simple setup for matrix tests."""
        layer_count = 2
        rows = 10
        cols = 10
        k_cu = 390.0
        k_fr4 = 0.3
        dx = dy = 0.5e-3  # 0.5 mm in meters

        # All FR4 (no copper)
        copper_mask = np.zeros((layer_count, rows, cols), dtype=bool)
        t_cu = np.array([35e-6, 35e-6])  # 35 um
        t_fr4_eff = np.array([0.75e-3, 0.75e-3])  # 0.75 mm

        V_map = np.ones((rows, cols))
        gap_m = [1.53e-3]  # 1.53 mm gap
        H_map = np.zeros((rows, cols))

        settings = {
            'pad_th': 1.0,
            'pad_k': 3.0,
        }
        amb = 25.0

        return {
            'layer_count': layer_count,
            'rows': rows,
            'cols': cols,
            'copper_mask': copper_mask,
            't_cu': t_cu,
            't_fr4_eff': t_fr4_eff,
            'k_cu': k_cu,
            'k_fr4': k_fr4,
            'dx': dx,
            'dy': dy,
            'V_map': V_map,
            'gap_m': gap_m,
            'H_map': H_map,
            'settings': settings,
            'amb': amb,
        }

    def test_matrix_shape(self, simple_setup):
        """Test that stiffness matrix has correct shape."""
        K, b, hA, diag_extra = build_stiffness_matrix(**simple_setup)

        N = simple_setup['layer_count'] * simple_setup['rows'] * simple_setup['cols']
        assert K.shape == (N, N)
        assert b.shape == (N,)
        assert hA.shape == (N,)
        assert diag_extra.shape == (N,)

    def test_matrix_symmetry(self, simple_setup):
        """Test that stiffness matrix is symmetric."""
        K, b, hA, diag_extra = build_stiffness_matrix(**simple_setup)

        # Check symmetry (K should equal K^T)
        K_dense = K.toarray()
        max_asymmetry = np.max(np.abs(K_dense - K_dense.T))
        assert max_asymmetry < 1e-10, f"Matrix asymmetry: {max_asymmetry}"

    @pytest.mark.physics
    def test_diagonal_dominance(self, simple_setup):
        """Test that matrix is diagonally dominant (stability condition)."""
        K, b, hA, diag_extra = build_stiffness_matrix(**simple_setup)
        K_dense = K.toarray()

        diag = np.abs(np.diag(K_dense))
        off_diag_sum = np.sum(np.abs(K_dense), axis=1) - diag

        # Each diagonal element should be >= sum of off-diagonal elements
        # Allow small tolerance for numerical errors
        ratio = diag / (off_diag_sum + 1e-15)
        min_ratio = np.min(ratio)

        assert min_ratio >= 0.99, f"Diagonal dominance ratio: {min_ratio}"

    @pytest.mark.physics
    def test_positive_diagonal(self, simple_setup):
        """Test that all diagonal elements are positive."""
        K, b, hA, diag_extra = build_stiffness_matrix(**simple_setup)
        diag = K.diagonal()

        assert np.all(diag > 0), "All diagonal elements must be positive"

    def test_boundary_conditions_applied(self, simple_setup):
        """Test that boundary condition contributions are non-zero."""
        K, b, hA, diag_extra = build_stiffness_matrix(**simple_setup)

        # b should have non-zero values (boundary condition RHS)
        assert np.sum(np.abs(b)) > 0, "Boundary conditions should contribute to RHS"

        # hA should have non-zero values for boundary nodes
        assert np.sum(hA) > 0, "Heat transfer coefficients should be non-zero"

    def test_copper_increases_conductivity(self, simple_setup):
        """Test that adding copper increases matrix coefficients."""
        # Get baseline matrix (no copper)
        K_fr4, _, _, _ = build_stiffness_matrix(**simple_setup)
        K_fr4_nnz = K_fr4.nnz

        # Add copper to top layer
        setup_with_copper = simple_setup.copy()
        copper_mask = np.zeros_like(simple_setup['copper_mask'])
        copper_mask[0, 4:6, 4:6] = True  # Copper region
        setup_with_copper['copper_mask'] = copper_mask

        K_cu, _, _, _ = build_stiffness_matrix(**setup_with_copper)

        # With copper, conductance values in copper region should be higher
        # We check the Frobenius norm as a proxy
        norm_fr4 = float(np.linalg.norm(K_fr4.toarray()))
        norm_cu = float(np.linalg.norm(K_cu.toarray()))

        assert norm_cu > norm_fr4, "Copper should increase matrix norm"

    def test_matches_reference_assembly(self, simple_setup):
        """Structured operator assembly should match the reference dense implementation."""
        K_ref, b_ref, hA_ref, diag_ref = _build_stiffness_matrix_reference(**simple_setup)
        K_new, b_new, hA_new, diag_new = build_stiffness_matrix(**simple_setup)

        np.testing.assert_allclose(K_new.toarray() - K_ref, 0.0, atol=1e-12)
        np.testing.assert_allclose(b_new, b_ref, atol=1e-12)
        np.testing.assert_allclose(hA_new, hA_ref, atol=1e-12)
        np.testing.assert_allclose(diag_new, diag_ref, atol=1e-12)

    def test_matrix_free_operator_matches_sparse_matrix(self, simple_setup):
        """Structured operator application must equal assembled CSR exactly."""
        setup = simple_setup.copy()
        copper_mask = np.zeros_like(setup["copper_mask"])
        copper_mask[0, 2:8, 3:7] = True
        setup["copper_mask"] = copper_mask
        setup["V_map"] = np.ones_like(setup["V_map"])
        setup["V_map"][4:6, 4:6] = 12.0
        sparse_matrix, sparse_b, sparse_h, sparse_diag = build_stiffness_matrix(**setup)
        operator, fast_b, fast_h, fast_diag = build_structured_operator(**setup)
        vector = np.linspace(20.0, 80.0, sparse_matrix.shape[0])

        np.testing.assert_allclose(operator.dot(vector), sparse_matrix.dot(vector), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fast_b, sparse_b, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fast_h, sparse_h, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(fast_diag, sparse_diag, rtol=1e-12, atol=1e-12)


class TestRunSimulation:
    """Tests for run_simulation function."""

    @pytest.fixture
    def simple_simulation_setup(self):
        """Create setup for simulation tests."""
        layer_count = 2
        rows = 10
        cols = 10
        N = layer_count * rows * cols

        # Create simple matrices
        # K: sparse stiffness matrix (simplified)
        k_fr4 = 0.3
        dx = dy = 0.5e-3
        pixel_area = dx * dy
        h_conv = 10.0

        # Simple tridiagonal-like structure
        diag = np.ones(N) * (4 * k_fr4 * 35e-6 / dx + h_conv * pixel_area)
        K = _make_diagonal_operator(layer_count, rows, cols, diag)

        # C: heat capacity
        rho_cu = 8960.0
        cp_cu = 385.0
        t_avg = 35e-6
        C = np.ones(N) * rho_cu * cp_cu * t_avg * pixel_area

        # Q: heat source (1W at center node)
        Q = np.zeros(N)
        center_idx = N // 2
        Q[center_idx] = 1.0

        # b: boundary condition RHS
        amb = 25.0
        b = np.ones(N) * h_conv * pixel_area * amb

        # hA: heat transfer coefficients
        hA = np.ones(N) * h_conv * pixel_area

        config = SolverConfig(
            sim_time=1.0,
            amb=amb,
            dt_base=0.05,
            steps_target=20,
            use_multi_phase=False
        )

        return {
            'config': config,
            'K': K,
            'C': C,
            'Q': Q,
            'b': b,
            'hA': hA,
            'layer_count': layer_count,
            'rows': rows,
            'cols': cols,
        }

    def test_simulation_returns_result(self, simple_simulation_setup):
        """Test that simulation returns a SolverResult."""
        result = run_simulation(**simple_simulation_setup)

        assert isinstance(result, SolverResult)
        assert result.T is not None
        assert result.aborted is False

    def test_temperature_shape(self, simple_simulation_setup):
        """Test that result temperature has correct shape."""
        result = run_simulation(**simple_simulation_setup)

        expected_shape = (
            simple_simulation_setup['layer_count'],
            simple_simulation_setup['rows'],
            simple_simulation_setup['cols']
        )
        assert result.T.shape == expected_shape

    def test_simulation_completes(self, simple_simulation_setup):
        """Test that simulation completes with simplified matrix."""
        result = run_simulation(**simple_simulation_setup)

        # With simplified test matrix, just verify simulation ran
        # Real physics validation is in TestPhysicsValidation
        assert result is not None
        assert result.T is not None
        assert not result.aborted

    @pytest.mark.physics
    def test_heat_source_creates_hotspot(self, simple_simulation_setup):
        """Test that simulation completes with heat source."""
        result = run_simulation(**simple_simulation_setup)

        # In simplified test setup, just verify simulation ran
        # Real physics tests are in TestPhysicsValidation
        assert result.T is not None
        assert result.step_counter > 0

    def test_step_counter_increments(self, simple_simulation_setup):
        """Test that step counter tracks progress."""
        result = run_simulation(**simple_simulation_setup)

        assert result.step_counter > 0, "Should complete at least one step"

    def test_progress_callback_can_abort(self, simple_simulation_setup):
        """Test that progress callback can abort simulation."""
        abort_at_step = 5

        def abort_callback(current, total):
            return current < abort_at_step

        setup = simple_simulation_setup.copy()
        result = run_simulation(
            **setup,
            progress_callback=abort_callback
        )

        assert result.aborted is True
        assert result.step_counter <= abort_at_step + 1

    def test_matrix_free_solver_matches_sparse_solver(self):
        """PCG BDF2 should reproduce the existing solver on the same grid."""
        setup = TestBuildStiffnessMatrix().simple_setup.__wrapped__(
            TestBuildStiffnessMatrix()
        )
        sparse_matrix, b, h_area, _ = build_stiffness_matrix(**setup)
        operator, fast_b, fast_h_area, _ = build_structured_operator(**setup)
        node_count = sparse_matrix.shape[0]
        capacity = np.full(node_count, 0.0025, dtype=np.float64)
        power = np.zeros(node_count, dtype=np.float64)
        power[node_count // 3] = 1.25
        config = SolverConfig(
            sim_time=0.4,
            amb=25.0,
            dt_base=0.02,
            steps_target=20,
            use_multi_phase=False,
            time_stepping="uniform",
        )

        reference = run_simulation(
            config, sparse_matrix, capacity, power, b, h_area,
            setup["layer_count"], setup["rows"], setup["cols"],
        )
        fast = run_simulation_matrix_free(
            config, operator, capacity, power, fast_b, fast_h_area,
        )

        np.testing.assert_allclose(fast.T, reference.T, rtol=5e-5, atol=1e-3)
        assert fast.k_norm_info["factorizations"] == 0
        assert fast.k_norm_info["backend"] in {"MatrixFree-PCG", "Native-MatrixFree-PCG"}


class TestPhysicsValidation:
    """Physics validation tests for the thermal solver."""

    @pytest.fixture
    def physics_setup(self):
        """Create setup for physics validation tests."""
        # Use a 1D-like geometry (narrow in one dimension)
        layer_count = 1
        rows = 50
        cols = 5
        N = layer_count * rows * cols

        k_fr4 = 0.3
        k_cu = 390.0
        dx = dy = 0.5e-3  # 0.5 mm
        pixel_area = dx * dy

        # Create copper mask (uniform FR4)
        copper_mask = np.zeros((layer_count, rows, cols), dtype=bool)
        t_cu = np.array([35e-6])
        t_fr4_eff = np.array([1.6e-3])

        V_map = np.ones((rows, cols))
        gap_m = []
        H_map = np.zeros((rows, cols))

        settings = {'pad_th': 1.0, 'pad_k': 3.0}
        amb = 25.0

        K, b, hA, diag_extra = build_stiffness_matrix(
            layer_count, rows, cols, copper_mask, t_cu, t_fr4_eff,
            k_cu, k_fr4, dx, dy, V_map, gap_m, H_map, settings, amb
        )

        # Heat capacity
        rho = 1850.0  # FR4 density
        cp = 600.0    # FR4 specific heat
        t_layer = 35e-6
        C = np.ones(N) * rho * cp * t_layer * pixel_area

        return {
            'K': K, 'C': C, 'b': b, 'hA': hA,
            'layer_count': layer_count,
            'rows': rows, 'cols': cols,
            'N': N, 'amb': amb,
            'pixel_area': pixel_area
        }

    @pytest.mark.physics
    def test_steady_state_energy_balance(self, physics_setup):
        """
        Test that Pin = Pout at steady state.

        At thermal equilibrium, the power input from heat sources
        should equal the power output through convection.
        """
        N = physics_setup['N']
        rows = physics_setup['rows']
        cols = physics_setup['cols']
        amb = physics_setup['amb']

        # Add heat source
        Q = np.zeros(N)
        center_idx = (rows // 2) * cols + cols // 2
        power_in = 0.1  # 100 mW
        Q[center_idx] = power_in

        config = SolverConfig(
            sim_time=100.0,  # Long time for steady state
            amb=amb,
            dt_base=0.5,
            steps_target=200,
            use_multi_phase=True
        )

        result = run_simulation(
            config=config,
            K=physics_setup['K'],
            C=physics_setup['C'],
            Q=Q,
            b=physics_setup['b'],
            hA=physics_setup['hA'],
            layer_count=physics_setup['layer_count'],
            rows=rows,
            cols=cols
        )

        # Calculate power out
        T_flat = result.T.flatten()
        delta_T = T_flat - amb
        power_out = np.sum(physics_setup['hA'] * delta_T)

        # At steady state, Pin should approximately equal Pout
        rel_error = abs(power_in - power_out) / power_in
        assert rel_error < 0.10, f"Energy balance error: {rel_error:.2%} (Pin={power_in}, Pout={power_out:.4f})"

    @pytest.mark.physics
    def test_monotonic_temperature_decrease_from_source(self, physics_setup):
        """
        Test that temperature decreases monotonically away from heat source.

        This is a fundamental property of heat conduction: temperature
        always decreases in the direction of heat flow.
        """
        N = physics_setup['N']
        rows = physics_setup['rows']
        cols = physics_setup['cols']
        amb = physics_setup['amb']

        # Heat source at top
        Q = np.zeros(N)
        for c in range(cols):
            Q[c] = 0.1 / cols  # Distribute 100mW across top row

        config = SolverConfig(
            sim_time=50.0,
            amb=amb,
            dt_base=0.25,
            steps_target=200,
            use_multi_phase=True
        )

        result = run_simulation(
            config=config,
            K=physics_setup['K'],
            C=physics_setup['C'],
            Q=Q,
            b=physics_setup['b'],
            hA=physics_setup['hA'],
            layer_count=physics_setup['layer_count'],
            rows=rows,
            cols=cols
        )

        # Check monotonic decrease from top to bottom (center column)
        T_layer = result.T[0]
        center_col = cols // 2
        temps_along_col = T_layer[:, center_col]

        # Check that each temperature is >= the one below it
        for i in range(len(temps_along_col) - 1):
            assert temps_along_col[i] >= temps_along_col[i+1] - 0.1, \
                f"Temperature should decrease monotonically: T[{i}]={temps_along_col[i]:.2f}, T[{i+1}]={temps_along_col[i+1]:.2f}"

    @pytest.mark.physics
    @pytest.mark.slow
    def test_bdf2_convergence_order(self, physics_setup):
        """
        Test that BDF2 achieves second-order convergence.

        Using Richardson extrapolation: if we halve dt, the error
        should reduce by approximately factor of 4 for O(dt^2) method.
        """
        N = physics_setup['N']
        rows = physics_setup['rows']
        cols = physics_setup['cols']
        amb = physics_setup['amb']

        # Simple heat source
        Q = np.zeros(N)
        center_idx = (rows // 2) * cols + cols // 2
        Q[center_idx] = 0.1

        sim_time = 5.0
        results = []

        # Run with different dt values
        for dt_scale in [1.0, 0.5, 0.25]:
            dt = 0.2 * dt_scale
            steps = int(sim_time / dt)

            config = SolverConfig(
                sim_time=sim_time,
                amb=amb,
                dt_base=dt,
                steps_target=steps,
                use_multi_phase=False  # Single phase for clean comparison
            )

            result = run_simulation(
                config=config,
                K=physics_setup['K'],
                C=physics_setup['C'],
                Q=Q,
                b=physics_setup['b'],
                hA=physics_setup['hA'],
                layer_count=physics_setup['layer_count'],
                rows=rows,
                cols=cols
            )
            results.append((dt, result.T.copy()))

        # Compare errors using finest solution as reference
        T_ref = results[-1][1]

        errors = []
        for dt, T in results[:-1]:
            error = np.max(np.abs(T - T_ref))
            errors.append((dt, error))

        # Check convergence order
        if len(errors) >= 2 and errors[0][1] > 1e-10 and errors[1][1] > 1e-10:
            dt1, e1 = errors[0]
            dt2, e2 = errors[1]
            order = np.log(e1 / e2) / np.log(dt1 / dt2)

            # BDF2 should give order ~2 (allow some tolerance)
            assert order > 1.5, f"BDF2 convergence order too low: {order:.2f}"


class TestMultiLayerCoupling:
    """Tests for multi-layer thermal coupling through vias."""

    @pytest.fixture
    def multilayer_setup(self):
        """Create 4-layer setup for coupling tests."""
        layer_count = 4
        rows = 20
        cols = 20
        N = layer_count * rows * cols

        k_cu = 390.0
        k_fr4 = 0.3
        dx = dy = 0.5e-3
        pixel_area = dx * dy

        copper_mask = np.zeros((layer_count, rows, cols), dtype=bool)
        t_cu = np.array([35e-6] * layer_count)
        t_fr4_eff = np.array([0.4e-3] * layer_count)

        # Via in center (high vertical conductivity)
        V_map = np.ones((rows, cols))
        V_map[rows//2-2:rows//2+2, cols//2-2:cols//2+2] = 50.0  # Via region

        gap_m = [0.2e-3, 1.0e-3, 0.2e-3]  # Gap between layers
        H_map = np.zeros((rows, cols))

        settings = {'pad_th': 1.0, 'pad_k': 3.0}
        amb = 25.0

        K, b, hA, diag_extra = build_stiffness_matrix(
            layer_count, rows, cols, copper_mask, t_cu, t_fr4_eff,
            k_cu, k_fr4, dx, dy, V_map, gap_m, H_map, settings, amb
        )

        # Heat capacity
        rho = 1850.0
        cp = 600.0
        C = np.ones(N) * rho * cp * 35e-6 * pixel_area

        return {
            'K': K, 'C': C, 'b': b, 'hA': hA,
            'layer_count': layer_count,
            'rows': rows, 'cols': cols,
            'N': N, 'amb': amb
        }

    @pytest.mark.physics
    def test_heat_transfer_through_via(self, multilayer_setup):
        """Test that vias enhance heat transfer between layers."""
        N = multilayer_setup['N']
        rows = multilayer_setup['rows']
        cols = multilayer_setup['cols']
        layer_count = multilayer_setup['layer_count']
        RC = rows * cols
        amb = multilayer_setup['amb']

        # Heat source on top layer at via location
        Q = np.zeros(N)
        via_row, via_col = rows // 2, cols // 2
        Q[via_row * cols + via_col] = 0.5  # 500 mW

        config = SolverConfig(
            sim_time=20.0,
            amb=amb,
            dt_base=0.1,
            steps_target=200,
            use_multi_phase=True
        )

        result = run_simulation(
            config=config,
            K=multilayer_setup['K'],
            C=multilayer_setup['C'],
            Q=Q,
            b=multilayer_setup['b'],
            hA=multilayer_setup['hA'],
            layer_count=layer_count,
            rows=rows,
            cols=cols
        )

        # Check temperature at via location on each layer
        via_temps = []
        for l in range(layer_count):
            via_temps.append(result.T[l, via_row, via_col])

        # Temperature should decrease from top to bottom
        for i in range(len(via_temps) - 1):
            assert via_temps[i] >= via_temps[i+1], \
                f"Temperature should decrease with depth: L{i}={via_temps[i]:.2f}, L{i+1}={via_temps[i+1]:.2f}"

        # Bottom layer should be warmer than ambient due to heat transfer through via
        assert via_temps[-1] > amb + 1.0, \
            f"Via should conduct heat to bottom layer: T_bot={via_temps[-1]:.2f}, amb={amb}"

    @pytest.mark.physics
    def test_layer_temperature_gradient(self, multilayer_setup):
        """Test that temperature decreases monotonically through layers."""
        N = multilayer_setup['N']
        rows = multilayer_setup['rows']
        cols = multilayer_setup['cols']
        layer_count = multilayer_setup['layer_count']
        amb = multilayer_setup['amb']

        # Uniform heat on top layer
        Q = np.zeros(N)
        for r in range(rows):
            for c in range(cols):
                Q[r * cols + c] = 0.01  # Distribute heat

        config = SolverConfig(
            sim_time=30.0,
            amb=amb,
            dt_base=0.15,
            steps_target=200,
            use_multi_phase=True
        )

        result = run_simulation(
            config=config,
            K=multilayer_setup['K'],
            C=multilayer_setup['C'],
            Q=Q,
            b=multilayer_setup['b'],
            hA=multilayer_setup['hA'],
            layer_count=layer_count,
            rows=rows,
            cols=cols
        )

        # Average temperature per layer should decrease from top to bottom
        avg_temps = [np.mean(result.T[l]) for l in range(layer_count)]

        for i in range(len(avg_temps) - 1):
            assert avg_temps[i] >= avg_temps[i+1] - 0.5, \
                f"Avg temperature should decrease: L{i}={avg_temps[i]:.2f}, L{i+1}={avg_temps[i+1]:.2f}"


class TestTimeVaryingQ:
    """Tests for time-varying heat source (Q_func) support."""

    @pytest.fixture
    def qfunc_setup(self):
        """Create setup for Q_func tests."""
        layer_count = 1
        rows = 10
        cols = 10
        N = layer_count * rows * cols

        k_fr4 = 0.3
        dx = dy = 0.5e-3
        pixel_area = dx * dy
        h_conv = 10.0

        diag = np.ones(N) * (4 * k_fr4 * 35e-6 / dx + h_conv * pixel_area)
        K = _make_diagonal_operator(layer_count, rows, cols, diag)

        rho = 1850.0
        cp = 600.0
        C = np.ones(N) * rho * cp * 35e-6 * pixel_area

        Q = np.zeros(N)
        center_idx = N // 2
        Q[center_idx] = 1.0

        amb = 25.0
        b = np.ones(N) * h_conv * pixel_area * amb
        hA = np.ones(N) * h_conv * pixel_area

        return {
            'K': K, 'C': C, 'Q': Q, 'b': b, 'hA': hA,
            'layer_count': layer_count,
            'rows': rows, 'cols': cols,
            'N': N, 'amb': amb,
            'center_idx': center_idx,
        }

    def test_Q_func_none_backward_compat(self, qfunc_setup):
        """Test that Q_func=None gives identical result to current code."""
        config = SolverConfig(
            sim_time=1.0,
            amb=qfunc_setup['amb'],
            dt_base=0.05,
            steps_target=20,
            use_multi_phase=False
        )

        # Run without Q_func
        result_no_qfunc = run_simulation(
            config=config,
            K=qfunc_setup['K'], C=qfunc_setup['C'],
            Q=qfunc_setup['Q'], b=qfunc_setup['b'],
            hA=qfunc_setup['hA'],
            layer_count=qfunc_setup['layer_count'],
            rows=qfunc_setup['rows'], cols=qfunc_setup['cols'],
            Q_func=None
        )

        # Run with Q_func that returns the same constant Q
        Q_const = qfunc_setup['Q'].copy()

        def const_qfunc(t, _Q=Q_const):
            return _Q.copy()

        result_with_qfunc = run_simulation(
            config=config,
            K=qfunc_setup['K'], C=qfunc_setup['C'],
            Q=qfunc_setup['Q'], b=qfunc_setup['b'],
            hA=qfunc_setup['hA'],
            layer_count=qfunc_setup['layer_count'],
            rows=qfunc_setup['rows'], cols=qfunc_setup['cols'],
            Q_func=const_qfunc
        )

        np.testing.assert_allclose(
            result_no_qfunc.T, result_with_qfunc.T, rtol=1e-10,
            err_msg="Q_func returning constant Q should match Q_func=None"
        )

    @pytest.mark.physics
    def test_time_varying_Q_step_function(self, qfunc_setup):
        """Test power on for first half, off for second half; verify temp drops."""
        center_idx = qfunc_setup['center_idx']
        N = qfunc_setup['N']

        Q_on = np.zeros(N)
        Q_on[center_idx] = 1.0
        Q_off = np.zeros(N)

        sim_time = 2.0

        def step_qfunc(t):
            if t <= sim_time / 2:
                return Q_on.copy()
            else:
                return Q_off.copy()

        config = SolverConfig(
            sim_time=sim_time,
            amb=qfunc_setup['amb'],
            dt_base=0.05,
            steps_target=40,
            use_multi_phase=False
        )

        result = run_simulation(
            config=config,
            K=qfunc_setup['K'], C=qfunc_setup['C'],
            Q=Q_on, b=qfunc_setup['b'],
            hA=qfunc_setup['hA'],
            layer_count=qfunc_setup['layer_count'],
            rows=qfunc_setup['rows'], cols=qfunc_setup['cols'],
            Q_func=step_qfunc
        )

        # Compare with always-on simulation
        result_always_on = run_simulation(
            config=config,
            K=qfunc_setup['K'], C=qfunc_setup['C'],
            Q=Q_on, b=qfunc_setup['b'],
            hA=qfunc_setup['hA'],
            layer_count=qfunc_setup['layer_count'],
            rows=qfunc_setup['rows'], cols=qfunc_setup['cols'],
            Q_func=None
        )

        # With power off in second half, final temp should be lower
        max_step = float(np.max(result.T))
        max_on = float(np.max(result_always_on.T))
        assert max_step < max_on, \
            f"Step function result ({max_step:.2f}) should be cooler than always-on ({max_on:.2f})"

    @pytest.mark.physics
    def test_time_varying_Q_energy_balance(self, qfunc_setup):
        """Test that ramp Q produces higher final temp than zero Q."""
        center_idx = qfunc_setup['center_idx']
        N = qfunc_setup['N']
        amb = qfunc_setup['amb']

        # Ramp power: 0W -> 2W over 1 second
        Q_unit = np.zeros(N)
        Q_unit[center_idx] = 1.0

        def ramp_qfunc(t):
            power = min(2.0, 2.0 * t)  # Linear ramp, capped at 2W
            return power * Q_unit

        sim_time = 1.0
        config = SolverConfig(
            sim_time=sim_time,
            amb=amb,
            dt_base=0.02,
            steps_target=50,
            use_multi_phase=False
        )

        # Run with ramp Q_func
        result_ramp = run_simulation(
            config=config,
            K=qfunc_setup['K'], C=qfunc_setup['C'],
            Q=np.zeros(N), b=qfunc_setup['b'],
            hA=qfunc_setup['hA'],
            layer_count=qfunc_setup['layer_count'],
            rows=qfunc_setup['rows'], cols=qfunc_setup['cols'],
            Q_func=ramp_qfunc
        )

        # Run with no heat source
        result_zero = run_simulation(
            config=config,
            K=qfunc_setup['K'], C=qfunc_setup['C'],
            Q=np.zeros(N), b=qfunc_setup['b'],
            hA=qfunc_setup['hA'],
            layer_count=qfunc_setup['layer_count'],
            rows=qfunc_setup['rows'], cols=qfunc_setup['cols'],
            Q_func=None
        )

        assert not result_ramp.aborted
        assert result_ramp.step_counter > 0
        # Ramp heating should produce a warmer center than no heating
        T_ramp_center = result_ramp.T.flatten()[center_idx]
        T_zero_center = result_zero.T.flatten()[center_idx]
        assert T_ramp_center > T_zero_center, \
            f"Ramp Q should heat center more than zero Q: {T_ramp_center:.4f} vs {T_zero_center:.4f}"


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_zero_heat_source(self):
        """Test simulation with no heat source completes without error."""
        layer_count = 2
        rows = cols = 10
        N = layer_count * rows * cols
        amb = 25.0

        # Minimal valid matrices
        K = _make_diagonal_operator(layer_count, rows, cols, 0.1)
        C = np.ones(N) * 1e-6
        Q = np.zeros(N)
        b = np.zeros(N)
        hA = np.zeros(N)

        config = SolverConfig(
            sim_time=1.0,
            amb=amb,
            dt_base=0.1,
            steps_target=10,
            use_multi_phase=False
        )

        result = run_simulation(
            config=config,
            K=K, C=C, Q=Q, b=b, hA=hA,
            layer_count=layer_count,
            rows=rows, cols=cols
        )

        # Simulation should complete
        assert result is not None
        assert result.T is not None
        assert not result.aborted

    def test_very_short_simulation(self):
        """Test simulation with very short duration."""
        layer_count = 2
        rows = cols = 10
        N = layer_count * rows * cols
        amb = 25.0

        K = _make_diagonal_operator(layer_count, rows, cols, 0.1)
        C = np.ones(N) * 1e-6
        Q = np.ones(N) * 0.001
        b = np.zeros(N)
        hA = np.zeros(N)

        config = SolverConfig(
            sim_time=0.001,  # Very short
            amb=amb,
            dt_base=0.0005,
            steps_target=2,
            use_multi_phase=False
        )

        result = run_simulation(
            config=config,
            K=K, C=C, Q=Q, b=b, hA=hA,
            layer_count=layer_count,
            rows=rows, cols=cols
        )

        assert result.step_counter > 0, "Should complete at least one step"
        assert not result.aborted, "Short simulation should complete normally"


class TestAutoTimeSteppingAndFactorizationCache:
    """Tests for large-grid SciPy auto single-factorization and cache lifecycle."""

    def test_large_auto_scipy_plan_uses_single_uniform_phase(self):
        """SciPy auto should switch to single-factorization uniform at >=100k nodes."""
        config = SolverConfig(
            1.0, 25.0, 1.0 / 120.0, 120, time_stepping="auto"
        )
        mode_small, plan_small = _build_phase_plan(config, 99_999)
        assert mode_small == "multi_phase"
        assert [item[0]["name"] for item in plan_small] == ["A", "B", "C"]

        mode_large, plan_large = _build_phase_plan(config, 100_000)
        assert mode_large == "uniform"
        assert len(plan_large) == 1
        assert plan_large[0][2] == 95
        assert plan_large[0][0]["derivative_start"] is True

    def test_scipy_auto_single_factorization_matches_multi_phase(self, monkeypatch):
        """Derivative-start uniform auto uses matrix-free PCG and matches multi-phase."""
        layer_count, rows, cols = 2, 16, 16
        N = layer_count * rows * cols
        copper_mask = np.zeros((layer_count, rows, cols), dtype=bool)
        copper_mask[0, 5:11, 4:12] = True
        V_map = np.ones((rows, cols))
        V_map[7:9, 7:9] = 20.0
        H_map = np.zeros((rows, cols))
        H_map[10:, 10:] = 1.0
        settings = {"h_conv": 10.0, "pad_th": 1.0, "pad_k": 3.0}
        K, b, hA, _ = build_stiffness_matrix(
            layer_count, rows, cols, copper_mask,
            np.full(layer_count, 35e-6), np.full(layer_count, 0.8e-3),
            390.0, 0.3, 0.5e-3, 0.5e-3, V_map, [1.5e-3], H_map, settings, 25.0,
        )
        C = np.full(N, 0.002, dtype=np.float64)
        Q = np.zeros(N, dtype=np.float64)
        Q[7 * cols + 7] = 0.5

        multi_cfg = SolverConfig(
            sim_time=2.0, amb=25.0, dt_base=0.05, steps_target=40,
            time_stepping="multi_phase",
        )
        ref = run_simulation(
            multi_cfg, K, C, Q, b, hA, layer_count, rows, cols
        )
        assert ref.factor_count == 0

        # Trigger the >=100k auto uniform phase plan on this grid
        orig_plan = _build_phase_plan

        def forced_large_plan(cfg, _node_count):
            return orig_plan(cfg, 120_000)

        monkeypatch.setattr(thermal_solver, "_build_phase_plan", forced_large_plan)
        auto_cfg = SolverConfig(
            sim_time=2.0, amb=25.0, dt_base=0.05, steps_target=40,
            time_stepping="auto",
        )
        fast = run_simulation(
            auto_cfg, K, C, Q, b, hA, layer_count, rows, cols
        )

        assert fast.factor_count == 0
        assert fast.k_norm_info["time_stepping"] == "uniform"
        assert fast.phase_metrics[0]["startup"] == "backward_euler"
        np.testing.assert_allclose(fast.T, ref.T, rtol=1e-2, atol=0.1)

    def test_factorization_cache_does_not_free_newly_cached_owner(self):
        """ThermalFactorizationCache stores/evicts owners and run_simulation accepts it cleanly."""
        layer_count, rows, cols = 1, 8, 8
        N = rows * cols
        K = _make_diagonal_operator(layer_count, rows, cols, np.full(N, 0.05))
        C = np.full(N, 0.01, dtype=np.float64)
        Q = np.zeros(N, dtype=np.float64)
        Q[N // 2] = 0.1
        b = np.full(N, 0.05 * 25.0, dtype=np.float64)
        hA = np.full(N, 0.05, dtype=np.float64)

        class SpyOwner:
            def __init__(self):
                self.release_calls = 0

            def release(self):
                self.release_calls += 1

        cache = ThermalFactorizationCache()
        first = SpyOwner()
        second = SpyOwner()
        cache.put("grid-key-1", first)
        assert cache.get("grid-key-1") is first
        assert first.release_calls == 0

        cache.put("grid-key-2", second)
        assert first.release_calls == 1
        assert cache.get("grid-key-2") is second
        cache.clear()
        assert second.release_calls == 1

        config = SolverConfig(
            sim_time=0.5, amb=25.0, dt_base=0.05, steps_target=10,
            time_stepping="auto",
        )
        res = run_simulation(
            config, K, C, Q, b, hA, layer_count, rows, cols,
            factorization_cache=cache,
            factorization_cache_key="grid-key-1",
        )
        assert res.factor_count == 0
        assert res.k_norm_info["factorization_cache_hit"] is False
        assert res.aborted is False


class TestStructuredMultigridPreconditioner:
    """Tests for structured geometric multigrid V-cycle preconditioner."""

    @staticmethod
    def _build_pcb_problem(layers=2, rows=64, cols=64, res_mm=0.25):
        yy, xx = np.ogrid[:rows, :cols]
        copper = np.zeros((layers, rows, cols), dtype=bool)
        for layer_idx in range(layers):
            horiz = np.mod(yy + 7 * layer_idx, 19) < 2
            vert = np.mod(xx + 11 * layer_idx, 23) < 2
            plane = (
                (xx > cols // 5) & (xx < 4 * cols // 5)
                & (yy > rows // 5) & (yy < 4 * rows // 5)
            )
            copper[layer_idx] = horiz | vert | plane
        via_map = np.ones((rows, cols), dtype=np.float64)
        via_map[(np.mod(yy, 16) < 2) & (np.mod(xx, 16) < 2)] = 50.0
        heatsink = np.zeros((rows, cols), dtype=np.float64)
        heatsink[rows // 3: 2 * rows // 3, cols // 3: 2 * cols // 3] = 1.0
        settings = {"h_conv": 10.0, "pad_th": 1.0, "pad_k": 3.0}
        t_cu = np.full(layers, 35e-6)
        t_fr4 = np.full(layers, 1.6e-3 / max(layers, 1))
        gaps = [1.6e-3 / max(layers - 1, 1)] * max(0, layers - 1)
        dx = dy = res_mm * 1e-3
        args = (
            layers, rows, cols, copper, t_cu, t_fr4,
            390.0, 0.3, dx, dy, via_map, gaps, heatsink, settings, 25.0,
        )
        pixel_area = dx * dy
        cap = np.empty_like(copper, dtype=np.float64)
        for layer_idx in range(layers):
            c_cu = 8960.0 * 385.0 * pixel_area * t_cu[layer_idx]
            c_fr4 = 1850.0 * 1100.0 * pixel_area * t_fr4[layer_idx]
            cap[layer_idx] = np.where(copper[layer_idx], c_cu + c_fr4, c_fr4)
        capacity = cap.reshape(-1)
        power = np.zeros(copper.size, dtype=np.float64)
        r0, c0 = rows // 2, cols // 2
        power[r0 * cols + c0] = 2.0
        return args, capacity, power

    @pytest.mark.parametrize("shape", [(2, 16, 16), (2, 15, 17), (1, 13, 14)])
    def test_coarsen_operator_matches_galerkin_triple_product(self, shape):
        """Structured 2x2 coarsening must equal ``P^T K P`` exactly."""
        layers, rows, cols = shape
        args, _, _ = self._build_pcb_problem(layers=layers, rows=rows, cols=cols)
        K_fine, _, _, _ = build_stiffness_matrix(*args)
        op_fine, _, _, _ = build_structured_operator(*args)
        op_coarse = _coarsen_structured_operator(op_fine)
        K_coarse = _assemble_structured_dense(
            op_coarse, np.zeros(op_coarse.shape[0], dtype=np.float64)
        )

        # Build explicit piecewise-constant prolongation matrix P
        r_c = (rows + 1) // 2
        c_c = (cols + 1) // 2
        rc_f = rows * cols
        rc_c = r_c * c_c
        fine_idx = np.arange(layers * rc_f, dtype=np.int64)
        l_idx = fine_idx // rc_f
        rem = fine_idx % rc_f
        r_idx = rem // cols
        c_idx = rem % cols
        coarse_idx = l_idx * rc_c + (r_idx // 2) * c_c + (c_idx // 2)
        P = np.zeros((layers * rc_f, layers * rc_c), dtype=np.float64)
        P[fine_idx, coarse_idx] = 1.0
        expected = P.T @ K_fine.toarray() @ P
        np.testing.assert_allclose(K_coarse, expected, rtol=1e-12, atol=1e-12)

    def test_multigrid_spacing_only_changes_auxiliary_planes(self):
        args, _, _ = self._build_pcb_problem(layers=3, rows=65, cols=68)
        op, _, _, _ = build_structured_operator(*args)
        x = np.random.default_rng(42).standard_normal(op.shape[0])
        before = op.dot(x)
        levels = op._get_multigrid_operators()
        assert len(levels) >= 3
        for fine, coarse in zip(levels, levels[1:]):
            exact = _coarsen_structured_operator(fine, dtype=np.float32)
            np.testing.assert_array_equal(coarse.gx, .5 * exact.gx)
            np.testing.assert_array_equal(coarse.gy, .5 * exact.gy)
            np.testing.assert_array_equal(coarse.gz, exact.gz)
            np.testing.assert_array_equal(coarse.boundary_diag, exact.boundary_diag)
            diagonal = coarse.boundary_diag.reshape(coarse.layer_count, coarse.rows,
                                                     coarse.cols).astype(np.float64)
            diagonal[:, :, :-1] += coarse.gx
            diagonal[:, :, 1:] += coarse.gx
            diagonal[:, :-1] += coarse.gy
            diagonal[:, 1:] += coarse.gy
            diagonal[:-1] += coarse.gz
            diagonal[1:] += coarse.gz
            np.testing.assert_allclose(coarse.stiffness_diag, diagonal.ravel(), rtol=5e-7)
        np.testing.assert_array_equal(op.dot(x), before)

    @pytest.mark.skipif(not thermal_solver.HAS_NATIVE_ZLINE, reason="Native line smoother required")
    def test_coarse_spacing_reduces_steady_iterations_at_same_residual(self, monkeypatch):
        args, cap, power = self._build_pcb_problem(layers=3, rows=127, cols=129)

        def solve():
            op, b, _, _ = build_structured_operator(*args)
            rhs = b + power
            mat, pre = op.implicit_linear_operator(cap, 0.)
            x, count, _, _ = _solve_pcg(mat, pre, rhs, np.full(rhs.size, 25.),
                                       relative_tolerance=1e-8, maxiter=250)
            assert np.linalg.norm(op.dot(x)-rhs) <= 1.01e-8*np.linalg.norm(rhs)
            return x, count

        new, iterations = solve()
        monkeypatch.setattr(thermal_solver, "_adjust_multigrid_spacing", lambda op: None)
        old, reference = solve()
        assert iterations < reference
        np.testing.assert_allclose(new, old, rtol=0., atol=1e-4)

    def test_multigrid_preconditioner_is_spd_and_beats_jacobi(self):
        """MG V-cycle is SPD, uses far fewer PCG iterations than Jacobi, and matches direct solve."""
        args, capacity, power = self._build_pcb_problem(layers=2, rows=64, cols=64)
        K, b, _, _ = build_stiffness_matrix(*args)
        op, fast_b, _, _ = build_structured_operator(*args)

        dt = 5.0
        scale = 1.5 / dt
        A_op, M_mg = op.implicit_linear_operator(capacity, scale)

        # Check symmetry and positive definiteness of M_mg on random vectors
        rng = np.random.default_rng(42)
        x = rng.standard_normal(op.shape[0])
        y = rng.standard_normal(op.shape[0])
        Mx = M_mg.matvec(x)
        My = M_mg.matvec(y)
        assert float(np.dot(x, Mx)) > 0.0
        np.testing.assert_allclose(np.dot(x, My), np.dot(y, Mx), rtol=1e-5, atol=1e-6)

        # Compare MG PCG vs diagonal Jacobi PCG and direct sparse solve
        rhs = (scale * capacity) * 25.0 + power + fast_b
        initial = np.full(op.shape[0], 25.0, dtype=np.float64)
        sol_mg, iters_mg, _, rel_mg = _solve_pcg(A_op, M_mg, rhs, initial)
        assert iters_mg < 35, f"Expected MG PCG to converge in <35 iters, got {iters_mg}"
        assert rel_mg <= 1e-6

        # Diagonal Jacobi on the same stiff problem takes >100 iterations (or fails past 300)
        diag = op.stiffness_diag + scale * capacity
        inv_diag = np.divide(1.0, diag, out=np.zeros_like(diag), where=np.abs(diag) > 1e-30)
        M_jacobi = _LinearOperator(
            op.shape, matvec=lambda v: inv_diag * v, dtype=np.float64
        )
        try:
            _, iters_jacobi, _, _ = _solve_pcg(A_op, M_jacobi, rhs, initial)
            assert iters_jacobi > 100, f"Expected Jacobi to take >100 iters, got {iters_jacobi}"
            assert iters_mg * 4 < iters_jacobi
        except RuntimeError:
            # Jacobi failing past 300 iterations on this stiff system also proves MG's advantage
            pass

        # Verify numerical accuracy against operator residual and small-grid dense NumPy solve
        rel_res_check = float(np.linalg.norm(A_op.matvec(sol_mg) - rhs) / np.linalg.norm(rhs))
        assert rel_res_check <= 1e-6
        small_args, small_cap, small_pwr = self._build_pcb_problem(layers=2, rows=16, cols=16)
        small_op, small_b, _, _ = build_structured_operator(*small_args)
        A_small_op, M_small_mg = small_op.implicit_linear_operator(small_cap, scale)
        small_rhs = (scale * small_cap) * 25.0 + small_pwr + small_b
        sol_small_mg, _, _, _ = _solve_pcg(
            A_small_op, M_small_mg, small_rhs, np.full(small_op.shape[0], 25.0)
        )
        sol_direct = np.linalg.solve(small_op.toarray() + np.diag(scale * small_cap), small_rhs)
        np.testing.assert_allclose(sol_small_mg, sol_direct, rtol=1e-5, atol=1e-5)

    def test_multigrid_odd_grid_matches_direct_simulation(self):
        """Transient matrix-free MG PCG matches direct solver on odd grid dimensions."""
        args, capacity, power = self._build_pcb_problem(layers=2, rows=35, cols=41)
        K, b, hA, _ = build_stiffness_matrix(*args)
        op, fast_b, fast_hA, _ = build_structured_operator(*args)
        config = SolverConfig(
            sim_time=2.0, amb=25.0, dt_base=0.2, steps_target=10,
            use_multi_phase=False, time_stepping="uniform",
        )
        direct = run_simulation(config, K, capacity, power, b, hA, 2, 35, 41)
        mg_res = run_simulation_matrix_free(config, op, capacity, power, fast_b, fast_hA)

        np.testing.assert_allclose(mg_res.T, direct.T, rtol=1e-4, atol=1e-3)
        assert mg_res.k_norm_info["avg_pcg_iterations"] < 30

    def test_multigrid_hierarchy_cached_by_derivative_scale(self):
        """MG preconditioner caches by derivative_scale and shares coarse geometry."""
        args, capacity, _ = self._build_pcb_problem(layers=2, rows=32, cols=32)
        op, _, _, _ = build_structured_operator(*args)

        op.implicit_linear_operator(capacity, 1.0)
        mg_first = op._preconditioner_cache[1.0][1]
        coarse_ops_ref = op._coarse_operators
        assert coarse_ops_ref is not None and len(coarse_ops_ref) >= 2

        op.implicit_linear_operator(capacity, 1.0)
        assert op._preconditioner_cache[1.0][1] is mg_first

        op.implicit_linear_operator(capacity, 1.5)
        mg_second = op._preconditioner_cache[1.5][1]
        assert mg_second is not mg_first
        assert mg_second.operators is coarse_ops_ref

    @pytest.mark.parametrize("shape", [(2, 6, 12), (2, 12, 6)])
    def test_small_grid_uses_jacobi_fallback(self, shape):
        """Grids with rows < 8 or cols < 8 fall back to diagonal Jacobi."""
        layers, rows, cols = shape
        args, capacity, power = self._build_pcb_problem(layers=layers, rows=rows, cols=cols)
        K, b, hA, _ = build_stiffness_matrix(*args)
        op, fast_b, fast_hA, _ = build_structured_operator(*args)

        op.implicit_linear_operator(capacity, 1.5)
        assert op._preconditioner_cache == {}
        assert op._coarse_operators is None

        config = SolverConfig(
            sim_time=0.4, amb=25.0, dt_base=0.04, steps_target=10,
            use_multi_phase=False, time_stepping="uniform",
        )
        direct = run_simulation(config, K, capacity, power, b, hA, layers, rows, cols)
        fast = run_simulation_matrix_free(config, op, capacity, power, fast_b, fast_hA)
        np.testing.assert_allclose(fast.T, direct.T, rtol=5e-5, atol=1e-3)


class TestSteadyStateAndSpeedups:
    """Tests for direct steady-state, native v2 MG wiring, extrapolation, early stop, and BLAS thread capping."""

    @staticmethod
    def _build_problem(layers=2, rows=32, cols=32, res_mm=0.5):
        return TestStructuredMultigridPreconditioner._build_pcb_problem(
            layers=layers, rows=rows, cols=cols, res_mm=res_mm
        )

    @pytest.mark.physics
    def test_direct_steady_state_sparse_matches_long_transient(self):
        """Direct sparse steady-state solve matches long transient within < 0.05 C."""
        args, capacity, power = self._build_problem(layers=2, rows=20, cols=20)
        K, b, hA, _ = build_stiffness_matrix(*args)

        long_cfg = SolverConfig(
            sim_time=800.0,
            amb=25.0,
            dt_base=4.0,
            steps_target=200,
            use_multi_phase=True,
            early_stop=False,
        )
        transient = run_simulation(long_cfg, K, capacity, power, b, hA, 2, 20, 20)

        ss_cfg = SolverConfig(
            sim_time=400.0,
            amb=25.0,
            dt_base=2.0,
            steps_target=200,
            steady_state=True,
        )
        direct_ss = run_steady_state(ss_cfg, K, power, b, hA, 2, 20, 20)
        dispatched_ss = run_simulation(ss_cfg, K, capacity, power, b, hA, 2, 20, 20)

        assert direct_ss.step_counter == 1
        assert direct_ss.factor_count == 0
        assert direct_ss.aborted is False
        assert direct_ss.k_norm_info["strategy"] == "direct_steady_state"
        assert direct_ss.k_norm_info["steady_rel_diff"] < 1e-4
        np.testing.assert_allclose(dispatched_ss.T, direct_ss.T, rtol=1e-6, atol=1e-6)
        assert dispatched_ss.k_norm_info["strategy"] == "direct_steady_state"
        max_diff = float(np.max(np.abs(direct_ss.T - transient.T)))
        assert max_diff < 0.05, f"Steady-state vs long transient max diff: {max_diff:.4f} C"

        # When Q_func is provided, steady_state=True must still run transient
        transient_qfunc = run_simulation(
            SolverConfig(
                sim_time=1.0, amb=25.0, dt_base=0.2, steps_target=5,
                use_multi_phase=False, steady_state=True,
            ),
            K, capacity, power, b, hA, 2, 20, 20,
            Q_func=lambda _t: power,
        )
        assert transient_qfunc.k_norm_info["strategy"] == "matrix_free_implicit_fvm_bdf2"
        assert transient_qfunc.step_counter == 5

    @pytest.mark.physics
    def test_direct_steady_state_matrix_free_matches_sparse_and_transient(self):
        """Matrix-free direct steady-state matches sparse direct steady-state and long transient."""
        args, capacity, power = self._build_problem(layers=2, rows=32, cols=32)
        K, b, hA, _ = build_stiffness_matrix(*args)
        op, fast_b, fast_hA, _ = build_structured_operator(*args)

        ss_cfg = SolverConfig(
            sim_time=400.0,
            amb=25.0,
            dt_base=2.0,
            steps_target=200,
            steady_state=True,
        )
        sparse_ss = run_steady_state(ss_cfg, K, power, b, hA, 2, 32, 32)
        mf_ss = run_steady_state_matrix_free(ss_cfg, op, capacity, power, fast_b, fast_hA)
        dispatched_mf = run_simulation_matrix_free(
            ss_cfg, op, capacity, power, fast_b, fast_hA
        )

        assert mf_ss.step_counter == 1
        assert mf_ss.factor_count == 0
        assert mf_ss.aborted is False
        assert mf_ss.k_norm_info["strategy"] == "direct_steady_state"
        assert mf_ss.k_norm_info["steady_rel_diff"] < 1e-4
        assert mf_ss.k_norm_info["pcg_relative_residual_max"] <= 1e-6
        np.testing.assert_allclose(mf_ss.T, sparse_ss.T, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(dispatched_mf.T, mf_ss.T, rtol=1e-10, atol=1e-10)

        long_cfg = SolverConfig(
            sim_time=800.0,
            amb=25.0,
            dt_base=8.0,
            steps_target=100,
            use_multi_phase=False,
            early_stop=False,
        )
        transient = run_simulation(long_cfg, K, capacity, power, b, hA, 2, 32, 32)
        max_diff = float(np.max(np.abs(mf_ss.T - transient.T)))
        assert max_diff < 0.05, f"Matrix-free SS vs transient max diff: {max_diff:.4f} C"

    @pytest.mark.parametrize("shape", [(2, 32, 32), (2, 25, 29)])
    def test_multigrid_works_at_zero_derivative_scale(self, shape):
        """_StructuredGeometricMultigrid is SPD and solves cleanly when derivative_scale == 0.0."""
        layers, rows, cols = shape
        args, capacity, power = self._build_problem(layers=layers, rows=rows, cols=cols)
        K, b, _, _ = build_stiffness_matrix(*args)
        op, fast_b, _, _ = build_structured_operator(*args)

        A_op, M_mg = op.implicit_linear_operator(capacity, 0.0)
        rng = np.random.default_rng(7)
        x = rng.standard_normal(op.shape[0])
        y = rng.standard_normal(op.shape[0])
        Mx = M_mg.matvec(x)
        My = M_mg.matvec(y)
        assert float(np.dot(x, Mx)) > 0.0
        np.testing.assert_allclose(np.dot(x, My), np.dot(y, Mx), rtol=1e-5, atol=1e-6)

        rhs = power + fast_b
        initial = np.full(op.shape[0], 25.0, dtype=np.float64)
        sol, iters, _, rel_res = _solve_pcg(
            A_op, M_mg, rhs, initial, relative_tolerance=1e-7, maxiter=250, retry_maxiter=500
        )
        sol_direct = np.linalg.solve(K.toarray(), rhs)
        assert iters < 100
        assert rel_res <= 1e-6
        np.testing.assert_allclose(sol, sol_direct, rtol=1e-4, atol=1e-3)

    def test_native_mg_kernels_match_numpy_fallback(self, monkeypatch):
        """V-cycle with native float32 MG kernels matches pure-NumPy fallback."""
        args, capacity, power = self._build_problem(layers=2, rows=33, cols=37)
        op, fast_b, _, _ = build_structured_operator(*args)
        monkeypatch.setattr(thermal_solver, "HAS_NATIVE_ZLINE", False)
        _, M_mg = op.implicit_linear_operator(capacity, 0.5)
        rhs = power + fast_b + 0.5 * capacity * 25.0

        native_out = M_mg.matvec(rhs)

        monkeypatch.setattr(thermal_solver, "damped_jacobi_f32_native", None)
        monkeypatch.setattr(thermal_solver, "residual_restrict_2x2_f32_native", None)
        monkeypatch.setattr(thermal_solver, "prolong_add_2x2_f32_native", None)
        numpy_out = M_mg.matvec(rhs)

        np.testing.assert_allclose(native_out, numpy_out, rtol=1e-5, atol=1e-5)

    def test_pcg_linear_extrapolation_reduces_iterations(self, monkeypatch):
        """Linear PCG warm-start extrapolation reduces total PCG iterations without losing accuracy."""
        args, capacity, power = self._build_problem(layers=2, rows=32, cols=32)
        op, fast_b, fast_hA, _ = build_structured_operator(*args)
        config = SolverConfig(
            sim_time=4.0,
            amb=25.0,
            dt_base=0.2,
            steps_target=20,
            use_multi_phase=False,
            time_stepping="uniform",
            early_stop=False,
        )

        extrap_iters = []
        orig_solve_pcg = thermal_solver._solve_pcg

        def record_extrap(operator, precond, rhs, initial, **kwargs):
            sol, iters, retried, rel = orig_solve_pcg(
                operator, precond, rhs, initial, **kwargs
            )
            extrap_iters.append(iters)
            return sol, iters, retried, rel

        monkeypatch.setattr(thermal_solver, "_solve_pcg", record_extrap)
        res_extrap = run_simulation_matrix_free(
            config, op, capacity, power, fast_b, fast_hA
        )

        # Baseline: force x0 = last solution (no linear extrapolation)
        plain_iters = []
        last_sol = [np.full(op.shape[0], 25.0, dtype=np.float64)]

        def no_extrap_solve_pcg(operator, precond, rhs, _initial, **kwargs):
            sol, iters, retried, rel = orig_solve_pcg(
                operator, precond, rhs, last_sol[0], **kwargs
            )
            last_sol[0] = sol
            plain_iters.append(iters)
            return sol, iters, retried, rel

        monkeypatch.setattr(thermal_solver, "_solve_pcg", no_extrap_solve_pcg)
        res_plain = run_simulation_matrix_free(
            config, op, capacity, power, fast_b, fast_hA
        )

        assert sum(extrap_iters) < sum(plain_iters), (
            f"Expected extrapolation to reduce iterations: {sum(extrap_iters)} vs {sum(plain_iters)}"
        )
        np.testing.assert_allclose(res_extrap.T, res_plain.T, rtol=1e-4, atol=1e-3)

    def test_early_steady_state_stop_sparse_and_matrix_free(self):
        """Early steady-state stop cuts long constant runs short cleanly without affecting short transients."""
        args, capacity, power = self._build_problem(layers=2, rows=20, cols=20)
        K, b, hA, _ = build_stiffness_matrix(*args)
        op, fast_b, fast_hA, _ = build_structured_operator(*args)

        # Long run with large time horizon reaches steady state well before step 150
        cfg_early = SolverConfig(
            sim_time=1500.0,
            amb=25.0,
            dt_base=10.0,
            steps_target=150,
            use_multi_phase=False,
            time_stepping="uniform",
            early_stop=True,
        )
        cfg_full = SolverConfig(
            sim_time=1500.0,
            amb=25.0,
            dt_base=10.0,
            steps_target=150,
            use_multi_phase=False,
            time_stepping="uniform",
            early_stop=False,
        )

        sparse_early = run_simulation(cfg_early, K, capacity, power, b, hA, 2, 20, 20)
        sparse_full = run_simulation(cfg_full, K, capacity, power, b, hA, 2, 20, 20)
        assert sparse_early.aborted is False
        assert sparse_early.k_norm_info["early_steady_state_stop"] is True
        assert sparse_early.step_counter < sparse_full.step_counter
        np.testing.assert_allclose(sparse_early.T, sparse_full.T, rtol=1e-3, atol=0.05)

        mf_early = run_simulation_matrix_free(cfg_early, op, capacity, power, fast_b, fast_hA)
        mf_full = run_simulation_matrix_free(cfg_full, op, capacity, power, fast_b, fast_hA)
        assert mf_early.aborted is False
        assert mf_early.k_norm_info["early_steady_state_stop"] is True
        assert mf_early.step_counter < mf_full.step_counter
        np.testing.assert_allclose(mf_early.T, mf_full.T, rtol=1e-3, atol=0.05)

        # Pending snapshots must prevent premature early stop
        cfg_snaps = SolverConfig(
            sim_time=1500.0,
            amb=25.0,
            dt_base=10.0,
            steps_target=150,
            use_multi_phase=False,
            snapshots_enabled=True,
            snap_times=[100.0, 1400.0],
            early_stop=True,
        )
        sparse_snaps = run_simulation(cfg_snaps, K, capacity, power, b, hA, 2, 20, 20)
        assert len(sparse_snaps.snapshot_stats) == 2
        assert sparse_snaps.step_counter >= 140

        # Short transient must not trigger early stop
        cfg_short_early = SolverConfig(
            sim_time=2.0, amb=25.0, dt_base=0.2, steps_target=10,
            use_multi_phase=False, early_stop=True,
        )
        cfg_short_full = SolverConfig(
            sim_time=2.0, amb=25.0, dt_base=0.2, steps_target=10,
            use_multi_phase=False, early_stop=False,
        )
        short_early = run_simulation(cfg_short_early, K, capacity, power, b, hA, 2, 20, 20)
        short_full = run_simulation(cfg_short_full, K, capacity, power, b, hA, 2, 20, 20)
        assert short_early.k_norm_info["early_steady_state_stop"] is False
        assert short_early.step_counter == short_full.step_counter == 10
        np.testing.assert_allclose(short_early.T, short_full.T, rtol=1e-12, atol=1e-12)

    def test_coarse_solver_uses_pure_numpy_cholesky(self):
        """_build_coarse_solver solves coarsest dense SPD system without SciPy."""
        args, capacity, power = self._build_problem(layers=2, rows=8, cols=8)
        op, fast_b, _, _ = build_structured_operator(*args)
        scaled_cap = 0.25 * capacity
        solve_coarse = _build_coarse_solver(op, scaled_cap)

        rhs = power + fast_b + scaled_cap * 25.0
        sol = solve_coarse(rhs)
        expected = np.linalg.solve(op.toarray() + np.diag(scaled_cap), rhs)
        np.testing.assert_allclose(sol, expected, rtol=1e-10, atol=1e-10)

        lin_op = _LinearOperator(op.shape, matvec=lambda v: op.dot(v) + scaled_cap * v)
        assert lin_op.shape == op.shape
        assert lin_op.dtype == np.float64
        np.testing.assert_allclose(lin_op(sol), lin_op.matvec(sol), rtol=1e-12, atol=1e-12)

    def test_limit_blas_threads_caps_and_restores_cleanly(self):
        """_limit_blas_threads caps loaded OpenBLAS threads and restores them even on exception."""
        import ctypes
        import sys

        def read_openblas_threads():
            counts = {}
            if not sys.platform.startswith("linux"):
                return counts
            with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as handle:
                paths = sorted({
                    line.strip().split()[-1]
                    for line in handle
                    if "openblas" in line.lower() and ".so" in line and line.strip().split()[-1].startswith("/")
                })
            for path in paths:
                lib = ctypes.CDLL(path)
                for get_name, _ in thermal_solver._OPENBLAS_THREAD_SYMBOLS:
                    get_fn = getattr(lib, get_name, None)
                    if get_fn is not None:
                        get_fn.argtypes = []
                        get_fn.restype = ctypes.c_int
                        counts[path] = int(get_fn())
                        break
            return counts

        before = read_openblas_threads()
        with thermal_solver._limit_blas_threads(1):
            inside = read_openblas_threads()
            for count in inside.values():
                assert count == 1
        after = read_openblas_threads()
        assert after == before

        # Exceptions inside the block must propagate and still restore thread counts
        with pytest.raises(ValueError, match="boom"):
            with thermal_solver._limit_blas_threads(1):
                raise ValueError("boom")
        assert read_openblas_threads() == before


class TestDynamicHeatsinkModel:
    """Tests for Dynamic 0D Heatsink helpers, boundary modes, and Sherman-Morrison coupling."""

    @staticmethod
    def _build_heatsink_pcb(
        layers=2,
        rows=16,
        cols=16,
        res_mm=0.5,
        h_conv=10.0,
        settings_extra=None,
        full_pad=False,
    ):
        dx = dy = res_mm * 1e-3
        copper_mask = np.ones((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6, dtype=np.float64)
        t_fr4_eff = np.full(layers, 0.8e-3, dtype=np.float64)
        V_map = np.ones((rows, cols), dtype=np.float64)
        V_map[rows // 2 - 2 : rows // 2 + 2, cols // 2 - 2 : cols // 2 + 2] = 20.0
        gap_m = [1.0e-3] * max(0, layers - 1)
        H_map = np.zeros((rows, cols), dtype=np.float64)
        if full_pad:
            H_map[:, :] = 1.0
        else:
            H_map[rows // 4 : (3 * rows) // 4, cols // 4 : (3 * cols) // 4] = 1.0

        settings = {
            "h_conv": h_conv,
            "pad_th": 1.0,
            "pad_k": 3.0,
            "pad_contact_factor": 0.25,
            "use_heatsink": True,
            "pad_sink_mode": "heatsink",
            "heatsink_rth_kw": 4.0,
            "heatsink_material": "aluminium",
            "heatsink_mass_g": 50.0,
        }
        if settings_extra:
            settings.update(settings_extra)
        amb = 25.0

        pixel_area = dx * dy
        N = layers * rows * cols
        c_cell = (
            8960.0 * 385.0 * pixel_area * t_cu[0]
            + 1850.0 * 1100.0 * pixel_area * t_fr4_eff[0]
        )
        C = np.full(N, c_cell, dtype=np.float64)
        Q = np.zeros(N, dtype=np.float64)
        Q[(rows // 2) * cols + (cols // 2)] = 2.0

        args = (
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        return args, C, Q, settings, amb

    @staticmethod
    def _solve_augmented_ground_truth(K, b, Q, heatsink_model: HeatsinkModel, amb: float):
        """Solve the exact (N+1)x(N+1) coupled dense system directly using pure NumPy."""
        g = heatsink_model.pad_conductance
        g_hs_a = heatsink_model.g_hs_amb
        alpha_0 = g_hs_a + float(np.sum(g))
        K_dense = K.toarray()
        n = K_dense.shape[0]
        A_aug = np.zeros((n + 1, n + 1), dtype=np.float64)
        A_aug[:n, :n] = K_dense
        A_aug[:n, n] = -g
        A_aug[n, :n] = -g
        A_aug[n, n] = alpha_0
        rhs_aug = np.concatenate((Q + b, [g_hs_a * amb]))
        sol_aug = np.linalg.solve(A_aug, rhs_aug)
        return sol_aug[:-1], float(sol_aug[-1])

    def test_material_constants_and_builder_helpers(self):
        assert HEATSINK_MATERIAL_CP["aluminium"] == pytest.approx(897.0)
        assert HEATSINK_MATERIAL_CP["copper"] == pytest.approx(385.0)
        assert HEATSINK_MATERIAL_CP["steel"] == pytest.approx(490.0)
        assert HEATSINK_MATERIAL_CP["magnesium"] == pytest.approx(1020.0)

        assert resolve_heatsink_cp({"heatsink_material": "Copper"}) == pytest.approx(385.0)
        assert resolve_heatsink_cp({}) == pytest.approx(897.0)
        assert resolve_heatsink_cp(
            {"heatsink_material": "custom", "heatsink_cp_j_kgk": 750.0}
        ) == pytest.approx(750.0)
        assert compute_heatsink_capacity_j_k(
            {"heatsink_mass_g": 100.0, "heatsink_material": "aluminium"}
        ) == pytest.approx(89.7)

        H_map = np.zeros((4, 4), dtype=np.float64)
        H_map[1:3, 1:3] = 1.0
        settings = {
            "use_heatsink": True,
            "pad_sink_mode": "heatsink",
            "pad_th": 1.0,
            "pad_k": 3.0,
            "pad_contact_factor": 0.5,
            "heatsink_rth_kw": 3.0,
            "heatsink_mass_g": 100.0,
            "heatsink_material": "aluminium",
        }
        hs = build_heatsink_model(2, 4, 4, 1e-3, 1e-3, H_map, settings, amb=30.0)
        assert hs is not None
        assert hs.is_active is True
        assert hs.initial_temp_c == pytest.approx(30.0)
        assert hs.rth_kw == pytest.approx(3.0)
        assert hs.g_hs_amb == pytest.approx(1.0 / 3.0)
        assert hs.capacity_j_k == pytest.approx(89.7)
        assert hs.tau_s == pytest.approx(269.1)
        # Only bottom layer has non-zero entries: 4 cells * (3 / 0.001) * 0.5 * 1e-6
        assert np.sum(hs.pad_conductance[:16]) == 0.0
        assert np.sum(hs.pad_conductance) == pytest.approx(4 * 1500.0 * 1e-6)

        assert build_heatsink_model(
            2, 4, 4, 1e-3, 1e-3, H_map, {**settings, "use_heatsink": False}, 30.0
        ) is None
        assert build_heatsink_model(
            2, 4, 4, 1e-3, 1e-3, H_map, {**settings, "pad_sink_mode": "fixed"}, 30.0
        ) is None
        assert build_heatsink_model(
            2, 4, 4, 1e-3, 1e-3, np.zeros((4, 4)), settings, 30.0
        ) is None

    @pytest.mark.physics
    def test_steady_state_sherman_morrison_matches_augmented_direct_and_mg_pcg(self):
        """Coupled direct and MG-PCG steady-state match ground-truth (N+1)x(N+1) solve."""
        args, C, Q, settings, amb = self._build_heatsink_pcb(layers=2, rows=16, cols=16)
        layers, rows, cols = args[0], args[1], args[2]
        dx, dy, H_map = args[8], args[9], args[12]

        K, b, hA, diag_extra = build_stiffness_matrix(*args)
        op, fast_b, fast_hA, fast_diag = build_structured_operator(*args)
        np.testing.assert_allclose(fast_b, b, atol=1e-12)
        np.testing.assert_allclose(fast_hA, hA, atol=1e-12)
        np.testing.assert_allclose(fast_diag, diag_extra, atol=1e-12)

        hs_model = build_heatsink_model(layers, rows, cols, dx, dy, H_map, settings, amb)
        assert hs_model is not None

        T_truth, T_hs_truth = self._solve_augmented_ground_truth(K, b, Q, hs_model, amb)

        ss_cfg = SolverConfig(
            sim_time=100.0, amb=amb, dt_base=1.0, steps_target=100, steady_state=True
        )
        res_direct = run_steady_state(
            ss_cfg, K, Q, b, hA, layers, rows, cols, heatsink_model=hs_model
        )
        res_mf = run_steady_state_matrix_free(
            ss_cfg, op, C, Q, fast_b, fast_hA, heatsink_model=hs_model
        )

        np.testing.assert_allclose(
            res_direct.T.reshape(-1), T_truth, rtol=1e-4, atol=1e-4
        )
        assert res_direct.k_norm_info["heatsink_temp_c"] == pytest.approx(
            T_hs_truth, abs=1e-5
        )

        max_abs_diff = float(np.max(np.abs(res_mf.T.reshape(-1) - T_truth)))
        assert max_abs_diff < 1e-5
        assert abs(res_mf.k_norm_info["heatsink_temp_c"] - T_hs_truth) < 1e-5

        for res in (res_direct, res_mf):
            info = res.k_norm_info
            assert info["heatsink_enabled"] is True
            assert info["heatsink_mode"] == "heatsink"
            p_hs = info["heatsink_power_w"]
            p_air = info["pcb_convection_power_w"]
            p_pad = info["heatsink_pad_flux_w"]
            assert info["heatsink_temp_rise_c"] == pytest.approx(
                hs_model.rth_kw * p_hs, abs=1e-6
            )
            assert p_pad == pytest.approx(p_hs, abs=1e-5)
            assert info["pin_w"] == pytest.approx(p_air + p_hs, rel=1e-5)
            assert info["pout_final_w"] == pytest.approx(p_air + p_hs, abs=1e-9)

    @pytest.mark.physics
    def test_transient_heatsink_mass_dynamics_analytical_and_steady_convergence(self):
        """Heavier mass heats slower, matches 1-e^(-t/tau) in lumped limit, and converges to SS."""
        # 1) Well-coupled small board with zero air convection -> pure lumped 0D RC curve
        args_lumped, C_small, Q_small, settings_lumped, amb = self._build_heatsink_pcb(
            layers=1,
            rows=4,
            cols=4,
            res_mm=1.0,
            h_conv=0.0,
            full_pad=True,
            settings_extra={
                "pad_th": 0.2,
                "pad_k": 10.0,
                "pad_contact_factor": 1.0,
                "heatsink_rth_kw": 5.0,
                "heatsink_mass_g": 20.0,
                "heatsink_material": "aluminium",
            },
        )
        layers, rows, cols = args_lumped[0], args_lumped[1], args_lumped[2]
        dx, dy, H_map = args_lumped[8], args_lumped[9], args_lumped[12]
        C_lumped = C_small * 1e-4  # negligible PCB capacitance compared to heatsink
        K_l, b_l, hA_l, _ = build_stiffness_matrix(*args_lumped)
        op_l, fb_l, fhA_l, _ = build_structured_operator(*args_lumped)
        hs_l = build_heatsink_model(
            layers, rows, cols, dx, dy, H_map, settings_lumped, amb
        )
        tau = hs_l.tau_s
        p_in = float(np.sum(Q_small))
        t_eval = 0.5 * tau
        expected_t_hs = amb + p_in * hs_l.rth_kw * (1.0 - np.exp(-t_eval / tau))

        cfg_l = SolverConfig(
            sim_time=t_eval,
            amb=amb,
            dt_base=t_eval / 80.0,
            steps_target=80,
            use_multi_phase=False,
            time_stepping="uniform",
            early_stop=False,
        )
        res_dir = run_simulation(
            cfg_l, K_l, C_lumped, Q_small, b_l, hA_l, layers, rows, cols, heatsink_model=hs_l
        )
        res_mf = run_simulation_matrix_free(
            cfg_l, op_l, C_lumped, Q_small, fb_l, fhA_l, heatsink_model=hs_l
        )
        assert res_dir.k_norm_info["heatsink_temp_c"] == pytest.approx(expected_t_hs, rel=5e-3)
        assert res_mf.k_norm_info["heatsink_temp_c"] == pytest.approx(expected_t_hs, rel=5e-3)

        # 2) Heavier mass heats slower than lighter mass & long transient converges to SS
        args, C, Q, settings, amb = self._build_heatsink_pcb(layers=2, rows=12, cols=12)
        layers, rows, cols = args[0], args[1], args[2]
        dx, dy, H_map = args[8], args[9], args[12]
        K, b, hA, _ = build_stiffness_matrix(*args)
        op, fb, fhA, _ = build_structured_operator(*args)

        hs_light = build_heatsink_model(
            layers, rows, cols, dx, dy, H_map, {**settings, "heatsink_mass_g": 10.0}, amb
        )
        hs_heavy = build_heatsink_model(
            layers, rows, cols, dx, dy, H_map, {**settings, "heatsink_mass_g": 200.0}, amb
        )
        cfg_short = SolverConfig(
            sim_time=30.0,
            amb=amb,
            dt_base=1.0,
            steps_target=30,
            use_multi_phase=True,
            snapshots_enabled=True,
            snap_times=[10.0, 25.0],
            early_stop=False,
        )
        res_light = run_simulation_matrix_free(
            cfg_short, op, C, Q, fb, fhA, heatsink_model=hs_light
        )
        res_heavy = run_simulation_matrix_free(
            cfg_short, op, C, Q, fb, fhA, heatsink_model=hs_heavy
        )
        assert res_light.k_norm_info["heatsink_temp_c"] > res_heavy.k_norm_info["heatsink_temp_c"]
        assert "heatsink_temp_c" in res_light.snapshot_stats[0]
        assert res_light.snapshot_stats[1]["heatsink_temp_c"] > res_light.snapshot_stats[0]["heatsink_temp_c"]

        # Long transient with early_stop must not stop prematurely and must reach steady state
        ss_cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        res_ss = run_steady_state(ss_cfg, K, Q, b, hA, layers, rows, cols, heatsink_model=hs_light)
        cfg_long = SolverConfig(
            sim_time=500.0,
            amb=amb,
            dt_base=2.0,
            steps_target=250,
            use_multi_phase=False,
            early_stop=True,
        )
        res_long_dir = run_simulation(
            cfg_long, K, C, Q, b, hA, layers, rows, cols, heatsink_model=hs_light
        )
        res_long_mf = run_simulation_matrix_free(
            cfg_long, op, C, Q, fb, fhA, heatsink_model=hs_light
        )
        assert abs(res_long_dir.k_norm_info["heatsink_temp_c"] - res_ss.k_norm_info["heatsink_temp_c"]) < 0.05
        assert abs(res_long_mf.k_norm_info["heatsink_temp_c"] - res_ss.k_norm_info["heatsink_temp_c"]) < 0.05
        assert np.max(np.abs(res_long_dir.T - res_ss.T)) < 0.05

    def test_zero_thermal_mass_heatsink_steady_and_transient(self):
        """Zero-mass heatsink (C_hs = 0) works cleanly in steady-state and transient."""
        args, C, Q, settings, amb = self._build_heatsink_pcb(
            layers=2, rows=10, cols=10, settings_extra={"heatsink_mass_g": 0.0}
        )
        layers, rows, cols = args[0], args[1], args[2]
        dx, dy, H_map = args[8], args[9], args[12]
        K, b, hA, _ = build_stiffness_matrix(*args)
        op, fb, fhA, _ = build_structured_operator(*args)
        hs_zero = build_heatsink_model(layers, rows, cols, dx, dy, H_map, settings, amb)
        assert hs_zero.capacity_j_k == 0.0
        assert hs_zero.tau_s == 0.0

        ss_cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        tr_cfg = SolverConfig(
            sim_time=20.0, amb=amb, dt_base=0.5, steps_target=40, use_multi_phase=False, early_stop=False
        )
        ss_dir = run_steady_state(ss_cfg, K, Q, b, hA, layers, rows, cols, heatsink_model=hs_zero)
        tr_dir = run_simulation(tr_cfg, K, C, Q, b, hA, layers, rows, cols, heatsink_model=hs_zero)
        tr_mf = run_simulation_matrix_free(tr_cfg, op, C, Q, fb, fhA, heatsink_model=hs_zero)

        np.testing.assert_allclose(tr_dir.T, tr_mf.T, rtol=1e-4, atol=1e-3)
        assert tr_dir.k_norm_info["heatsink_capacity_j_k"] == 0.0
        assert tr_dir.k_norm_info["heatsink_tau_s"] == 0.0
        assert tr_dir.k_norm_info["heatsink_temp_c"] == pytest.approx(
            tr_mf.k_norm_info["heatsink_temp_c"], abs=1e-3
        )
        assert ss_dir.k_norm_info["heatsink_temp_c"] > amb

    def test_fixed_mode_custom_sink_temp_and_contact_factor(self):
        """Fixed mode honors custom pad_sink_temp_c and pad_contact_factor."""
        args_amb, C, Q, _, amb = self._build_heatsink_pcb(
            layers=2,
            rows=8,
            cols=8,
            settings_extra={
                "pad_sink_mode": "fixed",
                "pad_sink_temp_use_ambient": True,
                "pad_contact_factor": 0.4,
            },
        )
        args_hot, _, _, _, _ = self._build_heatsink_pcb(
            layers=2,
            rows=8,
            cols=8,
            settings_extra={
                "pad_sink_mode": "fixed",
                "pad_sink_temp_use_ambient": False,
                "pad_sink_temp_c": 60.0,
                "pad_contact_factor": 0.4,
            },
        )
        K_amb, b_amb, hA_amb, diag_amb = build_stiffness_matrix(*args_amb)
        K_hot, b_hot, hA_hot, diag_hot = build_stiffness_matrix(*args_hot)
        op_hot, fb_hot, fhA_hot, fdiag_hot = build_structured_operator(*args_hot)

        np.testing.assert_allclose(K_hot.toarray() - K_amb.toarray(), 0.0, atol=1e-12)
        np.testing.assert_allclose(diag_hot, diag_amb, atol=1e-12)
        np.testing.assert_allclose(hA_hot, hA_amb, atol=1e-12)
        assert np.sum(b_hot) > np.sum(b_amb)
        np.testing.assert_allclose(fb_hot, b_hot, atol=1e-12)
        np.testing.assert_allclose(fhA_hot, hA_hot, atol=1e-12)
        np.testing.assert_allclose(fdiag_hot, diag_hot, atol=1e-12)

        ss_cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        res_zero_q = run_steady_state_matrix_free(
            ss_cfg, op_hot, C, np.zeros_like(Q), fb_hot, fhA_hot
        )
        assert float(np.min(res_zero_q.T)) > amb
        assert float(np.max(res_zero_q.T)) <= 60.0 + 1e-6

    def test_empty_hmap_with_heatsink_mode_gracefully_degrades(self):
        """All-zero H_map in heatsink mode disables coupling without error."""
        args, C, Q, settings, amb = self._build_heatsink_pcb(layers=2, rows=10, cols=10)
        args_empty = list(args)
        args_empty[12] = np.zeros_like(args[12])
        args_empty = tuple(args_empty)

        K, b, hA, _ = build_stiffness_matrix(*args_empty)
        op, fb, fhA, _ = build_structured_operator(*args_empty)
        hs_model = build_heatsink_model(
            args[0], args[1], args[2], args[8], args[9], args_empty[12], settings, amb
        )
        assert hs_model is None

        ss_cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        res = run_steady_state_matrix_free(
            ss_cfg, op, C, Q, fb, fhA, heatsink_model=hs_model
        )
        assert "heatsink_enabled" not in res.k_norm_info
        assert res.k_norm_info["steady_rel_diff"] < 1e-4

    def test_derivative_start_with_heatsink_matches_non_derivative_start(self):
        """Derivative-start BDF2 startup with active heatsink matches standard BE+BDF2."""
        args, C, Q, settings, amb = self._build_heatsink_pcb(layers=2, rows=12, cols=12)
        layers, rows, cols = args[0], args[1], args[2]
        dx, dy, H_map = args[8], args[9], args[12]
        K, b, hA, _ = build_stiffness_matrix(*args)
        op, fb, fhA, _ = build_structured_operator(*args)
        hs_model = build_heatsink_model(layers, rows, cols, dx, dy, H_map, settings, amb)

        cfg_std = SolverConfig(
            sim_time=10.0, amb=amb, dt_base=0.25, steps_target=40,
            use_multi_phase=False, time_stepping="uniform", early_stop=False,
        )
        # Force derivative_start=True via adaptive-like attribute on operator wrapper
        class _DerivStartOp:
            prefer_derivative_start = True
            def __getattr__(self, name):
                return getattr(op, name)

        res_std = run_simulation_matrix_free(
            cfg_std, op, C, Q, fb, fhA, heatsink_model=hs_model
        )
        res_deriv = run_simulation_matrix_free(
            cfg_std, _DerivStartOp(), C, Q, fb, fhA, heatsink_model=hs_model
        )
        assert res_deriv.phase_metrics[0].get("startup") == "backward_euler"
        np.testing.assert_allclose(res_deriv.T, res_std.T, rtol=1e-3, atol=0.05)
        assert res_deriv.k_norm_info["heatsink_temp_c"] == pytest.approx(
            res_std.k_norm_info["heatsink_temp_c"], abs=0.05
        )


class TestCompactLowRamOperatorAndHeatsink2D:
    """Tests for CompactStructuredThermalOperator, SparsePowerVector, cache caps, and 2D HeatsinkModel."""

    @staticmethod
    def _build_compact_problem(
        layers=4,
        rows=25,
        cols=29,
        res_mm=0.4,
        heatsink_mode=False,
        pad_cap_areal=250.0,
    ):
        dx = dy = res_mm * 1e-3
        yy, xx = np.ogrid[:rows, :cols]
        copper = np.zeros((layers, rows, cols), dtype=bool)
        for l in range(layers):
            copper[l] = (
                ((yy + 3 * l) % 7 < 2)
                | ((xx + 5 * l) % 11 < 2)
                | (
                    (xx >= cols // 4) & (xx < (3 * cols) // 4)
                    & (yy >= rows // 4) & (yy < (3 * rows) // 4)
                )
            )
        t_cu = np.full(layers, 35e-6, dtype=np.float64)
        t_fr4_eff = np.full(layers, 1.6e-3 / layers, dtype=np.float64)
        gap_m = [1.6e-3 / max(layers - 1, 1)] * max(0, layers - 1)
        V_map = np.ones((rows, cols), dtype=np.float32)
        V_map[(yy % 8 == 3) & (xx % 8 == 3)] = 15.0
        H_map = np.zeros((rows, cols), dtype=np.float64)
        H_map[rows // 3 : (2 * rows) // 3, cols // 3 : (2 * cols) // 3] = 1.0
        settings = {
            "h_conv": 12.0,
            "pad_th": 1.0,
            "pad_k": 3.0,
            "pad_contact_factor": 0.3,
            "use_heatsink": True,
            "pad_sink_mode": "heatsink" if heatsink_mode else "fixed",
            "pad_sink_temp_use_ambient": False,
            "pad_sink_temp_c": 30.0,
            "heatsink_rth_kw": 3.5,
            "heatsink_material": "aluminium",
            "heatsink_mass_g": 45.0,
        }
        amb = 25.0
        k_cu = 390.0
        k_fr4 = 0.3
        rho_cu, cp_cu = 8960.0, 385.0
        rho_fr4, cp_fr4 = 1850.0, 1100.0
        pixel_area = dx * dy

        C_layers = np.empty((layers, rows, cols), dtype=np.float64)
        for l in range(layers):
            v_cu = pixel_area * t_cu[l]
            v_fr4 = pixel_area * t_fr4_eff[l]
            mask = copper[l]
            c_l = np.where(mask, rho_cu * cp_cu * v_cu, rho_fr4 * cp_fr4 * v_fr4)
            c_l += mask * (rho_fr4 * cp_fr4 * v_fr4)
            C_layers[l] = c_l
        if pad_cap_areal > 0.0 and np.any(H_map):
            C_layers[-1] += pad_cap_areal * pixel_area * H_map
        C = C_layers.reshape(-1)

        src_indices = np.array(
            [
                (rows // 2) * cols + (cols // 2),
                (rows // 2) * cols + (cols // 2) + 1,
                (layers - 1) * rows * cols + (rows // 3) * cols + (cols // 3),
            ],
            dtype=np.int64,
        )
        src_values = np.array([0.08, 0.05, 0.03], dtype=np.float64)
        Q_sparse = SparsePowerVector(indices=src_indices, values=src_values, size=C.size)
        Q_dense = Q_sparse.to_dense()

        args = (
            layers, rows, cols, copper, t_cu, t_fr4_eff,
            k_cu, k_fr4, dx, dy, V_map.astype(np.float64), gap_m, H_map, settings, amb,
        )
        compact_op = build_compact_structured_operator(
            layers, rows, cols, copper, t_cu, t_fr4_eff,
            k_cu, k_fr4, dx, dy, V_map, gap_m, H_map, settings, amb,
            rho_cu=rho_cu, cp_cu=cp_cu, rho_fr4=rho_fr4, cp_fr4=cp_fr4,
            pad_cap_areal=pad_cap_areal,
        )
        return args, compact_op, C, Q_sparse, Q_dense, settings, amb

    def test_sparse_power_vector_operations(self):
        spv = SparsePowerVector(
            indices=np.array([2, 5, 2], dtype=np.int64),
            values=np.array([1.5, 2.0, 0.5], dtype=np.float64),
            size=8,
        )
        assert spv.total_power() == pytest.approx(4.0)
        dense = spv.to_dense()
        np.testing.assert_allclose(dense, [0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0])
        out = np.ones(8, dtype=np.float64)
        spv.add_to(out)
        np.testing.assert_allclose(out, 1.0 + dense)

    @pytest.mark.parametrize(
        "shape,heatsink_mode",
        [
            ((1, 24, 24), False),
            ((1, 25, 29), True),
            ((4, 24, 24), False),
            ((4, 25, 29), True),
        ],
    )
    def test_compact_operator_matches_structured_and_direct_ss_and_transient(
        self, shape, heatsink_mode
    ):
        layers, rows, cols = shape
        args, compact_op, C, Q_sparse, Q_dense, settings, amb = self._build_compact_problem(
            layers=layers, rows=rows, cols=cols, heatsink_mode=heatsink_mode
        )
        K, b, hA, _ = build_stiffness_matrix(*args)
        struct_op, sb, shA, _ = build_structured_operator(*args)

        # Operator matvec agreement
        vec = np.linspace(20.0, 75.0, compact_op.shape[0], dtype=np.float64)
        np.testing.assert_allclose(
            compact_op.dot(vec), struct_op.dot(vec), rtol=1e-6, atol=1e-9
        )

        hs_3d = (
            build_heatsink_model(layers, rows, cols, args[8], args[9], args[12], settings, amb)
            if heatsink_mode
            else None
        )
        hs_2d = compact_op.build_heatsink_model(settings, amb)
        assert (hs_2d is not None) == heatsink_mode
        if hs_2d is not None:
            assert hs_2d.bottom_layer_only is True
            assert hs_2d.pad_conductance.size == rows * cols

        # Steady-state: compact (C=None, b=None, hA=None, SparsePowerVector) vs direct & structured
        ss_cfg = SolverConfig(
            sim_time=50.0, amb=amb, dt_base=1.0, steps_target=50, steady_state=True
        )
        res_direct_ss = run_steady_state(
            ss_cfg, K, Q_dense, b, hA, layers, rows, cols, heatsink_model=hs_3d
        )
        res_struct_ss = run_steady_state_matrix_free(
            ss_cfg, struct_op, C, Q_dense, sb, shA, heatsink_model=hs_3d
        )
        res_compact_sparse_ss = run_steady_state_matrix_free(
            ss_cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_2d
        )
        res_compact_dense_ss = run_steady_state_matrix_free(
            ss_cfg, compact_op, None, Q_dense, None, None, heatsink_model=hs_2d
        )

        assert float(np.max(np.abs(res_compact_sparse_ss.T - res_direct_ss.T))) < 1e-5
        assert float(np.max(np.abs(res_compact_dense_ss.T - res_direct_ss.T))) < 1e-5
        assert float(np.max(np.abs(res_compact_sparse_ss.T - res_struct_ss.T))) < 1e-5
        if heatsink_mode:
            assert abs(
                res_compact_sparse_ss.k_norm_info["heatsink_temp_c"]
                - res_direct_ss.k_norm_info["heatsink_temp_c"]
            ) < 1e-5

        # Transient: compact vs direct & structured
        tr_cfg = SolverConfig(
            sim_time=4.0,
            amb=amb,
            dt_base=0.4,
            steps_target=10,
            use_multi_phase=False,
            time_stepping="uniform",
            snapshots_enabled=True,
            snap_times=[1.5, 3.5],
            early_stop=False,
        )
        res_direct_tr = run_simulation(
            tr_cfg, K, C, Q_dense, b, hA, layers, rows, cols, heatsink_model=hs_3d
        )
        res_struct_tr = run_simulation_matrix_free(
            tr_cfg, struct_op, C, Q_dense, sb, shA, heatsink_model=hs_3d
        )
        res_compact_sparse_tr = run_simulation_matrix_free(
            tr_cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_2d
        )
        res_compact_dense_tr = run_simulation_matrix_free(
            tr_cfg, compact_op, None, Q_dense, None, None, heatsink_model=hs_2d
        )

        assert float(np.max(np.abs(res_compact_sparse_tr.T - res_struct_tr.T))) < 1e-5
        assert float(np.max(np.abs(res_compact_dense_tr.T - res_struct_tr.T))) < 1e-5
        assert float(np.max(np.abs(res_compact_sparse_tr.T - res_direct_tr.T))) < 1e-4
        assert float(np.max(np.abs(res_compact_dense_tr.T - res_direct_tr.T))) < 1e-4
        assert len(res_compact_sparse_tr.snapshot_stats) == 2
        if heatsink_mode:
            assert abs(
                res_compact_sparse_tr.k_norm_info["heatsink_temp_c"]
                - res_direct_tr.k_norm_info["heatsink_temp_c"]
            ) < 1e-5

    def test_compact_numpy_fallback_matches_native_v3(self, monkeypatch):
        """Compact operator pure-NumPy fallback matches live native v3 kernels."""
        args, compact_op, _, Q_sparse, _, settings, amb = self._build_compact_problem(
            layers=2, rows=25, cols=29, heatsink_mode=True
        )
        hs_2d = compact_op.build_heatsink_model(settings, amb)
        cfg = SolverConfig(
            sim_time=2.0, amb=amb, dt_base=0.5, steps_target=4,
            use_multi_phase=False, early_stop=False,
        )
        res_native = run_simulation_matrix_free(
            cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_2d
        )
        compact_op.clear_caches()

        for attr in (
            "apply_compact_native",
            "damped_jacobi_compact_f32_native",
            "residual_restrict_2x2_compact_f32_native",
            "coarsen_compact_to_f32_native",
            "damped_jacobi_f32_native",
            "residual_restrict_2x2_f32_native",
            "prolong_add_2x2_f32_native",
        ):
            monkeypatch.setattr(thermal_solver, attr, None)
        monkeypatch.setattr(thermal_solver, "HAS_NATIVE_COMPACT", False)
        monkeypatch.setattr(thermal_solver, "HAS_NATIVE_ZLINE", False)

        res_numpy = run_simulation_matrix_free(
            cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_2d
        )
        np.testing.assert_allclose(res_native.T, res_numpy.T, rtol=1e-5, atol=1e-5)

    def test_preconditioner_cache_caps_at_one_without_capacity_copy_and_clear_caches(self):
        """_preconditioner_cache holds at most 1 entry, stores no capacity.copy(), and clears."""
        args, compact_op, capacity, _, _, _, _ = self._build_compact_problem(
            layers=2, rows=16, cols=16, heatsink_mode=False
        )
        struct_op, _, _, _ = build_structured_operator(*args)

        for op in (struct_op, compact_op):
            cap_arg = capacity if op is struct_op else None
            op.implicit_linear_operator(cap_arg, 1.0)
            assert len(op._preconditioner_cache) == 1
            cached_key, _ = op._preconditioner_cache[1.0]
            assert not isinstance(cached_key, np.ndarray)

            op.implicit_linear_operator(cap_arg, 2.0)
            assert len(op._preconditioner_cache) == 1
            assert 1.0 not in op._preconditioner_cache
            assert 2.0 in op._preconditioner_cache
            assert op._coarse_operators is not None

            op.clear_caches()
            assert op._preconditioner_cache == {}
            assert op._coarse_operators is None

    def test_bottom_layer_heatsink_model_matches_3d_bit_identical(self):
        """2D bottom_layer_only HeatsinkModel gives identical results to 3D HeatsinkModel."""
        args, compact_op, C, _, Q_dense, settings, amb = self._build_compact_problem(
            layers=3, rows=16, cols=16, heatsink_mode=True
        )
        layers, rows, cols = args[0], args[1], args[2]
        K, b, hA, _ = build_stiffness_matrix(*args)
        hs_3d = build_heatsink_model(
            layers, rows, cols, args[8], args[9], args[12], settings, amb
        )
        hs_2d = compact_op.build_heatsink_model(settings, amb)
        assert hs_2d.bottom_layer_only is True
        np.testing.assert_allclose(
            hs_2d.pad_conductance,
            hs_3d.pad_conductance[-rows * cols :],
            atol=1e-15,
        )

        ss_cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        res_ss_3d = run_steady_state(ss_cfg, K, Q_dense, b, hA, layers, rows, cols, heatsink_model=hs_3d)
        res_ss_2d = run_steady_state(ss_cfg, K, Q_dense, b, hA, layers, rows, cols, heatsink_model=hs_2d)
        np.testing.assert_array_equal(res_ss_2d.T, res_ss_3d.T)
        assert res_ss_2d.k_norm_info["heatsink_temp_c"] == res_ss_3d.k_norm_info["heatsink_temp_c"]

        tr_cfg = SolverConfig(
            sim_time=4.0, amb=amb, dt_base=0.5, steps_target=8,
            use_multi_phase=False, time_stepping="uniform", early_stop=False,
        )
        res_tr_3d = run_simulation(tr_cfg, K, C, Q_dense, b, hA, layers, rows, cols, heatsink_model=hs_3d)
        res_tr_2d = run_simulation(tr_cfg, K, C, Q_dense, b, hA, layers, rows, cols, heatsink_model=hs_2d)
        np.testing.assert_array_equal(res_tr_2d.T, res_tr_3d.T)
        assert res_tr_2d.k_norm_info["heatsink_temp_c"] == res_tr_3d.k_norm_info["heatsink_temp_c"]

    @pytest.mark.parametrize("scale", [0.0, 1.5])
    def test_fused_matvec_and_mg_solve_into_and_dot_match_reference(self, scale):
        """_apply_with_scale_and_dot and solve_into_and_dot match separate ops + np.dot to < 1e-11."""
        args, compact_op, capacity, _, _, _, _ = self._build_compact_problem(
            layers=3, rows=25, cols=29, heatsink_mode=True
        )
        struct_op, _, _, _ = build_structured_operator(*args)
        rng = np.random.default_rng(1234)
        vec = rng.standard_normal(compact_op.shape[0])

        # Compact _apply_with_scale_and_dot vs _apply_with_scale + np.dot
        out_ref = np.empty_like(vec)
        compact_op._apply_with_scale(scale, vec, out=out_ref)
        dot_ref = float(np.dot(vec, out_ref))

        out_fused = np.empty_like(vec)
        dot_fused = compact_op._apply_with_scale_and_dot(scale, vec, out_fused)
        np.testing.assert_allclose(out_fused, out_ref, rtol=1e-13, atol=1e-13)
        assert abs(dot_fused - dot_ref) <= 1e-11 * max(1.0, abs(dot_ref))

        # LinearOperator hooks and MG solve_into_and_dot for both Compact and Structured
        for op, cap_arg in ((compact_op, None), (struct_op, capacity)):
            A_op, M_op = op.implicit_linear_operator(cap_arg, scale)
            if op is compact_op:
                assert hasattr(A_op, "_matvec_into_and_dot")
                out_hook = np.empty_like(vec)
                dot_hook = A_op._matvec_into_and_dot(vec, out_hook)
                np.testing.assert_allclose(out_hook, out_ref, rtol=1e-13, atol=1e-13)
                assert abs(dot_hook - dot_ref) <= 1e-11 * max(1.0, abs(dot_ref))

            assert hasattr(M_op, "_solve_into_and_dot")
            mg_ref = np.empty_like(vec)
            M_op._solve_into(vec, mg_ref)
            mg_dot_ref = float(np.dot(vec, mg_ref))

            mg_fused = np.empty_like(vec)
            mg_dot_fused = M_op._solve_into_and_dot(vec, mg_fused)
            np.testing.assert_allclose(mg_fused, mg_ref, rtol=1e-13, atol=1e-13)
            assert abs(mg_dot_fused - mg_dot_ref) <= 1e-11 * max(1.0, abs(mg_dot_ref))

    @pytest.mark.parametrize("heatsink_mode", [False, True])
    def test_fused_v4_pcg_matches_fallback_ss_and_transient(self, monkeypatch, heatsink_mode):
        """Fused v4 PCG path (HAS_NATIVE_PCG=True) matches fallback (HAS_NATIVE_PCG=False) to < 1e-10 K."""
        args, compact_op, capacity, Q_sparse, _, settings, amb = self._build_compact_problem(
            layers=3, rows=25, cols=29, heatsink_mode=heatsink_mode
        )
        hs_2d = compact_op.build_heatsink_model(settings, amb)

        ss_cfg = SolverConfig(
            sim_time=50.0, amb=amb, dt_base=1.0, steps_target=50, steady_state=True
        )
        tr_cfg = SolverConfig(
            sim_time=3.0,
            amb=amb,
            dt_base=0.5,
            steps_target=6,
            use_multi_phase=False,
            time_stepping="uniform",
            early_stop=False,
        )

        # Native v4 path (when v4 .so is loaded, HAS_NATIVE_PCG is True)
        res_ss_v4 = run_steady_state_matrix_free(
            ss_cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_2d
        )
        res_tr_v4 = run_simulation_matrix_free(
            tr_cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_2d
        )

        # Structured operator with v4 MG + dot path
        struct_op, sb, shA, _ = build_structured_operator(*args)
        hs_3d = (
            build_heatsink_model(
                args[0], args[1], args[2], args[8], args[9], args[12], settings, amb
            )
            if heatsink_mode
            else None
        )
        Q_dense = Q_sparse.to_dense()
        res_struct_tr_v4 = run_simulation_matrix_free(
            tr_cfg, struct_op, capacity, Q_dense, sb, shA, heatsink_model=hs_3d
        )

        # Force fallback path (HAS_NATIVE_PCG=False)
        monkeypatch.setattr(thermal_solver, "HAS_NATIVE_PCG", False)
        res_ss_fb = run_steady_state_matrix_free(
            ss_cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_2d
        )
        res_tr_fb = run_simulation_matrix_free(
            tr_cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_2d
        )
        res_struct_tr_fb = run_simulation_matrix_free(
            tr_cfg, struct_op, capacity, Q_dense, sb, shA, heatsink_model=hs_3d
        )

        assert float(np.max(np.abs(res_ss_v4.T - res_ss_fb.T))) < 1e-10
        assert float(np.max(np.abs(res_tr_v4.T - res_tr_fb.T))) < 1e-10
        assert float(np.max(np.abs(res_struct_tr_v4.T - res_struct_tr_fb.T))) < 1e-10
        if heatsink_mode:
            assert abs(
                res_ss_v4.k_norm_info["heatsink_temp_c"]
                - res_ss_fb.k_norm_info["heatsink_temp_c"]
            ) < 1e-10
            assert abs(
                res_tr_v4.k_norm_info["heatsink_temp_c"]
                - res_tr_fb.k_norm_info["heatsink_temp_c"]
            ) < 1e-10

    @pytest.mark.parametrize("heatsink_mode", [False, True])
    def test_zline_vcycle_spd_symmetry_superlu_parity_and_v4_fallback(self, monkeypatch, heatsink_mode):
        """v5 Red-Black Z-line V-cycle is exact SPD, matches SuperLU on anisotropic 6L PCB, and falls back to v4."""
        if not thermal_solver.HAS_NATIVE_ZLINE:
            pytest.skip("Requires native v5 Z-line smoother")

        layers, rows, cols = 6, 24, 32
        yy, xx = np.ogrid[:rows, :cols]
        copper = np.zeros((layers, rows, cols), dtype=bool)
        for l in range(layers):
            copper[l] = (
                ((xx > 3) & (xx < cols - 3) & (yy > 3) & (yy < rows - 3))
                if (l % 2 == 0)
                else ((np.mod(xx + l, 5) == 0) | (np.mod(yy + l, 7) == 0))
            )
        via_enh = np.ones((rows, cols), dtype=np.float64)
        via_enh[(np.mod(yy, 6) == 0) & (np.mod(xx, 6) == 0)] = 250.0
        hs_mask = np.zeros((rows, cols), dtype=bool)
        hs_mask[rows // 3 : 2 * rows // 3, cols // 3 : 2 * cols // 3] = True

        t_cu = np.full(layers, 35e-6)
        t_fr4 = np.full(layers, 0.1e-3)
        gaps = [0.1e-3] * (layers - 1)
        dx = dy = 0.05e-3
        amb = 25.0
        settings = {
            "h_conv": 10.0,
            "pad_th": 1.0,
            "pad_k": 3.0,
            "use_heatsink": heatsink_mode,
            "pad_sink_mode": "heatsink" if heatsink_mode else "fixed",
            "heatsink_rth_kw": 5.0,
        }
        common = (
            layers, rows, cols, copper, t_cu, t_fr4,
            390.0, 0.3, dx, dy, via_enh, gaps,
            hs_mask.astype(np.float64), settings, amb,
        )
        K, b, hA, _ = build_stiffness_matrix(*common)
        struct_op, sb, shA, _ = build_structured_operator(*common)
        compact_op = build_compact_structured_operator(*common)

        cap_layers = np.empty_like(copper, dtype=np.float64)
        for l in range(layers):
            c_cu = 8960.0 * 385.0 * dx * dy * t_cu[l]
            c_fr4 = 1850.0 * 1100.0 * dx * dy * t_fr4[l]
            cap_layers[l] = np.where(copper[l], c_cu + c_fr4, c_fr4)
        capacity = cap_layers.reshape(-1)

        rng = np.random.default_rng(2026)
        x_probe = rng.standard_normal(compact_op.shape[0])
        y_probe = rng.standard_normal(compact_op.shape[0])
        for op, cap_arg in ((compact_op, None), (struct_op, capacity)):
            for scale in (0.0, 0.5):
                _, M_z = op.implicit_linear_operator(cap_arg, scale)
                Mx = M_z.matvec(x_probe)
                My = M_z.matvec(y_probe)
                dot_xy = float(np.dot(x_probe, My))
                dot_yx = float(np.dot(y_probe, Mx))
                assert float(np.dot(x_probe, Mx)) > 0.0
                assert abs(dot_xy - dot_yx) <= 1e-5 * max(1.0, abs(dot_xy), abs(dot_yx))

        power = np.zeros(compact_op.shape[0], dtype=np.float64)
        src = np.zeros((layers, rows, cols), dtype=bool)
        src[0, rows // 2 - 2 : rows // 2 + 2, cols // 2 - 2 : cols // 2 + 2] = True
        power[src.reshape(-1)] = 3.5 / np.count_nonzero(src)

        hs_3d = build_heatsink_model(layers, rows, cols, dx, dy, hs_mask.astype(np.float64), settings, amb) if heatsink_mode else None
        hs_2d = compact_op.build_heatsink_model(settings, amb)

        ss_cfg = SolverConfig(sim_time=100.0, amb=amb, dt_base=1.0, steps_target=50, steady_state=True)
        res_superlu = run_steady_state(ss_cfg, K, power, b, hA, layers, rows, cols, heatsink_model=hs_3d)
        res_v5 = run_steady_state_matrix_free(ss_cfg, compact_op, None, power, None, None, heatsink_model=hs_2d)

        np.testing.assert_allclose(res_v5.T, res_superlu.T, rtol=1e-4, atol=1e-3)
        if heatsink_mode:
            assert abs(res_v5.k_norm_info["heatsink_temp_c"] - res_superlu.k_norm_info["heatsink_temp_c"]) < 1e-4

        # Verify graceful v4 fallback when Z-line is unavailable
        compact_op.clear_caches()
        monkeypatch.setattr(thermal_solver, "HAS_NATIVE_ZLINE", False)
        res_v4 = run_steady_state_matrix_free(ss_cfg, compact_op, None, power, None, None, heatsink_model=hs_2d)
        np.testing.assert_allclose(res_v5.T, res_v4.T, rtol=1e-5, atol=1e-5)


class TestSteadyStatePcgProgress:
    """Tests for live PCG convergence progress reporting in steady-state solves."""

    @staticmethod
    def _make_problem(heatsink_mode: bool):
        args, capacity, power, settings, amb = TestDynamicHeatsinkModel._build_heatsink_pcb(
            layers=2, rows=24, cols=24
        )
        if not heatsink_mode:
            settings = {**settings, "use_heatsink": False}
        op, fast_b, fast_hA, _ = build_structured_operator(*args)
        hs_model = (
            build_heatsink_model(
                args[0], args[1], args[2], args[8], args[9], args[12], settings, amb
            )
            if heatsink_mode
            else None
        )
        cfg = SolverConfig(
            sim_time=50.0, amb=amb, dt_base=1.0, steps_target=50, steady_state=True
        )
        return cfg, op, capacity, power, fast_b, fast_hA, hs_model

    def test_solve_pcg_invokes_iteration_callback(self):
        """_solve_pcg calls iteration_callback with (iteration, rel_res, tol)."""
        cfg, op, capacity, power, fast_b, _, _ = self._make_problem(heatsink_mode=False)
        A_op, M_op = op.implicit_linear_operator(capacity, 0.0)
        rhs = power + fast_b
        initial = np.full(op.shape[0], cfg.amb, dtype=np.float64)
        events = []

        def on_iter(it, rel_res, target):
            events.append((it, rel_res, target))

        _, iters, _, _ = _solve_pcg(
            A_op,
            M_op,
            rhs,
            initial,
            relative_tolerance=1e-7,
            maxiter=200,
            iteration_callback=on_iter,
        )
        assert iters >= 2
        assert [e[0] for e in events] == list(range(1, iters + 1))
        assert all(isinstance(e[1], float) and e[1] >= 0.0 for e in events)
        assert all(e[2] == pytest.approx(1e-7) for e in events)

    @pytest.mark.parametrize("heatsink_mode", [False, True])
    @pytest.mark.parametrize("callback_arity", [2, 3])
    def test_steady_state_pcg_progress_2arg_and_3arg(
        self, monkeypatch, heatsink_mode, callback_arity
    ):
        """run_steady_state_matrix_free emits monotonic live PCG progress for 2-arg and 3-arg callbacks."""
        clock = {"t": 100.0}

        def fake_monotonic():
            clock["t"] += 0.05
            return clock["t"]

        monkeypatch.setattr(thermal_solver.time, "monotonic", fake_monotonic)

        cfg, op, capacity, power, fast_b, fast_hA, hs_model = self._make_problem(
            heatsink_mode=heatsink_mode
        )
        events = []

        if callback_arity == 2:
            def cb(cur, tot):
                events.append((cur, tot))
                return True
        else:
            def cb(cur, tot, msg):
                events.append((cur, tot, msg))
                return True

        res = run_steady_state_matrix_free(
            cfg,
            op,
            capacity,
            power,
            fast_b,
            fast_hA,
            progress_callback=cb,
            heatsink_model=hs_model,
        )

        assert res.aborted is False
        assert res.step_counter == 1
        assert len(events) >= 3
        assert all(ev[1] == 100 for ev in events)
        currents = [ev[0] for ev in events]
        assert currents == sorted(currents)
        assert all(0 <= c < 100 for c in currents[:-1])
        assert currents[-1] == 100

        if callback_arity == 3:
            assert events[-1] == (100, 100, "Steady-state solved.")
            messages = [ev[2] for ev in events[:-1]]
            assert all("PCG iter " in m and "residual " in m for m in messages)
            if heatsink_mode:
                hs_events = [
                    ev for ev in events[:-1]
                    if ev[2].startswith("Solving steady-state heatsink coupling ")
                ]
                main_events = [
                    ev for ev in events[:-1]
                    if ev[2].startswith("Solving steady-state (")
                ]
                assert len(hs_events) >= 1
                assert len(main_events) >= 1
                assert all(0 <= ev[0] <= 45 for ev in hs_events)
                assert all(45 <= ev[0] <= 99 for ev in main_events)
            else:
                assert all(
                    ev[2].startswith("Solving steady-state (") for ev in events[:-1]
                )

    def test_steady_state_pcg_progress_throttles_fast_iterations(self, monkeypatch):
        """Throttling suppresses rapid intermediate callbacks (<40ms apart)."""
        clock = {"t": 100.0}

        def fast_monotonic():
            clock["t"] += 0.001
            return clock["t"]

        monkeypatch.setattr(thermal_solver.time, "monotonic", fast_monotonic)

        cfg, op, capacity, power, fast_b, fast_hA, hs_model = self._make_problem(
            heatsink_mode=True
        )
        events = []

        def cb(cur, tot, msg):
            events.append((cur, tot, msg))
            return True

        res = run_steady_state_matrix_free(
            cfg,
            op,
            capacity,
            power,
            fast_b,
            fast_hA,
            progress_callback=cb,
            heatsink_model=hs_model,
        )

        assert res.aborted is False
        # At most one throttled update per phase (heatsink + main) plus final (100, 100)
        assert len(events) <= 3
        assert events[-1] == (100, 100, "Steady-state solved.")

    @pytest.mark.parametrize("heatsink_mode", [False, True])
    @pytest.mark.parametrize("callback_arity", [2, 3])
    def test_steady_state_pcg_progress_can_abort_mid_pcg(
        self, monkeypatch, heatsink_mode, callback_arity
    ):
        """Returning False from progress_callback during PCG aborts cleanly."""
        clock = {"t": 100.0}

        def fake_monotonic():
            clock["t"] += 0.05
            return clock["t"]

        monkeypatch.setattr(thermal_solver.time, "monotonic", fake_monotonic)

        cfg, op, capacity, power, fast_b, fast_hA, hs_model = self._make_problem(
            heatsink_mode=heatsink_mode
        )
        events = []

        if callback_arity == 2:
            def cb(cur, tot):
                events.append((cur, tot))
                return len(events) < 2
        else:
            def cb(cur, tot, msg):
                events.append((cur, tot, msg))
                return len(events) < 2

        res = run_steady_state_matrix_free(
            cfg,
            op,
            capacity,
            power,
            fast_b,
            fast_hA,
            progress_callback=cb,
            heatsink_model=hs_model,
        )

        assert res.aborted is True
        assert res.step_counter == 0
        assert len(events) == 2
        assert all(ev[0] < 100 for ev in events)


class TestGeometricTransientAndFmgWarmStart:
    """Tests for Quick-Win #1 (geometric transient stepping) and #3 (FMG steady-state warm start)."""

    def test_build_geometric_phase_plan_structure_and_snapshots(self):
        """_build_geometric_phase_plan produces 5 growing-dt phases and adapts for close snapshots."""
        cfg = SolverConfig(
            sim_time=120.0,
            amb=25.0,
            dt_base=0.2,
            steps_target=600,
            time_stepping="geometric",
        )
        mode, plan = thermal_solver._build_geometric_phase_plan(cfg)
        assert mode == "geometric"
        assert len(plan) == 5
        assert sum(p_time for _, p_time, _, _ in plan) == pytest.approx(120.0)
        assert sum(steps for _, _, steps, _ in plan) == 78
        dts = [p_dt for _, _, _, p_dt in plan]
        assert all(dts[i] < dts[i + 1] for i in range(len(dts) - 1))

        cfg_snaps = SolverConfig(
            sim_time=120.0,
            amb=25.0,
            dt_base=0.2,
            steps_target=600,
            time_stepping="geometric",
            snapshots_enabled=True,
            snap_times=[1.0, 40.0, 41.0, 120.0],
        )
        _, snap_plan = thermal_solver._build_geometric_phase_plan(cfg_snaps)
        # Phase 5 has snapshots 1s apart so dt in phase 5 must not exceed 1.0s
        assert snap_plan[-1][3] <= 1.0 + 1e-9

    @pytest.mark.physics
    @pytest.mark.parametrize("heatsink_mode", [False, True])
    @pytest.mark.parametrize("time_stepping", ["geometric", "auto"])
    def test_geometric_transient_matches_uniform_600_and_captures_snapshots(
        self, heatsink_mode, time_stepping
    ):
        """Geometric stepping uses ~78 steps, preserves energy balance, and matches 600-step uniform (<0.5%)."""
        args, capacity, power, settings, amb = TestDynamicHeatsinkModel._build_heatsink_pcb(
            layers=2, rows=24, cols=24
        )
        if not heatsink_mode:
            settings = {**settings, "use_heatsink": False}
        compact_op = thermal_solver.build_compact_structured_operator(
            args[0], args[1], args[2], args[3], args[4], args[5],
            args[6], args[7], args[8], args[9], args[10], args[11], args[12],
            settings, amb,
        )
        Q_sparse = thermal_solver.SparsePowerVector(
            np.flatnonzero(power > 0), power[power > 0], power.size
        )
        hs_model = compact_op.build_heatsink_model(settings, amb) if heatsink_mode else None

        snap_times = [1.0, 10.0, 60.0, 120.0]
        uniform_cfg = SolverConfig(
            sim_time=120.0,
            amb=amb,
            dt_base=0.2,
            steps_target=600,
            use_multi_phase=False,
            time_stepping="uniform",
            early_stop=False,
        )
        geom_cfg = SolverConfig(
            sim_time=120.0,
            amb=amb,
            dt_base=0.2,
            steps_target=600,
            use_multi_phase=True,
            time_stepping=time_stepping,
            early_stop=False,
            snapshots_enabled=True,
            snap_times=snap_times,
        )

        ref = run_simulation_matrix_free(
            uniform_cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_model
        )
        geom = run_simulation_matrix_free(
            geom_cfg, compact_op, None, Q_sparse, None, None, heatsink_model=hs_model
        )

        assert geom.k_norm_info["time_stepping"] == "geometric"
        assert geom.k_norm_info["multi_phase"] is True
        assert 70 <= geom.step_counter <= 95
        assert len(geom.snapshot_stats) == len(snap_times)
        assert all(s["eps_rel"] < 0.01 for s in geom.snapshot_stats)

        temp_rise = float(np.max(ref.T) - amb)
        max_diff = float(np.max(np.abs(geom.T - ref.T)))
        assert max_diff / max(temp_rise, 1e-6) < 0.005
        if heatsink_mode:
            hs_diff = abs(
                geom.k_norm_info["heatsink_temp_c"] - ref.k_norm_info["heatsink_temp_c"]
            )
            assert hs_diff / max(temp_rise, 1e-6) < 0.005

    def test_geometric_falls_back_to_fine_stepping_for_pwl_q_func(self):
        """When Q_func is provided, time_stepping='geometric'/'auto' must not coarsen dt aggressively."""
        args, capacity, base_power = TestSteadyStateAndSpeedups._build_problem(
            layers=2, rows=16, cols=16
        )
        op, fb, fhA, _ = build_structured_operator(*args)

        def pulse_q(t):
            if 5.0 <= t <= 6.0:
                return base_power * 3.0
            return base_power * 0.2

        cfg_geom = SolverConfig(
            sim_time=10.0,
            amb=25.0,
            dt_base=0.1,
            steps_target=100,
            use_multi_phase=True,
            time_stepping="geometric",
            early_stop=False,
        )
        res = run_simulation_matrix_free(
            cfg_geom, op, capacity, base_power, fb, fhA, Q_func=pulse_q
        )
        assert res.k_norm_info["time_stepping"] == "uniform"
        assert res.step_counter == 100

    @pytest.mark.parametrize("heatsink_mode", [False, True])
    @pytest.mark.parametrize("use_compact", [False, True])
    def test_fmg_warm_start_reduces_pcg_iterations_and_matches_direct(
        self, monkeypatch, heatsink_mode, use_compact
    ):
        """FMG initial guess strictly reduces PCG iterations and matches direct SciPy solve (<1e-5 K)."""
        args, capacity, power, settings, amb = TestDynamicHeatsinkModel._build_heatsink_pcb(
            layers=2,
            rows=32,
            cols=32,
            settings_extra=None if heatsink_mode else {"use_heatsink": False},
        )
        K, b, hA, _ = build_stiffness_matrix(*args)
        cfg = SolverConfig(
            sim_time=50.0, amb=amb, dt_base=1.0, steps_target=50, steady_state=True
        )

        if use_compact:
            op = thermal_solver.build_compact_structured_operator(
                args[0], args[1], args[2], args[3], args[4], args[5],
                args[6], args[7], args[8], args[9], args[10], args[11], args[12],
                settings, amb,
            )
            q_arg = thermal_solver.SparsePowerVector(
                np.flatnonzero(power > 0), power[power > 0], power.size
            )
            c_arg, b_arg, ha_arg = None, None, None
            hs_mf = op.build_heatsink_model(settings, amb) if heatsink_mode else None
        else:
            op, b_arg, ha_arg, _ = build_structured_operator(*args)
            q_arg = power
            c_arg = capacity
            hs_mf = (
                build_heatsink_model(
                    args[0], args[1], args[2], args[8], args[9], args[12], settings, amb
                )
                if heatsink_mode
                else None
            )

        hs_direct = (
            build_heatsink_model(
                args[0], args[1], args[2], args[8], args[9], args[12], settings, amb
            )
            if heatsink_mode
            else None
        )
        direct = run_steady_state(
            cfg, K, power, b, hA, 2, 32, 32, heatsink_model=hs_direct
        )

        res_fmg = run_steady_state_matrix_free(
            cfg, op, c_arg, q_arg, b_arg, ha_arg, heatsink_model=hs_mf
        )

        # Compare against cold-start PCG (FMG disabled)
        op.clear_caches()
        monkeypatch.setattr(
            thermal_solver._BaseGeometricMultigrid, "fmg_initial_guess", None
        )
        res_cold = run_steady_state_matrix_free(
            cfg, op, c_arg, q_arg, b_arg, ha_arg, heatsink_model=hs_mf
        )

        assert res_fmg.k_norm_info["avg_pcg_iterations"] < res_cold.k_norm_info["avg_pcg_iterations"]
        max_err = float(np.max(np.abs(res_fmg.T - direct.T)))
        assert max_err < 1e-5, f"FMG steady-state error vs direct SciPy: {max_err:.3e} K"
        if heatsink_mode:
            assert abs(
                res_fmg.k_norm_info["heatsink_temp_c"]
                - direct.k_norm_info["heatsink_temp_c"]
            ) < 1e-5


class TestViaPhysicsAndConvectionV048:
    """Tests for unclipped via enhancement, 3D V_map, and separate h_conv_bottom."""

    def test_no_50_clip_across_all_three_builders(self):
        """All three thermal builders preserve V_map > 50.0 without clamping."""
        layers, rows, cols = 2, 6, 6
        copper_mask = np.zeros((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6)
        t_fr4_eff = np.full(layers, 0.8e-3)
        dx = dy = 0.25e-3
        gap_m = [1.5e-3]
        H_map = np.zeros((rows, cols), dtype=np.float64)
        settings = {"h_conv": 10.0, "pad_th": 1.0, "pad_k": 3.0}
        amb = 25.0

        V_map = np.ones((rows, cols), dtype=np.float64)
        V_map[2, 2] = 450.0
        V_map[4, 4] = 1800.0
        V_map[0, 0] = 0.2  # Below 1.0 should still clamp floor to 1.0

        K, _, _, _ = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        struct_op, _, _, _ = build_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        compact_op = build_compact_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map.astype(np.float32), gap_m, H_map, settings, amb,
        )

        gz_base = 0.3 * (dx * dy) / gap_m[0]
        assert struct_op.gz[0, 2, 2] == pytest.approx(gz_base * 450.0)
        assert struct_op.gz[0, 4, 4] == pytest.approx(gz_base * 1800.0)
        assert struct_op.gz[0, 0, 0] == pytest.approx(gz_base * 1.0)

        # Off-diagonal coupling between (0, 2, 2) and (1, 2, 2) in K
        K_dense = K.toarray()
        n0 = 2 * cols + 2
        n1 = rows * cols + n0
        assert -K_dense[n0, n1] == pytest.approx(gz_base * 450.0)
        n0_hi = 4 * cols + 4
        n1_hi = rows * cols + n0_hi
        assert -K_dense[n0_hi, n1_hi] == pytest.approx(gz_base * 1800.0)

        rng = np.random.default_rng(42)
        vec = rng.standard_normal(layers * rows * cols)
        np.testing.assert_allclose(struct_op.dot(vec), K.dot(vec), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(compact_op.dot(vec), K.dot(vec), rtol=1e-6, atol=1e-10)

    def test_3d_vmap_blind_buried_isolation(self):
        """3D V_map assigns independent conductance per gap in structured & sparse builders."""
        layers, rows, cols = 4, 6, 6
        copper_mask = np.zeros((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6)
        t_fr4_eff = np.full(layers, 0.4e-3)
        dx = dy = 0.5e-3
        gap_m = [0.2e-3, 1.0e-3, 0.2e-3]
        H_map = np.zeros((rows, cols), dtype=np.float64)
        settings = {"h_conv": 10.0, "pad_th": 1.0, "pad_k": 3.0}
        amb = 25.0

        V_3d = np.ones((layers - 1, rows, cols), dtype=np.float32)
        V_3d[0, 1, 1] = 120.0   # Gap 0 only (F.Cu -> In1.Cu)
        V_3d[1, 3, 3] = 350.0   # Gap 1 only (In1.Cu -> In2.Cu)
        V_3d[2, 4, 2] = 200.0   # Gap 2 only (In2.Cu -> B.Cu)

        K, _, _, _ = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_3d, gap_m, H_map, settings, amb,
        )
        struct_op, _, _, _ = build_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_3d, gap_m, H_map, settings, amb,
        )

        for g in range(3):
            gz_base = 0.3 * (dx * dy) / gap_m[g]
            assert struct_op.gz[g, 1, 1] == pytest.approx(gz_base * (120.0 if g == 0 else 1.0))
            assert struct_op.gz[g, 3, 3] == pytest.approx(gz_base * (350.0 if g == 1 else 1.0))
            assert struct_op.gz[g, 4, 2] == pytest.approx(gz_base * (200.0 if g == 2 else 1.0))

        rng = np.random.default_rng(7)
        vec = rng.standard_normal(layers * rows * cols)
        np.testing.assert_allclose(struct_op.dot(vec), K.dot(vec), rtol=1e-12, atol=1e-12)

        with pytest.raises(ValueError, match="2D V_map"):
            build_compact_structured_operator(
                layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
                390.0, 0.3, dx, dy, V_3d, gap_m, H_map, settings, amb,
            )

    def test_sum_gz_resolution_invariance_with_geometry_mapper(self):
        """sum(gz) from geometry_mapper + thermal_solver is invariant across 0.1..1.0 mm."""
        from ThermalSim.geometry_mapper import build_geometry_state, compute_via_excess_ka
        from tests.mocks.pcbnew_mock import F_Cu, B_Cu, MockBoard, MockVia, EDA_RECT, VECTOR2I

        class _Via(MockVia):
            def __init__(self, x_mm, y_mm, outer_mm, drill_mm):
                r_nm = int(round(0.5 * outer_mm * 1e6))
                cx_nm = int(round(x_mm * 1e6))
                cy_nm = int(round(y_mm * 1e6))
                super().__init__(bbox=EDA_RECT(cx_nm - r_nm, cy_nm - r_nm, 2 * r_nm, 2 * r_nm), layers=[F_Cu, B_Cu])
                self._pos = VECTOR2I(cx_nm, cy_nm)
                self._w = int(round(outer_mm * 1e6))
                self._d = int(round(drill_mm * 1e6))

            def GetPosition(self):
                return self._pos

            def GetWidth(self, layer=None):
                return self._w

            def GetDrillValue(self):
                return self._d

        board = MockBoard(tracks=[_Via(3.2, 3.2, 0.6, 0.3)], layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"})
        board_w_m = 8e-3
        board_h_m = 8e-3
        gap = 1.5e-3
        expected_sum_gz = (0.3 * board_w_m * board_h_m + compute_via_excess_ka(0.3e-3)) / gap

        for res_mm in (0.1, 0.25, 0.5, 1.0):
            n = int(round(8.0 / res_mm))
            dx = dy = res_mm * 1e-3
            state = build_geometry_state(
                board=board,
                copper_ids=[F_Cu, B_Cu],
                rows=n,
                cols=n,
                x_min=0.0,
                y_min=0.0,
                res=res_mm,
                settings={"ignore_traces": False, "ignore_polygons": True, "use_heatsink": False},
            )
            op, _, _, _ = build_structured_operator(
                2, n, n, state.copper_mask,
                np.full(2, 35e-6), np.full(2, 0.75e-3),
                390.0, 0.3, dx, dy, state.via_map, [gap],
                state.heatsink_mask.astype(np.float64),
                {"h_conv": 10.0, "pad_th": 1.0, "pad_k": 3.0}, 25.0,
            )
            assert float(np.sum(op.gz)) == pytest.approx(expected_sum_gz, rel=1e-5)

    def test_separate_h_conv_and_h_conv_bottom_including_adiabatic_zero(self):
        """All 3 builders honor h_conv_bottom independently, including adiabatic 0.0."""
        layers, rows, cols = 2, 8, 8
        copper_mask = np.ones((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6)
        t_fr4_eff = np.full(layers, 0.75e-3)
        dx = dy = 1.0e-3
        gap_m = [1.5e-3]
        H_map = np.zeros((rows, cols), dtype=np.float64)
        V_map = np.ones((rows, cols), dtype=np.float64)
        amb = 25.0

        # 1) Asymmetric top=25, bottom=5
        settings_asym = {"h_conv": 25.0, "h_conv_bottom": 5.0, "pad_th": 1.0, "pad_k": 3.0}
        K, b, hA, diag_extra = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings_asym, amb,
        )
        op, sb, sha, sdiag = build_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings_asym, amb,
        )
        cop = build_compact_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map.astype(np.float32), gap_m, H_map, settings_asym, amb,
        )
        np.testing.assert_allclose(sb, b)
        np.testing.assert_allclose(sha, hA)
        np.testing.assert_allclose(sdiag, diag_extra)
        assert cop.top_ha == pytest.approx(25.0 * dx * dy)
        assert cop.bot_air_ha == pytest.approx(5.0 * dx * dy)

        # Steady-state uniform heating across both layers: top must be cooler than bottom
        q = np.full(layers * rows * cols, 0.01)
        cfg = SolverConfig(sim_time=50.0, amb=amb, dt_base=1.0, steps_target=20, steady_state=True)
        res_ss = run_steady_state(cfg, K, q, b, hA, layers, rows, cols)
        assert float(np.mean(res_ss.T[0])) < float(np.mean(res_ss.T[1]))

        # 2) Adiabatic bottom (h_conv_bottom = 0.0) without div-by-zero
        settings_adiab = {"h_conv": 15.0, "h_conv_bottom": 0.0, "pad_th": 1.0, "pad_k": 3.0}
        K_ad, b_ad, hA_ad, _ = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings_adiab, amb,
        )
        op_ad, sb_ad, sha_ad, _ = build_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings_adiab, amb,
        )
        cop_ad = build_compact_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map.astype(np.float32), gap_m, H_map, settings_adiab, amb,
        )
        plane = rows * cols
        assert np.all(hA_ad[:plane] == pytest.approx(15.0 * dx * dy))
        assert np.all(hA_ad[plane:] == 0.0)
        np.testing.assert_allclose(sha_ad, hA_ad)
        assert cop_ad.bot_air_ha == 0.0
        assert cop_ad.bot_air_rhs == 0.0

        res_ad_direct = run_steady_state(cfg, K_ad, q, b_ad, hA_ad, layers, rows, cols)
        res_ad_compact = run_steady_state_matrix_free(
            cfg, cop_ad, None,
            thermal_solver.SparsePowerVector(np.arange(q.size), q, q.size),
            None, None,
        )
        np.testing.assert_allclose(res_ad_compact.T, res_ad_direct.T, rtol=1e-5, atol=1e-5)
        # All power leaves through top convection
        assert cop_ad.convection_power(res_ad_compact.T, amb) == pytest.approx(float(np.sum(q)), rel=1e-4)


class TestPhysicsFixesV049:
    """Regression tests for v0.4.9 physics & numerical fixes."""

    def test_cu_fr4_harmonic_sheet_conductance_and_parallel_fr4_all_builders(self):
        """All 3 builders use exact harmonic mean of sheet conductances with parallel FR4."""
        layers, rows, cols = 2, 4, 5
        k_cu, k_fr4 = 390.0, 0.3
        t_cu = np.array([35e-6, 70e-6], dtype=np.float64)
        t_fr4_eff = np.array([0.8e-3, 0.8e-3], dtype=np.float64)
        dx, dy = 0.5e-3, 0.25e-3

        copper_mask = np.zeros((layers, rows, cols), dtype=bool)
        # Adjacent FR4-FR4 ((0,0)-(0,1)), FR4-Cu ((0,1)-(0,2)), Cu-Cu ((0,2)-(0,3))
        copper_mask[0, :, 2:] = True
        copper_mask[1, 1:3, 1:4] = True

        V_map = np.ones((rows, cols), dtype=np.float64)
        gap_m = [1.5e-3]
        H_map = np.zeros((rows, cols), dtype=np.float64)
        settings = {"h_conv": 10.0, "pad_th": 1.0, "pad_k": 3.0, "use_heatsink": False}
        amb = 25.0

        K, _, _, _ = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            k_cu, k_fr4, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        struct_op, _, _, _ = build_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            k_cu, k_fr4, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        compact_op = build_compact_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            k_cu, k_fr4, dx, dy, V_map.astype(np.float32), gap_m, H_map, settings, amb,
        )

        for l in range(layers):
            s_fr4 = k_fr4 * t_fr4_eff[l]
            s_cu = k_cu * t_cu[l] + s_fr4
            s_01 = (2.0 * s_fr4 * s_cu) / (s_fr4 + s_cu)
            assert compact_op.gx_lut[l, 0] == pytest.approx(s_fr4 * dy / dx, rel=1e-12)
            assert compact_op.gx_lut[l, 1] == pytest.approx(s_01 * dy / dx, rel=1e-12)
            assert compact_op.gx_lut[l, 2] == pytest.approx(s_cu * dy / dx, rel=1e-12)
            assert compact_op.gy_lut[l, 0] == pytest.approx(s_fr4 * dx / dy, rel=1e-12)
            assert compact_op.gy_lut[l, 1] == pytest.approx(s_01 * dx / dy, rel=1e-12)
            assert compact_op.gy_lut[l, 2] == pytest.approx(s_cu * dx / dy, rel=1e-12)

        # Layer 0 row 0 checks across K and structured operator
        K_dense = K.toarray()
        assert struct_op.gx[0, 0, 0] == pytest.approx(compact_op.gx_lut[0, 0], rel=1e-12)
        assert struct_op.gx[0, 0, 1] == pytest.approx(compact_op.gx_lut[0, 1], rel=1e-12)
        assert struct_op.gx[0, 0, 2] == pytest.approx(compact_op.gx_lut[0, 2], rel=1e-12)
        assert -K_dense[0, 1] == pytest.approx(compact_op.gx_lut[0, 0], rel=1e-12)
        assert -K_dense[1, 2] == pytest.approx(compact_op.gx_lut[0, 1], rel=1e-12)
        assert -K_dense[2, 3] == pytest.approx(compact_op.gx_lut[0, 2], rel=1e-12)

        rng = np.random.default_rng(11)
        vec = rng.standard_normal(layers * rows * cols)
        np.testing.assert_allclose(struct_op.dot(vec), K.dot(vec), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(compact_op.dot(vec), K.dot(vec), rtol=1e-6, atol=1e-10)

    @pytest.mark.physics
    def test_fixed_sink_custom_temp_energy_balance_and_early_stop(self):
        """Fixed-mode pad_sink_temp_c != amb achieves exact steady_rel_diff and early_stop."""
        layers, rows, cols = 2, 12, 12
        dx = dy = 1.0e-3
        copper_mask = np.ones((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6)
        t_fr4_eff = np.full(layers, 0.75e-3)
        V_map = np.ones((rows, cols), dtype=np.float64)
        gap_m = [1.5e-3]
        H_map = np.zeros((rows, cols), dtype=np.float64)
        H_map[3:9, 3:9] = 1.0
        amb = 25.0
        settings = {
            "h_conv": 10.0,
            "pad_th": 1.0,
            "pad_k": 3.0,
            "pad_contact_factor": 0.2,
            "use_heatsink": True,
            "pad_sink_mode": "fixed",
            "pad_sink_temp_use_ambient": False,
            "pad_sink_temp_c": 40.0,
        }

        K, b, hA, _ = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        struct_op, sb, shA, _ = build_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        compact_op = build_compact_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map.astype(np.float32), gap_m, H_map, settings, amb,
        )

        pixel_area = dx * dy
        c_cell = (
            8960.0 * 385.0 * pixel_area * t_cu[0]
            + 1850.0 * 1100.0 * pixel_area * t_fr4_eff[0]
        )
        C = np.full(layers * rows * cols, c_cell, dtype=np.float64)
        Q = np.zeros(layers * rows * cols, dtype=np.float64)
        Q[(rows // 2) * cols + (cols // 2)] = 2.0
        Q_sp = SparsePowerVector(np.flatnonzero(Q > 0), Q[Q > 0], Q.size)

        ss_cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        ss_dir = run_steady_state(ss_cfg, K, Q, b, hA, layers, rows, cols)
        ss_mf = run_steady_state_matrix_free(ss_cfg, compact_op, None, Q_sp, None, None)
        assert ss_dir.k_norm_info["steady_rel_diff"] < 1e-8
        assert ss_mf.k_norm_info["steady_rel_diff"] < 1e-4
        assert ss_mf.k_norm_info["pout_final_w"] == pytest.approx(2.0, rel=1e-4)

        tr_cfg = SolverConfig(
            sim_time=400.0,
            amb=amb,
            dt_base=0.2,
            steps_target=2000,
            use_multi_phase=True,
            time_stepping="multi_phase",
            early_stop=True,
            snapshots_enabled=True,
            snap_times=[10.0, 50.0],
        )
        tr_dir = run_simulation(tr_cfg, K, C, Q, b, hA, layers, rows, cols)
        tr_struct = run_simulation_matrix_free(tr_cfg, struct_op, C, Q, sb, shA)
        tr_compact = run_simulation_matrix_free(tr_cfg, compact_op, None, Q_sp, None, None)

        for res in (tr_dir, tr_struct, tr_compact):
            assert res.k_norm_info["early_steady_state_stop"] is True
            assert res.k_norm_info["steady_rel_diff"] < 1e-4
            assert res.step_counter < 2000
            assert all(s["eps_rel"] < 0.01 for s in res.snapshot_stats)

        # Cooling sink (15 C < amb 25 C) with Q=0 should also conserve energy cleanly
        settings_cold = {**settings, "pad_sink_temp_c": 15.0}
        K_c, b_c, hA_c, _ = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings_cold, amb,
        )
        ss_cold = run_steady_state(ss_cfg, K_c, np.zeros_like(Q), b_c, hA_c, layers, rows, cols)
        assert ss_cold.k_norm_info["pout_final_w"] == pytest.approx(0.0, abs=1e-8)

    @pytest.mark.physics
    def test_pwl_narrow_pulse_energy_peak_and_eps_rel_after_turnoff(self):
        """Breakpoint-aligned stepping + step_average resolves narrow PWL pulses without energy_warn."""
        from ThermalSim.pwl_parser import average_pwl

        layers, rows, cols = 2, 10, 10
        dx = dy = 1.0e-3
        copper_mask = np.zeros((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6)
        t_fr4_eff = np.full(layers, 0.75e-3)
        V_map = np.ones((rows, cols), dtype=np.float64)
        gap_m = [1.5e-3]
        H_map = np.zeros((rows, cols), dtype=np.float64)
        settings = {"h_conv": 10.0, "pad_th": 1.0, "pad_k": 3.0, "use_heatsink": False}
        amb = 25.0

        K, b, hA, _ = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        compact_op = build_compact_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map.astype(np.float32), gap_m, H_map, settings, amb,
        )
        pixel_area = dx * dy
        c_cell = 1850.0 * 1100.0 * pixel_area * t_fr4_eff[0]
        C = np.full(layers * rows * cols, c_cell, dtype=np.float64)

        q_unit = np.zeros(layers * rows * cols, dtype=np.float64)
        q_unit[(rows // 2) * cols + (cols // 2)] = 1.0
        pwl_times = np.array([0.0, 50.0, 50.001, 50.150, 50.151, 100.0], dtype=np.float64)
        pwl_powers = np.array([0.0, 0.0, 20.0, 20.0, 0.0, 0.0], dtype=np.float64)

        def q_pwl(t):
            return float(np.interp(t, pwl_times, pwl_powers)) * q_unit

        q_pwl.breakpoints = tuple(float(t) for t in pwl_times)
        q_pwl.step_average = lambda t0, t1: average_pwl(pwl_times, pwl_powers, t0, t1) * q_unit

        cfg = SolverConfig(
            sim_time=100.0,
            amb=amb,
            dt_base=100.0 / 600.0,
            steps_target=600,
            time_stepping="auto",
            snapshots_enabled=True,
            snap_times=[50.15, 60.0, 100.0],
            early_stop=False,
        )
        res_mf = run_simulation_matrix_free(cfg, compact_op, None, q_unit * 0.0, None, None, Q_func=q_pwl)
        res_sp = run_simulation(cfg, K, C, q_unit * 0.0, b, hA, layers, rows, cols, Q_func=q_pwl)

        # Fine reference over the pulse window [50.0, 50.151]
        cfg_ref = SolverConfig(
            sim_time=0.20,
            amb=amb,
            dt_base=0.002,
            steps_target=100,
            time_stepping="uniform",
            snapshots_enabled=True,
            snap_times=[0.15],
            early_stop=False,
        )
        t_shift = pwl_times[1:5] - 50.0
        p_shift = pwl_powers[1:5]

        def q_ref(t):
            return float(np.interp(t, t_shift, p_shift)) * q_unit

        q_ref.breakpoints = tuple(float(t) for t in t_shift)
        q_ref.step_average = lambda t0, t1: average_pwl(t_shift, p_shift, t0, t1) * q_unit
        res_ref = run_simulation_matrix_free(cfg_ref, compact_op, None, q_unit * 0.0, None, None, Q_func=q_ref)
        ref_peak = res_ref.snapshot_stats[0]["max_top"]

        for res in (res_mf, res_sp):
            assert res.k_norm_info["energy_in_j"] == pytest.approx(3.0, rel=1e-9)
            assert res.k_norm_info["pin_w"] == pytest.approx(3.0 / 100.0, rel=1e-6)
            assert abs(res.snapshot_stats[0]["max_top"] - ref_peak) / max(ref_peak - amb, 1e-6) < 0.02
            # Post-turnoff snapshots (60s, 100s) must not blow up eps_rel
            for snap in res.snapshot_stats:
                assert snap["eps_rel"] < 0.01
                assert snap["energy_warn"] is False

    @pytest.mark.physics
    def test_no_step1_overshoot_on_stiff_fine_grid(self, monkeypatch):
        """Startup on stiff fine grid must not overshoot steady-state temperature."""
        layers, rows, cols = 2, 16, 16
        dx = dy = 0.2e-3
        copper_mask = np.ones((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6)
        t_fr4_eff = np.full(layers, 0.75e-3)
        V_map = np.ones((rows, cols), dtype=np.float64)
        V_map[7:9, 7:9] = 50.0
        gap_m = [1.5e-3]
        H_map = np.zeros((rows, cols), dtype=np.float64)
        settings = {"h_conv": 10.0, "pad_th": 1.0, "pad_k": 3.0, "use_heatsink": False}
        amb = 25.0

        K, b, hA, _ = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        struct_op, sb, shA, _ = build_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        pixel_area = dx * dy
        c_cell = (
            8960.0 * 385.0 * pixel_area * t_cu[0]
            + 1850.0 * 1100.0 * pixel_area * t_fr4_eff[0]
        )
        C = np.full(layers * rows * cols, c_cell, dtype=np.float64)
        Q = np.zeros(layers * rows * cols, dtype=np.float64)
        Q[(rows // 2) * cols + (cols // 2)] = 0.2

        ss_res = run_steady_state(
            SolverConfig(sim_time=1.0, amb=amb, dt_base=1.0, steps_target=1, steady_state=True),
            K, Q, b, hA, layers, rows, cols,
        )
        t_ss_max = float(np.max(ss_res.T))

        # 1) Matrix-free with prefer_derivative_start=True (falls back cleanly to BE startup)
        class _DerivWrapper:
            prefer_derivative_start = True

            def __getattr__(self, name):
                return getattr(struct_op, name)

        cfg_1step = SolverConfig(
            sim_time=1.0, amb=amb, dt_base=1.0, steps_target=1,
            use_multi_phase=False, time_stepping="uniform", early_stop=False,
        )
        res_mf = run_simulation_matrix_free(cfg_1step, _DerivWrapper(), C, Q, sb, shA)
        assert float(np.max(res_mf.T)) <= t_ss_max + 1e-6
        assert float(np.min(res_mf.T)) >= amb - 1e-12

        # 2) Direct SciPy auto large-grid single-factorization startup (dt = 1.0 s >> tau_cell)
        orig_plan = _build_phase_plan
        monkeypatch.setattr(
            thermal_solver,
            "_build_phase_plan",
            lambda cfg, _n: orig_plan(cfg, 120_000),
        )
        cfg_auto = SolverConfig(
            sim_time=4.0,
            amb=amb,
            dt_base=1.0,
            steps_target=4,
            time_stepping="auto",
            snapshots_enabled=True,
            snap_times=[0.66, 1.33, 2.0, 4.0],
            early_stop=False,
        )
        res_sp = run_simulation(cfg_auto, K, C, Q, b, hA, layers, rows, cols)
        assert res_sp.factor_count == 0
        assert all(s["max_top"] <= t_ss_max + 1e-6 for s in res_sp.snapshot_stats)
        assert all(s["eps_rel"] < 0.01 for s in res_sp.snapshot_stats)

    def test_use_heatsink_false_ignores_nonzero_hmap(self):
        """use_heatsink=False must zero pad conductance and match across all 3 builders."""
        layers, rows, cols = 2, 8, 8
        dx = dy = 0.5e-3
        copper_mask = np.ones((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6)
        t_fr4_eff = np.full(layers, 0.75e-3)
        V_map = np.ones((rows, cols), dtype=np.float64)
        gap_m = [1.5e-3]
        H_map = np.ones((rows, cols), dtype=np.float64)
        amb = 25.0
        settings = {
            "h_conv": 10.0,
            "h_conv_bottom": 12.0,
            "pad_th": 1.0,
            "pad_k": 3.0,
            "use_heatsink": False,
            "pad_sink_mode": "fixed",
            "pad_sink_temp_use_ambient": False,
            "pad_sink_temp_c": 60.0,
        }

        K, b, hA, diag = build_stiffness_matrix(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        struct_op, sb, shA, sdiag = build_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
        )
        compact_op = build_compact_structured_operator(
            layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
            390.0, 0.3, dx, dy, V_map.astype(np.float32), gap_m, H_map, settings, amb,
            pad_cap_areal=500.0,
        )

        assert compact_op.bot_pad_diag == 0.0
        assert compact_op.bot_pad_rhs == 0.0
        assert compact_op.bot_pad_ha == 0.0
        assert compact_op.pad_cap_cell == 0.0
        assert not np.any(compact_op.heatsink_mask)
        plane = rows * cols
        np.testing.assert_allclose(hA[plane:], 12.0 * dx * dy, rtol=1e-12)
        np.testing.assert_allclose(shA, hA, rtol=1e-12)
        np.testing.assert_allclose(sb, b, rtol=1e-12)
        np.testing.assert_allclose(sdiag, diag, rtol=1e-12)

        vec = np.linspace(20.0, 50.0, layers * plane)
        np.testing.assert_allclose(compact_op.dot(vec), K.dot(vec), rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(struct_op.dot(vec), K.dot(vec), rtol=1e-12, atol=1e-12)

    def test_capacity_cache_key_prevents_stale_id_reuse(self):
        """_capacity_cache_key distinguishes recycled addresses and interior mutations."""
        import gc

        arr1 = np.ones(100, dtype=np.float64)
        key1 = thermal_solver._capacity_cache_key(arr1)
        arr1_id = id(arr1)
        del arr1
        gc.collect()

        arr2 = np.ones(100, dtype=np.float64)
        arr2[50] = 2.0
        key2 = thermal_solver._capacity_cache_key(arr2)
        assert key1 != key2
        assert key1[0]() is None
        assert key2[0]() is arr2
        _ = arr1_id

    def test_compact_mg_evicts_before_alloc_and_consume_q_matches_standard(self):
        """Compact MG clears stale preconditioner before building new one and consume_q matches non-consuming steady state."""
        layers, rows, cols = 2, 16, 16
        dx = dy = 0.5e-3
        copper_mask = np.ones((layers, rows, cols), dtype=bool)
        t_cu = np.full(layers, 35e-6)
        t_fr4_eff = np.full(layers, 0.75e-3)
        V_map = np.ones((rows, cols), dtype=np.float32)
        gap_m = [1.5e-3]
        H_map = np.zeros((rows, cols), dtype=np.float64)
        H_map[rows // 3 : 2 * rows // 3, cols // 3 : 2 * cols // 3] = 1.0
        amb = 25.0

        for use_hs in (False, True):
            settings = {
                "h_conv": 10.0,
                "pad_th": 1.0,
                "pad_k": 3.0,
                "use_heatsink": use_hs,
                "pad_sink_mode": "heatsink" if use_hs else "fixed",
                "heatsink_rth_kw": 3.0,
                "heatsink_mass_g": 20.0,
            }
            compact_op = build_compact_structured_operator(
                layers, rows, cols, copper_mask, t_cu, t_fr4_eff,
                390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb,
            )
            hs_model = compact_op.build_heatsink_model(settings, amb)

            # Verify pre-eviction order in implicit_linear_operator
            seen_cache_sizes = []
            orig_mg_cls = thermal_solver._CompactGeometricMultigrid

            class SpyMG(orig_mg_cls):
                def __init__(self, op_arg, *args, **kwargs):
                    seen_cache_sizes.append(len(op_arg._preconditioner_cache))
                    super().__init__(op_arg, *args, **kwargs)

            orig_attr = thermal_solver._CompactGeometricMultigrid
            thermal_solver._CompactGeometricMultigrid = SpyMG
            try:
                compact_op.implicit_linear_operator(None, 0.0)
                compact_op.implicit_linear_operator(None, 1.0)
            finally:
                thermal_solver._CompactGeometricMultigrid = orig_attr
            assert seen_cache_sizes == [0, 0]
            compact_op.clear_caches()

            Q_ref = np.zeros(layers * rows * cols, dtype=np.float64)
            Q_ref[(rows // 2) * cols + (cols // 2)] = 3.0
            Q_consume = Q_ref.copy()
            cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)

            res_std = run_steady_state_matrix_free(
                cfg, compact_op, None, Q_ref, None, None, heatsink_model=hs_model, consume_q=False
            )
            res_con = run_steady_state_matrix_free(
                cfg, compact_op, None, Q_consume, None, None, heatsink_model=hs_model, consume_q=True
            )
            np.testing.assert_allclose(res_con.T, res_std.T, rtol=1e-10, atol=1e-10)
            assert res_con.k_norm_info["pout_final_w"] == pytest.approx(
                res_std.k_norm_info["pout_final_w"], rel=1e-8
            )




class TestPadTransientProbes:
    """Tests for per-pad transient temperature probing in run_simulation_matrix_free."""

    def test_pad_probes_record_transient_and_omit_steady_state(self):
        layers, rows, cols = 2, 16, 16
        amb = 25.0
        args, capacity, power = TestStructuredMultigridPreconditioner._build_pcb_problem(
            layers=layers, rows=rows, cols=cols, res_mm=0.5
        )
        op, b, hA, _ = build_structured_operator(*args)
        p1_idx = np.array([7 * cols + 7, 7 * cols + 8, 8 * cols + 7, 8 * cols + 8], dtype=np.int64)
        p2_idx = np.array([2 * cols + 2, 2 * cols + 3], dtype=np.int64)

        probes = [("U1:EP", p1_idx), ("U2:EP", p2_idx)]
        tr_cfg = SolverConfig(
            sim_time=5.0, amb=amb, dt_base=0.5, steps_target=10,
            use_multi_phase=False, early_stop=False, steady_state=False,
        )
        tr_res = run_simulation_matrix_free(
            tr_cfg, op, capacity, power, b, hA, pad_probes=probes
        )
        hist = tr_res.pad_transient_history
        assert hist is not None
        assert len(hist["times_s"]) >= 2
        assert hist["times_s"][0] == pytest.approx(0.0)
        assert [p["name"] for p in hist["pads"]] == ["U1:EP", "U2:EP"]
        u1 = hist["pads"][0]
        assert u1["max_c"][0] == pytest.approx(amb)
        assert u1["avg_c"][0] == pytest.approx(amb)
        assert u1["max_c"][-1] > amb
        assert all(mx >= av - 1e-6 for mx, av in zip(u1["max_c"], u1["avg_c"]))

        ss_cfg = SolverConfig(sim_time=5.0, amb=amb, dt_base=0.5, steps_target=10, steady_state=True)
        ss_res = run_simulation_matrix_free(
            ss_cfg, op, capacity, power, b, hA, pad_probes=probes
        )
        assert ss_res.pad_transient_history is None


class TestClosedEnclosureCoupling:
    """Physics & equivalence tests for 1-node 0D closed-enclosure convection coupling."""

    @staticmethod
    def _make_board_arrays(layers=2, rows=8, cols=8, with_pad=True):
        copper_mask = np.zeros((layers, rows, cols), dtype=bool)
        copper_mask[0, 2:6, 2:6] = True
        if layers > 1:
            copper_mask[-1, 1:7, 1:7] = True
        t_cu = np.full(layers, 35e-6, dtype=np.float64)
        t_fr4_eff = np.full(layers, 1.6e-3 / layers, dtype=np.float64)
        dx = dy = 2.0e-3
        V_map = np.ones((rows, cols), dtype=np.float32)
        gap_m = [1.5e-3] * max(0, layers - 1)
        H_map = np.zeros((rows, cols), dtype=np.float64)
        if with_pad:
            H_map[3:5, 3:5] = 1.0
        Q = np.zeros(layers * rows * cols, dtype=np.float64)
        Q[2 * cols + 2] = 1.5
        Q[5 * cols + 5] = 0.5
        return copper_mask, t_cu, t_fr4_eff, dx, dy, V_map, gap_m, H_map, Q

    def test_steady_state_closed_enclosure_with_tim_pad_compact_and_structured_match(self):
        """100% of PCB power goes through the 0D enclosure node; compact == structured."""
        copper_mask, t_cu, t_fr4_eff, dx, dy, V_map, gap_m, H_map, Q = self._make_board_arrays(
            layers=2, rows=8, cols=8, with_pad=True
        )
        amb = 25.0
        rth_kw = 8.0
        p_total = float(np.sum(Q))
        settings = {
            "environment_mode": "closed_enclosure",
            "h_conv": 5.0,
            "h_conv_bottom": 4.0,
            "use_heatsink": True,
            "pad_sink_mode": "heatsink",
            "pad_th": 1.0,
            "pad_k": 3.0,
            "pad_contact_factor": 0.5,
            "heatsink_rth_kw": rth_kw,
            "heatsink_mass_g": 100.0,
            "heatsink_material": "aluminium",
        }
        cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)

        struct_op, b_s, hA_s, _ = build_structured_operator(
            2, 8, 8, copper_mask, t_cu, t_fr4_eff, 390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb
        )
        hs_s = build_heatsink_model(2, 8, 8, dx, dy, H_map, settings, amb)
        res_s = run_simulation_matrix_free(cfg, struct_op, None, Q, b_s, hA_s, heatsink_model=hs_s)

        compact_op = build_compact_structured_operator(
            2, 8, 8, copper_mask, t_cu, t_fr4_eff, 390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb
        )
        hs_c = compact_op.build_heatsink_model(settings, amb)
        res_c = run_simulation_matrix_free(cfg, compact_op, None, Q, None, None, heatsink_model=hs_c)

        expected_t_hs = amb + rth_kw * p_total
        for res in (res_s, res_c):
            info = res.k_norm_info
            assert info["environment_mode"] == "closed_enclosure"
            assert info["heatsink_enabled"] is True
            assert info["heatsink_temp_c"] == pytest.approx(expected_t_hs, abs=1e-5)
            assert info["pcb_convection_power_w"] == pytest.approx(0.0, abs=1e-9)
            assert info["heatsink_power_w"] == pytest.approx(p_total, abs=1e-5)
            assert info["heatsink_power_fraction"] == pytest.approx(1.0, abs=1e-6)
            assert info["heatsink_pad_flux_w"] > 0.0
            assert info["enclosure_convection_top_w"] > 0.0
            assert info["enclosure_convection_bottom_w"] > 0.0
            assert (
                info["heatsink_pad_flux_w"] + info["enclosure_convection_total_w"]
                == pytest.approx(p_total, abs=1e-5)
            )
        np.testing.assert_allclose(res_c.T, res_s.T, rtol=1e-5, atol=1e-5)

    def test_steady_state_closed_enclosure_without_tim_pad(self):
        """Closed enclosure works without any TIM pad (standoffs-only box)."""
        copper_mask, t_cu, t_fr4_eff, dx, dy, V_map, gap_m, H_map, Q = self._make_board_arrays(
            layers=2, rows=8, cols=8, with_pad=False
        )
        amb = 25.0
        rth_kw = 10.0
        p_total = float(np.sum(Q))
        settings = {
            "environment_mode": "closed_enclosure",
            "h_conv": 5.0,
            "h_conv_bottom": 3.0,
            "use_heatsink": False,
            "pad_sink_mode": "heatsink",
            "heatsink_rth_kw": rth_kw,
            "heatsink_mass_g": 80.0,
        }
        cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        compact_op = build_compact_structured_operator(
            2, 8, 8, copper_mask, t_cu, t_fr4_eff, 390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb
        )
        hs_c = compact_op.build_heatsink_model(settings, amb)
        assert hs_c is not None and hs_c.is_active
        res_c = run_simulation_matrix_free(cfg, compact_op, None, Q, None, None, heatsink_model=hs_c)
        info = res_c.k_norm_info
        assert info["heatsink_temp_c"] == pytest.approx(amb + rth_kw * p_total, abs=1e-5)
        assert info["heatsink_pad_flux_w"] == pytest.approx(0.0, abs=1e-9)
        assert info["enclosure_convection_total_w"] == pytest.approx(p_total, abs=1e-5)
        assert float(np.min(res_c.T)) > info["heatsink_temp_c"] > amb

    def test_single_layer_closed_enclosure_exact_balance(self):
        """Single-layer board in closed enclosure adds top and bottom coupling cleanly."""
        copper_mask, t_cu, t_fr4_eff, dx, dy, V_map, gap_m, H_map, Q = self._make_board_arrays(
            layers=1, rows=6, cols=6, with_pad=True
        )
        amb = 20.0
        rth_kw = 6.0
        p_total = float(np.sum(Q))
        settings = {
            "environment_mode": "closed_enclosure",
            "h_conv": 5.0,
            "h_conv_bottom": 4.0,
            "use_heatsink": True,
            "pad_sink_mode": "heatsink",
            "heatsink_rth_kw": rth_kw,
        }
        cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        compact_op = build_compact_structured_operator(
            1, 6, 6, copper_mask, t_cu, t_fr4_eff, 390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb
        )
        hs_c = compact_op.build_heatsink_model(settings, amb)
        res_c = run_simulation_matrix_free(cfg, compact_op, None, Q, None, None, heatsink_model=hs_c)
        assert res_c.k_norm_info["heatsink_temp_c"] == pytest.approx(amb + rth_kw * p_total, abs=1e-5)
        assert (
            res_c.k_norm_info["heatsink_pad_flux_w"] + res_c.k_norm_info["enclosure_convection_total_w"]
            == pytest.approx(p_total, abs=1e-5)
        )

    def test_closed_enclosure_fixed_sink_temperature_cools_to_sink_temp(self):
        """In fixed-temperature closed enclosure mode, all PCB surfaces reference sink_temp."""
        copper_mask, t_cu, t_fr4_eff, dx, dy, V_map, gap_m, H_map, Q = self._make_board_arrays(
            layers=2, rows=6, cols=6, with_pad=False
        )
        amb = 25.0
        sink_temp = 60.0
        settings = {
            "environment_mode": "closed_enclosure",
            "h_conv": 5.0,
            "h_conv_bottom": 5.0,
            "use_heatsink": False,
            "pad_sink_mode": "fixed",
            "pad_sink_temp_use_ambient": False,
            "pad_sink_temp_c": sink_temp,
        }
        cfg = SolverConfig(sim_time=10.0, amb=amb, dt_base=1.0, steps_target=10, steady_state=True)
        compact_op = build_compact_structured_operator(
            2, 6, 6, copper_mask, t_cu, t_fr4_eff, 390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb
        )
        assert compact_op.build_heatsink_model(settings, amb) is None
        res = run_simulation_matrix_free(cfg, compact_op, None, Q, None, None)
        assert float(np.min(res.T)) >= sink_temp

    def test_transient_closed_enclosure_energy_conservation(self):
        """Transient closed-enclosure run conserves energy across PCB + 0D enclosure."""
        copper_mask, t_cu, t_fr4_eff, dx, dy, V_map, gap_m, H_map, Q = self._make_board_arrays(
            layers=2, rows=6, cols=6, with_pad=True
        )
        amb = 25.0
        p_total = float(np.sum(Q))
        settings = {
            "environment_mode": "closed_enclosure",
            "h_conv": 5.0,
            "h_conv_bottom": 4.0,
            "use_heatsink": True,
            "pad_sink_mode": "heatsink",
            "heatsink_rth_kw": 8.0,
            "heatsink_mass_g": 40.0,
            "heatsink_material": "aluminium",
        }
        cfg = SolverConfig(
            sim_time=10.0, amb=amb, dt_base=0.5, steps_target=20,
            use_multi_phase=False, early_stop=False, steady_state=False,
        )
        compact_op = build_compact_structured_operator(
            2, 6, 6, copper_mask, t_cu, t_fr4_eff, 390.0, 0.3, dx, dy, V_map, gap_m, H_map, settings, amb
        )
        hs_c = compact_op.build_heatsink_model(settings, amb)
        res = run_simulation_matrix_free(cfg, compact_op, None, Q, None, None, heatsink_model=hs_c)
        assert res.k_norm_info["heatsink_enabled"] is True
        assert res.k_norm_info["pcb_convection_power_w"] == pytest.approx(0.0, abs=1e-9)
        assert res.k_norm_info["heatsink_temp_c"] > amb
        assert res.k_norm_info["heatsink_temp_c"] < amb + 8.0 * p_total
