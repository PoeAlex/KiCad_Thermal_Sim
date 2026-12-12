"""Cross-check compressed operators against independent full-grid assembly."""

import numpy as np
import pytest

from ThermalSim import indexed_grid as indexed, simulation_core as core
from ThermalSim import thermal_solver as ts, workflow


def test_preflight_memory(monkeypatch):
    monkeypatch.setattr(core, "INDEXED_AVAILABLE", True)
    def bounds(steady):
        return core.estimate_solver_cost(
            4_000_000, dict(_outline_grid=True, steady_state=steady),
            has_native_compact=True, has_native_mg=True)[:2]

    assert bounds(True)[1] < bounds(False)[1]
    monkeypatch.setattr(workflow, "available_memory_mib", lambda: 512)
    assert workflow.memory_pressure_warning(bounds(True)[1]) is None
    assert "512 MiB" in workflow.memory_pressure_warning(bounds(False)[1])
    monkeypatch.setattr(workflow, "available_memory_mib", lambda: None)
    assert workflow.memory_pressure_warning(10000) is None


@pytest.mark.skipif(not indexed.INDEXED_AVAILABLE, reason="Requires native indexed kernels")
@pytest.mark.parametrize("rows,cols", [(5, 6), (19, 17), (20, 18)])
@pytest.mark.parametrize("steady", [True, False])
def test_multistrip_equivalence(monkeypatch, rows, cols, steady):
    rng = np.random.default_rng(42)
    layers = 3
    monkeypatch.setattr(indexed, "_STRIP_NODES", layers * cols * 3)
    board = np.ones((rows, cols))
    board[:, 0] = .65
    board[1:4, 2:4] = 0.
    vias = np.ones((layers-1, rows, cols))
    vias[0, 0, 1] = 12.
    barrels = np.array([[3*cols+1, 0, 2, 2e-8, 1e-7], [2*cols+1, 1, 2, 1e-8, 5e-8]])
    pad = np.zeros_like(board)
    pad[-1, -2:] = .35
    settings = dict(_board=board, _barrels=barrels, materials={"k_fr4_xy": .61},
                    pad_cap_areal=500., pad_sink_temp_use_ambient=False, pad_sink_temp_c=32.)
    copper = rng.choice([.0, .35, 1.], size=(layers, rows, cols))
    gaps = [.0005, .0007]
    cu = [35e-6]*layers
    common = (layers, rows, cols, copper, cu, [.00025, .0006, .00035])
    args = (*common, 390., .31, .001, .0008, vias, gaps, pad, settings, 25.)
    material = dict(rho_cu=8960., cp_cu=385., rho_fr4=1850., cp_fr4=1100.)
    dense, b, ha, _ = ts.build_structured_operator(*args)
    cap = core.build_dense_capacity(*common, 8e-7, *material.values(), 500., pad)
    core.correct_capacity(cap, settings, gaps, cu, *material.values(), 8e-7, pad)
    op = indexed.build_indexed_operator(*args, **material, pad_cap_areal=500.)
    x = rng.normal(27., 1., size=cap.size)
    np.testing.assert_allclose(op.dot(x), dense.dot(x), atol=1e-13)
    np.testing.assert_allclose(op.add_boundary_rhs(np.zeros_like(x)), b, atol=1e-15)
    np.testing.assert_allclose(op.add_scaled_capacity(np.zeros_like(x), x, 3.), 3.*cap*x)
    np.testing.assert_allclose(op.diagonal(np.arange(x.size), 3.), dense.stiffness_diag+3.*cap)
    assert op.convection_power(x, 25.) == pytest.approx(ha@x - b.sum())
    assert op.thermal_energy(x, 25.) == pytest.approx(cap@(x-25.))
    with pytest.raises(ValueError):
        op.dot(x[:-1])

    coarse = ts._coarsen_structured_operator(dense, np.float32)
    expected = (coarse.gx, coarse.gy, coarse.gz, coarse.boundary_diag,
                coarse.stiffness_diag, ts._restrict_2x2(cap.reshape(copper.shape)).ravel())
    for actual, ref in zip(op.coarsen(), expected):
        np.testing.assert_allclose(actual, ref, rtol=5e-7)

    cfg = ts.SolverConfig(.04, 25., .01, 4, steady_state=steady, early_stop=False)
    q = np.zeros_like(x)
    q[1] = .1
    ref = ts.run_simulation_matrix_free(cfg, dense, cap, q, b, ha)
    result = ts.run_simulation_matrix_free(cfg, op, None, q, None, None)
    np.testing.assert_allclose(result.T, ref.T, atol=2e-5, rtol=0.)
    assert not result.aborted


@pytest.mark.skipif(not indexed.INDEXED_AVAILABLE, reason="Requires native indexed kernels")
def test_irregular_grid_uses_full_operator():
    # More than 65,536 different node entries make the dictionary too expensive.
    rows, cols = 185, 190
    copper = np.random.default_rng(7).random((2, rows, cols))
    mask = np.zeros((rows, cols))
    cfg = dict(_board=None, _barrels=None)
    cap, op, rhs, losses = indexed.build_compressed_system(
        indexed.build_indexed_operator, 2, rows, cols, copper, [35e-6]*2, [.0005]*2,
        390., .3, .001, .001, np.ones_like(mask), [.001], mask, cfg, 25.,
        rho_cu=8960., cp_cu=385., rho_fr4=1850., cp_fr4=1100., pad_cap_areal=0.)
    assert isinstance(op, ts.StructuredThermalOperator)
    assert cap.size == copper.size
    np.testing.assert_allclose(op.dot(np.full(cap.size, 25.)), rhs)
    np.testing.assert_allclose(losses*25., rhs)


@pytest.mark.skipif(not indexed.INDEXED_AVAILABLE, reason="Requires native indexed kernels")
@pytest.mark.parametrize("steady", [True, False])
def test_dynamic_heatsink_and_old_native_fallback(monkeypatch, sample_2layer_board_file, steady):
    from ThermalSim import headless_api as api
    from .test_headless_api import _make_board

    board = _make_board(sample_2layer_board_file, with_eco1=True)
    job = dict(power_pads={"U1.EP": 1.}, res=2., amb=25., steady_state=steady, time=.1,
               materials={"k_fr4_xy": .6}, environment_mode="closed_enclosure",
               use_heatsink=True, pad_sink_mode="heatsink", heatsink_mass_g=25.)
    operators = []
    solve = api.run_simulation_matrix_free

    def capture(config, op, *args, **kwargs):
        operators.append(type(op))
        return solve(config, op, *args, **kwargs)

    monkeypatch.setattr(api, "run_simulation_matrix_free", capture)
    def run(enabled):
        monkeypatch.setattr(api, "INDEXED_AVAILABLE", enabled)
        result = api.run_headless_simulation(board, job, generate_plots=False, generate_html=False)
        assert result["status"] == "ok", result["errors"]
        return result["temperatures"]["max_c"]

    assert run(True) == pytest.approx(run(False), abs=2e-5)
    assert set(operators) == {ts.IndexedThermalOperator, ts.StructuredThermalOperator}
