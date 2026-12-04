"""Tests for electrical current-path Joule heating."""

from types import SimpleNamespace
import warnings

import numpy as np

import pytest

import ThermalSim.electrical_solver as electrical_solver
from ThermalSim.electrical_solver import (
    CSRMatrix,
    CurrentTerminal,
    ElectricalConfig,
    ElectricalLayerDiagnostics,
    ElectricalViaDiagnostics,
    EquipotentialBus,
    _build_relevant_net_masks,
    _coo_to_csr,
    _csr_principal_submatrix,
    _solve_dense_csr,
    _solve_electrical_system,
    solve_electrical_heating,
)
from ThermalSim.geometry_mapper import GeometryCancelledError
from tests.mocks.pcbnew_mock import (
    B_Cu,
    EDA_RECT,
    F_Cu,
    MockBoard,
    MockFootprint,
    MockLayerSet,
    MockPad,
    MockTrack,
    MockVia,
    MockZone,
    PAD_ATTRIB_PTH,
    PAD_ATTRIB_SMD,
    VECTOR2I,
)


def _config(layers=None, rows=4, cols=12, res=1.0):
    return ElectricalConfig(
        copper_ids=layers or [F_Cu],
        rows=rows,
        cols=cols,
        x_min=0.0,
        y_min=0.0,
        res=res,
        t_cu=np.array([35e-6] * len(layers or [F_Cu]), dtype=np.float64),
    )


def _pad(x_mm, y_mm, number, net_code=1, net_name="PWR", layer=F_Cu):
    x = int(x_mm * 1e6)
    y = int(y_mm * 1e6)
    return MockPad(
        position=VECTOR2I(x, y),
        layer=layer,
        bbox=EDA_RECT(x, y, 100000, 100000),
        net_code=net_code,
        net_name=net_name,
        number=number,
    )


def test_unbalanced_current_blocks_solve():
    """A net with non-zero sum(I) must fail validation."""
    pad_a = _pad(0.25, 1.25, "1")
    pad_b = _pad(9.25, 1.25, "2")
    board = MockBoard(footprints=[MockFootprint(pads=[pad_a, pad_b])])

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_a, "J1-1", "PWR", 1, 9.0),
            CurrentTerminal(pad_b, "J2-1", "PWR", 1, -6.0),
        ],
        _config(),
    )

    assert not result.valid
    assert any("not current-balanced" in err for err in result.errors)


def test_disconnected_pads_block_solve():
    """Balanced pads on separate copper islands must fail validation."""
    pad_a = _pad(0.25, 1.25, "1")
    pad_b = _pad(9.25, 1.25, "2")
    board = MockBoard(footprints=[MockFootprint(pads=[pad_a, pad_b])])

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_a, "J1-1", "PWR", 1, 1.0),
            CurrentTerminal(pad_b, "J2-1", "PWR", 1, -1.0),
        ],
        _config(),
    )

    assert not result.valid
    assert any("not electrically connected" in err for err in result.errors)


def test_track_loss_matches_i_squared_r_order():
    """A simple one-cell-wide copper strip should produce I^2R loss."""
    pad_a = _pad(0.25, 1.25, "1")
    pad_b = _pad(9.25, 1.25, "2")
    track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(250000, 1250000, 9100000, 100000),
        start=VECTOR2I(500000, 1500000),
        end=VECTOR2I(9500000, 1500000),
        width=1000000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track],
    )

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_a, "J1-1", "PWR", 1, 1.0),
            CurrentTerminal(pad_b, "J2-1", "PWR", 1, -1.0),
        ],
        _config(),
    )

    expected_r = 9.0 * (1.724e-8 / 35e-6)
    assert result.valid, result.errors
    assert result.total_loss_w > 0.0
    np.testing.assert_allclose(result.total_loss_w, expected_r, rtol=0.25)


def test_ideal_20mm_strip_reports_kicad_calculator_order():
    """A 20 mm x 2.0792 mm top trace at 5 A should report KiCad-order diagnostics."""
    width_mm = 2.0792
    length_mm = 20.0
    current_a = 5.0
    pad_size_mm = 0.05
    y_mid_mm = 1.5
    pad_a = MockPad(
        position=VECTOR2I(int(0.025e6), int(y_mid_mm * 1e6)),
        layer=F_Cu,
        bbox=EDA_RECT(0, int((y_mid_mm - pad_size_mm / 2) * 1e6), int(pad_size_mm * 1e6), int(pad_size_mm * 1e6)),
        net_code=1,
        net_name="PWR",
        number="1",
    )
    pad_b = MockPad(
        position=VECTOR2I(int((length_mm - 0.025) * 1e6), int(y_mid_mm * 1e6)),
        layer=F_Cu,
        bbox=EDA_RECT(
            int((length_mm - pad_size_mm) * 1e6),
            int((y_mid_mm - pad_size_mm / 2) * 1e6),
            int(pad_size_mm * 1e6),
            int(pad_size_mm * 1e6),
        ),
        net_code=1,
        net_name="PWR",
        number="2",
    )
    track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(0, int((y_mid_mm - width_mm / 2) * 1e6), int(length_mm * 1e6), int(width_mm * 1e6)),
        start=VECTOR2I(0, int(y_mid_mm * 1e6)),
        end=VECTOR2I(int(length_mm * 1e6), int(y_mid_mm * 1e6)),
        width=int(width_mm * 1e6),
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track],
        layer_names={F_Cu: "F.Cu"},
    )
    config = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=70,
        cols=410,
        x_min=0.0,
        y_min=0.0,
        res=0.05,
        t_cu=np.array([35e-6], dtype=np.float64),
        layer_names={F_Cu: "F.Cu"},
    )

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_a, "J1-1", "PWR", 1, current_a),
            CurrentTerminal(pad_b, "J2-1", "PWR", 1, -current_a),
        ],
        config,
    )

    expected_r = 1.724e-8 * (length_mm * 1e-3) / ((width_mm * 1e-3) * 35e-6)
    expected_p = current_a * current_a * expected_r
    summary = result.net_summaries[0]
    assert result.valid, result.errors
    np.testing.assert_allclose(result.total_loss_w, expected_p, rtol=0.20)
    np.testing.assert_allclose(summary.effective_resistance_ohm, expected_r, rtol=0.20)
    np.testing.assert_allclose(summary.equivalent_voltage_drop_v, expected_p / current_a, rtol=0.20)
    assert summary.terminal_diagnostics[0].cell_count > 0
    assert summary.primitive_diagnostics


def test_multi_terminal_summary_uses_effective_values_without_pad_resistance():
    """Multi-terminal nets should avoid pretending there is one pad-to-pad resistance."""
    a1 = _pad(0.25, 1.25, "1")
    a2 = _pad(0.25, 2.25, "2")
    b1 = _pad(9.25, 1.25, "3")
    b2 = _pad(9.25, 2.25, "4")
    track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(250000, 1250000, 9100000, 1100000),
        start=VECTOR2I(500000, 1750000),
        end=VECTOR2I(9500000, 1750000),
        width=2000000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[a1, a2, b1, b2])],
        tracks=[track],
    )

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(a1, "A1", "PWR", 1, 1.0),
            CurrentTerminal(a2, "A2", "PWR", 1, 1.0),
            CurrentTerminal(b1, "B1", "PWR", 1, -1.0),
            CurrentTerminal(b2, "B2", "PWR", 1, -1.0),
        ],
        _config(rows=5, cols=12),
    )

    summary = result.net_summaries[0]
    assert result.valid, result.errors
    assert summary.effective_resistance_ohm is not None
    assert summary.equivalent_voltage_drop_v is not None
    assert summary.pad_resistance_ohm is None


def test_via_connects_current_between_layers():
    """A via should create a valid vertical path between copper layers."""
    top_pad = _pad(2.25, 1.25, "1", layer=F_Cu)
    bottom_pad = _pad(2.25, 1.25, "2", layer=B_Cu)
    via = MockVia(
        bbox=EDA_RECT(2250000, 1250000, 100000, 100000),
        layers=[F_Cu, B_Cu],
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[top_pad, bottom_pad])],
        tracks=[via],
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
    )

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(top_pad, "J1-1", "PWR", 1, 1.0),
            CurrentTerminal(bottom_pad, "J2-1", "PWR", 1, -1.0),
        ],
        _config(layers=[F_Cu, B_Cu]),
    )

    assert result.valid, result.errors
    assert result.total_loss_w > 0.0


def test_independent_nets_are_solved_separately():
    """Active nets should not share a global copper matrix."""
    a1 = _pad(0.25, 1.25, "1", net_code=1, net_name="A")
    a2 = _pad(3.25, 1.25, "2", net_code=1, net_name="A")
    b1 = _pad(6.25, 1.25, "1", net_code=2, net_name="B")
    b2 = _pad(9.25, 1.25, "2", net_code=2, net_name="B")
    track_a = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(250000, 1250000, 3100000, 100000),
        start=VECTOR2I(500000, 1500000),
        end=VECTOR2I(3500000, 1500000),
        width=1000000,
        net_code=1,
        net_name="A",
    )
    track_b = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(6250000, 1250000, 3100000, 100000),
        start=VECTOR2I(6500000, 1500000),
        end=VECTOR2I(9500000, 1500000),
        width=1000000,
        net_code=2,
        net_name="B",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[a1, a2, b1, b2])],
        tracks=[track_a, track_b],
    )

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(a1, "A1", "A", 1, 1.0),
            CurrentTerminal(a2, "A2", "A", 1, -1.0),
            CurrentTerminal(b1, "B1", "B", 2, 2.0),
            CurrentTerminal(b2, "B2", "B", 2, -2.0),
        ],
        _config(),
    )

    assert result.valid, result.errors
    assert {summary.net_name for summary in result.net_summaries} == {"A", "B"}


def _build_grid_laplacian(rows=6, cols=8):
    """Build a small grounded 2D resistor-network SPD Laplacian and RHS."""
    n_total = rows * cols
    edges_i = []
    edges_j = []
    edges_g = []
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if c + 1 < cols:
                edges_i.append(idx)
                edges_j.append(idx + 1)
                edges_g.append(12.5)
            if r + 1 < rows:
                edges_i.append(idx)
                edges_j.append(idx + cols)
                edges_g.append(12.5)
    ei = np.asarray(edges_i, dtype=np.int64)
    ej = np.asarray(edges_j, dtype=np.int64)
    eg = np.asarray(edges_g, dtype=np.float64)
    lap = _coo_to_csr(
        np.concatenate([ei, ej, ei, ej]),
        np.concatenate([ei, ej, ej, ei]),
        np.concatenate([eg, eg, -eg, -eg]),
        shape=(n_total, n_total),
        dtype=np.float64,
    )
    solve_nodes = np.arange(1, n_total, dtype=np.int64)
    sub_lap = _csr_principal_submatrix(lap, solve_nodes)
    sub_rhs = np.zeros(solve_nodes.size, dtype=np.float64)
    sub_rhs[0] = 2.0
    sub_rhs[-1] = -2.0
    return sub_lap, sub_rhs


def test_local_bbox_mapped_cell_counts_exact_for_all_primitives(monkeypatch):
    """BBox-sliced counting matches exact newly-occupied cells for pads, vias, tracks, zones."""
    config = ElectricalConfig(
        copper_ids=[F_Cu, B_Cu],
        rows=40,
        cols=50,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.array([35e-6, 35e-6], dtype=np.float64),
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
    )

    # 1) Two partially overlapping SMD pads on F.Cu:
    #    pad1 covers cols 2..4 (3 cols) x rows 2..4 (3 rows) = 9 cells
    #    pad2 covers cols 4..6 (3 cols) x rows 2..4 (3 rows) = 9 cells, 3 already occupied -> 6 new
    smd_pad_1 = MockPad(
        position=VECTOR2I(3000000, 3000000),
        layer=F_Cu,
        bbox=EDA_RECT(2000000, 2000000, 2100000, 2100000),
        net_code=1,
        net_name="PWR",
        number="1",
    )
    smd_pad_2 = MockPad(
        position=VECTOR2I(5000000, 3000000),
        layer=F_Cu,
        bbox=EDA_RECT(4000000, 2000000, 2100000, 2100000),
        net_code=1,
        net_name="PWR",
        number="2",
    )
    # 2) PTH pad at cols 10..11 x rows 2..3 (2x2 = 4 cells):
    #    adds 4 cells to via_mask + 4 cells to F.Cu + 4 cells to B.Cu = 12 newly occupied cells
    pth_pad = MockPad(
        position=VECTOR2I(10500000, 2500000),
        layer=F_Cu,
        attribute=PAD_ATTRIB_PTH,
        bbox=EDA_RECT(10000000, 2000000, 1100000, 1100000),
        net_code=1,
        net_name="PWR",
        number="3",
    )
    # 3) Off-board SMD pad (negative/out-of-range bbox) must contribute 0 cells safely
    offboard_pad = MockPad(
        position=VECTOR2I(-5000000, -5000000),
        layer=F_Cu,
        bbox=EDA_RECT(-6000000, -6000000, 1000000, 1000000),
        net_code=1,
        net_name="PWR",
        number="4",
    )
    # 4) Via overlapping 1 column of pth_pad: cols 11..12 x rows 2..3 (2x2 = 4 cells per mask)
    #    col 11 rows 2..3 (2 cells) already filled in via_mask, F.Cu, B.Cu -> 2 new per mask = 6 total
    via = MockVia(
        bbox=EDA_RECT(11000000, 2000000, 1100000, 1100000),
        layers=[F_Cu, B_Cu],
        net_code=1,
        net_name="PWR",
    )
    # 5) Track on F.Cu bridging smd_pad_2 (col 6) to pth_pad (col 10) along row 3 (y=3.5 mm):
    #    cols 6..10 at row 3; cols 6 and 10 are already occupied -> cols 7, 8, 9 are newly occupied (3 cells)
    track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(6000000, 3100000, 4100000, 800000),
        start=VECTOR2I(6500000, 3500000),
        end=VECTOR2I(10500000, 3500000),
        width=1000000,
        net_code=1,
        net_name="PWR",
    )
    # 6) Filled zone on F.Cu and B.Cu: bbox x in [20.0, 24.1], y in [10.0, 13.1].
    #    Cell centers inside bbox: x in {20.5, 21.5, 22.5, 23.5} (4 cols) x y in {10.5, 11.5, 12.5} (3 rows) = 12 cells/layer.
    #    Second zone on B.Cu only: bbox x in [23.0, 26.1], y in [10.0, 13.1] -> x in {23.5, 24.5, 25.5},
    #    where x=23.5 is already filled -> 2 new cols x 3 rows = 6 new cells.
    #    Plus an off-board zone contributing 0 cells.
    zone_1 = MockZone(
        layers=[F_Cu, B_Cu],
        bbox=EDA_RECT(20000000, 10000000, 4100000, 3100000),
        filled=True,
        net_code=1,
        net_name="PWR",
    )
    zone_2 = MockZone(
        layers=[B_Cu],
        bbox=EDA_RECT(23000000, 10000000, 3100000, 3100000),
        filled=True,
        net_code=1,
        net_name="PWR",
    )
    offboard_zone = MockZone(
        layers=[F_Cu],
        bbox=EDA_RECT(-8000000, -8000000, 1000000, 1000000),
        filled=True,
        net_code=1,
        net_name="PWR",
    )

    board = MockBoard(
        footprints=[MockFootprint(pads=[smd_pad_1, smd_pad_2, pth_pad, offboard_pad])],
        tracks=[via, track],
        zones=[zone_1, zone_2, offboard_zone],
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
    )

    # Spy on np.count_nonzero to ensure full-grid (40x50 = 2000) scans are never performed
    seen_sizes = []
    real_count_nonzero = np.count_nonzero

    def _spy_count_nonzero(arr, *args, **kwargs):
        seen_sizes.append(np.asarray(arr).size)
        return real_count_nonzero(arr, *args, **kwargs)

    monkeypatch.setattr(electrical_solver.np, "count_nonzero", _spy_count_nonzero)

    net_masks, via_masks, primitive_summaries, collision_count = _build_relevant_net_masks(
        board, config, {"C:1"}
    )

    assert collision_count == 0
    assert seen_sizes, "Expected local count_nonzero calls"
    assert max(seen_sizes) < config.rows * config.cols

    by_type_layer = {
        (item.primitive_type, item.layer): item
        for item in primitive_summaries["C:1"]
    }
    assert by_type_layer[("Pad", "F.Cu")].mapped_cell_count == 9 + 6
    assert by_type_layer[("Pad", "All copper")].mapped_cell_count == 12
    assert by_type_layer[("Via/PTH", "All copper")].mapped_cell_count == 12
    assert by_type_layer[("Via/PTH", "F.Cu -> B.Cu")].mapped_cell_count == 6
    assert by_type_layer[("Track", "F.Cu")].mapped_cell_count == 3
    assert by_type_layer[("Zone", "F.Cu")].mapped_cell_count == 12
    assert by_type_layer[("Zone", "B.Cu")].mapped_cell_count == 12 + 6

    # Total occupied cells in net_masks + via_masks must equal sum of unique additions
    expected_total_cells = (
        9 + 6  # SMD pads on F.Cu
        + 12   # PTH pad (via_mask + F.Cu + B.Cu)
        + 6    # Via (via_mask + F.Cu + B.Cu)
        + 3    # Track on F.Cu
        + 12   # zone_1 on F.Cu
        + 12 + 6  # zone_1 + zone_2 on B.Cu
    )
    actual_total_cells = int(real_count_nonzero(net_masks["C:1"])) + int(
        real_count_nonzero(via_masks["C:1"])
    )
    assert actual_total_cells == expected_total_cells


def test_solve_electrical_system_iterative_pcg_and_fallback(monkeypatch):
    """Large systems use PCG and fall back to dense direct solve on failure."""
    sub_lap, sub_rhs = _build_grid_laplacian(rows=8, cols=10)
    expected = _solve_dense_csr(sub_lap, sub_rhs)

    # 1) Small system (< threshold) uses dense direct solve without calling _run_cg or warnings
    cg_calls = []
    dense_calls = []
    real_cg = electrical_solver._run_cg
    real_dense = electrical_solver._solve_dense_csr

    def spy_cg(*args, **kwargs):
        cg_calls.append(True)
        return real_cg(*args, **kwargs)

    def spy_dense(matrix, rhs, *args, **kwargs):
        dense_calls.append(matrix.format)
        return real_dense(matrix, rhs, *args, **kwargs)

    monkeypatch.setattr(electrical_solver, "_run_cg", spy_cg)
    monkeypatch.setattr(electrical_solver, "_solve_dense_csr", spy_dense)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol_small = _solve_electrical_system(sub_lap, sub_rhs, iterative_threshold=1000)
    np.testing.assert_allclose(sol_small, expected, rtol=1e-12, atol=1e-12)
    assert cg_calls == []
    assert dense_calls == ["csr"]
    assert not caught

    # 2) Large system (>= threshold) solves via PCG without calling _solve_dense_csr
    cg_calls.clear()
    dense_calls.clear()
    sol_pcg = _solve_electrical_system(sub_lap, sub_rhs, iterative_threshold=10)
    np.testing.assert_allclose(sol_pcg, expected, rtol=1e-7, atol=1e-10)
    assert cg_calls == [True]
    assert dense_calls == []

    # 3) PCG non-convergence safely falls back to dense direct solve
    dense_calls.clear()
    monkeypatch.setattr(
        electrical_solver,
        "_run_cg",
        lambda a, b, precond, **kwargs: (np.zeros_like(b), 4000),
    )
    sol_nonconv = _solve_electrical_system(sub_lap, sub_rhs, iterative_threshold=10)
    np.testing.assert_allclose(sol_nonconv, expected, rtol=1e-12, atol=1e-12)
    assert dense_calls == ["csr"]

    # 4) PCG reporting info=0 with bad residual safely falls back to dense direct solve
    dense_calls.clear()
    monkeypatch.setattr(
        electrical_solver,
        "_run_cg",
        lambda a, b, precond, **kwargs: (expected * 0.5, 0),
    )
    sol_bad_res = _solve_electrical_system(sub_lap, sub_rhs, iterative_threshold=10)
    np.testing.assert_allclose(sol_bad_res, expected, rtol=1e-12, atol=1e-12)
    assert dense_calls == ["csr"]


def test_end_to_end_joule_loss_matches_between_direct_and_pcg(monkeypatch):
    """End-to-end potentials and Joule loss match between direct spsolve and iterative PCG."""
    pad_a = _pad(0.25, 1.25, "1")
    pad_b = _pad(9.25, 1.25, "2")
    track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(250000, 1250000, 9100000, 100000),
        start=VECTOR2I(500000, 1500000),
        end=VECTOR2I(9500000, 1500000),
        width=1000000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track],
    )
    terminals = [
        CurrentTerminal(pad_a, "J1-1", "PWR", 1, 2.5),
        CurrentTerminal(pad_b, "J2-1", "PWR", 1, -2.5),
    ]
    config = _config()

    monkeypatch.setattr(electrical_solver, "_ELECTRICAL_ITERATIVE_NODE_THRESHOLD", 100_000)
    res_direct = solve_electrical_heating(board, terminals, config)

    monkeypatch.setattr(electrical_solver, "_ELECTRICAL_ITERATIVE_NODE_THRESHOLD", 2)
    res_pcg = solve_electrical_heating(board, terminals, config)

    assert res_direct.valid and res_pcg.valid
    np.testing.assert_allclose(res_pcg.q_joule, res_direct.q_joule, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(
        res_pcg.total_loss_w, res_direct.total_loss_w, rtol=1e-7, atol=1e-12
    )
    np.testing.assert_allclose(
        res_pcg.net_summaries[0].pad_voltage_drop_v,
        res_direct.net_summaries[0].pad_voltage_drop_v,
        rtol=1e-7,
        atol=1e-12,
    )


def test_solve_electrical_heating_progress_and_cancellation():
    """solve_electrical_heating reports progress and aborts on cancellation."""
    pad_a = _pad(0.25, 1.25, "1")
    pad_b = _pad(9.25, 1.25, "2")
    track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(250000, 1250000, 9100000, 100000),
        start=VECTOR2I(500000, 1500000),
        end=VECTOR2I(9500000, 1500000),
        width=1000000,
        net_code=1,
        net_name="PWR",
    )
    zone = MockZone(
        layers=[F_Cu],
        bbox=EDA_RECT(0, 1000000, 10000000, 1000000),
        filled=True,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track],
        zones=[zone],
    )
    terminals = [
        CurrentTerminal(pad_a, "J1-1", "PWR", 1, 1.0),
        CurrentTerminal(pad_b, "J2-1", "PWR", 1, -1.0),
    ]
    config = _config()

    events = []
    res = solve_electrical_heating(
        board,
        terminals,
        config,
        progress_callback=lambda done, total, msg: events.append((done, total, msg)) or True,
    )
    assert res.valid, res.errors
    msgs = [m.lower() for _, _, m in events]
    assert any("pads" in m for m in msgs)
    assert any("tracks" in m for m in msgs)
    assert any("zone" in m for m in msgs)
    assert any("solving electrical net" in m for m in msgs)

    with pytest.raises(GeometryCancelledError):
        solve_electrical_heating(
            board,
            terminals,
            config,
            cancel_check=lambda: True,
        )

    def cancel_on_solve(done, total, msg):
        if "solving electrical net" in msg.lower():
            return False
        return True

    with pytest.raises(GeometryCancelledError):
        solve_electrical_heating(
            board,
            terminals,
            config,
            progress_callback=cancel_on_solve,
        )


def test_b_cu_smd_current_terminals_with_kicad10_getlayer_zero():
    """B.Cu SMD pads with GetLayer()==0 and LayerSet=={B_Cu} solve on B.Cu."""
    import pcbnew

    class _KiCad10BCuPad(MockPad):
        def __init__(self, x_mm, y_mm, number):
            super().__init__(
                position=VECTOR2I(int(x_mm * 1e6), int(y_mm * 1e6)),
                layer=F_Cu,  # Simulates KiCad 10 GetLayer() == 0 on B.Cu SMD pad
                attribute=PAD_ATTRIB_SMD,
                bbox=EDA_RECT(
                    int((x_mm - 0.5) * 1e6),
                    int((y_mm - 0.5) * 1e6),
                    1_000_000,
                    1_000_000,
                ),
                net_code=1,
                net_name="PWR",
                number=number,
            )
            self._layer_set = MockLayerSet([B_Cu])

        def GetLayerSet(self):
            return self._layer_set

        def GetSize(self):
            return VECTOR2I(1_000_000, 1_000_000)

        def GetShape(self):
            return getattr(pcbnew, "PAD_SHAPE_RECT", 1)

    pad_a = _KiCad10BCuPad(1.5, 1.5, "1")
    pad_b = _KiCad10BCuPad(8.5, 1.5, "2")
    track = MockTrack(
        layer=B_Cu,
        bbox=EDA_RECT(1_500_000, 1_000_000, 7_000_000, 1_000_000),
        start=VECTOR2I(1_500_000, 1_500_000),
        end=VECTOR2I(8_500_000, 1_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track],
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
    )
    config = ElectricalConfig(
        copper_ids=[F_Cu, B_Cu],
        rows=4,
        cols=12,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.array([35e-6, 35e-6], dtype=np.float64),
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
    )

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_a, "J1-1", "PWR", 1, 2.0),
            CurrentTerminal(pad_b, "J2-1", "PWR", 1, -2.0),
        ],
        config,
    )

    assert result.valid, result.errors
    assert result.total_loss_w > 0.0
    summary = result.net_summaries[0]
    assert [t.layer for t in summary.terminal_diagnostics] == ["B.Cu", "B.Cu"]
    # Joule heat must exist only on B.Cu (layer index 1), zero on F.Cu (layer index 0)
    q_3d = result.q_joule.reshape(2, 4, 12)
    assert np.sum(q_3d[0]) == 0.0
    assert np.sum(q_3d[1]) > 0.0


class _ElectricalVia(MockVia):
    """Via mock with explicit position, outer width, drill value, and KiCad 10 LayerPair guard."""

    def __init__(self, x_mm, y_mm, outer_d_mm, drill_mm, layers, net_code=1, net_name="PWR"):
        r_nm = int(round(0.5 * outer_d_mm * 1e6))
        cx_nm = int(round(x_mm * 1e6))
        cy_nm = int(round(y_mm * 1e6))
        super().__init__(
            bbox=EDA_RECT(cx_nm - r_nm, cy_nm - r_nm, 2 * r_nm, 2 * r_nm),
            layers=layers,
            net_code=net_code,
            net_name=net_name,
        )
        self._pos = VECTOR2I(cx_nm, cy_nm)
        self._outer_nm = int(round(outer_d_mm * 1e6))
        self._drill_nm = int(round(drill_mm * 1e6))

    def GetPosition(self):
        return self._pos

    def GetWidth(self, layer=None):
        return self._outer_nm

    def GetDrillValue(self):
        return self._drill_nm

    def GetLayerPair(self):
        raise TypeError("PCB_VIA::GetLayerPair requires 2 args in KiCad 10")


def test_physical_via_resistance_resolution_invariance_and_fill():
    """Via barrel resistance is resolution-invariant and reflects plated vs copper fill."""
    from ThermalSim.geometry_mapper import compute_via_copper_area_m2

    via_x, via_y = 2.0, 2.0
    drill_mm = 0.3
    outer_mm = 0.6
    gap_m = 1.6e-3

    for via_fill in ("plated", "copper"):
        a_cu = compute_via_copper_area_m2(drill_mm * 1e-3, plating_um=25.0, via_fill=via_fill)
        t_cu_val = 1.0
        h_eff = gap_m + 0.5 * (t_cu_val + t_cu_val)
        expected_r_via = 1.724e-8 * h_eff / a_cu
        resistances = []

        for res_mm in (0.1, 0.25, 0.5, 1.0):
            n = int(round(4.0 / res_mm))
            # Point-like pads centered inside the via so in-plane spreading is negligible
            pad_top = MockPad(
                position=VECTOR2I(int(via_x * 1e6), int(via_y * 1e6)),
                layer=F_Cu,
                bbox=EDA_RECT(int(via_x * 1e6) - 10_000, int(via_y * 1e6) - 10_000, 20_000, 20_000),
                net_code=1,
                net_name="PWR",
                number="1",
            )
            pad_bot = MockPad(
                position=VECTOR2I(int(via_x * 1e6), int(via_y * 1e6)),
                layer=B_Cu,
                bbox=EDA_RECT(int(via_x * 1e6) - 10_000, int(via_y * 1e6) - 10_000, 20_000, 20_000),
                net_code=1,
                net_name="PWR",
                number="2",
            )
            via = _ElectricalVia(via_x, via_y, outer_mm, drill_mm, [F_Cu, B_Cu])
            board = MockBoard(
                footprints=[MockFootprint(pads=[pad_top, pad_bot])],
                tracks=[via],
                layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
            )
            # Thick pads/copper planes? No: at res > outer_mm, single pixel; at res=0.1, sheet conductance is small
            # unless we use thick t_cu or compare edge G directly; check via_g_maps sum & full solve with high t_cu
            config = ElectricalConfig(
                copper_ids=[F_Cu, B_Cu],
                rows=n,
                cols=n,
                x_min=0.0,
                y_min=0.0,
                res=res_mm,
                t_cu=np.array([1.0, 1.0], dtype=np.float64),  # isolate via resistance from sheet spreading
                via_plating_um=25.0,
                via_fill=via_fill,
                ambient_c=20.0,
                gap_m=[gap_m],
            )
            result = solve_electrical_heating(
                board,
                [
                    CurrentTerminal(pad_top, "TP1", "PWR", 1, 2.0),
                    CurrentTerminal(pad_bot, "TP2", "PWR", 1, -2.0),
                ],
                config,
            )
            assert result.valid, result.errors
            resistances.append(result.net_summaries[0].effective_resistance_ohm)

        for r_val in resistances:
            np.testing.assert_allclose(r_val, expected_r_via, rtol=1e-4)


def test_blind_via_does_not_short_adjacent_layers_in_electrical_solver():
    """A blind via F.Cu->In1.Cu must not connect to a same-net island on In2.Cu."""
    from tests.mocks.pcbnew_mock import In1_Cu, In2_Cu

    pad_top = _pad(2.5, 2.5, "1", layer=F_Cu)
    pad_in2 = _pad(2.5, 2.5, "2", layer=In2_Cu)
    blind_via = _ElectricalVia(2.5, 2.5, 0.6, 0.3, [F_Cu, In1_Cu])
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_top, pad_in2])],
        tracks=[blind_via],
        layer_names={F_Cu: "F.Cu", In1_Cu: "In1.Cu", In2_Cu: "In2.Cu", B_Cu: "B.Cu"},
    )
    config = ElectricalConfig(
        copper_ids=[F_Cu, In1_Cu, In2_Cu, B_Cu],
        rows=6,
        cols=6,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.full(4, 35e-6),
        gap_m=[0.2e-3, 1.0e-3, 0.2e-3],
    )
    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_top, "TP1", "PWR", 1, 1.0),
            CurrentTerminal(pad_in2, "TP2", "PWR", 1, -1.0),
        ],
        config,
    )
    assert not result.valid
    assert any("not electrically connected" in err for err in result.errors)


def test_copper_tcr_scales_resistance_and_loss_at_85c():
    """Electrical resistivity scales by 1 + 0.00393 * (ambient_c - 20.0) at 85 C."""
    pad_a = _pad(0.25, 1.25, "1")
    pad_b = _pad(9.25, 1.25, "2")
    track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(250000, 1250000, 9100000, 100000),
        start=VECTOR2I(500000, 1500000),
        end=VECTOR2I(9500000, 1500000),
        width=1000000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track],
    )
    terms = [
        CurrentTerminal(pad_a, "J1-1", "PWR", 1, 2.0),
        CurrentTerminal(pad_b, "J2-1", "PWR", 1, -2.0),
    ]
    cfg_20 = _config()
    cfg_85 = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=4,
        cols=12,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.array([35e-6], dtype=np.float64),
        ambient_c=85.0,
    )
    res_20 = solve_electrical_heating(board, terms, cfg_20)
    res_85 = solve_electrical_heating(board, terms, cfg_85)
    assert res_20.valid and res_85.valid
    expected_ratio = 1.0 + 0.00393 * (85.0 - 20.0)
    assert res_85.total_loss_w / res_20.total_loss_w == pytest.approx(expected_ratio, rel=1e-12)
    assert (
        res_85.net_summaries[0].effective_resistance_ohm
        / res_20.net_summaries[0].effective_resistance_ohm
    ) == pytest.approx(expected_ratio, rel=1e-12)


def test_pcb_arc_true_rasterization_and_arc_length():
    """PCB_ARC must rasterize along the circular arc and report R * |delta_theta| length."""
    class _MockArcTrack(MockTrack):
        def __init__(self, *, layer, start, middle, end, width, bbox, net_code=1, net_name="PWR"):
            super().__init__(
                layer=layer, bbox=bbox, start=start, end=end, width=width,
                net_code=net_code, net_name=net_name,
            )
            self._mid = middle

        def GetMid(self):
            return self._mid

    # 180-degree semicircle of radius R = 4.0 mm centered at (6.0, 6.0):
    # start=(2.0, 6.0), mid=(6.0, 2.0), end=(10.0, 6.0)
    radius_mm = 4.0
    pad_a = _pad(2.0, 6.0, "1")
    pad_b = _pad(10.0, 6.0, "2")
    arc = _MockArcTrack(
        layer=F_Cu,
        start=VECTOR2I(2_000_000, 6_000_000),
        middle=VECTOR2I(6_000_000, 2_000_000),
        end=VECTOR2I(10_000_000, 6_000_000),
        width=1_000_000,
        bbox=EDA_RECT(1_500_000, 1_500_000, 9_000_000, 5_000_000),
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[arc],
        layer_names={F_Cu: "F.Cu"},
    )
    res_mm = 0.25
    config = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=40,
        cols=48,
        x_min=0.0,
        y_min=0.0,
        res=res_mm,
        t_cu=np.array([35e-6], dtype=np.float64),
        layer_names={F_Cu: "F.Cu"},
    )
    net_masks, _, _, summaries, _ = electrical_solver._build_relevant_net_data(
        board, config, {"C:1"}, compute_via_conductance=False,
    )
    # Center of chord (6.0, 6.0) -> row 24, col 24 must NOT be copper!
    assert not net_masks["C:1"][0, int(6.0 / res_mm), int(6.0 / res_mm)]
    # Peak of arc (6.0, 2.0) -> row 8, col 24 MUST be copper!
    assert net_masks["C:1"][0, int(2.0 / res_mm), int(6.0 / res_mm)]

    track_diag = [p for p in summaries["C:1"] if p.primitive_type == "Track"][0]
    assert track_diag.track_length_mm == pytest.approx(np.pi * radius_mm, rel=1e-6)

    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_a, "J1-1", "PWR", 1, 2.0),
            CurrentTerminal(pad_b, "J2-1", "PWR", 1, -2.0),
        ],
        config,
    )
    assert result.valid, result.errors
    expected_arc_r = 1.724e-8 * (np.pi * radius_mm * 1e-3) / (1.0e-3 * 35e-6)
    assert result.net_summaries[0].effective_resistance_ohm == pytest.approx(expected_arc_r, rel=0.25)
    # Must be clearly higher than a straight chord resistance (ratio pi/2 ~= 1.57x)
    chord_r = 1.724e-8 * (2.0 * radius_mm * 1e-3) / (1.0e-3 * 35e-6)
    assert result.net_summaries[0].effective_resistance_ohm > chord_r * 1.25


def test_electrical_solver_skips_rule_and_keepout_zones():
    """Rule/keepout zones with matching net must be ignored by electrical rasterization."""
    class _KeepoutZone(MockZone):
        def GetIsRuleArea(self):
            return True

    pad_a = _pad(1.5, 1.5, "1")
    pad_b = _pad(8.5, 1.5, "2")
    keepout = _KeepoutZone(
        layers=[F_Cu],
        bbox=EDA_RECT(1_000_000, 1_000_000, 8_000_000, 1_000_000),
        filled=True,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        zones=[keepout],
    )
    res = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_a, "J1-1", "PWR", 1, 1.0),
            CurrentTerminal(pad_b, "J2-1", "PWR", 1, -1.0),
        ],
        _config(),
    )
    assert not res.valid
    assert any("not electrically connected" in err for err in res.errors)


def _rect_pad(x_mm, y_mm, w_mm, h_mm, number, net_code=1, net_name="PWR", layer=F_Cu):
    """Create a rectangular SMD MockPad with explicit GetSize/GetShape for multi-cell tests."""
    import pcbnew

    class _RectPad(MockPad):
        def __init__(self):
            cx_nm = int(round(x_mm * 1e6))
            cy_nm = int(round(y_mm * 1e6))
            w_nm = int(round(w_mm * 1e6))
            h_nm = int(round(h_mm * 1e6))
            super().__init__(
                position=VECTOR2I(cx_nm, cy_nm),
                layer=layer,
                attribute=PAD_ATTRIB_SMD,
                bbox=EDA_RECT(cx_nm - w_nm // 2, cy_nm - h_nm // 2, w_nm, h_nm),
                net_code=net_code,
                net_name=net_name,
                number=number,
            )
            self._size = VECTOR2I(w_nm, h_nm)

        def GetSize(self):
            return self._size

        def GetShape(self):
            return getattr(pcbnew, "PAD_SHAPE_RECT", 1)

    return _RectPad()


def test_equipotential_pad_contraction_zero_gradient_and_pcg_parity(monkeypatch):
    """Equipotential pad contraction eliminates intra-pad spreading loss and matches direct/PCG."""
    # Two 2x2 mm pads (each 4x4 = 16 cells on 0.5 mm grid) bridged by a 6 mm x 1 mm strip
    pad_a = _rect_pad(2.0, 3.0, 2.0, 2.0, "1")
    pad_b = _rect_pad(10.0, 3.0, 2.0, 2.0, "2")
    track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(2_000_000, 2_500_000, 8_000_000, 1_000_000),
        start=VECTOR2I(2_000_000, 3_000_000),
        end=VECTOR2I(10_000_000, 3_000_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track],
        layer_names={F_Cu: "F.Cu"},
    )
    terms = [
        CurrentTerminal(pad_a, "J1.1", "PWR", 1, 4.0),
        CurrentTerminal(pad_b, "J2.1", "PWR", 1, -4.0),
    ]
    cfg_eq = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=12,
        cols=24,
        x_min=0.0,
        y_min=0.0,
        res=0.5,
        t_cu=np.array([35e-6], dtype=np.float64),
        equipotential_pads=True,
    )
    cfg_spread = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=12,
        cols=24,
        x_min=0.0,
        y_min=0.0,
        res=0.5,
        t_cu=np.array([35e-6], dtype=np.float64),
        equipotential_pads=False,
    )

    monkeypatch.setattr(electrical_solver, "_ELECTRICAL_ITERATIVE_NODE_THRESHOLD", 100_000)
    res_eq = solve_electrical_heating(board, terms, cfg_eq)
    res_spread = solve_electrical_heating(board, terms, cfg_spread)

    monkeypatch.setattr(electrical_solver, "_ELECTRICAL_ITERATIVE_NODE_THRESHOLD", 2)
    res_eq_pcg = solve_electrical_heating(board, terms, cfg_eq)

    assert res_eq.valid and res_spread.valid and res_eq_pcg.valid
    # Equipotential pads have zero internal spreading loss -> lower resistance than uncontracted pads
    assert res_eq.total_loss_w < res_spread.total_loss_w
    # Strip between inner pad edges: 6.0 mm long x 1.0 mm wide
    expected_strip_r = 1.724e-8 * (6.0e-3) / (1.0e-3 * 35e-6)
    np.testing.assert_allclose(
        res_eq.net_summaries[0].effective_resistance_ohm,
        expected_strip_r,
        rtol=0.10,
    )
    # Direct spsolve and iterative CG match cleanly on contracted Laplacian
    np.testing.assert_allclose(res_eq_pcg.total_loss_w, res_eq.total_loss_w, rtol=1e-7)
    np.testing.assert_allclose(res_eq_pcg.q_joule, res_eq.q_joule, rtol=1e-7, atol=1e-12)
    # Interior of pad_a has zero Joule dissipation when contracted
    q_2d = res_eq.q_joule.reshape(12, 24)
    assert q_2d[5, 3] == 0.0


def test_equipotential_bus_1_to_3_asymmetric_natural_sharing():
    """EquipotentialBus shares current proportionally to copper conductance and sums to total_current_a."""
    # Source J1.1 at (1.25, 6.25), three sink pads on an EquipotentialBus fed by asymmetric traces:
    # Branch 1 (y=2.25): short (4 mm) & wide (2.0 mm) -> highest current
    # Branch 2 (y=6.25): medium (8 mm) & medium (1.0 mm) -> middle current
    # Branch 3 (y=10.25): long (16 mm) & narrow (0.5 mm) -> lowest current
    pad_src = _rect_pad(1.25, 6.25, 0.5, 9.0, "1")
    pad_u1 = _rect_pad(6.25, 2.25, 0.5, 0.5, "1")
    pad_u2 = _rect_pad(10.25, 6.25, 0.5, 0.5, "1")
    pad_u3 = _rect_pad(18.25, 10.25, 0.5, 0.5, "1")

    t1 = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_250_000, 1_250_000, 5_000_000, 2_000_000),
        start=VECTOR2I(1_250_000, 2_250_000),
        end=VECTOR2I(6_250_000, 2_250_000),
        width=2_000_000,
        net_code=1,
        net_name="PWR",
    )
    t2 = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_250_000, 5_750_000, 9_000_000, 1_000_000),
        start=VECTOR2I(1_250_000, 6_250_000),
        end=VECTOR2I(10_250_000, 6_250_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    t3 = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_250_000, 10_000_000, 17_000_000, 500_000),
        start=VECTOR2I(1_250_000, 10_250_000),
        end=VECTOR2I(18_250_000, 10_250_000),
        width=500_000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_src, pad_u1, pad_u2, pad_u3])],
        tracks=[t1, t2, t3],
        layer_names={F_Cu: "F.Cu"},
    )
    cfg = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=26,
        cols=40,
        x_min=0.0,
        y_min=0.0,
        res=0.5,
        t_cu=np.array([35e-6], dtype=np.float64),
    )
    bus = EquipotentialBus(
        name="Loads",
        net_name="PWR",
        net_code=1,
        pads=[(pad_u1, "U1.1"), (pad_u2, "U2.1"), (pad_u3, "U3.1")],
        total_current_a=-12.0,
    )
    result = solve_electrical_heating(
        board,
        [CurrentTerminal(pad_src, "J1.1", "PWR", 1, 12.0)],
        cfg,
        equipotential_buses=[bus],
    )

    assert result.valid, result.errors
    summary = result.net_summaries[0]
    bus_diags = {d.name: d for d in summary.terminal_diagnostics if d.bus_name == "Loads"}
    assert set(bus_diags.keys()) == {"U1.1", "U2.1", "U3.1"}
    i1 = bus_diags["U1.1"].current_a
    i2 = bus_diags["U2.1"].current_a
    i3 = bus_diags["U3.1"].current_a
    # KCL conservation to machine precision
    assert (i1 + i2 + i3) == pytest.approx(-12.0, abs=1e-9)
    # Shorter/wider path carries more negative extraction current
    assert i1 < i2 < i3 < 0.0
    assert abs(i1) > 2.0 * abs(i2)
    assert abs(i2) > 2.0 * abs(i3)
    # All bus pads share the exact same potential
    v_vals = [bus_diags[k].mean_potential_v for k in ("U1.1", "U2.1", "U3.1")]
    np.testing.assert_allclose(v_vals, v_vals[0], atol=1e-12)


def test_superposition_duplicate_pad_terminals():
    """Multiple CurrentTerminal entries on the same pad superpose cleanly without double-contracting."""
    pad_j1 = _rect_pad(1.25, 2.25, 0.5, 0.5, "1")
    pad_u1 = _rect_pad(9.25, 2.25, 0.5, 0.5, "2")
    pad_u2 = _rect_pad(1.25, 6.25, 0.5, 0.5, "3")
    t_right = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_000_000, 2_000_000, 8_500_000, 500_000),
        start=VECTOR2I(1_250_000, 2_250_000),
        end=VECTOR2I(9_250_000, 2_250_000),
        width=500_000,
        net_code=1,
        net_name="PWR",
    )
    t_down = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_000_000, 2_000_000, 500_000, 4_500_000),
        start=VECTOR2I(1_250_000, 2_250_000),
        end=VECTOR2I(1_250_000, 6_250_000),
        width=500_000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_j1, pad_u1, pad_u2])],
        tracks=[t_right, t_down],
    )
    cfg = _config(rows=16, cols=22, res=0.5)

    res_dup = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_j1, "J1.1", "PWR", 1, 3.0),
            CurrentTerminal(pad_u1, "U1.1", "PWR", 1, -3.0),
            CurrentTerminal(pad_j1, "J1.1", "PWR", 1, 5.0),
            CurrentTerminal(pad_u2, "U2.1", "PWR", 1, -5.0),
        ],
        cfg,
    )
    res_merged = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_j1, "J1.1", "PWR", 1, 8.0),
            CurrentTerminal(pad_u1, "U1.1", "PWR", 1, -3.0),
            CurrentTerminal(pad_u2, "U2.1", "PWR", 1, -5.0),
        ],
        cfg,
    )

    assert res_dup.valid and res_merged.valid
    np.testing.assert_allclose(res_dup.q_joule, res_merged.q_joule, rtol=1e-12, atol=1e-15)
    summary = res_dup.net_summaries[0]
    assert summary.source_current_a == pytest.approx(8.0)
    assert summary.sink_current_a == pytest.approx(8.0)
    j1_diag = [d for d in summary.terminal_diagnostics if d.name == "J1.1"]
    assert len(j1_diag) == 1
    assert j1_diag[0].current_a == pytest.approx(8.0)


def test_subgrid_narrow_trace_width_correction():
    """A 0.2 mm narrow trace on a 0.6 mm grid matches analytical resistance within 10%."""
    res_mm = 0.6
    width_mm = 0.2
    length_mm = 12.0  # 20 cells along X
    y_mm = 0.9  # center of row 1
    pad_a = _pad(0.3, y_mm, "1")
    pad_b = _pad(0.3 + length_mm, y_mm, "2")
    narrow_track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(
            int(round(0.3 * 1e6)),
            int(round((y_mm - 0.5 * width_mm) * 1e6)),
            int(round(length_mm * 1e6)),
            int(round(width_mm * 1e6)),
        ),
        start=VECTOR2I(int(round(0.3 * 1e6)), int(round(y_mm * 1e6))),
        end=VECTOR2I(int(round((0.3 + length_mm) * 1e6)), int(round(y_mm * 1e6))),
        width=int(round(width_mm * 1e6)),
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[narrow_track],
    )
    cfg = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=4,
        cols=24,
        x_min=0.0,
        y_min=0.0,
        res=res_mm,
        t_cu=np.array([35e-6], dtype=np.float64),
    )
    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_a, "J1.1", "PWR", 1, 1.0),
            CurrentTerminal(pad_b, "J2.1", "PWR", 1, -1.0),
        ],
        cfg,
    )
    assert result.valid, result.errors
    expected_r = 1.724e-8 * (length_mm * 1e-3) / ((width_mm * 1e-3) * 35e-6)
    np.testing.assert_allclose(
        result.net_summaries[0].effective_resistance_ohm,
        expected_r,
        rtol=0.10,
    )


def test_local_temperature_field_copper_resistivity_100c():
    """Passing temperature_field at 100 C increases Joule loss by ~+31.44% vs 20 C (including vias)."""
    pad_top = _pad(1.5, 1.5, "1", layer=F_Cu)
    pad_bot = _pad(8.5, 1.5, "2", layer=B_Cu)
    track_top = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_500_000, 1_000_000, 3_500_000, 1_000_000),
        start=VECTOR2I(1_500_000, 1_500_000),
        end=VECTOR2I(5_000_000, 1_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    via = _ElectricalVia(5.0, 1.5, 0.6, 0.3, [F_Cu, B_Cu])
    track_bot = MockTrack(
        layer=B_Cu,
        bbox=EDA_RECT(5_000_000, 1_000_000, 3_500_000, 1_000_000),
        start=VECTOR2I(5_000_000, 1_500_000),
        end=VECTOR2I(8_500_000, 1_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_top, pad_bot])],
        tracks=[track_top, via, track_bot],
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
    )
    cfg = ElectricalConfig(
        copper_ids=[F_Cu, B_Cu],
        rows=4,
        cols=10,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.array([35e-6, 35e-6], dtype=np.float64),
        gap_m=[1.6e-3],
        ambient_c=20.0,
    )
    terms = [
        CurrentTerminal(pad_top, "J1.1", "PWR", 1, 3.0),
        CurrentTerminal(pad_bot, "J2.1", "PWR", 1, -3.0),
    ]
    t_20 = np.full((2, 4, 10), 20.0, dtype=np.float64)
    t_100 = np.full((2, 4, 10), 100.0, dtype=np.float64)

    res_20 = solve_electrical_heating(board, terms, cfg, temperature_field=t_20)
    res_100 = solve_electrical_heating(board, terms, cfg, temperature_field=t_100)
    assert res_20.valid and res_100.valid

    expected_ratio = 1.0 + 0.00393 * (100.0 - 20.0)
    assert res_100.total_loss_w / res_20.total_loss_w == pytest.approx(expected_ratio, rel=1e-11)


def test_top_vias_current_and_current_density_map():
    """Single via carrying 5.0 A reports ~5.0 A in top_vias and current_density_map matches I/(w*t)."""
    from ThermalSim.geometry_mapper import compute_via_copper_area_m2

    pad_top = _pad(1.5, 1.5, "1", layer=F_Cu)
    pad_bot = _pad(10.5, 1.5, "2", layer=B_Cu)
    track_top = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_500_000, 1_000_000, 4_500_000, 1_000_000),
        start=VECTOR2I(1_500_000, 1_500_000),
        end=VECTOR2I(6_000_000, 1_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    via = _ElectricalVia(6.0, 1.5, 0.6, 0.3, [F_Cu, B_Cu])
    track_bot = MockTrack(
        layer=B_Cu,
        bbox=EDA_RECT(6_000_000, 1_000_000, 4_500_000, 1_000_000),
        start=VECTOR2I(6_000_000, 1_500_000),
        end=VECTOR2I(10_500_000, 1_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_top, pad_bot])],
        tracks=[track_top, via, track_bot],
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
    )
    cfg = ElectricalConfig(
        copper_ids=[F_Cu, B_Cu],
        rows=4,
        cols=12,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.array([35e-6, 35e-6], dtype=np.float64),
        gap_m=[1.6e-3],
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
    )
    current_a = 5.0
    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_top, "J1.1", "PWR", 1, current_a),
            CurrentTerminal(pad_bot, "J2.1", "PWR", 1, -current_a),
        ],
        cfg,
    )
    assert result.valid, result.errors
    summary = result.net_summaries[0]

    assert len(summary.top_vias) == 1
    v_diag = summary.top_vias[0]
    assert isinstance(v_diag, ElectricalViaDiagnostics)
    assert v_diag.current_a == pytest.approx(current_a, rel=1e-4)
    assert summary.max_via_current_a == pytest.approx(current_a, rel=1e-4)
    a_cu = compute_via_copper_area_m2(0.3e-3, plating_um=25.0, via_fill="plated")
    h_eff = 1.6e-3 + 0.5 * (35e-6 + 35e-6)
    expected_r_via = 1.724e-8 * h_eff / a_cu
    assert v_diag.power_w == pytest.approx(current_a * current_a * expected_r_via, rel=1e-3)

    assert result.current_density_map is not None
    assert result.current_density_map.shape == (2, 4, 12)
    assert result.current_density_map.dtype == np.float32
    expected_j = current_a / (1.0 * 0.035)  # 5.0 A / (1.0 mm * 0.035 mm) = 142.857 A/mm^2
    assert summary.max_current_density_a_mm2 == pytest.approx(expected_j, rel=1e-3)
    assert float(np.max(result.current_density_map)) == pytest.approx(expected_j, rel=1e-3)


def test_euclidean_current_density_for_straight_and_diagonal_flow():
    """Euclidean hypot(Ix, Iy) gives exact I/(w*t) for straight and 45-degree diagonal flows without +41% L1 bias."""
    # Straight Y track (1 cell wide) -> exact I / (w * t)
    pad_top = _pad(1.5, 1.5, "1")
    pad_bot = _pad(1.5, 8.5, "2")
    track_y = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_000_000, 1_500_000, 1_000_000, 7_000_000),
        start=VECTOR2I(1_500_000, 1_500_000),
        end=VECTOR2I(1_500_000, 8_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    board_y = MockBoard(
        footprints=[MockFootprint(pads=[pad_top, pad_bot])],
        tracks=[track_y],
    )
    res_y = solve_electrical_heating(
        board_y,
        [
            CurrentTerminal(pad_top, "J1.1", "PWR", 1, 4.0),
            CurrentTerminal(pad_bot, "J2.1", "PWR", 1, -4.0),
        ],
        _config(rows=10, cols=4, res=1.0),
    )
    assert res_y.valid, res_y.errors
    expected_jy = 4.0 / (1.0 * 0.035)
    assert res_y.net_summaries[0].max_current_density_a_mm2 == pytest.approx(expected_jy, rel=1e-3)
    assert 0.0 < res_y.net_summaries[0].p99_current_density_a_mm2 <= res_y.net_summaries[0].max_current_density_a_mm2

    # Wide 45-degree diagonal track (4.0 mm wide on 0.25 mm grid) -> midpoint density ~ I / (w * t)
    res_mm = 0.25
    width_mm = 4.0
    pad_d1 = _rect_pad(2.0, 2.0, 0.5, 0.5, "1")
    pad_d2 = _rect_pad(10.0, 10.0, 0.5, 0.5, "2")
    diag_track = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(0, 0, 12_000_000, 12_000_000),
        start=VECTOR2I(2_000_000, 2_000_000),
        end=VECTOR2I(10_000_000, 10_000_000),
        width=int(round(width_mm * 1e6)),
        net_code=1,
        net_name="PWR",
    )
    board_d = MockBoard(
        footprints=[MockFootprint(pads=[pad_d1, pad_d2])],
        tracks=[diag_track],
    )
    cfg_d = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=48,
        cols=48,
        x_min=0.0,
        y_min=0.0,
        res=res_mm,
        t_cu=np.array([35e-6], dtype=np.float64),
    )
    current_a = 7.0
    res_d = solve_electrical_heating(
        board_d,
        [
            CurrentTerminal(pad_d1, "D1", "PWR", 1, current_a),
            CurrentTerminal(pad_d2, "D2", "PWR", 1, -current_a),
        ],
        cfg_d,
    )
    assert res_d.valid, res_d.errors
    summary_d = res_d.net_summaries[0]
    assert 0.0 < summary_d.p99_current_density_a_mm2 <= summary_d.max_current_density_a_mm2

    # Sample the interior midpoint of the 45-degree diagonal trace (6.0 mm, 6.0 mm)
    j_map = res_d.current_density_map[0]
    mid_idx = int(6.0 / res_mm)
    j_mid = float(j_map[mid_idx, mid_idx])
    expected_j_diag = current_a / (width_mm * 0.035)  # 50.0 A/mm^2
    # Must match I/(w*t) cleanly and avoid the +41.4% (70.7 A/mm^2) L1 inflation
    assert j_mid == pytest.approx(expected_j_diag, rel=0.10)
    assert j_mid < expected_j_diag * 1.15


def test_via_barrel_current_density_plated_vs_copper_filled():
    """ElectricalViaDiagnostics.current_density_a_mm2 matches I_via / A_barrel_mm2 for plated and copper-filled vias."""
    from ThermalSim.geometry_mapper import compute_via_copper_area_m2

    drill_mm = 0.3
    outer_mm = 0.6
    current_a = 3.0

    densities = {}
    for via_fill in ("plated", "copper"):
        pad_top = _pad(1.5, 1.5, "1", layer=F_Cu)
        pad_bot = _pad(8.5, 1.5, "2", layer=B_Cu)
        t_top = MockTrack(
            layer=F_Cu,
            bbox=EDA_RECT(1_500_000, 1_000_000, 3_500_000, 1_000_000),
            start=VECTOR2I(1_500_000, 1_500_000),
            end=VECTOR2I(5_000_000, 1_500_000),
            width=1_000_000,
            net_code=1,
            net_name="PWR",
        )
        via = _ElectricalVia(5.0, 1.5, outer_mm, drill_mm, [F_Cu, B_Cu])
        t_bot = MockTrack(
            layer=B_Cu,
            bbox=EDA_RECT(5_000_000, 1_000_000, 3_500_000, 1_000_000),
            start=VECTOR2I(5_000_000, 1_500_000),
            end=VECTOR2I(8_500_000, 1_500_000),
            width=1_000_000,
            net_code=1,
            net_name="PWR",
        )
        board = MockBoard(
            footprints=[MockFootprint(pads=[pad_top, pad_bot])],
            tracks=[t_top, via, t_bot],
            layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
        )
        cfg = ElectricalConfig(
            copper_ids=[F_Cu, B_Cu],
            rows=4,
            cols=10,
            x_min=0.0,
            y_min=0.0,
            res=1.0,
            t_cu=np.array([35e-6, 35e-6], dtype=np.float64),
            gap_m=[1.6e-3],
            via_plating_um=25.0,
            via_fill=via_fill,
        )
        res = solve_electrical_heating(
            board,
            [
                CurrentTerminal(pad_top, "J1.1", "PWR", 1, current_a),
                CurrentTerminal(pad_bot, "J2.1", "PWR", 1, -current_a),
            ],
            cfg,
        )
        assert res.valid, res.errors
        v_diag = res.net_summaries[0].top_vias[0]
        a_cu_mm2 = compute_via_copper_area_m2(drill_mm * 1e-3, plating_um=25.0, via_fill=via_fill) * 1e6
        expected_j = v_diag.current_a / a_cu_mm2
        assert v_diag.current_density_a_mm2 == pytest.approx(expected_j, rel=1e-6)
        densities[via_fill] = v_diag.current_density_a_mm2

    assert densities["plated"] > densities["copper"] > 0.0


def test_equipotential_bus_share_pct_sums_to_100():
    """ElectricalTerminalDiagnostics.share_pct sums to 100.0% across an EquipotentialBus."""
    pad_src = _rect_pad(1.25, 4.25, 0.5, 5.0, "1")
    pad_a = _rect_pad(5.25, 2.25, 0.5, 0.5, "1")
    pad_b = _rect_pad(9.25, 6.25, 0.5, 0.5, "1")
    ta = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_250_000, 1_750_000, 4_000_000, 1_000_000),
        start=VECTOR2I(1_250_000, 2_250_000),
        end=VECTOR2I(5_250_000, 2_250_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    tb = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_250_000, 5_750_000, 8_000_000, 1_000_000),
        start=VECTOR2I(1_250_000, 6_250_000),
        end=VECTOR2I(9_250_000, 6_250_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_src, pad_a, pad_b])],
        tracks=[ta, tb],
    )
    cfg = _config(rows=18, cols=22, res=0.5)
    bus = EquipotentialBus(
        name="Loads",
        net_name="PWR",
        net_code=1,
        pads=[(pad_a, "U1.1"), (pad_b, "U2.1")],
        total_current_a=-10.0,
    )
    result = solve_electrical_heating(
        board,
        [CurrentTerminal(pad_src, "J1.1", "PWR", 1, 10.0)],
        cfg,
        equipotential_buses=[bus],
    )
    assert result.valid, result.errors
    diags = result.net_summaries[0].terminal_diagnostics
    src_diag = next(d for d in diags if d.name == "J1.1")
    assert src_diag.share_pct is None

    bus_diags = [d for d in diags if d.bus_name == "Loads"]
    assert len(bus_diags) == 2
    for d in bus_diags:
        assert d.share_pct is not None
        assert d.share_pct == pytest.approx(100.0 * abs(d.current_a) / 10.0, rel=1e-9)
    assert sum(d.share_pct for d in bus_diags) == pytest.approx(100.0, abs=1e-6)


def test_compute_pad_rth_metrics_isolated_multipath_heatsink_transient_and_pwl():
    """compute_pad_rth_metrics handles isolated R_th, multi-pad coupling, heatsink, transient Z_th(t), and PWL."""
    from ThermalSim.simulation_core import SparsePadContribution, compute_pad_rth_metrics

    # 1. Single isolated pad -> rth_self_k_w == rth_eff_k_w, coupling == 0.0
    T = np.array([25.0, 65.0, 75.0, 25.0], dtype=np.float64)
    c1 = SparsePadContribution(
        indices=np.array([1, 2], dtype=np.int64),
        weights=np.array([0.5, 0.5], dtype=np.float64),
    )
    single = compute_pad_rth_metrics(
        T,
        [c1],
        [("U1.1", 2.0)],
        25.0,
        steady_state=True,
        heatsink_temp_c=35.0,
    )
    assert len(single) == 1
    row = single[0]
    assert row["name"] == "U1.1"
    assert row["power_w"] == pytest.approx(2.0)
    assert row["t_avg_c"] == pytest.approx(70.0)
    assert row["t_max_c"] == pytest.approx(75.0)
    assert row["delta_t_avg_c"] == pytest.approx(45.0)
    assert row["delta_t_max_c"] == pytest.approx(50.0)
    assert row["rth_eff_k_w"] == pytest.approx(22.5)
    assert row["rth_peak_k_w"] == pytest.approx(25.0)
    assert row["rth_to_sink_k_w"] == pytest.approx((70.0 - 35.0) / 2.0)
    assert row["rth_self_k_w"] == pytest.approx(22.5)
    assert row["coupling_delta_t_c"] == pytest.approx(0.0)
    assert row["metric_kind"] == "R_th"
    assert row["is_isolated"] is True

    # 2. Multi-pad with explicit self_rth_by_pad -> exact coupling_delta_t_c
    c2 = SparsePadContribution(
        indices=np.array([3], dtype=np.float64).astype(np.int64),
        weights=np.array([1.0], dtype=np.float64),
    )
    T_multi = np.array([25.0, 80.0, 80.0, 55.0], dtype=np.float64)
    multi = compute_pad_rth_metrics(
        T_multi,
        [c1, c2],
        [("U1.1", 2.0), ("U2.1", 1.0)],
        25.0,
        steady_state=False,
        self_rth_by_pad={0: 20.0, 1: 18.0},
    )
    assert len(multi) == 2
    assert multi[0]["metric_kind"] == "Z_th(t)"
    assert multi[0]["is_isolated"] is False
    assert multi[0]["rth_eff_k_w"] == pytest.approx(27.5)
    assert multi[0]["rth_self_k_w"] == pytest.approx(20.0)
    assert multi[0]["coupling_delta_t_c"] == pytest.approx(55.0 - 20.0 * 2.0)
    assert multi[1]["rth_eff_k_w"] == pytest.approx(30.0)
    assert multi[1]["rth_self_k_w"] == pytest.approx(18.0)
    assert multi[1]["coupling_delta_t_c"] == pytest.approx(30.0 - 18.0 * 1.0)

    # 3. PWL and 0 W pads safely return None for R_th fields and prevent is_isolated when mixed
    pwl_res = compute_pad_rth_metrics(
        T_multi,
        [c1, c2],
        [("U1.1", 2.0), ("U2.1", "PWL:pulse.csv")],
        25.0,
        steady_state=False,
    )
    assert pwl_res[0]["is_isolated"] is False
    assert pwl_res[0]["rth_self_k_w"] is None
    assert pwl_res[1]["power_w"] is None
    assert pwl_res[1]["power_label"] == "PWL:pulse.csv"
    assert pwl_res[1]["rth_eff_k_w"] is None
    assert pwl_res[1]["rth_peak_k_w"] is None
    assert pwl_res[1]["rth_to_sink_k_w"] is None
    assert pwl_res[1]["rth_self_k_w"] is None
    assert pwl_res[1]["coupling_delta_t_c"] is None

    zero_res = compute_pad_rth_metrics(
        T,
        [c1],
        [("U1.1", 0.0)],
        25.0,
        steady_state=True,
    )
    assert zero_res[0]["rth_eff_k_w"] is None
    assert zero_res[0]["rth_self_k_w"] is None
    assert zero_res[0]["coupling_delta_t_c"] is None
    assert zero_res[0]["t_bottom_avg_c"] is None
    assert zero_res[0]["tim_coverage_pct"] is None
    assert zero_res[0]["rth_top_to_bottom_k_w"] is None
    assert zero_res[0]["rth_tim_k_w"] is None


def test_dense_non_overlapping_vias_no_phantom_short_on_empty_inner_layers():
    """Dense non-overlapping vias on empty inner layers have 0 A neighbor via current and 0 mW inner loss."""
    from tests.mocks.pcbnew_mock import In1_Cu, In2_Cu

    for res_mm in (0.25, 0.50):
        rows = int(round(4.0 / res_mm))
        cols = int(round(5.0 / res_mm))
        pad_src = _rect_pad(2.0, 2.0, 0.5, 0.5, "1", layer=F_Cu)
        pad_sink = _rect_pad(2.0, 2.0, 0.5, 0.5, "2", layer=B_Cu)
        # Neighbor via at 0.7 mm pitch (0.5 mm outer pad) tied only on B.Cu to pad_sink
        t_bot_2 = MockTrack(
            layer=B_Cu,
            bbox=EDA_RECT(2_000_000, 1_750_000, 700_000, 500_000),
            start=VECTOR2I(2_000_000, 2_000_000),
            end=VECTOR2I(2_700_000, 2_000_000),
            width=500_000,
            net_code=1,
            net_name="PWR",
        )
        via_1 = _ElectricalVia(2.0, 2.0, 0.5, 0.3, [F_Cu, In1_Cu, In2_Cu, B_Cu])
        via_2 = _ElectricalVia(2.7, 2.0, 0.5, 0.3, [F_Cu, In1_Cu, In2_Cu, B_Cu])
        board = MockBoard(
            footprints=[MockFootprint(pads=[pad_src, pad_sink])],
            tracks=[t_bot_2, via_1, via_2],
            layer_names={F_Cu: "F.Cu", In1_Cu: "In1.Cu", In2_Cu: "In2.Cu", B_Cu: "B.Cu"},
        )
        cfg = ElectricalConfig(
            copper_ids=[F_Cu, In1_Cu, In2_Cu, B_Cu],
            rows=rows,
            cols=cols,
            x_min=0.0,
            y_min=0.0,
            res=res_mm,
            t_cu=np.full(4, 35e-6, dtype=np.float64),
            gap_m=[0.2e-3, 1.0e-3, 0.2e-3],
            layer_names={F_Cu: "F.Cu", In1_Cu: "In1.Cu", In2_Cu: "In2.Cu", B_Cu: "B.Cu"},
        )
        result = solve_electrical_heating(
            board,
            [
                CurrentTerminal(pad_src, "J1.1", "PWR", 1, 5.0),
                CurrentTerminal(pad_sink, "J2.1", "PWR", 1, -5.0),
            ],
            cfg,
        )
        assert result.valid, result.errors
        summary = result.net_summaries[0]
        assert len(summary.top_vias) == 2

        v1_diag = next(v for v in summary.top_vias if abs(v.x_mm - 2.0) < 1e-6)
        v2_diag = next(v for v in summary.top_vias if abs(v.x_mm - 2.7) < 1e-6)
        assert v1_diag.current_a == pytest.approx(5.0, rel=1e-4)
        assert v2_diag.current_a == pytest.approx(0.0, abs=1e-10)
        assert v2_diag.power_w == pytest.approx(0.0, abs=1e-12)
        assert v2_diag.peak_gap == ""

        in1_diag = next(d for d in summary.layer_diagnostics if d.layer == "In1.Cu")
        in2_diag = next(d for d in summary.layer_diagnostics if d.layer == "In2.Cu")
        assert in1_diag.loss_w == pytest.approx(0.0, abs=1e-12)
        assert in2_diag.loss_w == pytest.approx(0.0, abs=1e-12)
        assert in1_diag.copper_cell_count == 0
        assert in2_diag.copper_cell_count == 0


def test_narrow_trace_ending_at_via_center_connects_without_neighbor_bridge():
    """A narrow trace ending at a via center uses all barrel cells via via_owner without bridging to a neighbor via."""
    from tests.mocks.pcbnew_mock import In1_Cu, In2_Cu

    res_mm = 0.50
    pad_src = _pad(0.75, 2.0, "1", layer=F_Cu)
    pad_sink = _pad(0.75, 2.0, "2", layer=B_Cu)
    # 0.2 mm narrow trace (< 0.50 mm grid) ending at Via 1 center (2.0, 2.0)
    t_top = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(750_000, 1_900_000, 1_250_000, 200_000),
        start=VECTOR2I(750_000, 2_000_000),
        end=VECTOR2I(2_000_000, 2_000_000),
        width=200_000,
        net_code=1,
        net_name="PWR",
    )
    t_bot = MockTrack(
        layer=B_Cu,
        bbox=EDA_RECT(750_000, 1_900_000, 1_950_000, 200_000),
        start=VECTOR2I(750_000, 2_000_000),
        end=VECTOR2I(2_700_000, 2_000_000),
        width=200_000,
        net_code=1,
        net_name="PWR",
    )
    via_1 = _ElectricalVia(2.0, 2.0, 0.5, 0.3, [F_Cu, In1_Cu, In2_Cu, B_Cu])
    via_2 = _ElectricalVia(2.7, 2.0, 0.5, 0.3, [F_Cu, In1_Cu, In2_Cu, B_Cu])
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_src, pad_sink])],
        tracks=[t_top, t_bot, via_1, via_2],
        layer_names={F_Cu: "F.Cu", In1_Cu: "In1.Cu", In2_Cu: "In2.Cu", B_Cu: "B.Cu"},
    )
    cfg = ElectricalConfig(
        copper_ids=[F_Cu, In1_Cu, In2_Cu, B_Cu],
        rows=8,
        cols=10,
        x_min=0.0,
        y_min=0.0,
        res=res_mm,
        t_cu=np.full(4, 35e-6, dtype=np.float64),
        gap_m=[0.2e-3, 1.0e-3, 0.2e-3],
        layer_names={F_Cu: "F.Cu", In1_Cu: "In1.Cu", In2_Cu: "In2.Cu", B_Cu: "B.Cu"},
    )
    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_src, "J1.1", "PWR", 1, 3.0),
            CurrentTerminal(pad_sink, "J2.1", "PWR", 1, -3.0),
        ],
        cfg,
    )
    assert result.valid, result.errors
    summary = result.net_summaries[0]
    v1_diag = next(v for v in summary.top_vias if abs(v.x_mm - 2.0) < 1e-6)
    v2_diag = next(v for v in summary.top_vias if abs(v.x_mm - 2.7) < 1e-6)
    assert v1_diag.current_a == pytest.approx(3.0, rel=1e-4)
    assert v2_diag.current_a == pytest.approx(0.0, abs=1e-12)


def test_via_peak_gap_and_layer_diagnostics_sum_to_100_percent():
    """ElectricalViaDiagnostics.peak_gap and ElectricalNetSummary.layer_diagnostics accurately sum to 100%."""
    from tests.mocks.pcbnew_mock import In1_Cu, In2_Cu

    pad_src = _pad(1.5, 1.5, "1", layer=F_Cu)
    pad_in1 = _pad(9.5, 1.5, "2", layer=In1_Cu)
    pad_bot = _pad(9.5, 3.5, "3", layer=B_Cu)

    t_top = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(1_500_000, 1_000_000, 3_500_000, 1_000_000),
        start=VECTOR2I(1_500_000, 1_500_000),
        end=VECTOR2I(5_000_000, 1_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    via = _ElectricalVia(5.0, 1.5, 0.6, 0.3, [F_Cu, In1_Cu, In2_Cu, B_Cu])
    t_in1 = MockTrack(
        layer=In1_Cu,
        bbox=EDA_RECT(5_000_000, 1_000_000, 4_500_000, 1_000_000),
        start=VECTOR2I(5_000_000, 1_500_000),
        end=VECTOR2I(9_500_000, 1_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    t_bot = MockTrack(
        layer=B_Cu,
        bbox=EDA_RECT(4_500_000, 1_500_000, 5_000_000, 2_500_000),
        start=VECTOR2I(5_000_000, 1_500_000),
        end=VECTOR2I(9_500_000, 3_500_000),
        width=1_000_000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_src, pad_in1, pad_bot])],
        tracks=[t_top, via, t_in1, t_bot],
        layer_names={F_Cu: "F.Cu", In1_Cu: "In1.Cu", In2_Cu: "In2.Cu", B_Cu: "B.Cu"},
    )
    cfg = ElectricalConfig(
        copper_ids=[F_Cu, In1_Cu, In2_Cu, B_Cu],
        rows=5,
        cols=12,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.full(4, 35e-6, dtype=np.float64),
        gap_m=[0.2e-3, 1.0e-3, 0.2e-3],
        layer_names={F_Cu: "F.Cu", In1_Cu: "In1.Cu", In2_Cu: "In2.Cu", B_Cu: "B.Cu"},
    )
    result = solve_electrical_heating(
        board,
        [
            CurrentTerminal(pad_src, "J1.1", "PWR", 1, 5.0),
            CurrentTerminal(pad_in1, "U1.1", "PWR", 1, -3.0),
            CurrentTerminal(pad_bot, "U2.1", "PWR", 1, -2.0),
        ],
        cfg,
    )
    assert result.valid, result.errors
    summary = result.net_summaries[0]
    assert len(summary.top_vias) == 1
    assert summary.top_vias[0].current_a == pytest.approx(5.0, rel=1e-4)
    assert summary.top_vias[0].peak_gap == "F.Cu -> In1.Cu"

    assert len(summary.layer_diagnostics) == 5
    for row in summary.layer_diagnostics:
        assert isinstance(row, ElectricalLayerDiagnostics)
    assert [row.layer for row in summary.layer_diagnostics] == [
        "F.Cu", "In1.Cu", "In2.Cu", "B.Cu", "Vias (vertical)"
    ]
    assert summary.layer_diagnostics[-1].is_via_vertical is True
    assert all(not row.is_via_vertical for row in summary.layer_diagnostics[:-1])

    in2_row = summary.layer_diagnostics[2]
    assert in2_row.copper_cell_count == 0
    assert in2_row.loss_w == pytest.approx(0.0, abs=1e-12)

    assert sum(row.loss_w for row in summary.layer_diagnostics) == pytest.approx(
        summary.total_loss_w, rel=1e-9
    )
    assert sum(row.loss_share_pct for row in summary.layer_diagnostics) == pytest.approx(
        100.0, rel=1e-9
    )
    assert summary.layer_diagnostics[-1].loss_w == pytest.approx(
        summary.top_vias[0].power_w, rel=1e-6
    )


def test_compute_pad_rth_metrics_housing_cooled_tim_split():
    """compute_pad_rth_metrics splits R_th,pad->sink into R_th,Top->Bot and R_th,TIM for housing-cooled pads."""
    from ThermalSim.simulation_core import SparsePadContribution, compute_pad_rth_metrics

    # 2 layers x 2 rows x 3 cols
    T = np.array(
        [
            [
                [90.0, 90.0, 80.0],
                [50.0, 50.0, 45.0],
            ],
            [
                [60.0, 60.0, 70.0],
                [52.0, 52.0, 44.0],
            ],
        ],
        dtype=np.float64,
    )
    hs_mask = np.array(
        [
            [True, True, False],
            [True, True, False],
        ],
        dtype=bool,
    )
    top_cooled = SparsePadContribution(
        indices=np.array([0, 1], dtype=np.int64),
        weights=np.array([0.5, 0.5], dtype=np.float64),
    )
    bot_cooled = SparsePadContribution(
        indices=np.array([9, 10], dtype=np.int64),
        weights=np.array([0.5, 0.5], dtype=np.float64),
    )
    uncooled = SparsePadContribution(
        indices=np.array([2], dtype=np.int64),
        weights=np.array([1.0], dtype=np.float64),
    )
    partial_cooled = SparsePadContribution(
        indices=np.array([1, 2], dtype=np.int64),
        weights=np.array([0.5, 0.5], dtype=np.float64),
    )

    rows = compute_pad_rth_metrics(
        T,
        [top_cooled, bot_cooled, uncooled, partial_cooled],
        [("U1.top", 2.0), ("U2.bot", 4.0), ("U3.unc", 1.0), ("U4.part", 2.0)],
        25.0,
        steady_state=True,
        heatsink_temp_c=40.0,
        heatsink_mask=hs_mask,
        layer_count=2,
    )
    assert len(rows) == 4

    r_top, r_bot, r_unc, r_part = rows
    assert r_top["t_bottom_avg_c"] == pytest.approx(60.0)
    assert r_top["tim_coverage_pct"] == pytest.approx(100.0)
    assert r_top["rth_top_to_bottom_k_w"] == pytest.approx(15.0)
    assert r_top["rth_tim_k_w"] == pytest.approx(10.0)
    assert r_top["rth_to_sink_k_w"] == pytest.approx(25.0)
    assert r_top["rth_top_to_bottom_k_w"] + r_top["rth_tim_k_w"] == pytest.approx(
        r_top["rth_to_sink_k_w"]
    )

    assert r_bot["t_bottom_avg_c"] == pytest.approx(52.0)
    assert r_bot["tim_coverage_pct"] == pytest.approx(100.0)
    assert r_bot["rth_top_to_bottom_k_w"] == pytest.approx(0.0)
    assert r_bot["rth_tim_k_w"] == pytest.approx(3.0)
    assert r_bot["rth_to_sink_k_w"] == pytest.approx(3.0)

    assert r_unc["t_bottom_avg_c"] is None
    assert r_unc["tim_coverage_pct"] is None
    assert r_unc["rth_top_to_bottom_k_w"] is None
    assert r_unc["rth_tim_k_w"] is None
    assert r_unc["rth_to_sink_k_w"] == pytest.approx((80.0 - 40.0) / 1.0)

    assert r_part["tim_coverage_pct"] == pytest.approx(50.0)
    assert r_part["t_bottom_avg_c"] == pytest.approx(65.0)
    assert r_part["rth_top_to_bottom_k_w"] + r_part["rth_tim_k_w"] == pytest.approx(
        r_part["rth_to_sink_k_w"]
    )

    # Also works with flattened 1D T_final and inferred layer_count
    flat_rows = compute_pad_rth_metrics(
        T.reshape(-1),
        [top_cooled],
        [("U1.top", 2.0)],
        25.0,
        steady_state=True,
        heatsink_temp_c=40.0,
        heatsink_mask=hs_mask,
    )
    assert flat_rows[0]["rth_top_to_bottom_k_w"] == pytest.approx(15.0)
    assert flat_rows[0]["rth_tim_k_w"] == pytest.approx(10.0)


def _build_multilayer_via_laplacian(layers=2, rows=44, cols=44):
    """Build a grounded multilayer resistor-network Laplacian with stitched vias."""
    rc = rows * cols
    n_total = layers * rc
    edges_i = []
    edges_j = []
    edges_g = []

    for l_idx in range(layers):
        base = l_idx * rc
        # Horizontal edges
        r_h, c_h = np.meshgrid(np.arange(rows), np.arange(cols - 1), indexing="ij")
        u_h = base + (r_h * cols + c_h).reshape(-1)
        edges_i.append(u_h)
        edges_j.append(u_h + 1)
        edges_g.append(np.full(u_h.size, 15.0, dtype=np.float64))
        # Vertical edges
        r_v, c_v = np.meshgrid(np.arange(rows - 1), np.arange(cols), indexing="ij")
        u_v = base + (r_v * cols + c_v).reshape(-1)
        edges_i.append(u_v)
        edges_j.append(u_v + cols)
        edges_g.append(np.full(u_v.size, 15.0, dtype=np.float64))

    # Stitched vias every 6 cells in r and c
    vr, vc = np.meshgrid(np.arange(2, rows, 6), np.arange(2, cols, 6), indexing="ij")
    via_rc = (vr * cols + vc).reshape(-1)
    for l_idx in range(layers - 1):
        u_z = l_idx * rc + via_rc
        v_z = (l_idx + 1) * rc + via_rc
        edges_i.append(u_z)
        edges_j.append(v_z)
        edges_g.append(np.full(u_z.size, 40.0, dtype=np.float64))

    ei = np.concatenate(edges_i).astype(np.int64)
    ej = np.concatenate(edges_j).astype(np.int64)
    eg = np.concatenate(edges_g).astype(np.float64)
    lap = _coo_to_csr(
        np.concatenate([ei, ej, ei, ej]),
        np.concatenate([ei, ej, ej, ei]),
        np.concatenate([eg, eg, -eg, -eg]),
        shape=(n_total, n_total),
        dtype=np.float64,
    )

    all_idx = np.arange(n_total, dtype=np.int64)
    node_l = all_idx // rc
    rem = all_idx % rc
    node_r = rem // cols
    node_c = rem % cols

    solve_nodes = np.arange(1, n_total, dtype=np.int64)
    sub_lap = _csr_principal_submatrix(lap, solve_nodes)
    sub_rhs = np.zeros(solve_nodes.size, dtype=np.float64)
    src_global = 0 * rc + 4 * cols + 4
    sink_global = (layers - 1) * rc + (rows - 5) * cols + (cols - 5)
    sub_rhs[src_global - 1] = 5.0
    sub_rhs[sink_global - 1] = -5.0
    coords = (node_l[solve_nodes], node_r[solve_nodes], node_c[solve_nodes])
    return sub_lap, sub_rhs, coords


def test_mg_pcg_multilayer_stitched_via_accuracy_and_warm_start(monkeypatch):
    """MG-PCG achieves <1e-6 relative error vs dense LAPACK on multilayer stitched-via systems and supports warm-start x0."""
    sub_lap, sub_rhs, coords = _build_multilayer_via_laplacian(layers=2, rows=32, cols=32)
    expected = _solve_dense_csr(sub_lap, sub_rhs)

    cg_calls = []
    dense_calls = []
    real_cg = electrical_solver._run_cg
    real_dense = electrical_solver._solve_dense_csr

    def spy_cg(*args, **kwargs):
        iter_count = [0]
        user_cb = kwargs.get("callback")

        def _cb(xk):
            iter_count[0] += 1
            if user_cb is not None:
                user_cb(xk)

        kwargs["callback"] = _cb
        sol, info = real_cg(*args, **kwargs)
        cg_calls.append((iter_count[0], kwargs.get("x0") is not None, kwargs.get("maxiter")))
        return sol, info

    def spy_dense(*args, **kwargs):
        dense_calls.append(True)
        return real_dense(*args, **kwargs)

    monkeypatch.setattr(electrical_solver, "_run_cg", spy_cg)
    monkeypatch.setattr(electrical_solver, "_solve_dense_csr", spy_dense)

    sol_mg = _solve_electrical_system(
        sub_lap,
        sub_rhs,
        iterative_threshold=100,
        node_coords=coords,
    )
    rel_err = float(np.linalg.norm(sol_mg - expected) / np.linalg.norm(expected))
    assert rel_err < 1e-6
    assert dense_calls == []
    assert len(cg_calls) == 1
    cold_iters, has_x0, maxiter = cg_calls[0]
    assert not has_x0
    assert maxiter == 500
    assert cold_iters < 80

    # Warm-start from near-solution converges in significantly fewer CG iterations
    cg_calls.clear()
    sol_warm = _solve_electrical_system(
        sub_lap,
        sub_rhs,
        iterative_threshold=100,
        node_coords=coords,
        x0=expected * 0.99,
    )
    rel_err_warm = float(np.linalg.norm(sol_warm - expected) / np.linalg.norm(expected))
    assert rel_err_warm < 1e-6
    assert dense_calls == []
    assert len(cg_calls) == 1
    warm_iters, has_x0_warm, _ = cg_calls[0]
    assert has_x0_warm
    assert warm_iters <= cold_iters


def test_tight_2d_bbox_cropping_matches_full_grid_reference(monkeypatch):
    """Tight 2D bbox cropping in _solve_one_net matches full-grid reference exactly."""
    rows, cols = 40, 50
    res = 0.5
    config = ElectricalConfig(
        copper_ids=[F_Cu, B_Cu],
        rows=rows,
        cols=cols,
        x_min=0.0,
        y_min=0.0,
        res=res,
        t_cu=np.array([35e-6, 35e-6], dtype=np.float64),
    )

    # Localized net in the middle of the board: x in [9, 17] mm, y in [7, 13] mm
    pad_a = MockPad(
        position=VECTOR2I(int(9.5e6), int(8.5e6)),
        layer=F_Cu,
        bbox=EDA_RECT(int(9.0e6), int(8.0e6), int(1.0e6), int(1.0e6)),
        net_code=1,
        net_name="LOC",
        number="1",
    )
    pad_b = MockPad(
        position=VECTOR2I(int(16.0e6), int(12.0e6)),
        layer=B_Cu,
        bbox=EDA_RECT(int(15.5e6), int(11.5e6), int(1.0e6), int(1.0e6)),
        net_code=1,
        net_name="LOC",
        number="2",
    )
    track_f = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(int(9.5e6), int(8.2e6), int(3.5e6), int(0.6e6)),
        start=VECTOR2I(int(9.5e6), int(8.5e6)),
        end=VECTOR2I(int(13.0e6), int(8.5e6)),
        width=int(0.6e6),
        net_code=1,
        net_name="LOC",
    )
    via = MockVia(
        bbox=EDA_RECT(int(12.6e6), int(8.1e6), int(0.8e6), int(0.8e6)),
        layers=[F_Cu, B_Cu],
        net_code=1,
        net_name="LOC",
    )
    track_b = MockTrack(
        layer=B_Cu,
        bbox=EDA_RECT(int(12.7e6), int(8.5e6), int(3.5e6), int(3.5e6)),
        start=VECTOR2I(int(13.0e6), int(8.5e6)),
        end=VECTOR2I(int(16.0e6), int(12.0e6)),
        width=int(0.6e6),
        net_code=1,
        net_name="LOC",
    )
    zone_b = MockZone(
        layers=[B_Cu],
        bbox=EDA_RECT(int(14.5e6), int(10.5e6), int(2.5e6), int(2.5e6)),
        filled=True,
        net_code=1,
        net_name="LOC",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track_f, via, track_b],
        zones=[zone_b],
    )
    terminals = [
        CurrentTerminal(pad_a, "J1-1", "LOC", 1, 3.0),
        CurrentTerminal(pad_b, "J2-1", "LOC", 1, -3.0),
    ]

    # Non-uniform temperature field across the full board
    yy, xx = np.meshgrid(np.linspace(25.0, 95.0, rows), np.linspace(25.0, 85.0, cols), indexing="ij")
    t_field = np.stack([yy + 5.0, xx], axis=0)
    rho_local = np.maximum(config.rho_cu * (1.0 + 0.00393 * (t_field - 20.0)), 1e-20)
    sigma_grid = 1.0 / rho_local

    # Build bundle once to run direct full-grid vs tight-bbox _solve_one_net comparison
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
    ) = electrical_solver._build_relevant_net_bundle(board, config, {"C:1"})
    assert collision_count == 0

    observed_shapes = []
    real_build_edges = electrical_solver._build_net_edges_detailed

    def spy_build_edges(mask, *args, **kwargs):
        observed_shapes.append(mask.shape)
        return real_build_edges(mask, *args, **kwargs)

    monkeypatch.setattr(electrical_solver, "_build_net_edges_detailed", spy_build_edges)
    res_cropped = solve_electrical_heating(
        board,
        terminals,
        config,
        temperature_field=t_field,
    )
    assert res_cropped.valid, res_cropped.errors
    assert len(observed_shapes) == 1
    assert observed_shapes[0][0] == 2
    assert observed_shapes[0][1] < rows
    assert observed_shapes[0][2] < cols

    # Force full-grid bbox in reference by adding two isolated corner cells to copper_mask
    full_mask = net_masks["C:1"].copy()
    full_mask[0, 0, 0] = True
    full_mask[0, rows - 1, cols - 1] = True
    res_full = electrical_solver._solve_one_net(
        "C:1",
        "LOC",
        full_mask,
        via_masks["C:1"],
        terminals,
        config,
        primitive_summaries["C:1"],
        via_g_map=via_g_maps["C:1"],
        width_scale=width_scales["C:1"],
        via_records=via_records["C:1"],
        sigma_grid=sigma_grid,
        planar_mask=planar_masks["C:1"],
        via_owner=via_owner_maps["C:1"],
    )
    assert res_full.valid, res_full.errors
    assert observed_shapes[1] == (2, rows, cols)

    np.testing.assert_allclose(res_cropped.q_joule, res_full.q_joule, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_cropped.total_loss_w, res_full.total_loss_w, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_cropped.current_density_map,
        res_full.current_density_map,
        rtol=1e-12,
        atol=1e-12,
    )
    assert res_cropped.net_summaries[0].effective_resistance_ohm == pytest.approx(
        res_full.net_summaries[0].effective_resistance_ohm, rel=1e-12
    )
    assert res_cropped.net_summaries[0].top_vias[0].current_a == pytest.approx(
        res_full.net_summaries[0].top_vias[0].current_a, rel=1e-12
    )


def test_prepared_bundle_reuse_and_warm_start_pass2(monkeypatch):
    """Pass 2 reuses ElectricalGeometryBundle without rasterizing and warm-starts potentials."""
    pad_a = _pad(0.25, 1.25, "1", layer=F_Cu)
    pad_b = _pad(9.25, 1.25, "2", layer=B_Cu)
    track_f = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(250000, 1000000, 5000000, 600000),
        start=VECTOR2I(500000, 1500000),
        end=VECTOR2I(5000000, 1500000),
        width=600000,
        net_code=1,
        net_name="PWR",
    )
    via = MockVia(
        bbox=EDA_RECT(4600000, 1100000, 800000, 800000),
        layers=[F_Cu, B_Cu],
        net_code=1,
        net_name="PWR",
    )
    track_b = MockTrack(
        layer=B_Cu,
        bbox=EDA_RECT(5000000, 1000000, 4500000, 600000),
        start=VECTOR2I(5000000, 1500000),
        end=VECTOR2I(9500000, 1500000),
        width=600000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track_f, via, track_b],
    )
    terminals = [
        CurrentTerminal(pad_a, "J1-1", "PWR", 1, 2.5),
        CurrentTerminal(pad_b, "J2-1", "PWR", 1, -2.5),
    ]
    config = _config(layers=[F_Cu, B_Cu], rows=6, cols=12, res=1.0)
    t_pass1 = np.full((2, 6, 12), 25.0, dtype=np.float64)
    t_pass2 = np.full((2, 6, 12), 85.0, dtype=np.float64)

    monkeypatch.setattr(electrical_solver, "_ELECTRICAL_ITERATIVE_NODE_THRESHOLD", 10)
    res1 = solve_electrical_heating(board, terminals, config, temperature_field=t_pass1)
    assert res1.valid, res1.errors
    assert res1.prepared_bundle is not None
    assert res1.potentials_by_net is not None
    assert "C:1" in res1.potentials_by_net

    res2_cold = solve_electrical_heating(board, terminals, config, temperature_field=t_pass2)
    assert res2_cold.valid, res2_cold.errors

    seen_x0 = []
    real_solve_sys = electrical_solver._solve_electrical_system

    def spy_solve_sys(sub_lap, sub_rhs, **kwargs):
        seen_x0.append(kwargs.get("x0"))
        return real_solve_sys(sub_lap, sub_rhs, **kwargs)

    monkeypatch.setattr(
        electrical_solver,
        "_build_relevant_net_bundle",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("_build_relevant_net_bundle must be skipped when reusing prepared_bundle")
        ),
    )
    monkeypatch.setattr(electrical_solver, "_solve_electrical_system", spy_solve_sys)

    res2_warm = solve_electrical_heating(
        board,
        terminals,
        config,
        temperature_field=t_pass2,
        prepared_bundle=res1.prepared_bundle,
        initial_potentials=res1.potentials_by_net,
    )
    assert res2_warm.valid, res2_warm.errors
    assert res2_warm.prepared_bundle is res1.prepared_bundle
    assert len(seen_x0) == 1 and seen_x0[0] is not None
    np.testing.assert_allclose(res2_warm.q_joule, res2_cold.q_joule, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(res2_warm.total_loss_w, res2_cold.total_loss_w, rtol=1e-7, atol=1e-12)
    assert res2_warm.net_summaries[0].pad_voltage_drop_v == pytest.approx(
        res2_cold.net_summaries[0].pad_voltage_drop_v, rel=1e-7
    )


def test_parallel_multi_net_solve_deterministic_order_and_parity():
    """Parallel multi-net solve preserves deterministic ordered_nets order and matches sequential."""
    config = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=16,
        cols=16,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.array([35e-6], dtype=np.float64),
    )
    pads = []
    tracks = []
    terminals = []
    for idx in range(4):
        y_mm = 1.5 + idx * 3.0
        y_nm = int(y_mm * 1e6)
        net_code = idx + 1
        net_name = f"NET_{idx + 1}"
        p_a = _pad(1.25, y_mm, f"{idx}A", net_code=net_code, net_name=net_name)
        p_b = _pad(13.25, y_mm, f"{idx}B", net_code=net_code, net_name=net_name)
        pads.extend([p_a, p_b])
        tracks.append(
            MockTrack(
                layer=F_Cu,
                bbox=EDA_RECT(1000000, y_nm - 300000, 13000000, 600000),
                start=VECTOR2I(1250000, y_nm),
                end=VECTOR2I(13250000, y_nm),
                width=600000,
                net_code=net_code,
                net_name=net_name,
            )
        )
        current = 1.5 * (idx + 1)
        terminals.append(CurrentTerminal(p_a, f"J{idx}-1", net_name, net_code, current))
        terminals.append(CurrentTerminal(p_b, f"J{idx}-2", net_name, net_code, -current))

    board = MockBoard(footprints=[MockFootprint(pads=pads)], tracks=tracks)

    res_seq = solve_electrical_heating(board, terminals, config, max_workers=1)
    events = []
    res_par = solve_electrical_heating(
        board,
        terminals,
        config,
        progress_callback=lambda done, total, msg: events.append((done, total, msg)) or True,
        max_workers=4,
    )

    assert res_seq.valid and res_par.valid
    assert [s.net_key for s in res_seq.net_summaries] == ["C:1", "C:2", "C:3", "C:4"]
    assert [s.net_key for s in res_par.net_summaries] == ["C:1", "C:2", "C:3", "C:4"]
    np.testing.assert_allclose(res_par.q_joule, res_seq.q_joule, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_par.total_loss_w, res_seq.total_loss_w, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_par.current_density_map, res_seq.current_density_map, rtol=1e-12, atol=1e-12
    )
    for s_par, s_seq in zip(res_par.net_summaries, res_seq.net_summaries):
        assert s_par.total_loss_w == pytest.approx(s_seq.total_loss_w, rel=1e-12)
    for key in ("C:1", "C:2", "C:3", "C:4"):
        np.testing.assert_allclose(
            res_par.potentials_by_net[key],
            res_seq.potentials_by_net[key],
            rtol=1e-12,
            atol=1e-12,
        )
    assert any(done == 100 for done, _, _ in events)


def test_solve_electrical_system_accepts_positive_info_when_residual_converged(monkeypatch):
    """Iterative solutions with info > 0 and rel_res <= 1e-6 are accepted without dense direct solve."""
    sub_lap, sub_rhs, coords = _build_multilayer_via_laplacian(layers=2, rows=20, cols=20)
    expected = _solve_dense_csr(sub_lap, sub_rhs)

    dense_calls = []
    monkeypatch.setattr(
        electrical_solver,
        "_run_cg",
        lambda a, b, precond, **kwargs: (expected * (1.0 + 1e-8), 500),
    )
    monkeypatch.setattr(
        electrical_solver,
        "_solve_dense_csr",
        lambda *args, **kwargs: dense_calls.append(True),
    )

    sol = _solve_electrical_system(
        sub_lap,
        sub_rhs,
        iterative_threshold=10,
        node_coords=coords,
    )
    np.testing.assert_allclose(sol, expected, rtol=1e-7, atol=1e-12)
    assert dense_calls == []


def test_mg_preconditioner_coarsest_cholesky_oom_uses_iterative_fallback(monkeypatch):
    """Coarsest-level Cholesky MemoryError falls back to iterative coarse solve and still converges."""
    sub_lap, sub_rhs, coords = _build_multilayer_via_laplacian(layers=2, rows=32, cols=32)
    expected = _solve_dense_csr(sub_lap, sub_rhs)

    dense_calls = []

    def fail_cholesky(*args, **kwargs):
        raise MemoryError("not enough memory to perform factorization")

    monkeypatch.setattr(electrical_solver.np.linalg, "cholesky", fail_cholesky)
    monkeypatch.setattr(
        electrical_solver,
        "_solve_dense_csr",
        lambda *args, **kwargs: dense_calls.append(True),
    )

    sol = _solve_electrical_system(
        sub_lap,
        sub_rhs,
        iterative_threshold=100,
        node_coords=coords,
    )
    rel_err = float(np.linalg.norm(sol - expected) / np.linalg.norm(expected))
    assert rel_err < 1e-5
    assert dense_calls == []


def test_solve_electrical_system_never_calls_dense_above_direct_limit(monkeypatch):
    """Nets above _ELECTRICAL_DIRECT_MAX_NODES never invoke _solve_dense_csr."""
    sub_lap, sub_rhs, coords = _build_multilayer_via_laplacian(layers=2, rows=22, cols=22)
    expected = _solve_dense_csr(sub_lap, sub_rhs)
    n_nodes = sub_lap.shape[0]
    assert n_nodes > 500

    def forbid_dense(*args, **kwargs):
        raise AssertionError("_solve_dense_csr must never be called above _ELECTRICAL_DIRECT_MAX_NODES")

    monkeypatch.setattr(electrical_solver, "_ELECTRICAL_DIRECT_MAX_NODES", 500)
    monkeypatch.setattr(electrical_solver, "_solve_dense_csr", forbid_dense)

    # 1) Converged iterative solve succeeds even if iterative_threshold > _ELECTRICAL_DIRECT_MAX_NODES
    sol_ok = _solve_electrical_system(
        sub_lap,
        sub_rhs,
        iterative_threshold=10_000,
        node_coords=coords,
    )
    assert float(np.linalg.norm(sol_ok - expected) / np.linalg.norm(expected)) < 1e-5

    # 2) Best finite iterate within relaxed tolerance (<= 1e-4) is accepted with a warning
    monkeypatch.setattr(
        electrical_solver,
        "_run_cg",
        lambda a, b, precond, **kwargs: (expected * (1.0 + 2e-5), 500),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol_relaxed = _solve_electrical_system(
            sub_lap,
            sub_rhs,
            iterative_threshold=100,
            node_coords=coords,
        )
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    np.testing.assert_allclose(sol_relaxed, expected * (1.0 + 2e-5))

    # 3) Total non-convergence raises RuntimeError without invoking _solve_dense_csr
    monkeypatch.setattr(
        electrical_solver,
        "_run_cg",
        lambda a, b, precond, **kwargs: (np.zeros_like(b), 500),
    )
    with pytest.raises(RuntimeError, match="dense direct solve"):
        _solve_electrical_system(
            sub_lap,
            sub_rhs,
            iterative_threshold=100,
            node_coords=coords,
        )


def test_solve_electrical_system_small_net_dense_oom_falls_back_to_iterative(monkeypatch):
    """When _solve_dense_csr raises MemoryError below _ELECTRICAL_DIRECT_MAX_NODES, iterative fallback solves it."""
    sub_lap, sub_rhs, coords = _build_multilayer_via_laplacian(layers=2, rows=16, cols=16)
    expected = _solve_dense_csr(sub_lap, sub_rhs)

    def oom_dense(*args, **kwargs):
        raise MemoryError("not enough memory to perform factorization")

    monkeypatch.setattr(electrical_solver, "_solve_dense_csr", oom_dense)
    sol = _solve_electrical_system(
        sub_lap,
        sub_rhs,
        iterative_threshold=10_000,
        node_coords=coords,
    )
    assert float(np.linalg.norm(sol - expected) / np.linalg.norm(expected)) < 1e-5


def test_mg_preconditioner_coarsens_beyond_6_levels_with_int64_keys(monkeypatch):
    """_build_mg_preconditioner coarsens >6 levels (up to 12) and uses int64 aggregation keys."""
    sub_lap, sub_rhs, coords = _build_multilayer_via_laplacian(layers=1, rows=140, cols=140)
    # Shift coordinates past 32-bit multiplication range to verify int64 keys
    node_l = coords[0].astype(np.int32)
    node_r = (coords[1] + 50_000).astype(np.int32)
    node_c = (coords[2] + 50_000).astype(np.int32)

    key_dtypes = []
    level_sizes = []
    real_unique = np.unique

    def spy_unique(arr, *args, **kwargs):
        key_dtypes.append(arr.dtype)
        level_sizes.append(int(arr.size))
        return real_unique(arr, *args, **kwargs)

    monkeypatch.setattr(electrical_solver, "_ELECTRICAL_MG_COARSEST_MAX_NODES", 8)
    monkeypatch.setattr(electrical_solver.np, "unique", spy_unique)

    m_mg = electrical_solver._build_mg_preconditioner(sub_lap, node_l, node_r, node_c)
    out = m_mg.matvec(sub_rhs)

    assert len(level_sizes) > 6
    assert len(level_sizes) <= 12
    assert all(dt == np.int64 for dt in key_dtypes)
    assert out.shape == sub_rhs.shape
    assert np.all(np.isfinite(out))


def test_solve_electrical_heating_ram_aware_worker_cap(monkeypatch):
    """solve_electrical_heating caps ThreadPoolExecutor workers based on net cell counts."""
    import concurrent.futures

    config = ElectricalConfig(
        copper_ids=[F_Cu],
        rows=10,
        cols=10,
        x_min=0.0,
        y_min=0.0,
        res=1.0,
        t_cu=np.array([35e-6], dtype=np.float64),
    )

    def _make_inputs(n_nets: int, cells_per_net: list):
        terminals = []
        net_masks = {}
        for idx in range(n_nets):
            net_code = idx + 1
            net_name = f"NET_{net_code}"
            net_key = f"C:{net_code}"
            p_a = _pad(1.0, 1.0, f"{idx}A", net_code=net_code, net_name=net_name)
            p_b = _pad(5.0, 1.0, f"{idx}B", net_code=net_code, net_name=net_name)
            terminals.extend([
                CurrentTerminal(p_a, f"J{idx}-1", net_name, net_code, 1.0),
                CurrentTerminal(p_b, f"J{idx}-2", net_name, net_code, -1.0),
            ])
            mask = np.zeros(cells_per_net[idx], dtype=bool)
            mask[:] = True
            net_masks[net_key] = mask
        bundle = electrical_solver.ElectricalGeometryBundle(
            net_masks=net_masks,
            via_masks={},
            via_g_maps={},
            width_scales={},
            planar_masks={},
            via_owner_maps={},
            via_records={},
            primitive_summaries={},
            collision_count=0,
            relevant_nets=set(net_masks.keys()),
        )
        return terminals, bundle

    executor_workers = []
    real_tpe = concurrent.futures.ThreadPoolExecutor

    class SpyExecutor:
        def __init__(self, max_workers=None, **kwargs):
            executor_workers.append(max_workers)
            self._inner = real_tpe(max_workers=max_workers, **kwargs)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return self._inner.__exit__(exc_type, exc_val, exc_tb)

        def submit(self, fn, *args, **kwargs):
            return self._inner.submit(fn, *args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", SpyExecutor)
    monkeypatch.setattr(
        electrical_solver,
        "_solve_one_net",
        lambda net_key, net_name, *args, **kwargs: electrical_solver.ElectricalResult(
            np.zeros(100, dtype=np.float64), [], [], []
        ),
    )

    board = MockBoard()

    # 1) Small nets keep full parallelism (4 workers)
    executor_workers.clear()
    terms_small, bundle_small = _make_inputs(4, [10_000, 10_000, 10_000, 10_000])
    solve_electrical_heating(
        board, terms_small, config, prepared_bundle=bundle_small, max_workers=4
    )
    assert executor_workers == [4]

    # 2) Medium-large nets (>= 150k single or >= 600k total) cap workers at 2
    executor_workers.clear()
    terms_med, bundle_med = _make_inputs(4, [160_000, 160_000, 160_000, 160_000])
    solve_electrical_heating(
        board, terms_med, config, prepared_bundle=bundle_med, max_workers=4
    )
    assert executor_workers == [2]

    # 3) Giant single net (>= 500k) forces sequential execution (no ThreadPoolExecutor)
    executor_workers.clear()
    terms_giant_single, bundle_giant_single = _make_inputs(2, [500_000, 1_000])
    solve_electrical_heating(
        board, terms_giant_single, config, prepared_bundle=bundle_giant_single, max_workers=4
    )
    assert executor_workers == []

    # 4) Giant total cells (>= 2M) forces sequential execution (no ThreadPoolExecutor)
    executor_workers.clear()
    terms_giant_total, bundle_giant_total = _make_inputs(5, [400_000, 400_000, 400_000, 400_000, 400_000])
    solve_electrical_heating(
        board, terms_giant_total, config, prepared_bundle=bundle_giant_total, max_workers=4
    )
    assert executor_workers == []


def test_solve_electrical_system_continuation_and_jacobi_warm_start(monkeypatch):
    """MG-PCG -> continuation MG-PCG -> Jacobi-CG passes preserve best finite iterate as x0."""
    sub_lap, sub_rhs, coords = _build_multilayer_via_laplacian(layers=2, rows=16, cols=16)
    expected = _solve_dense_csr(sub_lap, sub_rhs)

    # First MG-PCG returns expected * 0.9 (rel=0.1); continuation returns expected * 0.99 (rel=0.01);
    # Jacobi-CG receives expected * 0.99 as x0 and returns expected.
    x0_history = []
    call_idx = [0]

    def scripted_cg(a, b, precond, **kwargs):
        x0_history.append(kwargs.get("x0"))
        call_idx[0] += 1
        if call_idx[0] == 1:
            return expected * 0.9, 500
        if call_idx[0] == 2:
            return expected * 0.99, 500
        return expected, 0

    dense_calls = []
    monkeypatch.setattr(electrical_solver, "_run_cg", scripted_cg)
    monkeypatch.setattr(
        electrical_solver,
        "_solve_dense_csr",
        lambda *args, **kwargs: dense_calls.append(True),
    )

    sol = _solve_electrical_system(
        sub_lap,
        sub_rhs,
        iterative_threshold=10,
        node_coords=coords,
    )
    assert len(x0_history) == 3
    assert x0_history[0] is None
    np.testing.assert_allclose(x0_history[1], expected * 0.9)
    np.testing.assert_allclose(x0_history[2], expected * 0.99)
    np.testing.assert_allclose(sol, expected)
    assert dense_calls == []


def test_keep_bundle_false_and_cropped_outputs_release_per_net_arrays():
    """keep_bundle=False drops prepared_bundle/potentials_by_net and frees per-net masks; full_board_outputs=False skips full-board per-net copies."""
    pad_a = _pad(0.25, 1.25, "1", layer=F_Cu)
    pad_b = _pad(9.25, 1.25, "2", layer=B_Cu)
    track_f = MockTrack(
        layer=F_Cu,
        bbox=EDA_RECT(250000, 1000000, 5000000, 600000),
        start=VECTOR2I(500000, 1500000),
        end=VECTOR2I(5000000, 1500000),
        width=600000,
        net_code=1,
        net_name="PWR",
    )
    via = MockVia(
        bbox=EDA_RECT(4600000, 1100000, 800000, 800000),
        layers=[F_Cu, B_Cu],
        net_code=1,
        net_name="PWR",
    )
    track_b = MockTrack(
        layer=B_Cu,
        bbox=EDA_RECT(5000000, 1000000, 4500000, 600000),
        start=VECTOR2I(5000000, 1500000),
        end=VECTOR2I(9500000, 1500000),
        width=600000,
        net_code=1,
        net_name="PWR",
    )
    board = MockBoard(
        footprints=[MockFootprint(pads=[pad_a, pad_b])],
        tracks=[track_f, via, track_b],
    )
    terms = [
        CurrentTerminal(pad_a, "J1-1", "PWR", 1, 2.5),
        CurrentTerminal(pad_b, "J2-1", "PWR", 1, -2.5),
    ]
    config = _config(layers=[F_Cu, B_Cu], rows=6, cols=12, res=1.0)

    res_keep = solve_electrical_heating(board, terms, config, keep_bundle=True)
    res_drop = solve_electrical_heating(board, terms, config, keep_bundle=False)

    assert res_keep.prepared_bundle is not None
    assert res_keep.potentials_by_net is not None
    assert res_drop.prepared_bundle is None
    assert res_drop.potentials_by_net is None
    np.testing.assert_allclose(res_drop.q_joule, res_keep.q_joule)
    np.testing.assert_allclose(res_drop.current_density_map, res_keep.current_density_map)
    assert res_drop.total_loss_w == pytest.approx(res_keep.total_loss_w)

    # Also test _solve_one_net with full_board_outputs=False
    bundle = res_keep.prepared_bundle
    net_key = next(iter(bundle.net_masks))
    one_full = electrical_solver._solve_one_net(
        net_key, "VCC", bundle.net_masks[net_key], bundle.via_masks.get(net_key),
        terms, config, bundle.primitive_summaries.get(net_key, []),
        via_g_map=bundle.via_g_maps.get(net_key),
        width_scale=bundle.width_scales.get(net_key),
        via_records=bundle.via_records.get(net_key, []),
        planar_mask=bundle.planar_masks.get(net_key),
        via_owner=bundle.via_owner_maps.get(net_key),
        full_board_outputs=True,
    )
    one_crop = electrical_solver._solve_one_net(
        net_key, "VCC", bundle.net_masks[net_key], bundle.via_masks.get(net_key),
        terms, config, bundle.primitive_summaries.get(net_key, []),
        via_g_map=bundle.via_g_maps.get(net_key),
        width_scale=bundle.width_scales.get(net_key),
        via_records=bundle.via_records.get(net_key, []),
        planar_mask=bundle.planar_masks.get(net_key),
        via_owner=bundle.via_owner_maps.get(net_key),
        full_board_outputs=False,
    )
    assert one_full.net_summaries[0].current_density_a_mm2 is not None
    assert one_crop.net_summaries[0].current_density_a_mm2 is None
    assert one_crop.q_joule.size == 0
    assert one_crop.total_loss_w == pytest.approx(one_full.total_loss_w)
    g_idx, q_vals = one_crop._q_sparse
    reconstructed = np.zeros_like(one_full.q_joule)
    reconstructed[g_idx] = q_vals
    np.testing.assert_allclose(reconstructed, one_full.q_joule)


def test_zero_scipy_csr_kernels_and_numpy_fallback_parity(monkeypatch):
    """CSRMatrix helpers, v6 native CSR kernels, and pure-NumPy fallbacks agree exactly."""
    # Duplicate COO entries + empty row 2 + unsorted input
    rows = np.array([0, 0, 1, 1, 3, 0], dtype=np.int64)
    cols = np.array([1, 0, 1, 0, 3, 1], dtype=np.int64)
    vals = np.array([-1.5, 4.0, 3.0, -1.5, 5.0, -0.5], dtype=np.float64)
    csr64 = _coo_to_csr(rows, cols, vals, shape=(4, 4), dtype=np.float64)
    expected_dense = np.array(
        [
            [4.0, -2.0, 0.0, 0.0],
            [-1.5, 3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(csr64.to_dense(), expected_dense)
    np.testing.assert_allclose(csr64.diagonal(), np.diag(expected_dense))

    x64 = np.array([1.0, -2.0, 3.5, 0.25], dtype=np.float64)
    y_ref = expected_dense @ x64

    csr32 = CSRMatrix(
        shape=csr64.shape,
        indptr=csr64.indptr,
        indices=csr64.indices,
        data=csr64.data.astype(np.float32),
    )
    x32 = x64.astype(np.float32)

    # Native path (when available) and pure-NumPy fallback path must agree
    for use_native in (True, False):
        if use_native and not electrical_solver.HAS_NATIVE_CSR:
            continue
        monkeypatch.setattr(electrical_solver, "HAS_NATIVE_CSR", use_native)
        monkeypatch.setattr(electrical_solver, "HAS_NATIVE_PCG", use_native)

        y64 = electrical_solver._csr_spmv(csr64, x64)
        np.testing.assert_allclose(y64, y_ref, rtol=1e-12, atol=1e-12)

        y32 = electrical_solver._csr_spmv(csr32, x32)
        np.testing.assert_allclose(y32, y_ref.astype(np.float32), rtol=1e-6, atol=1e-6)

        # Connected components with 3 islands: {0, 1}, {2}, {3}
        comp_count, labels = electrical_solver._csr_connected_components(
            4,
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
        )
        assert comp_count == 3
        assert labels[0] == labels[1]
        assert len({int(labels[0]), int(labels[2]), int(labels[3])}) == 3

        # Galerkin coarsening R @ A @ P parity against dense P.T @ A @ P
        agg32 = np.array([0, 0, 1, 1], dtype=np.int32)
        coarse_csr = electrical_solver._csr_galerkin_coarsen_f32(csr32, agg32, 2)
        p_dense = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32)
        expected_coarse = p_dense.T @ csr32.to_dense() @ p_dense
        np.testing.assert_allclose(coarse_csr.to_dense(), expected_coarse, rtol=1e-6, atol=1e-6)


def test_native_v6_vs_numpy_mg_pcg_parity_on_large_net(monkeypatch):
    """Native v6 CSR MG-PCG and pure-NumPy fallback produce matching solutions > 1,500 nodes."""
    sub_lap, sub_rhs, coords = _build_multilayer_via_laplacian(layers=2, rows=32, cols=32)
    assert sub_lap.shape[0] > 1500

    monkeypatch.setattr(electrical_solver, "HAS_NATIVE_CSR", False)
    monkeypatch.setattr(electrical_solver, "HAS_NATIVE_PCG", False)
    sol_np = _solve_electrical_system(sub_lap, sub_rhs, node_coords=coords)
    rel_np = electrical_solver._relative_residual(sub_lap, sol_np, sub_rhs)
    assert rel_np <= 1e-6

    monkeypatch.undo()
    sol_native = _solve_electrical_system(sub_lap, sub_rhs, node_coords=coords)
    rel_native = electrical_solver._relative_residual(sub_lap, sol_native, sub_rhs)
    assert rel_native <= 1e-6
    np.testing.assert_allclose(sol_native, sol_np, rtol=1e-5, atol=1e-8)
