"""Regression cases for transient sources, physical boundaries and editing workflows."""
from types import SimpleNamespace

import numpy as np
import pytest

from ThermalSim import gui_dialogs as gui, headless_api as api, thermal_solver as ts
from ThermalSim import simulation_core as core
from ThermalSim.thermal_plugin import ThermalPlugin
from ThermalSim.transient import with_joule
from .test_headless_api import _make_board


def pads():
    return [dict(name=f"J{i}.1", pad_key=f"J{i}:1", net_name="VIN", net_code=1,
                 power=str(w), layer="F.Cu") for i, w in enumerate((1, 3), 1)]


def dialog():
    return gui.SettingsDialog(None, 2, .5, ["F.Cu", "B.Cu"],
                              initial_power_pads=pads(), selection_provider=pads)


def test_power_selection_decimal_and_later_edit():
    dlg = dialog()
    dlg.power_input.SetValue("2,5")
    dlg._on_power_apply_value(None)
    assert [p["power"] for p in dlg.power_pads] == ["1", "3"]
    dlg.power_pad_list.Select(1)
    dlg._on_power_apply_value(None)
    assert dlg._selected_power_pad_indices() == [1]
    assert [p["power"] for p in dlg.power_pads] == ["1", "2.5"]
    dlg.power_input.SetValue("0,25")
    assert dlg.get_values()["power_str"] == "1, 0.25"
    dlg.power_input.SetValue("1,1;3,2")
    dlg._on_power_apply_list(None)
    assert dlg.get_values()["power_str"] == "1.1, 3.2"


def test_reversible_group_and_history():
    dlg = dialog()
    for i in range(2):
        dlg.power_pad_list.Select(i)
    dlg._on_power_group_selected(None)
    assert dlg.power_pads[0]["power"] == "4"
    dlg.power_pad_list.Select(0)
    dlg._on_power_ungroup_selected(None)
    assert [p["power"] for p in dlg.power_pads] == ["1", "3"]
    dlg._restore_table("power", 0)
    assert len(dlg.power_pads) == 1
    dlg._restore_table("power", 1)
    assert len(dlg.power_pads) == 2


def test_pwl_mode_and_grouping(tmp_path):
    profile = tmp_path / "pulse.pwl"
    profile.write_text("0 0\n0.1 3\n0.2 0\n")
    dlg = dialog()
    dlg.power_pad_list.Select(0)
    dlg.power_input.SetValue(str(profile))
    dlg._on_power_apply_value(None)
    assert not dlg.get_values()["steady_state"]
    assert not dlg.chk_steady_state.IsEnabled()
    assert "3 W peak" in dlg.lbl_heat_summary.GetLabel()
    dlg.power_pad_list.Select(1)
    dlg._on_power_group_selected(None)
    assert len(dlg.power_pads) == 2
    dlg._restore_table("power", 0)
    assert dlg.get_values()["steady_state"]


def test_selection_survives_filter_and_flow_swap():
    picker = gui.PadPickerDialog(None, pads())
    picker.pad_list.Select(0)
    picker.set_search_text("J2")
    picker.pad_list.Select(0)
    assert len(picker.get_selected_pads()) == 2
    dlg = dialog()
    dlg._flow_pair(None)
    assert dlg.flow_total_input.IsEnabled()
    dlg.flow_total_input.SetValue(1.25)
    dlg._swap_flow(None)
    flow = dlg.get_values()["current_flows"][0]
    assert flow["from_pads"][0]["name"] == "J2.1"
    assert flow["total_current_a"] == 1.25
    dlg._restore_table("flow", 0)
    assert dlg.current_flows[0]["from_pads"][0]["name"] == "J1.1"


def test_material_and_junction_editors():
    dlg = dialog()
    dlg.material_inputs["k_fr4_xy"].SetValue("0,65")
    assert dlg.get_values()["materials"] == {"k_fr4_xy": .65}
    dlg.material_inputs["cp_cu"].SetValue("nan")
    assert dlg.get_values_with_errors()[0] is None
    edit = gui.HeatSourceEditDialog(dlg, pads()[0])
    edit.cj_input.SetValue("0,025")
    assert edit.get_result() is None
    edit.rth_jc_input.SetValue("1,2")
    assert edit.get_result()["junction_capacity_j_k"] == .025


def test_project_settings_do_not_cross_boards(tmp_path, monkeypatch):
    plugin = ThermalPlugin()
    monkeypatch.setattr(plugin, "_settings_path", lambda: str(tmp_path / "global.json"))
    a, b = [plugin._project_settings_path(tmp_path / name / "pcb.kicad_pcb") for name in "ab"]
    assert a != b
    plugin._save_settings({"power_pads": pads()}, path=a)
    assert plugin._load_settings(path=a)["power_pads"] == pads()
    assert not plugin._load_settings(path=b)
    assert plugin._project_settings_path("") is None


def test_fixed_sink_offset_removed_by_unit_solve(sample_2layer_board_file):
    board = _make_board(sample_2layer_board_file, with_eco1=True)
    def solve(sink):
        job = dict(power_pads={"U1.EP": 1.}, res=2., amb=25., steady_state=True,
                   use_heatsink=True, pad_sink_mode="fixed", pad_sink_temp_c=sink)
        return api.run_headless_simulation(board, job, generate_plots=False,
                                           generate_html=False)["pad_rth"][0]
    cold, warm = solve(25.), solve(45.)
    assert warm["rth_eff_k_w"] > cold["rth_eff_k_w"]
    assert warm["rth_self_k_w"] == pytest.approx(cold["rth_self_k_w"], rel=1e-4)


def test_pulse_at_503_ms_checks_peak_and_optional_capacity(sample_2layer_board_file, tmp_path):
    board = _make_board(sample_2layer_board_file)
    profile = tmp_path / "pulse.pwl"
    profile.write_text("0 0\n0.501 0\n0.503 10\n0.505 0\n1 0\n")
    def solve(capacity):
        job = dict(power_pads=[dict(ref="U1", pad="EP", pwl=str(profile),
                                    rth_jc_k_w=10., junction_capacity_j_k=capacity)],
                   limits={"max_tj_c": 100.}, time=1., res=2., materials={"k_fr4_xy": .65})
        return api.run_headless_simulation(board, job, generate_plots=False, generate_html=False)
    fast = solve(0.)
    row = fast["pad_rth"][0]
    assert row["peak_t_j_time_s"] == pytest.approx(.503)
    assert row["peak_t_j_c"] > 100 > row["t_j_c"]
    assert not fast["limits_check"]["passed"]
    slow = solve(.01)
    assert slow["limits_check"]["passed"]
    assert slow["pad_rth"][0]["junction_capacity_j_k"] == .01


def test_joule_breakpoints_and_energy_balance():
    times = np.linspace(0, 1, 101)
    powers = np.tile([0., 1.], 51)[:101]
    idx = np.array([0])
    probe = SimpleNamespace(indices=idx, weights=np.ones(1))
    _, q = core.build_power_vector([("pwl", (times, powers))], [probe], 2)
    q = with_joule(q, np.array([.25, 0.]))
    cfg = ts.SolverConfig(1., 25., .003, 333, early_stop=False)
    assert len(ts._build_pwl_phase_plan(cfg, 2, q)[1]) == 100
    op, b, ha, _ = ts.build_structured_operator(
        2, 1, 1, np.zeros((2, 1, 1), dtype=bool), [35e-6]*2, [.0005]*2,
        390., .3, .001, .001, np.zeros((1, 1)), [.001], np.zeros((1, 1)),
        dict(h_conv=0., h_conv_bottom=0., use_heatsink=False), 25.)
    result = ts.run_simulation_matrix_free(cfg, op, np.ones(2), np.zeros(2), b, ha, Q_func=q)
    assert result.k_norm_info["energy_in_j"] == pytest.approx(.75)
    assert (result.T - 25.).sum() == pytest.approx(.75, abs=1e-5)


def test_via_volume_and_fractional_contact():
    cfg = {"_board": np.array([[1., 0.]]),
           "_barrels": np.array([[0, 0, 1, 2e-8, 1e-7]])}
    capacity = np.ones(4)
    core.correct_capacity(capacity, cfg, [.001], [35e-6]*2, 8960, 385, 1850, 1100,
                          1e-6, np.zeros((1, 2)))
    delta = (2e-8 * 8960 * 385 - 1e-7 * 1850 * 1100) * .001 - 8e-8 * 8960 * 385 * 35e-6
    assert capacity.sum() == pytest.approx(2. + delta)
    assert np.all(capacity[1::2] == 0)
    g = ts.build_heatsink_coupling_vector(2, 1, 2, .001, .001, np.array([[.25, 0]]), cfg)
    assert g.sum() == pytest.approx(.25 * 600e-6)

def test_preview_without_sources_and_stale_status(tmp_path, sample_2layer_board_file):
    board = _make_board(sample_2layer_board_file)
    plugin = ThermalPlugin()
    settings = dict(output_dir=str(tmp_path), power_pads=[], current_enabled=False)
    args = (board, [0, 31], api._get_board_bbox(board))
    assert not plugin._preflight(*args, settings).ready
    assert plugin._preflight(*args, dict(settings, _preview_only=True)).ready
    dlg = dialog()
    dlg.set_artifacts(None, str(tmp_path), max_temp_c=81.2, key_metrics={"final_temp_c": 62.})
    assert "peak 81.2" in dlg.lbl_result.GetLabel()
    assert "final 62.0" in dlg.lbl_result.GetLabel()
    dlg.amb_input.SetValue(41)
    dlg._refresh_preflight()
    assert dlg.last_run_status == "stale"


def test_report_distinguishes_peak_from_last_step():
    from ThermalSim.thermal_report import _build_summary_metrics

    summary = _build_summary_metrics(
        {"amb": 25}, {"layers": [{"max_c": 34.}]},
        {"peak_board_c": 76., "peak_board_time_s": .4}, {},
        pad_rth_metrics=[{"name": "hot pulse", "t_j_c": 35., "peak_t_j_c": 110.,
                          "peak_t_j_time_s": .3}, {"name": "warm", "t_j_c": 42.}])
    for text in ("76.00 C", "Final maximum 34.00 C", "hot pulse", "110.00 C", "0.3 s"):
        assert text in summary


@pytest.mark.parametrize("materials", [{"k_fr4_xy": -1}, {"cp_cu": 0}, {"unknown": 1}, "copper"])
def test_material_validation(sample_2layer_board_file, materials):
    result = api.validate_job(_make_board(sample_2layer_board_file),
                              {"power_pads": {"U1.EP": 1}, "materials": materials})
    assert any(err["code"] == "INVALID_MATERIAL" for err in result["errors"])
