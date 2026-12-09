"""Unit tests for Stage 1 multi-pad heat-source groups and optional R_th,jc / T_j."""

import json
import os

import jsonschema
import numpy as np
import pytest

from ThermalSim import headless_api, simulation_core, thermalsim_cli
from ThermalSim.thermal_report import write_html_report
from ThermalSim.visualization import build_interactive_heatmap_payload
from tests.fixtures.temperature_arrays import create_uniform_temperature
from tests.mocks.pcbnew_mock import (
    B_Cu,
    EDA_RECT,
    Eco1_User,
    F_Cu,
    In1_Cu,
    In2_Cu,
    MockBoard,
    MockDrawing,
    MockFootprint,
    MockPad,
    MockZone,
    PAD_ATTRIB_PTH,
    PAD_ATTRIB_SMD,
    VECTOR2I,
)


def _make_group_board():
    """Create a 4-layer board with unequal SMD pads and a multi-layer THT pad on U1."""
    pad_small = MockPad(
        position=VECTOR2I(10_000_000, 10_000_000),
        layer=F_Cu,
        bbox=EDA_RECT(9_500_000, 9_500_000, 1_000_000, 1_000_000),
        net_code=1,
        net_name="VIN",
        number="1",
        attribute=PAD_ATTRIB_SMD,
    )
    pad_large = MockPad(
        position=VECTOR2I(15_000_000, 10_000_000),
        layer=F_Cu,
        bbox=EDA_RECT(13_500_000, 8_500_000, 3_000_000, 3_000_000),
        net_code=2,
        net_name="GND",
        number="EP",
        attribute=PAD_ATTRIB_SMD,
    )
    pad_tht = MockPad(
        position=VECTOR2I(20_000_000, 10_000_000),
        layer=F_Cu,
        bbox=EDA_RECT(19_500_000, 9_500_000, 1_000_000, 1_000_000),
        net_code=2,
        net_name="GND",
        number="2",
        attribute=PAD_ATTRIB_PTH,
    )
    zone = MockZone(
        layers=[F_Cu, B_Cu],
        bbox=EDA_RECT(0, 0, 40_000_000, 25_000_000),
        filled=True,
        net_code=2,
        net_name="GND",
    )
    eco1 = MockDrawing(
        layer=Eco1_User,
        bbox=EDA_RECT(8_000_000, 8_000_000, 14_000_000, 6_000_000),
    )
    board = MockBoard(
        layer_names={F_Cu: "F.Cu", In1_Cu: "In1.Cu", In2_Cu: "In2.Cu", B_Cu: "B.Cu"},
        footprints=[MockFootprint("U1", [pad_small, pad_large, pad_tht])],
        zones=[zone],
        drawings=[eco1],
    )
    return board, pad_small, pad_large, pad_tht


class TestCoreSourceContributionsAndJunction:
    def test_area_vs_equal_distribution_and_2d_tht_area_weighting(self):
        board, pad_small, pad_large, pad_tht = _make_group_board()
        copper_ids = [F_Cu, In1_Cu, In2_Cu, B_Cu]

        # Small SMD (1x1mm = 4 cells) vs Large SMD (3x3mm = 36 cells)
        area_c = simulation_core.build_sparse_source_contributions(
            board, copper_ids, [([pad_small, pad_large], "area")],
            rows=25, cols=40, x_min=0.0, y_min=0.0, res=0.5,
        )[0]
        equal_c = simulation_core.build_sparse_source_contributions(
            board, copper_ids, [([pad_small, pad_large], "equal")],
            rows=25, cols=40, x_min=0.0, y_min=0.0, res=0.5,
        )[0]

        assert np.sum(area_c.weights) == pytest.approx(1.0)
        assert np.sum(equal_c.weights) == pytest.approx(1.0)
        assert np.unique(area_c.indices).size == area_c.indices.size

        small_idx = set(simulation_core.build_sparse_pad_contributions(
            board, copper_ids, [pad_small], rows=25, cols=40, x_min=0.0, y_min=0.0, res=0.5
        )[0].indices.tolist())

        area_small_share = sum(
            w for idx, w in zip(area_c.indices, area_c.weights) if int(idx) in small_idx
        )
        equal_small_share = sum(
            w for idx, w in zip(equal_c.indices, equal_c.weights) if int(idx) in small_idx
        )
        assert equal_small_share == pytest.approx(0.5)
        assert area_small_share < 0.25  # 4 / (4 + 36) = 0.1

        # Small SMD + 4-layer THT in area mode: 2D area weighting is invariant to layer count
        # (not inflated 4x by the 4 copper layers of the THT pad)
        smd_tht_4l = simulation_core.build_sparse_source_contributions(
            board, [F_Cu, In1_Cu, In2_Cu, B_Cu], [([pad_small, pad_tht], "area")],
            rows=25, cols=40, x_min=0.0, y_min=0.0, res=0.5,
        )[0]
        smd_tht_2l = simulation_core.build_sparse_source_contributions(
            board, [F_Cu, B_Cu], [([pad_small, pad_tht], "area")],
            rows=25, cols=40, x_min=0.0, y_min=0.0, res=0.5,
        )[0]
        smd_share_4l = sum(
            w for idx, w in zip(smd_tht_4l.indices, smd_tht_4l.weights) if int(idx) in small_idx
        )
        smd_share_2l = sum(
            w for idx, w in zip(smd_tht_2l.indices, smd_tht_2l.weights) if int(idx) in small_idx
        )
        assert smd_share_4l == pytest.approx(smd_share_2l)

    def test_compute_pad_rth_metrics_with_group_and_rth_jc(self):
        T = np.full((2, 4, 4), 55.0, dtype=np.float64)
        contrib = simulation_core.SparsePadContribution(
            indices=np.array([0, 1], dtype=np.int64),
            weights=np.array([0.5, 0.5], dtype=np.float64),
        )
        metrics = simulation_core.compute_pad_rth_metrics(
            T,
            [contrib],
            [("U1", 4.0)],
            amb=25.0,
            steady_state=True,
            source_metadata=[{
                "pads": ["U1.1", "U1.EP"],
                "pad_count": 2,
                "distribution": "area",
                "rth_jc_k_w": 2.5,
                "final_power_w": 4.0,
            }],
        )
        assert len(metrics) == 1
        row = metrics[0]
        assert row["pad_count"] == 2
        assert row["distribution"] == "area"
        assert row["rth_jc_k_w"] == pytest.approx(2.5)
        assert row["t_j_c"] == pytest.approx(55.0 + 4.0 * 2.5)
        assert row["delta_t_j_c"] == pytest.approx(40.0)
        assert row["rth_ja_k_w"] == pytest.approx(row["rth_eff_k_w"] + 2.5)

    def test_attach_junction_transient_series_const_and_pwl(self):
        history = {
            "times_s": [0.0, 1.0, 2.0],
            "pads": [
                {"name": "U1", "max_c": [25.0, 40.0, 50.0], "avg_c": [25.0, 38.0, 46.0]},
                {"name": "U2", "max_c": [25.0, 35.0, 45.0], "avg_c": [25.0, 32.0, 40.0]},
            ],
        }
        simulation_core.attach_junction_transient_series(
            history,
            [
                ("U1", ("const", 2.0), 3.0),
                ("U2", ("pwl", (np.array([0.0, 2.0]), np.array([0.0, 4.0]))), 1.5),
            ],
        )
        assert history["pads"][0]["tj_c"] == pytest.approx([25.0, 44.0, 52.0])
        assert history["pads"][1]["tj_c"] == pytest.approx([25.0, 35.0, 46.0])


class TestGuiHeatSourceGroups:
    def test_add_group_ungroup_rth_jc_and_edit_dialog(self, monkeypatch):
        from ThermalSim import gui_dialogs

        selected = [
            {"pad_key": "U1:1:1:0:0", "name": "U1-1 [VIN]", "net_name": "VIN", "layer": "F.Cu"},
            {"pad_key": "U1:EP:2:1:0", "name": "U1-EP [GND]", "net_name": "GND", "layer": "F.Cu"},
        ]
        dlg = gui_dialogs.SettingsDialog(
            None, 0, 0.5, ["F.Cu", "B.Cu"],
            selection_provider=lambda: selected,
            board_pads=selected,
        )
        dlg.power_input.SetValue("3.0")
        dlg.rth_jc_input.SetValue("1.5")
        dlg.power_dist_choice.SetSelection(1)  # equal
        dlg._on_power_add_group_selection(None)

        assert len(dlg.power_pads) == 1
        grp = dlg.power_pads[0]
        assert grp["name"] == "U1"
        assert len(grp["pads"]) == 2
        assert grp["distribution"] == "equal"
        assert grp["rth_jc_k_w"] == pytest.approx(1.5)
        assert dlg.power_pad_list._items[0][0] == "U1"
        assert dlg.power_pad_list._items[0][1] == "2 pads (equal)"
        assert dlg.power_pad_list._items[0][4] == "1.5"

        # Ungroup splits power evenly and keeps R_th,jc
        dlg.power_pad_list.Select(0)
        dlg._on_power_ungroup_selected(None)
        assert len(dlg.power_pads) == 2
        assert [p["power"] for p in dlg.power_pads] == ["1.5", "1.5"]
        assert all(p.get("rth_jc_k_w") == pytest.approx(1.5) for p in dlg.power_pads)

        # Clear R_th,jc on first row, then re-group both rows
        dlg.power_pad_list.Select(0)
        dlg.rth_jc_input.SetValue("")
        dlg._on_power_apply_rth_jc(None)
        assert "rth_jc_k_w" not in dlg.power_pads[0]

        dlg.power_pad_list.Select(0)
        dlg.power_pad_list.Select(1)
        dlg.power_dist_choice.SetSelection(0)  # area
        dlg._on_power_group_selected(None)
        assert len(dlg.power_pads) == 1
        assert dlg.power_pads[0]["power"] == "3"
        assert dlg.power_pads[0]["distribution"] == "area"

        # Test HeatSourceEditDialog directly
        edit_dlg = gui_dialogs.HeatSourceEditDialog(dlg, dlg.power_pads[0])
        edit_dlg.name_input.SetValue("Buck U1")
        edit_dlg.power_input.SetValue("4.5")
        edit_dlg.rth_jc_input.SetValue("2.2")
        edit_dlg.dist_choice.SetSelection(1)
        edited = edit_dlg.get_result()
        assert edited["name"] == "Buck U1"
        assert edited["power"] == "4.5"
        assert edited["distribution"] == "equal"
        assert edited["rth_jc_k_w"] == pytest.approx(2.2)

        # Test Pick Pads... via mocked PadPickerDialog
        monkeypatch.setattr(
            gui_dialogs.PadPickerDialog,
            "get_selected_pads",
            lambda self: list(selected),
        )
        dlg._on_power_clear_pads(None)
        dlg._on_power_pick_pads(None)
        assert len(dlg.power_pads) == 1
        assert len(dlg.power_pads[0]["pads"]) == 2

        values = dlg.get_values()
        assert values["power_pads"][0]["name"] == "U1"
        assert len(values["power_pads"][0]["pads"]) == 2


class TestHeadlessAndCliGroups:
    def test_schemas_accept_grouped_power_pads_and_max_tj(self):
        schema_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "schema")
        )
        with open(os.path.join(schema_dir, "job.schema.json"), "r", encoding="utf-8") as fh:
            job_schema = json.load(fh)
        with open(os.path.join(schema_dir, "summary.schema.json"), "r", encoding="utf-8") as fh:
            summary_schema = json.load(fh)

        job_cfg = {
            "power_pads": [{
                "name": "U1",
                "ref": "U1",
                "pads": ["1", "EP"],
                "power_w": 2.5,
                "distribution": "area",
                "rth_jc_k_w": 1.8,
            }],
            "limits": {"max_tj_c": 125.0},
        }
        jsonschema.validate(instance=job_cfg, schema=job_schema)

        board, *_ = _make_group_board()
        summary = headless_api.run_headless_simulation(
            board,
            {**job_cfg, "steady_state": True, "res": 1.0},
        )
        jsonschema.validate(instance=summary, schema=summary_schema)
        assert summary["status"] in ("ok", "limit_violation")
        assert len(summary["pad_rth"]) == 1
        entry = summary["pad_rth"][0]
        assert entry["name"] == "U1"
        assert entry["pad_count"] == 2
        assert entry["distribution"] == "area"
        assert entry["rth_jc_k_w"] == pytest.approx(1.8)
        assert entry["t_j_c"] == pytest.approx(entry["t_avg_c"] + 2.5 * 1.8)
        assert entry["rth_ja_k_w"] == pytest.approx(entry["rth_eff_k_w"] + 1.8)

    def test_validate_job_group_errors_and_max_tj_limit_violation(self):
        board, *_ = _make_group_board()

        bad_dist = headless_api.validate_job(board, {
            "power_pads": [{"ref": "U1", "pads": ["1", "EP"], "power_w": 1.0, "distribution": "bogus"}],
        })
        assert bad_dist["valid"] is False
        assert any(e["code"] == "INVALID_POWER_DISTRIBUTION" for e in bad_dist["errors"])

        bad_rth = headless_api.validate_job(board, {
            "power_pads": [{"ref": "U1", "pads": ["1", "EP"], "power_w": 1.0, "rth_jc_k_w": -1.0}],
        })
        assert bad_rth["valid"] is False
        assert any(e["code"] == "INVALID_RTH_JC" for e in bad_rth["errors"])

        empty_grp = headless_api.validate_job(board, {
            "power_pads": [{"name": "U1", "pads": [], "power_w": 1.0}],
        })
        assert empty_grp["valid"] is False
        assert any(e["code"] == "INVALID_POWER_GROUP" for e in empty_grp["errors"])

        dup_warn = headless_api.validate_job(board, {
            "power_pads": [{"ref": "U1", "pads": ["1", "1", "EP"], "power_w": 1.0}],
        })
        assert dup_warn["valid"] is True
        assert any(w["code"] == "DUPLICATE_GROUP_PAD" for w in dup_warn["warnings"])

        viol = headless_api.run_headless_simulation(board, {
            "power_pads": [{"ref": "U1", "pads": ["1", "EP"], "power_w": 5.0, "rth_jc_k_w": 10.0}],
            "steady_state": True,
            "res": 1.0,
            "limits": {"max_tj_c": 40.0},
        })
        assert viol["status"] == "limit_violation"
        assert any(v["rule"] == "max_tj_c" and v["target"] == "U1" for v in viol["limits_check"]["violations"])

    def test_transient_headless_report_includes_tj_curve(self, tmp_path):
        board, *_ = _make_group_board()
        summary = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": [{"ref": "U1", "pads": ["1", "EP"], "power_w": 3.0, "rth_jc_k_w": 2.0}],
                "steady_state": False,
                "time": 2.0,
                "res": 2.0,
            },
            out_dir=str(tmp_path),
            generate_html=True,
        )
        assert summary["status"] == "ok"
        assert summary["pad_rth"][0]["metric_kind"] == "Z_th(t)"
        assert summary["pad_rth"][0]["t_j_c"] == pytest.approx(summary["pad_rth"][0]["t_avg_c"] + 6.0)
        report_path = summary["artifacts"]["report_html"]
        assert report_path and os.path.isfile(report_path)
        with open(report_path, "r", encoding="utf-8") as fh:
            html = fh.read()
        assert "Junction (T_j)" in html
        assert "Max Junction (T_j)" in html

    def test_cli_merge_power_pads_preserves_grouped_entry(self):
        existing = [{"name": "U1", "ref": "U1", "pads": ["1", "EP"], "power_w": 3.0}]
        merged = thermalsim_cli._merge_power_pads(existing, [{"ref": "R1", "pad": "1", "power": "0.5"}])
        assert len(merged) == 2
        assert merged[0]["pads"] == ["1", "EP"]
        assert merged[1]["ref"] == "R1"


class TestReportAndPluginGroups:
    def test_report_renders_group_and_junction_and_omits_when_absent(self, tmp_path):
        heatmap = build_interactive_heatmap_payload(
            create_uniform_temperature(2, 4, 4, temperature=60.0),
            amb=25.0,
            layer_names=["F.Cu", "B.Cu"],
            res_mm=0.5,
        )
        base_kwargs = {
            "settings": {"power_str": "4.0", "time": 10.0, "amb": 25.0, "res": 0.5},
            "stack_info": {},
            "stackup_derived": {
                "total_thick_mm_used": 1.6,
                "stack_board_thick_mm": 1.6,
                "copper_thickness_mm_used": [0.035, 0.035],
                "gap_mm_used": [1.53],
                "gap_fallback_used": False,
            },
            "pad_power": [("U1", 4.0)],
            "layer_names": ["F.Cu", "B.Cu"],
            "preview_path": None,
            "heatmap_path": None,
            "out_dir": str(tmp_path),
            "interactive_heatmap": heatmap,
        }

        out_tj = write_html_report(
            **base_kwargs,
            pad_rth_metrics=[{
                "name": "U1",
                "power_w": 4.0,
                "power_label": "4.000 W",
                "t_avg_c": 60.0,
                "t_max_c": 64.0,
                "delta_t_avg_c": 35.0,
                "delta_t_max_c": 39.0,
                "rth_eff_k_w": 8.75,
                "rth_peak_k_w": 9.75,
                "pad_count": 3,
                "pads": ["U1.1", "U1.2", "U1.EP"],
                "distribution": "area",
                "rth_jc_k_w": 2.0,
                "t_j_c": 68.0,
                "delta_t_j_c": 43.0,
                "rth_ja_k_w": 10.75,
                "metric_kind": "R_th",
                "is_isolated": True,
            }],
            pad_transient_history={
                "times_s": [0.0, 5.0, 10.0],
                "pads": [{
                    "name": "U1",
                    "max_c": [25.0, 50.0, 64.0],
                    "avg_c": [25.0, 47.0, 60.0],
                    "tj_c": [25.0, 55.0, 68.0],
                }],
            },
        )
        with open(out_tj, "r", encoding="utf-8") as fh:
            html_tj = fh.read()
        assert "Max Junction (T_j)" in html_tj
        assert "68.00 C" in html_tj
        assert "3 (area)" in html_tj
        assert "R_th,jc" in html_tj
        assert "R_th,ja" in html_tj
        assert "Junction (T_j)" in html_tj
        assert "_tj_C" in html_tj

        out_plain = write_html_report(
            **base_kwargs,
            pad_rth_metrics=[{
                "name": "U1.1",
                "power_w": 4.0,
                "power_label": "4.000 W",
                "t_avg_c": 60.0,
                "t_max_c": 64.0,
                "delta_t_avg_c": 35.0,
                "delta_t_max_c": 39.0,
                "rth_eff_k_w": 8.75,
                "rth_peak_k_w": 9.75,
                "metric_kind": "R_th",
                "is_isolated": True,
            }],
        )
        with open(out_plain, "r", encoding="utf-8") as fh:
            html_plain = fh.read()
        assert "Max Junction (T_j)" not in html_plain
        assert "R_th,jc" not in html_plain
        assert "data-pad-metric='tj'" not in html_plain

    def test_plugin_resolves_grouped_power_pads_and_computes_tj(self):
        from ThermalSim.thermal_plugin import ThermalPlugin

        board, pad_small, pad_large, _ = _make_group_board()
        plugin = ThermalPlugin()
        plugin.defaults()
        d1 = plugin._pad_descriptor(board, "U1", pad_small)
        d2 = plugin._pad_descriptor(board, "U1", pad_large)
        settings = {
            "power_pads": [{
                "name": "U1",
                "pads": [d1, d2],
                "power": "3.0",
                "distribution": "area",
                "rth_jc_k_w": 2.0,
            }],
        }
        entries, missing = plugin._resolve_power_pad_entries(board, settings)
        assert missing == []
        assert len(entries) == 1
        merged_desc, resolved_objs, pwr = entries[0]
        assert merged_desc["name"] == "U1"
        assert merged_desc["rth_jc_k_w"] == pytest.approx(2.0)
        assert resolved_objs == [pad_small, pad_large]
        assert pwr == "3.0"
        assert plugin._resolve_power_pad_objects(board, settings) == [pad_small, pad_large]

    def test_headless_job_format_roundtrips_through_gui_prepare_and_plugin_resolve(self):
        from ThermalSim.gui_dialogs import prepare_power_pads
        from ThermalSim.thermal_plugin import ThermalPlugin

        board, pad_small, pad_large, _ = _make_group_board()
        plugin = ThermalPlugin()
        plugin.defaults()

        headless_style = [
            {"ref": "U1", "pad": "EP", "power_w": 2.0},
            {"ref": "U1", "pads": ["1", "EP"], "power_w": 3.0, "rth_jc_k_w": 1.2},
        ]
        gui_prepared = prepare_power_pads(headless_style)
        assert gui_prepared[0]["name"] == "U1.EP"
        assert gui_prepared[0]["power"] == "2.0"
        assert gui_prepared[1]["name"] == "U1"
        assert gui_prepared[1]["power"] == "3.0"
        assert gui_prepared[1]["rth_jc_k_w"] == pytest.approx(1.2)

        entries, missing = plugin._resolve_power_pad_entries(board, {"power_pads": gui_prepared})
        assert missing == []
        assert len(entries) == 2
        assert entries[0][1] == [pad_large]
        assert entries[1][1] == [pad_small, pad_large]
