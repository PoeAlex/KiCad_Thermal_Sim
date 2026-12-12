"""Unit tests for ThermalSim.headless_api."""

import ast
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ThermalSim import headless_api, simulation_core
from ThermalSim.thermal_solver import SolverResult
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
    MockTrack,
    MockZone,
    PAD_ATTRIB_PTH,
    PAD_ATTRIB_SMD,
    VECTOR2I,
)


def _make_board(
    sample_2layer_board_file=None,
    *,
    with_eco1=True,
    unfilled_zone=False,
    extra_fps=None,
):
    """Build a deterministic test MockBoard with multiple footprints and pads."""
    u1_pad1 = MockPad(
        position=VECTOR2I(10_000_000, 10_000_000),
        layer=F_Cu,
        bbox=EDA_RECT(9_000_000, 9_000_000, 2_000_000, 2_000_000),
        net_code=1,
        net_name="VIN",
        number="1",
    )
    u1_ep = MockPad(
        position=VECTOR2I(12_000_000, 10_000_000),
        layer=F_Cu,
        bbox=EDA_RECT(10_500_000, 8_500_000, 3_000_000, 3_000_000),
        net_code=2,
        net_name="GND",
        number="EP",
    )
    c1_pad1 = MockPad(
        position=VECTOR2I(35_000_000, 35_000_000),
        layer=F_Cu,
        bbox=EDA_RECT(34_500_000, 34_500_000, 1_000_000, 1_000_000),
        net_code=1,
        net_name="VIN",
        number="1",
    )
    c1_pad2 = MockPad(
        position=VECTOR2I(37_000_000, 35_000_000),
        layer=F_Cu,
        bbox=EDA_RECT(36_500_000, 34_500_000, 1_000_000, 1_000_000),
        net_code=2,
        net_name="GND",
        number="2",
    )

    fps = [
        MockFootprint(reference="U1", pads=[u1_pad1, u1_ep]),
        MockFootprint(reference="C1", pads=[c1_pad1, c1_pad2]),
    ]
    if extra_fps:
        fps.extend(extra_fps)

    tracks = [
        MockTrack(
            layer=F_Cu,
            bbox=EDA_RECT(10_000_000, 9_500_000, 25_000_000, 1_000_000),
            start=VECTOR2I(10_000_000, 10_000_000),
            end=VECTOR2I(35_000_000, 10_000_000),
            width=1_000_000,
            net_code=1,
            net_name="VIN",
        ),
        MockTrack(
            layer=F_Cu,
            bbox=EDA_RECT(34_500_000, 10_000_000, 1_000_000, 25_000_000),
            start=VECTOR2I(35_000_000, 10_000_000),
            end=VECTOR2I(35_000_000, 35_000_000),
            width=1_000_000,
            net_code=1,
            net_name="VIN",
        ),
    ]
    zones = [
        MockZone(
            layers=[F_Cu, B_Cu],
            bbox=EDA_RECT(0, 0, 50_000_000, 50_000_000),
            filled=not unfilled_zone,
            net_code=2,
            net_name="GND",
        )
    ]
    drawings = (
        [MockDrawing(layer=Eco1_User, bbox=EDA_RECT(8_000_000, 8_000_000, 8_000_000, 8_000_000))]
        if with_eco1
        else []
    )

    return MockBoard(
        filename=sample_2layer_board_file or "",
        footprints=fps,
        tracks=tracks,
        zones=zones,
        drawings=drawings,
        layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu", Eco1_User: "User.Eco1"},
    )


class TestHeadlessIsolationAndJson:
    """Verify zero wx imports and strict JSON serializability."""

    def test_constants(self):
        assert headless_api.SCHEMA_VERSION == "1.0"
        assert headless_api.PLUGIN_VERSION == "0.6.1"

    def test_no_wx_or_gui_imports_in_ast(self):
        for mod in (headless_api, simulation_core):
            path = os.path.abspath(mod.__file__)
            with open(path, "r", encoding="utf-8") as handle:
                tree = ast.parse(handle.read(), filename=path)

            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.lstrip(".").split(".")[0])

            assert "wx" not in imported
            assert "thermal_plugin" not in imported
            assert "gui_dialogs" not in imported

    def test_fresh_subprocess_import_without_wx(self):
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        parent_dir = os.path.dirname(project_root)
        pkg_name = os.path.basename(project_root)
        code = (
            "import sys, types\n"
            "sys.modules['wx'] = None\n"
            f"sys.path.insert(0, {os.path.join(project_root, 'tests')!r})\n"
            "from mocks.pcbnew_mock import install_mock\n"
            "install_mock()\n"
            f"sys.path.insert(0, {parent_dir!r})\n"
            f"core = __import__('{pkg_name}.simulation_core', fromlist=['GRID_DETAIL_PRESETS'])\n"
            "assert core.DEFAULT_GRID_DETAIL == 'balanced'\n"
            f"mod = __import__('{pkg_name}.headless_api', fromlist=['SCHEMA_VERSION'])\n"
            "assert mod.SCHEMA_VERSION == '1.0'\n"
            "assert 'thermal_plugin' not in str(list(sys.modules.keys()))\n"
            "assert 'gui_dialogs' not in str(list(sys.modules.keys()))\n"
        )
        env = dict(os.environ, THERMALSIM_HEADLESS="1")
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    def test_json_clean_handles_numpy_and_non_finite(self):
        cleaned = headless_api._json_clean({
            "f": np.float64(1.25),
            "i": np.int64(7),
            "b": np.bool_(True),
            "arr": np.array([1.0, np.nan, np.inf, -np.inf]),
        })
        assert type(cleaned["f"]) is float
        assert type(cleaned["i"]) is int
        assert type(cleaned["b"]) is bool
        assert cleaned["arr"] == [1.0, None, None, None]
        dumped = json.dumps(cleaned, allow_nan=False)
        assert json.loads(dumped) == cleaned


class TestInspectBoard:
    """Tests for inspect_board."""

    def test_inspect_mock_board_and_thermal_candidates(self, sample_2layer_board_file):
        # 8-pad IC whose pad "8" is 2.5 mm^2 (largest on >=8-pad IC, >= 2.0 mm^2)
        ic_pads = [
            MockPad(
                position=VECTOR2I(20_000_000 + i * 1_000_000, 20_000_000),
                layer=F_Cu,
                bbox=EDA_RECT(19_800_000 + i * 1_000_000, 19_800_000, 400_000, 400_000),
                net_code=10 + i,
                net_name=f"SIG{i}",
                number=str(i + 1),
            )
            for i in range(7)
        ]
        ic_pads.append(
            MockPad(
                position=VECTOR2I(23_000_000, 23_000_000),
                layer=F_Cu,
                bbox=EDA_RECT(22_000_000, 22_000_000, 2_000_000, 1_250_000),  # 2.5 mm^2
                net_code=2,
                net_name="GND",
                number="8",
            )
        )
        # Large pad >= 4.0 mm^2 on a 2-pad component
        big_pad = MockPad(
            position=VECTOR2I(40_000_000, 40_000_000),
            layer=F_Cu,
            bbox=EDA_RECT(39_000_000, 39_000_000, 2_500_000, 2_000_000),  # 5.0 mm^2
            net_code=1,
            net_name="VIN",
            number="1",
        )
        extra_fps = [
            MockFootprint(reference="U2", pads=ic_pads),
            MockFootprint(reference="D1", pads=[big_pad]),
        ]
        board = _make_board(sample_2layer_board_file, extra_fps=extra_fps)

        info = headless_api.inspect_board(board)
        json.dumps(info, allow_nan=False)

        assert info["schema_version"] == "1.0"
        assert info["command"] == "inspect"
        assert info["board"]["width_mm"] == pytest.approx(50.0)
        assert info["board"]["height_mm"] == pytest.approx(50.0)
        assert info["stackup"]["layer_count"] == 2
        assert info["stackup"]["layers"] == ["F.Cu", "B.Cu"]
        assert info["stackup"]["total_thickness_mm"] == pytest.approx(1.6)
        assert info["zones"] == {"total": 1, "unfilled": 0}
        assert info["thermal_pad_eco1"] == {"present": True, "shape_count": 1}

        fp_refs = [fp["ref"] for fp in info["footprints"]]
        assert fp_refs == sorted(fp_refs)
        cand_names = {c["name"] for c in info["thermal_candidates"]}
        assert "U1.EP" in cand_names
        assert "U2.8" in cand_names
        assert "D1.1" in cand_names
        assert "C1.1" not in cand_names

        assert info["nets"][0]["pad_count"] >= info["nets"][-1]["pad_count"]
        assert all(n["name"] != "" for n in info["nets"])
        assert set(info["capabilities"].keys()) == {
            "has_libs", "native_core", "native_mg", "native_compact", "core_version"
        }

    def test_inspect_board_from_path_calls_loadboard(self, tmp_path, monkeypatch):
        pcb_path = tmp_path / "board.kicad_pcb"
        pcb_path.write_text("(kicad_pcb)", encoding="utf-8")
        board = _make_board(str(pcb_path))
        monkeypatch.setattr(headless_api.pcbnew, "LoadBoard", lambda p: board, raising=False)

        info = headless_api.inspect_board(pcb_path)
        assert info["board"]["name"] == "board.kicad_pcb"
        assert info["command"] == "inspect"


class TestNormalizeJobConfig:
    """Tests for normalize_job_config."""

    def test_does_not_mutate_input_and_normalizes_pad_formats(self):
        raw = {
            "power_pads": [
                {"ref": "U1", "pad": "EP", "power_w": 5.0},
                {"name": "U2.8", "power": "2.5W"},
                {"name": "D1.1", "pwl": "/tmp/profile.pwl"},
            ]
        }
        snapshot = json.dumps(raw)
        norm = headless_api.normalize_job_config(raw, suggested_res_mm=0.4)
        assert json.dumps(raw) == snapshot
        assert norm["res"] == pytest.approx(0.4)
        assert norm["steady_state"] is False  # PWL present
        assert norm["power_pads"] == [
            {"ref": "U1", "pad": "EP", "name": "U1.EP", "power": "5.0"},
            {"ref": "U2", "pad": "8", "name": "U2.8", "power": "2.5"},
            {"ref": "D1", "pad": "1", "name": "D1.1", "power": "/tmp/profile.pwl"},
        ]

    def test_dict_power_pads_and_steady_state_defaults(self):
        norm_ss = headless_api.normalize_job_config({"power_pads": {"U1.EP": 3.0}})
        assert norm_ss["steady_state"] is True
        assert norm_ss["power_pads"] == [{"ref": "U1", "pad": "EP", "name": "U1.EP", "power": "3.0"}]

        norm_tr = headless_api.normalize_job_config({"power_pads": {"U1.EP": 3.0}, "time": 15.0})
        assert norm_tr["steady_state"] is False
        assert norm_tr["time"] == pytest.approx(15.0)

        norm_explicit = headless_api.normalize_job_config(
            {"power_pads": {"U1.EP": 3.0}, "time": 15.0, "steady_state": True}
        )
        assert norm_explicit["steady_state"] is True

    def test_heatsink_inference_and_material_cp(self):
        norm = headless_api.normalize_job_config({
            "power_pads": {"U1.EP": 2.0},
            "heatsink_rth_kw": 3.5,
            "heatsink_material": "copper",
        })
        assert norm["use_heatsink"] is True
        assert norm["pad_sink_mode"] == "heatsink"
        assert norm["heatsink_rth_kw"] == pytest.approx(3.5)
        assert norm["heatsink_cp_j_kgk"] == pytest.approx(385.0)

        norm_fixed_temp = headless_api.normalize_job_config({
            "power_pads": {"U1.EP": 2.0},
            "use_heatsink": True,
            "pad_sink_temp_c": 40.0,
        })
        assert norm_fixed_temp["pad_sink_mode"] == "fixed"
        assert norm_fixed_temp["pad_sink_temp_use_ambient"] is False
        assert norm_fixed_temp["pad_sink_temp_c"] == pytest.approx(40.0)


class TestValidateJob:
    """Tests for validate_job."""

    def test_valid_job_and_case_insensitive_pad_match(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        res = headless_api.validate_job(board, {"power_pads": {"u1.ep": 4.0}})
        json.dumps(res, allow_nan=False)
        assert res["valid"] is True
        assert res["ready"] is True
        assert res["errors"] == []
        assert res["resolved_power_pads"][0]["name"] == "U1.EP"
        assert res["grid"]["nodes"] > 0

    def test_missing_pad_and_missing_footprint_hints(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        res = headless_api.validate_job(board, {
            "power_pads": {"U1.99": 2.0, "Z9.1": 1.0},
        })
        assert res["valid"] is False
        codes = {e["code"] for e in res["errors"]}
        assert "PAD_NOT_FOUND" in codes
        u1_err = next(e for e in res["errors"] if e["target"] == "U1.99")
        z9_err = next(e for e in res["errors"] if e["target"] == "Z9.1")
        assert "Available pads on U1:" in u1_err["hint"]
        assert "EP" in u1_err["hint"]
        assert "Available footprints:" in z9_err["hint"]

    def test_unfilled_zones_error_vs_refill_warning(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file, unfilled_zone=True)
        err_res = headless_api.validate_job(board, {"power_pads": {"U1.EP": 2.0}})
        assert err_res["valid"] is False
        assert any(e["code"] == "UNFILLED_ZONES" for e in err_res["errors"])

        warn_res = headless_api.validate_job(
            board, {"power_pads": {"U1.EP": 2.0}, "refill_zones": True}
        )
        assert warn_res["valid"] is True
        assert any(w["code"] == "UNFILLED_ZONES_WILL_REFILL" for w in warn_res["warnings"])

    def test_no_heat_source_and_no_eco1_warning(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file, with_eco1=False)
        res = headless_api.validate_job(board, {"heatsink_rth_kw": 4.0})
        assert res["valid"] is False
        assert any(e["code"] == "NO_HEAT_SOURCE" for e in res["errors"])
        assert any(w["code"] == "NO_ECO1_SHAPES" for w in res["warnings"])

    def test_pwl_validation(self, sample_2layer_board_file, tmp_path):
        board = _make_board(sample_2layer_board_file)
        pwl_file = tmp_path / "pulse.pwl"
        pwl_file.write_text("0.0 0.0\n1.0 5.0\n2.0 5.0\n", encoding="utf-8")

        ok = headless_api.validate_job(board, {"power_pads": {"U1.EP": str(pwl_file)}})
        assert ok["valid"] is True
        assert ok["normalized_config"]["steady_state"] is False

        bad = headless_api.validate_job(board, {"power_pads": {"U1.EP": str(tmp_path / "missing.pwl")}})
        assert bad["valid"] is False
        assert any(e["code"] == "INVALID_PWL" for e in bad["errors"])

    def test_current_groups_balance_validation(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        unbalanced = headless_api.validate_job(board, {
            "current_enabled": True,
            "current_groups": [
                {"name": "VIN", "pads": {"U1.1": 3.0, "C1.1": -1.0}},
            ],
        })
        assert unbalanced["valid"] is False
        assert any(e["code"] == "CURRENT_UNBALANCED" for e in unbalanced["errors"])

        balanced = headless_api.validate_job(board, {
            "current_enabled": True,
            "current_groups": [
                {"name": "VIN", "pads": {"U1.1": 3.0, "C1.1": -3.0}},
            ],
        })
        assert balanced["valid"] is True


class TestBuildSemanticSummary:
    """Tests for build_semantic_summary."""

    def test_hotspots_suppression_and_limits_evaluation(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        rows, cols = 100, 100
        res = 0.5
        T = np.full((2, rows, cols), 25.0, dtype=np.float64)
        # Peak 1 near U1 (10mm, 10mm -> r=20, c=20) with broad plateau
        T[0, 18:23, 18:23] = 120.0
        T[0, 20, 20] = 125.0
        # Peak 2 near C1 (35mm, 35mm -> r=70, c=70)
        T[0, 70, 70] = 110.0

        dummy_result = SolverResult(
            T=T,
            aborted=False,
            step_counter=1,
            total_solve_time=0.02,
            total_factor_time=0.01,
            factor_count=1,
            snapshot_stats=[],
            snapshot_files=[],
            phase_metrics=[],
            balance_history=[],
            k_norm_info={
                "backend": "SciPy",
                "strategy": "direct_steady_state",
                "steady_state": True,
                "N": T.size,
                "pin_w": 5.0,
                "pout_final_w": 5.0,
                "steady_rel_diff": 0.0,
                "heatsink_enabled": True,
                "heatsink_mode": "heatsink",
                "heatsink_temp_c": 62.0,
                "heatsink_temp_rise_c": 37.0,
                "heatsink_rth_kw": 5.0,
                "heatsink_capacity_j_k": 44.85,
                "heatsink_tau_s": 224.25,
                "heatsink_power_w": 7.4,
                "pcb_convection_power_w": 1.0,
                "heatsink_power_fraction": 0.88,
                "heatsink_pad_flux_w": 7.4,
            },
        )
        settings = headless_api.normalize_job_config({
            "power_pads": {"U1.EP": 5.0},
            "limits": {
                "max_board_c": 120.0,
                "max_heatsink_c": 60.0,
                "components": {"c*": 100.0, "U1": 130.0},
            },
        })
        summary = headless_api.build_semantic_summary(
            T=T,
            board=board,
            layer_names=["F.Cu", "B.Cu"],
            x_min=0.0,
            y_min=0.0,
            res=res,
            settings=settings,
            result=dummy_result,
            elapsed_s=0.05,
        )
        json.dumps(summary, allow_nan=False)

        assert summary["status"] == "limit_violation"
        assert summary["temperatures"]["max_c"] == pytest.approx(125.0)
        assert summary["temperatures"]["max_rise_k"] == pytest.approx(100.0)
        assert len(summary["hotspots"]) == 2
        assert summary["hotspots"][0]["nearest_component"]["ref"] == "U1"
        assert summary["hotspots"][1]["nearest_component"]["ref"] == "C1"
        dist_cells = np.hypot(
            (summary["hotspots"][0]["x_mm"] - summary["hotspots"][1]["x_mm"]) / res,
            (summary["hotspots"][0]["y_mm"] - summary["hotspots"][1]["y_mm"]) / res,
        )
        assert dist_cells >= max(3, int(round(3.0 / res)))

        assert list(summary["components"].keys()) == ["U1", "C1"]
        assert summary["top_components"][0]["ref"] == "U1"

        lim = summary["limits_check"]
        assert lim["enabled"] is True
        assert lim["passed"] is False
        rules = {(v["rule"], v["target"]): v for v in lim["violations"]}
        assert ("max_board_c", "board") in rules
        assert ("max_heatsink_c", "heatsink") in rules
        assert ("component_max_c", "C1") in rules
        assert rules[("max_board_c", "board")]["margin_c"] == pytest.approx(-5.0)


class TestRunAndSweepAndCompare:
    """End-to-end headless solve, sweep, and compare tests."""

    def test_run_validation_error_returns_structured_payload(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        res = headless_api.run_headless_simulation(board, {"power_pads": {"U1.999": 2.0}})
        assert res["status"] == "validation_error"
        assert res["valid"] is False
        assert res["errors"][0]["code"] == "PAD_NOT_FOUND"

    def test_run_steady_state_and_scales_and_artifacts(self, sample_2layer_board_file, tmp_path):
        board = _make_board(sample_2layer_board_file)
        out1 = tmp_path / "run1"
        res1 = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "compute_engine": "legacy",
                "limits": {"max_board_c": 200.0},
            },
            out_dir=out1,
            generate_plots=True,
            generate_html=True,
        )
        json.dumps(res1, allow_nan=False)
        assert res1["status"] == "ok"
        assert res1["temperatures"]["max_c"] > 25.0
        assert os.path.isfile(res1["artifacts"]["summary_json"])
        assert os.path.isfile(res1["artifacts"]["settings_json"])
        assert os.path.basename(res1["artifacts"]["settings_json"]) == "thermal_sim_settings.json"
        assert os.path.isfile(res1["artifacts"]["heatmap_png"])
        assert os.path.isfile(res1["artifacts"]["preview_png"])
        assert os.path.isfile(res1["artifacts"]["report_html"])
        with open(res1["artifacts"]["settings_json"], "r", encoding="utf-8") as fh:
            saved_cfg = json.load(fh)
        assert saved_cfg["schema_version"] == 2
        assert saved_cfg["power_pads"] == [
            {"name": "U1.EP", "pad": "EP", "power": "2.0", "ref": "U1"}
        ]

        res2 = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "compute_engine": "legacy",
                "power_scale": 2.0,
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res2["temperatures"]["max_rise_k"] == pytest.approx(
            2.0 * res1["temperatures"]["max_rise_k"], rel=1e-4
        )

        res_thick_cu = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "compute_engine": "legacy",
                "copper_thickness_scale": 3.0,
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res_thick_cu["temperatures"]["max_c"] < res1["temperatures"]["max_c"]

    def test_run_dynamic_heatsink_transient_fast_engine(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file, with_eco1=True)
        res = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 5.0},
                "time": 10.0,
                "res": 2.0,
                "compute_engine": "fast_native",
                "mesh_mode": "uniform",
                "heatsink_rth_kw": 4.0,
                "heatsink_mass_g": 25.0,
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "ok"
        assert res["heatsink"]["enabled"] is True
        assert res["heatsink"]["mode"] == "heatsink"
        assert res["heatsink"]["temp_c"] > 25.0
        assert res["heatsink"]["tau_s"] > 0.0

    def test_run_legacy_adaptive_mesh_option_resolves_to_uniform(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file, with_eco1=True)
        res = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 3.0},
                "res": 1.0,
                "compute_engine": "fast_native",
                "mesh_mode": "adaptive",
                "adaptive_max_cell_ratio": 4,
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "ok"
        assert res["solver"]["mesh_mode"] == "uniform"
        assert res["temperatures"]["max_c"] > 25.0

    def test_run_refills_zones_when_requested(self, sample_2layer_board_file, monkeypatch):
        board = _make_board(sample_2layer_board_file, unfilled_zone=True)
        fill_calls = []

        class RecordingFiller:
            def __init__(self, b):
                self.b = b

            def Fill(self, zones):
                fill_calls.append(len(list(zones)))
                for z in zones:
                    z._filled = True

        monkeypatch.setattr(headless_api.pcbnew, "ZONE_FILLER", RecordingFiller, raising=False)
        res = headless_api.run_headless_simulation(
            board,
            {"power_pads": {"U1.EP": 2.0}, "res": 2.0},
            generate_plots=False,
            generate_html=False,
            refill_zones=True,
        )
        assert res["status"] == "ok"
        assert fill_calls == [1]

    def test_run_electrical_joule_heating(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        res = headless_api.run_headless_simulation(
            board,
            {
                "res": 2.0,
                "compute_engine": "legacy",
                "current_enabled": True,
                "current_groups": [{"name": "VIN", "pads": {"U1.1": 5.0, "C1.1": -5.0}}],
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "ok"
        assert res["electrical"] is not None
        assert res["electrical"]["total_loss_w"] > 0.0
        assert res["temperatures"]["max_c"] > 25.0

    def test_parameter_sweep_reuses_geometry_state_and_compares(
        self, sample_2layer_board_file, tmp_path, monkeypatch
    ):
        board = _make_board(sample_2layer_board_file, with_eco1=True)
        geom_calls = []
        orig_build_geom = headless_api.build_geometry_state

        def spy_geom(*args, **kwargs):
            geom_calls.append(1)
            return orig_build_geom(*args, **kwargs)

        monkeypatch.setattr(headless_api, "build_geometry_state", spy_geom)

        sweep_dir = tmp_path / "sweep"
        sweep = headless_api.run_parameter_sweep(
            board,
            {
                "power_pads": {"U1.EP": 4.0},
                "res": 2.0,
                "compute_engine": "legacy",
                "heatsink_rth_kw": 5.0,
                "limits": {"max_board_c": 164.0},
            },
            param="heatsink_rth_kw",
            values=[2.0, 5.0, 15.0],
            out_dir=sweep_dir,
        )
        json.dumps(sweep, allow_nan=False)
        assert len(geom_calls) == 1
        assert sweep["status"] == "ok"
        assert sweep["best_value"] == pytest.approx(2.0)
        assert sweep["runs"][0]["max_temp_c"] < sweep["runs"][2]["max_temp_c"]
        assert os.path.isfile(sweep_dir / "sweep_summary.json")
        assert os.path.isfile(sweep["runs"][0]["summary_json"])

        cmp_dict = headless_api.compare_runs(
            sweep["runs"][0]["summary_json"],
            os.path.dirname(sweep["runs"][2]["summary_json"]),
        )
        json.dumps(cmp_dict, allow_nan=False)
        assert cmp_dict["command"] == "compare"
        assert cmp_dict["delta_max_temp_c"] > 0.0
        assert cmp_dict["delta_heatsink_temp_c"] > 0.0
        assert len(cmp_dict["layer_deltas"]) == 2
        assert len(cmp_dict["component_deltas"]) >= 1

    def test_compare_runs_limits_resolved_and_new_violations(self):
        run_a = {
            "temperatures": {"max_c": 110.0, "min_c": 30.0, "mean_c": 50.0, "layers": []},
            "heatsink": {"temp_c": 65.0},
            "components": {"U1": {"max_c": 110.0}},
            "limits_check": {
                "enabled": True,
                "passed": False,
                "violations": [
                    {"rule": "max_board_c", "target": "board", "limit_c": 100.0, "actual_c": 110.0, "margin_c": -10.0}
                ],
            },
        }
        run_b = {
            "temperatures": {"max_c": 95.0, "min_c": 28.0, "mean_c": 45.0, "layers": []},
            "heatsink": {"temp_c": 70.0},
            "components": {"U1": {"max_c": 95.0}},
            "limits_check": {
                "enabled": True,
                "passed": False,
                "violations": [
                    {"rule": "max_heatsink_c", "target": "heatsink", "limit_c": 65.0, "actual_c": 70.0, "margin_c": -5.0}
                ],
            },
        }
        cmp_res = headless_api.compare_runs(run_a, run_b)
        assert cmp_res["delta_max_temp_c"] == pytest.approx(-15.0)
        assert cmp_res["delta_heatsink_temp_c"] == pytest.approx(5.0)
        assert len(cmp_res["limits_comparison"]["resolved_violations"]) == 1
        assert cmp_res["limits_comparison"]["resolved_violations"][0]["rule"] == "max_board_c"
        assert len(cmp_res["limits_comparison"]["new_violations"]) == 1
        assert cmp_res["limits_comparison"]["new_violations"][0]["rule"] == "max_heatsink_c"

    def test_parameter_sweep_rejects_invalid_param(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        res = headless_api.run_parameter_sweep(
            board,
            {"power_pads": {"U1.EP": 2.0}},
            param="unknown_param",
            values=[1.0, 2.0],
        )
        assert res["status"] == "validation_error"
        assert res["errors"][0]["code"] == "INVALID_SWEEP_PARAM"


class _ShapeMockLayerSet:
    """Minimal KiCad LayerSet supporting Contains and CuStack."""

    def __init__(self, layers):
        self._layers = list(layers)

    def Contains(self, layer_id):
        return int(layer_id) in self._layers

    def CuStack(self):
        return list(self._layers)

    def IntSeq(self):
        return list(self._layers)


class _ShapeMockPad(MockPad):
    """MockPad with GetLayerSet, GetShape, GetSize, orientation, and corner radius."""

    def __init__(
        self,
        *,
        layer_set=None,
        shape=None,
        size=None,
        orientation_deg=0.0,
        corner_radius_nm=0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._layer_set = _ShapeMockLayerSet(layer_set) if layer_set is not None else None
        self._shape = shape
        self._size = size
        self._orientation_deg = float(orientation_deg)
        self._corner_radius_nm = int(corner_radius_nm)

    def GetLayerSet(self):
        if self._layer_set is None:
            return _ShapeMockLayerSet([self._layer])
        return self._layer_set

    def GetShape(self):
        return self._shape

    def GetSize(self):
        if self._size is not None:
            return self._size
        return VECTOR2I(self._bbox.GetWidth(), self._bbox.GetHeight())

    def GetOrientationDegrees(self):
        return self._orientation_deg

    def GetRoundRectCornerRadius(self):
        return self._corner_radius_nm


class TestPadAlignmentAndBottomLayerRegression:
    """Regression tests for v0.4.5 B.Cu LayerSet & pad shape/power alignment."""

    def test_bcu_smd_pad_with_fcu_getlayer_inspect_power_and_temp(
        self, sample_2layer_board_file, monkeypatch
    ):
        # KiCad 10 returns GetLayer() == 0 (F_Cu) even for B.Cu SMD pads;
        # GetLayerSet() carries the authoritative {B_Cu}.
        bcu_pad = _ShapeMockPad(
            position=VECTOR2I(10_000_000, 10_000_000),
            layer=F_Cu,
            layer_set=[B_Cu],
            attribute=PAD_ATTRIB_SMD,
            bbox=EDA_RECT(8_000_000, 8_000_000, 4_000_000, 4_000_000),
            size=VECTOR2I(4_000_000, 4_000_000),
            shape=1,
            net_code=1,
            net_name="HOT_BOT",
            number="1",
        )
        fp = MockFootprint(reference="Q1", pads=[bcu_pad])
        fp.GetLayer = lambda: B_Cu
        board = MockBoard(
            filename=sample_2layer_board_file,
            footprints=[fp],
            zones=[
                MockZone(
                    layers=[F_Cu, B_Cu],
                    bbox=EDA_RECT(0, 0, 20_000_000, 20_000_000),
                    filled=True,
                    net_code=0,
                    net_name="GND",
                )
            ],
            layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu", Eco1_User: "User.Eco1"},
        )
        board.GetEnabledLayers = lambda: _ShapeMockLayerSet([F_Cu, B_Cu])
        monkeypatch.setattr(headless_api.pcbnew, "PAD_SHAPE_RECT", 1, raising=False)

        # 1. inspect_board must report B.Cu, not F.Cu
        inspected = headless_api.inspect_board(board)
        q1_pads = [p for fp_d in inspected["footprints"] if fp_d["ref"] == "Q1" for p in fp_d["pads"]]
        assert len(q1_pads) == 1
        assert q1_pads[0]["layer"] == "B.Cu"

        # 2. _pad_target_layer_index & _build_sparse_pad_contributions target B.Cu copper only
        copper_ids = [F_Cu, B_Cu]
        lid_to_idx = {F_Cu: 0, B_Cu: 1}
        assert headless_api._pad_target_layer_index(board, copper_ids, bcu_pad, lid_to_idx) == 1

        rows = cols = 40
        res = 0.5
        state = headless_api.build_geometry_state(
            board=board,
            copper_ids=copper_ids,
            rows=rows,
            cols=cols,
            x_min=0.0,
            y_min=0.0,
            res=res,
            settings={"ignore_traces": True, "ignore_polygons": True, "use_heatsink": False, "area_mode": "full"},
            via_factor=1300.0,
            pads_list=[bcu_pad],
        )
        assert not np.any(state.copper_mask[0])
        assert np.any(state.copper_mask[1])

        contribs = headless_api._build_sparse_pad_contributions(
            board, copper_ids, [bcu_pad], rows, cols, 0.0, 0.0, res, area_mask=state.area_mask
        )
        assert len(contribs) == 1
        assert contribs[0].indices.size > 0
        assert np.all(contribs[0].indices >= rows * cols)
        assert np.all(state.copper_mask.ravel()[contribs[0].indices])

        # 3. _extract_components_temperatures must read B.Cu layer, not F.Cu
        T = np.zeros((2, rows, cols), dtype=np.float64)
        T[0, :, :] = 25.0
        T[1, state.copper_mask[1]] = 85.0
        comps, _ = headless_api._extract_components_temperatures(
            T, board, ["F.Cu", "B.Cu"], 0.0, 0.0, res
        )
        assert comps["Q1"]["max_c"] == pytest.approx(85.0)
        assert comps["Q1"]["mean_c"] == pytest.approx(85.0)

        # 4. End-to-end headless run heats B.Cu above F.Cu
        sim = headless_api.run_headless_simulation(
            board,
            {"power_pads": {"Q1.1": 2.0}, "res": 1.0, "compute_engine": "legacy"},
            generate_plots=False,
            generate_html=False,
        )
        assert sim["status"] == "ok"
        layers_by_name = {item["name"]: item for item in sim["temperatures"]["layers"]}
        assert layers_by_name["B.Cu"]["max_c"] > layers_by_name["F.Cu"]["max_c"]

    def test_shaped_rotated_and_narrow_pads_align_100_percent_with_copper(
        self, sample_2layer_board_file, monkeypatch
    ):
        monkeypatch.setattr(headless_api.pcbnew, "PAD_SHAPE_RECT", 1, raising=False)
        monkeypatch.setattr(headless_api.pcbnew, "PAD_SHAPE_CIRCLE", 2, raising=False)
        monkeypatch.setattr(headless_api.pcbnew, "PAD_SHAPE_ROUNDRECT", 3, raising=False)

        # Rotated 45° bbox is larger than the rotated 4x1 mm rectangle
        diag_half = int(round(0.5 * (4.0 + 1.0) / np.sqrt(2.0) * 1e6))
        rotated_pad = _ShapeMockPad(
            position=VECTOR2I(10_000_000, 10_000_000),
            layer=F_Cu,
            layer_set=[F_Cu],
            shape=1,
            size=VECTOR2I(4_000_000, 1_000_000),
            orientation_deg=45.0,
            bbox=EDA_RECT(
                10_000_000 - diag_half,
                10_000_000 - diag_half,
                2 * diag_half,
                2 * diag_half,
            ),
            number="1",
        )
        circle_pad = _ShapeMockPad(
            position=VECTOR2I(20_000_000, 10_000_000),
            layer=F_Cu,
            layer_set=[F_Cu],
            shape=2,
            size=VECTOR2I(4_000_000, 4_000_000),
            bbox=EDA_RECT(18_000_000, 8_000_000, 4_000_000, 4_000_000),
            number="2",
        )
        roundrect_pad = _ShapeMockPad(
            position=VECTOR2I(30_000_000, 10_000_000),
            layer=F_Cu,
            layer_set=[F_Cu],
            shape=3,
            size=VECTOR2I(4_000_000, 4_000_000),
            corner_radius_nm=1_000_000,
            bbox=EDA_RECT(28_000_000, 8_000_000, 4_000_000, 4_000_000),
            number="3",
        )
        narrow_pad = _ShapeMockPad(
            position=VECTOR2I(10_250_000, 20_250_000),
            layer=F_Cu,
            layer_set=[F_Cu],
            shape=1,
            size=VECTOR2I(120_000, 120_000),
            bbox=EDA_RECT(10_190_000, 20_190_000, 120_000, 120_000),
            number="4",
        )
        pads = [rotated_pad, circle_pad, roundrect_pad, narrow_pad]
        board = MockBoard(
            filename=sample_2layer_board_file,
            footprints=[MockFootprint(reference="U1", pads=pads)],
            layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
        )
        copper_ids = [F_Cu, B_Cu]
        rows, cols, res = 60, 80, 0.5
        state = headless_api.build_geometry_state(
            board=board,
            copper_ids=copper_ids,
            rows=rows,
            cols=cols,
            x_min=0.0,
            y_min=0.0,
            res=res,
            settings={"ignore_traces": True, "ignore_polygons": True, "use_heatsink": False, "area_mode": "full"},
            via_factor=1300.0,
            pads_list=pads,
        )
        contribs = headless_api._build_sparse_pad_contributions(
            board, copper_ids, pads, rows, cols, 0.0, 0.0, res, area_mask=state.area_mask
        )
        flat_copper = state.copper_mask.ravel()
        for c in contribs:
            assert c.indices.size > 0
            assert np.all(flat_copper[c.indices]), "Power injected into non-copper FR4 cell"
            assert np.sum(c.weights) == pytest.approx(1.0)

        # Ensure corner of circle bbox (FR4) is NOT in circle_pad power indices
        circle_indices = set(contribs[1].indices.tolist())
        # Corner cell at (18.25 mm, 8.25 mm) -> col=36, row=16 is outside radius 2.0 from (20,10)
        corner_flat = 0 * (rows * cols) + 16 * cols + 36
        assert not flat_copper[corner_flat]
        assert corner_flat not in circle_indices

        # Ensure _extract_components_temperatures excludes FR4 corner cells
        T = np.full((2, rows, cols), 25.0, dtype=np.float64)
        T[0, state.copper_mask[0]] = 60.0
        T[0, 16, 36] = 150.0  # artificial hot FR4 corner outside circle pad
        board_circle_only = MockBoard(
            filename=sample_2layer_board_file,
            footprints=[MockFootprint(reference="C_CIRC", pads=[circle_pad])],
            layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
        )
        comps, _ = headless_api._extract_components_temperatures(
            T, board_circle_only, ["F.Cu", "B.Cu"], 0.0, 0.0, res
        )
        assert comps["C_CIRC"]["max_c"] == pytest.approx(60.0)

    def test_estimate_solver_cost_matches_thermal_plugin_across_modes(self, monkeypatch):
        """Headless and GUI cost estimators share exact calibrated v4 RAM and runtime bounds."""
        import ThermalSim.thermal_plugin as plugin_mod

        cases = [
            (True, True, 6_000_000, {"compute_engine": "auto", "mesh_mode": "uniform"}, (330, 510, "Moderate")),
            (True, True, 6_000_000, {"compute_engine": "auto", "mesh_mode": "adaptive"}, (330, 510, "Moderate")),
            (True, True, 6_000_000, {"compute_engine": "auto", "mesh_mode": "auto"}, (330, 510, "Moderate")),
            (True, True, 1_000_000, {"compute_engine": "auto", "mesh_mode": "auto"}, (55, 85, "Fast")),
            (True, True, 3_000_000, {"compute_engine": "auto", "mesh_mode": "auto"}, (165, 255, "Moderate")),
            (True, True, 10_500_000, {"compute_engine": "auto", "mesh_mode": "uniform"}, (578, 893, "Slow")),
            (True, True, 25_600_000, {"compute_engine": "auto", "mesh_mode": "uniform"}, (1408, 2176, "Very slow")),
            (True, True, 10_000_000, {"compute_engine": "auto", "current_enabled": True}, (850, 1300, "Slow")),
            (True, False, 6_000_000, {"compute_engine": "auto", "mesh_mode": "uniform"}, (780, 1320, "Slow")),
            (False, False, 6_000_000, {"compute_engine": "fast_native", "mesh_mode": "uniform"}, (660, 1140, "Slow")),
            (True, True, 40_000, {"compute_engine": "auto"}, (3, 4, "Fast")),
            (True, True, 40_000, {"compute_engine": "legacy"}, (3, 4, "Fast")),
        ]
        for has_mg, has_compact, nodes, settings, expected in cases:
            monkeypatch.setattr(headless_api, "HAS_NATIVE_MG", has_mg)
            monkeypatch.setattr(headless_api, "HAS_NATIVE_COMPACT", has_compact)
            monkeypatch.setattr(plugin_mod, "HAS_NATIVE_MG", has_mg)
            monkeypatch.setattr(plugin_mod, "HAS_NATIVE_COMPACT", has_compact)
            h_res = headless_api._estimate_solver_cost(nodes, settings)
            p_res = plugin_mod._estimate_solver_cost(nodes, settings)
            assert h_res == expected
            assert p_res == h_res

    def test_fast_engine_preserves_auto_time_stepping(self, sample_2layer_board_file, monkeypatch):
        """Fast engine passes time_stepping='auto' through without forcing 'uniform'."""
        board = _make_board(sample_2layer_board_file, with_eco1=False)
        captured_configs = []

        def spy_mf(config, op, C, Q, b, hA, *args, **kwargs):
            captured_configs.append(config.time_stepping)
            return SolverResult(
                T=np.full((op.layer_count, op.rows, op.cols), 30.0),
                aborted=False,
                k_norm_info={},
                step_counter=1,
                total_solve_time=0.01,
                total_factor_time=0.0,
                factor_count=0,
                snapshot_stats=[],
                snapshot_files=[],
                phase_metrics=[],
                balance_history=[],
            )

        monkeypatch.setattr(headless_api, "run_simulation_matrix_free", spy_mf)
        res = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0},
                "time": 10.0,
                "res": 2.0,
                "compute_engine": "fast_native",
                "mesh_mode": "uniform",
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "ok"
        assert captured_configs == ["auto"]


class TestV048ConvectionAndViaSettings:
    """Tests for v0.4.8 h_conv_bottom, via_plating_um, via_fill, and 3D via_map routing."""

    def test_normalize_and_validate_convection_and_via_fields(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)

        # Default normalization: h_conv_bottom inherits h_conv; via defaults to 25 um / plated
        norm_default = headless_api.normalize_job_config({"h_conv": 18.0})
        assert norm_default["h_conv"] == pytest.approx(18.0)
        assert norm_default["h_conv_bottom"] == pytest.approx(18.0)
        assert norm_default["via_plating_um"] == pytest.approx(25.0)
        assert norm_default["via_fill"] == "plated"

        # Explicit copper_filled alias & zero convection allowed
        norm_cu = headless_api.normalize_job_config({
            "h_conv": 0.0,
            "h_conv_bottom": 5.0,
            "via_plating_um": 35.0,
            "via_fill": "copper_filled",
        })
        assert norm_cu["h_conv"] == pytest.approx(0.0)
        assert norm_cu["h_conv_bottom"] == pytest.approx(5.0)
        assert norm_cu["via_plating_um"] == pytest.approx(35.0)
        assert norm_cu["via_fill"] == "copper"

        v_ok = headless_api.validate_job(board, {
            "power_pads": {"U1.EP": 1.0},
            "h_conv": 0.0,
            "h_conv_bottom": 0.0,
            "via_plating_um": 30.0,
            "via_fill": "copper",
        })
        assert v_ok["valid"] is True

        v_bad_bot = headless_api.validate_job(board, {
            "power_pads": {"U1.EP": 1.0},
            "h_conv_bottom": -1.0,
        })
        assert v_bad_bot["valid"] is False
        assert any(e["target"] == "h_conv_bottom" for e in v_bad_bot["errors"])

        v_bad_plating = headless_api.validate_job(board, {
            "power_pads": {"U1.EP": 1.0},
            "via_plating_um": 2.0,
        })
        assert v_bad_plating["valid"] is False
        assert any(e["target"] == "via_plating_um" for e in v_bad_plating["errors"])

    def test_geometry_context_key_changes_with_via_settings(self):
        from ThermalSim.workflow import GridEstimate

        grid = GridEstimate(0.5, 0.5, 0.0, 0.0, 20, 20, 40, 40, 2, False, False, 3000000, 2550000)
        k1 = headless_api._build_geometry_context_key(grid, {"via_plating_um": 25.0, "via_fill": "plated"})
        k2 = headless_api._build_geometry_context_key(grid, {"via_plating_um": 35.0, "via_fill": "plated"})
        k3 = headless_api._build_geometry_context_key(grid, {"via_plating_um": 25.0, "via_fill": "copper"})
        assert len({k1, k2, k3}) == 3

    def test_job_schema_accepts_v048_fields(self):
        jsonschema = pytest.importorskip("jsonschema")
        schema_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "schema",
            "job.schema.json",
        )
        with open(schema_path, "r", encoding="utf-8") as handle:
            schema = json.load(handle)

        job = {
            "power_pads": {"U1.EP": 2.0},
            "h_conv": 0.0,
            "h_conv_bottom": 12.5,
            "via_plating_um": 35.0,
            "via_fill": "copper",
        }
        jsonschema.validate(instance=job, schema=schema)

    def test_custom_stackup_override_normalize_and_validate(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        norm = headless_api.normalize_job_config({
            "power_pads": {"U1.EP": 1.0},
            "stackup_override_enabled": True,
            "stackup_copper_um": [70, 70],
            "stackup_dielectric_gaps_um": [1460],
        })
        assert norm["stackup_override_enabled"] is True
        assert norm["stackup_copper_um"] == [70.0, 70.0]
        assert norm["stackup_dielectric_gaps_um"] == [1460.0]

        v_ok = headless_api.validate_job(board, norm)
        assert v_ok["valid"] is True

        v_bad_cu = headless_api.validate_job(board, {
            "power_pads": {"U1.EP": 1.0},
            "stackup_override_enabled": True,
            "stackup_copper_um": [70.0],
        })
        assert v_bad_cu["valid"] is False
        assert any(e["target"] == "stackup_copper_um" for e in v_bad_cu["errors"])

        v_bad_gap = headless_api.validate_job(board, {
            "power_pads": {"U1.EP": 1.0},
            "stackup_override_enabled": True,
            "stackup_copper_um": [70.0, 70.0],
            "stackup_dielectric_gaps_um": [-10.0],
        })
        assert v_bad_gap["valid"] is False
        assert any(e["target"] == "stackup_dielectric_gaps_um" for e in v_bad_gap["errors"])

    def test_headless_via_map_3d_bypasses_compact_operator_and_records_k_norm(
        self, sample_4layer_board_file, monkeypatch
    ):
        from tests.mocks.pcbnew_mock import In1_Cu, In2_Cu, MockVia

        board = _make_board(sample_4layer_board_file, with_eco1=False)
        blind_via = MockVia(
            bbox=EDA_RECT(12_000_000, 12_000_000, 600_000, 600_000),
            layers=[F_Cu, In1_Cu],
            net_code=2,
            net_name="GND",
        )
        board._tracks.append(blind_via)

        monkeypatch.setattr(
            headless_api,
            "_resolve_layers_and_stackup",
            lambda _b: ([F_Cu, In1_Cu, In2_Cu, B_Cu], ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], {}),
        )

        called = {"structured": 0, "compact": 0}
        orig_structured = headless_api.build_structured_operator

        def spy_structured(*args, **kwargs):
            called["structured"] += 1
            assert np.asarray(args[10]).ndim == 3
            return orig_structured(*args, **kwargs)

        def spy_compact(*args, **kwargs):
            called["compact"] += 1
            raise AssertionError("Compact operator must not be used when via_map_3d is present")

        monkeypatch.setattr(headless_api, "build_structured_operator", spy_structured)
        monkeypatch.setattr(headless_api, "_ORIG_BUILD_STRUCTURED_OPERATOR", spy_structured)
        # Exercise 3D via fallback with a pre-indexed native library.
        monkeypatch.setattr(headless_api, "INDEXED_AVAILABLE", False)
        monkeypatch.setattr(headless_api, "build_compact_structured_operator", spy_compact)

        captured_k_norm = {}
        orig_summary = headless_api.build_semantic_summary

        def spy_summary(*args, **kwargs):
            res_obj = kwargs["result"]
            captured_k_norm.update(res_obj.k_norm_info)
            return orig_summary(*args, **kwargs)

        monkeypatch.setattr(headless_api, "build_semantic_summary", spy_summary)

        res = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 1.0},
                "res": 2.0,
                "steady_state": True,
                "compute_engine": "fast_native",
                "h_conv": 15.0,
                "h_conv_bottom": 3.0,
                "via_plating_um": 35.0,
                "via_fill": "copper",
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "ok"
        assert called["structured"] == 1
        assert called["compact"] == 0
        assert captured_k_norm["h_top"] == pytest.approx(15.0)
        assert captured_k_norm["h_air_bottom"] == pytest.approx(3.0)
        assert captured_k_norm["via_plating_um"] == pytest.approx(35.0)
        assert captured_k_norm["via_fill"] == "copper"


class TestV049GapAndValidationFixes:
    """Tests for v0.4.9 ElectricalConfig gap_m wiring and job parameter validation."""

    def test_headless_passes_gap_m_to_electrical_config(self, monkeypatch):
        from ThermalSim.electrical_solver import ElectricalResult

        board = _make_board(None, with_eco1=False)
        captured_configs = []

        def spy_solve_electrical(b, terminals, config):
            captured_configs.append(config)
            n = len(config.copper_ids) * config.rows * config.cols
            return ElectricalResult(
                q_joule=np.zeros(n, dtype=np.float64),
                net_summaries=[],
                warnings=[],
                errors=[],
            )

        monkeypatch.setattr(headless_api, "solve_electrical_heating", spy_solve_electrical)

        res = headless_api.run_headless_simulation(
            board,
            {
                "thick": 0.8,
                "res": 2.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "current_enabled": True,
                "current_groups": [
                    {"name": "VIN", "pads": {"U1.1": 2.0, "C1.1": -2.0}},
                ],
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "ok"
        assert len(captured_configs) == 1
        assert captured_configs[0].gap_m is not None
        assert len(captured_configs[0].gap_m) == 1
        assert captured_configs[0].gap_m[0] == pytest.approx(0.73e-3, rel=1e-4)

    def test_validate_job_rejects_invalid_schema_bounds(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        invalid_cases = [
            ({"pad_th": 0.0}, "pad_th"),
            ({"pad_th": -0.5}, "pad_th"),
            ({"pad_k": 0.0}, "pad_k"),
            ({"pad_contact_factor": 0.01}, "pad_contact_factor"),
            ({"pad_contact_factor": 1.2}, "pad_contact_factor"),
            ({"heatsink_mass_g": -1.0}, "heatsink_mass_g"),
            ({"heatsink_material": "custom", "heatsink_cp_j_kgk": 0.0}, "heatsink_cp_j_kgk"),
            ({"thick": 0.0}, "thick"),
            ({"power_scale": -0.1}, "power_scale"),
            ({"pad_dist_mm": -5.0}, "pad_dist_mm"),
            ({"grid_node_budget": 999}, "grid_node_budget"),
            ({"grid_node_budget": 400_000_001}, "grid_node_budget"),
        ]
        for overrides, expected_target in invalid_cases:
            cfg = {"power_pads": {"U1.EP": 1.0}, **overrides}
            res = headless_api.validate_job(board, cfg)
            assert res["valid"] is False, f"Expected invalid for {overrides}"
            assert any(
                e["code"] == "INVALID_PARAMETER" and e["target"] == expected_target
                for e in res["errors"]
            ), f"Expected target {expected_target} in {res['errors']}"

        # Boundary values allowed by schema
        for valid_overrides in (
            {"pad_contact_factor": 0.05},
            {"pad_contact_factor": 1.0},
            {"heatsink_mass_g": 0.0},
            {"pad_dist_mm": 0.0},
            {"grid_detail_level": "custom", "grid_node_budget": 400_000_000},
        ):
            res = headless_api.validate_job(board, {"power_pads": {"U1.EP": 1.0}, **valid_overrides})
            assert res["valid"] is True, f"Expected valid for {valid_overrides}: {res['errors']}"


class TestV050CurrentFlowsAndElectroThermal:
    """Tests for v0.5.0 current_flows resolution, EquipotentialBus, electro-thermal coupling, and schemas."""

    @staticmethod
    def _make_1to2_board(sample_2layer_board_file=None):
        """Build a 2-layer board with 1 source pad (J1.1) feeding 2 asymmetric sink pads (U1.1, U2.1)."""
        j1_1 = MockPad(
            position=VECTOR2I(10_000_000, 10_000_000),
            layer=F_Cu,
            bbox=EDA_RECT(9_000_000, 9_000_000, 2_000_000, 2_000_000),
            net_code=1,
            net_name="VIN",
            number="1",
        )
        u1_1 = MockPad(
            position=VECTOR2I(18_000_000, 10_000_000),
            layer=F_Cu,
            bbox=EDA_RECT(17_000_000, 9_000_000, 2_000_000, 2_000_000),
            net_code=1,
            net_name="VIN",
            number="1",
        )
        u2_1 = MockPad(
            position=VECTOR2I(36_000_000, 10_000_000),
            layer=F_Cu,
            bbox=EDA_RECT(35_000_000, 9_000_000, 2_000_000, 2_000_000),
            net_code=1,
            net_name="VIN",
            number="1",
        )
        u3_1 = MockPad(
            position=VECTOR2I(20_000_000, 25_000_000),
            layer=F_Cu,
            bbox=EDA_RECT(19_000_000, 24_000_000, 2_000_000, 2_000_000),
            net_code=2,
            net_name="GND",
            number="1",
        )
        tracks = [
            MockTrack(
                layer=F_Cu,
                bbox=EDA_RECT(10_000_000, 9_500_000, 26_000_000, 1_000_000),
                start=VECTOR2I(10_000_000, 10_000_000),
                end=VECTOR2I(36_000_000, 10_000_000),
                width=1_000_000,
                net_code=1,
                net_name="VIN",
            ),
        ]
        return MockBoard(
            filename=sample_2layer_board_file or "",
            footprints=[
                MockFootprint(reference="J1", pads=[j1_1]),
                MockFootprint(reference="U1", pads=[u1_1]),
                MockFootprint(reference="U2", pads=[u2_1]),
                MockFootprint(reference="U3", pads=[u3_1]),
            ],
            tracks=tracks,
            zones=[],
            drawings=[],
            layer_names={F_Cu: "F.Cu", B_Cu: "B.Cu"},
        )

    def test_compact_1toN_fixed_and_equipotential_bus_validation_and_run(
        self, sample_2layer_board_file, tmp_path
    ):
        try:
            import jsonschema
        except ImportError:
            jsonschema = None

        board = self._make_1to2_board(sample_2layer_board_file)

        # 1. Compact fixed sink dict auto-balances source J1.1 to +9A
        cfg_fixed = {
            "res": 2.0,
            "steady_state": True,
            "compute_engine": "legacy",
            "current_enabled": True,
            "current_flows": [
                {"from": ["J1.1"], "to": {"U1.1": 4.0, "U2.1": 5.0}},
            ],
        }
        val_fixed = headless_api.validate_job(board, cfg_fixed)
        assert val_fixed["valid"] is True
        by_name = {t["name"]: t["current_a"] for t in val_fixed["resolved_current_terminals"]}
        assert by_name["J1.1"] == pytest.approx(9.0)
        assert by_name["U1.1"] == pytest.approx(-4.0)
        assert by_name["U2.1"] == pytest.approx(-5.0)

        # 2. Compact equipotential bus flow: J1.1 -> [U1.1, U2.1] at 12A
        cfg_bus = {
            "res": 1.0,
            "steady_state": True,
            "compute_engine": "legacy",
            "current_enabled": True,
            "current_flows": [
                {
                    "name": "MainBus",
                    "from": ["J1.1"],
                    "to": ["U1.1", "U2.1"],
                    "current_a": 12.0,
                    "to_sharing": "equipotential",
                },
            ],
        }
        schema_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "schema",
        )
        with open(os.path.join(schema_dir, "job.schema.json"), "r", encoding="utf-8") as fh:
            job_schema = json.load(fh)
        with open(os.path.join(schema_dir, "summary.schema.json"), "r", encoding="utf-8") as fh:
            summary_schema = json.load(fh)
        if jsonschema is not None:
            jsonschema.validate(cfg_bus, job_schema)

        val_bus = headless_api.validate_job(board, cfg_bus)
        assert val_bus["valid"] is True
        assert len(val_bus["resolved_equipotential_buses"]) == 1
        assert val_bus["resolved_equipotential_buses"][0]["total_current_a"] == pytest.approx(-12.0)

        out_dir = tmp_path / "bus_run"
        res = headless_api.run_headless_simulation(
            board,
            cfg_bus,
            out_dir=out_dir,
            generate_plots=True,
            generate_html=True,
        )
        assert res["status"] == "ok"
        assert res["electrical"] is not None
        assert res["electrical"]["total_loss_w"] > 0.0
        assert res["electrical"]["electro_thermal_passes"] >= 1
        assert res["artifacts"]["current_density_png"] is not None
        assert os.path.isfile(res["artifacts"]["current_density_png"])
        assert os.path.basename(res["artifacts"]["current_density_png"]) == "current_density.png"

        # Shorter path U1.1 must carry more current magnitude than longer path U2.1
        net0 = res["electrical"]["nets"][0]
        assert "current_density_a_mm2" not in net0
        diag_by_name = {d["name"]: d for d in net0["terminal_diagnostics"]}
        assert abs(diag_by_name["U1.1"]["current_a"]) > abs(diag_by_name["U2.1"]["current_a"])
        assert diag_by_name["U1.1"]["bus_name"] == "MainBus (To)"

        with open(res["artifacts"]["report_html"], "r", encoding="utf-8") as fh:
            html_text = fh.read()
        assert "current_density.png" in html_text
        assert "Terminal Current Sharing &amp; Voltage" in html_text
        assert "Top Vias by Current" in html_text
        if jsonschema is not None:
            jsonschema.validate(res, summary_schema)

        # 3. Net mismatch error
        bad_net = headless_api.validate_job(board, {
            "current_enabled": True,
            "current_flows": [{"from": ["J1.1"], "to": {"U3.1": 5.0}}],
        })
        assert bad_net["valid"] is False
        assert any(e["code"] == "FLOW_NET_MISMATCH" for e in bad_net["errors"])

        # 4. Fixed/fixed imbalance error
        bad_bal = headless_api.validate_job(board, {
            "current_enabled": True,
            "current_flows": [{
                "from": {"J1.1": 8.0},
                "to": {"U1.1": 3.0, "U2.1": 3.0},
                "from_sharing": "fixed",
                "to_sharing": "fixed",
            }],
        })
        assert bad_bal["valid"] is False
        assert any(e["code"] == "CURRENT_UNBALANCED" for e in bad_bal["errors"])

    def test_electro_thermal_coupling_2_pass_and_runaway_warning(self, monkeypatch):
        from ThermalSim.electrical_solver import ElectricalNetSummary, ElectricalResult

        board = _make_board(None, with_eco1=False)
        solve_calls = []

        def spy_solve_electrical(b, terminals, config, equipotential_buses=None, temperature_field=None):
            solve_calls.append(temperature_field)
            n = len(config.copper_ids) * config.rows * config.cols
            q = np.zeros(n, dtype=np.float64)
            if temperature_field is None:
                loss = 2.0
            else:
                # Simulate > 50% rise on pass 2 and quick convergence on pass 3
                t_max = float(np.max(temperature_field))
                loss = 3.5 if len(solve_calls) == 2 else 3.51
                assert t_max > 30.0
            q[0] = loss
            return ElectricalResult(
                q_joule=q,
                net_summaries=[ElectricalNetSummary(
                    net_key="net:1",
                    net_name="VIN",
                    terminal_count=2,
                    total_current_a=5.0,
                    total_abs_current_a=10.0,
                    total_loss_w=loss,
                    max_node_power_w=loss,
                    connected_component_count=1,
                    source_current_a=5.0,
                    sink_current_a=5.0,
                    current_balance_a=0.0,
                    effective_resistance_ohm=loss / 25.0,
                    equivalent_voltage_drop_v=loss / 5.0,
                    pad_resistance_ohm=loss / 25.0,
                    copper_cell_count=10,
                    edge_count=10,
                    via_edge_count=0,
                )],
                warnings=[],
                errors=[],
            )

        monkeypatch.setattr(headless_api, "solve_electrical_heating", spy_solve_electrical)

        res = headless_api.run_headless_simulation(
            board,
            {
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "current_enabled": True,
                "electro_thermal_coupling": True,
                "current_flows": [{"from": ["U1.1"], "to": {"C1.1": 5.0}}],
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "ok"
        assert len(solve_calls) == 3  # Pass 1 (None), Pass 2 (T1), Pass 3 (T2 -> converged <=2%)
        el = res["electrical"]
        assert el["electro_thermal_passes"] == 3
        assert el["initial_loss_w"] == pytest.approx(2.0)
        assert el["coupled_loss_w"] == pytest.approx(3.51)
        assert any("50%" in w or "runaway" in w.lower() for w in el["warnings"])
        assert any(w.get("code") == "ELECTRO_THERMAL_RUNAWAY_RISK" for w in res["warnings"])

        # Disabled electro_thermal_coupling runs only 1 pass
        solve_calls.clear()
        res_off = headless_api.run_headless_simulation(
            board,
            {
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "current_enabled": True,
                "electro_thermal_coupling": False,
                "current_flows": [{"from": ["U1.1"], "to": {"C1.1": 5.0}}],
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res_off["status"] == "ok"
        assert len(solve_calls) == 1
        assert res_off["electrical"]["electro_thermal_passes"] == 1


class TestV051PadRthAndElectricalSerialization:
    """Tests for v0.5.1 pad_rth metrics, self_rth solves, P99/via/share_pct serialization, and schemas."""

    def test_pad_rth_single_multi_heatsink_matrix_free_and_transient(
        self, sample_2layer_board_file, tmp_path
    ):
        try:
            import jsonschema
        except ImportError:
            jsonschema = None

        board = _make_board(sample_2layer_board_file, with_eco1=True)
        schema_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "schema",
        )
        with open(os.path.join(schema_dir, "job.schema.json"), "r", encoding="utf-8") as fh:
            job_schema = json.load(fh)
        with open(os.path.join(schema_dir, "summary.schema.json"), "r", encoding="utf-8") as fh:
            summary_schema = json.load(fh)

        # 1. Single-pad steady-state: rth_self_k_w == rth_eff_k_w at zero extra cost
        res_single = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
            },
            out_dir=tmp_path / "single",
            generate_plots=False,
            generate_html=False,
        )
        assert res_single["status"] == "ok"
        assert len(res_single["pad_rth"]) == 1
        p0 = res_single["pad_rth"][0]
        u1_name = p0["name"]
        assert p0["metric_kind"] == "R_th"
        assert p0["is_isolated"] is True
        assert p0["rth_self_k_w"] == pytest.approx(p0["rth_eff_k_w"])
        assert p0["coupling_delta_t_c"] == pytest.approx(0.0)
        if jsonschema is not None:
            jsonschema.validate(res_single, summary_schema)

        # 2. Multi-pad steady-state with compute_self_rth: exact isolated self_rth matches single-pad run
        res_multi = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0, "C1.1": 1.5},
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "compute_self_rth": True,
            },
            out_dir=tmp_path / "multi",
            generate_plots=False,
            generate_html=False,
        )
        assert res_multi["status"] == "ok"
        assert len(res_multi["pad_rth"]) == 2
        by_name = {item["name"]: item for item in res_multi["pad_rth"]}
        u1_row = by_name[u1_name]
        assert u1_row["is_isolated"] is False
        assert u1_row["rth_self_k_w"] == pytest.approx(p0["rth_self_k_w"], rel=1e-3)
        assert u1_row["rth_eff_k_w"] > u1_row["rth_self_k_w"]
        assert u1_row["coupling_delta_t_c"] > 0.0
        if jsonschema is not None:
            jsonschema.validate(res_multi, summary_schema)

        # 3. Multi-pad steady-state with dynamic heatsink: rth_to_sink_k_w + exact Sherman-Morrison rth_self_k_w
        res_hs_single = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "use_heatsink": True,
                "pad_sink_mode": "heatsink",
                "heatsink_rth_kw": 4.0,
            },
            generate_plots=False,
            generate_html=False,
        )
        res_hs_multi = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0, "C1.1": 1.5},
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "compute_self_rth": True,
                "use_heatsink": True,
                "pad_sink_mode": "heatsink",
                "heatsink_rth_kw": 4.0,
            },
            generate_plots=False,
            generate_html=False,
        )
        hs_single_row = res_hs_single["pad_rth"][0]
        hs_multi_u1 = {i["name"]: i for i in res_hs_multi["pad_rth"]}[u1_name]
        assert hs_multi_u1["rth_to_sink_k_w"] is not None
        assert hs_multi_u1["rth_self_k_w"] == pytest.approx(hs_single_row["rth_self_k_w"], rel=1e-3)

        # 4. Matrix-free steady-state: compute_self_rth=False omits rth_self_k_w, True computes it
        cfg_mf_off = {
            "power_pads": {"U1.EP": 2.0, "C1.1": 1.5},
            "res": 2.0,
            "amb": 25.0,
            "steady_state": True,
            "compute_engine": "fast_native",
            "compute_self_rth": False,
        }
        if jsonschema is not None:
            jsonschema.validate(cfg_mf_off, job_schema)
        res_mf_off = headless_api.run_headless_simulation(
            board, cfg_mf_off, generate_plots=False, generate_html=False
        )
        assert all(row["rth_self_k_w"] is None for row in res_mf_off["pad_rth"])

        cfg_mf_on = {**cfg_mf_off, "compute_self_rth": True}
        if jsonschema is not None:
            jsonschema.validate(cfg_mf_on, job_schema)
        res_mf_on = headless_api.run_headless_simulation(
            board, cfg_mf_on, generate_plots=False, generate_html=False
        )
        mf_u1 = {i["name"]: i for i in res_mf_on["pad_rth"]}[u1_name]
        assert mf_u1["rth_self_k_w"] == pytest.approx(p0["rth_self_k_w"], rel=1e-3)

        # 5. Transient run reports Z_th(t)
        res_tr = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "amb": 25.0,
                "steady_state": False,
                "time": 1.0,
                "compute_engine": "legacy",
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res_tr["pad_rth"][0]["metric_kind"] == "Z_th(t)"
        if jsonschema is not None:
            jsonschema.validate(res_tr, summary_schema)

    def test_electrical_p99_via_density_share_pct_and_viz_forwarding(
        self, sample_2layer_board_file, tmp_path, monkeypatch
    ):
        try:
            import jsonschema
        except ImportError:
            jsonschema = None
        from ThermalSim.electrical_solver import (
            ElectricalNetSummary,
            ElectricalResult,
            ElectricalTerminalDiagnostics,
            ElectricalViaDiagnostics,
        )
        from ThermalSim import visualization, thermal_report

        board = _make_board(sample_2layer_board_file, with_eco1=False)
        captured = {}

        def fake_solve_electrical(b, terminals, config, **kwargs):
            n = len(config.copper_ids) * config.rows * config.cols
            q = np.zeros(n, dtype=np.float64)
            q[0] = 0.5
            j_map = np.zeros((len(config.copper_ids), config.rows, config.cols), dtype=np.float32)
            j_map[0, 1, 1] = 25.0
            return ElectricalResult(
                q_joule=q,
                net_summaries=[
                    ElectricalNetSummary(
                        net_key="net:1",
                        net_name="VIN",
                        terminal_count=2,
                        total_current_a=5.0,
                        total_abs_current_a=10.0,
                        total_loss_w=0.5,
                        max_node_power_w=0.5,
                        connected_component_count=1,
                        source_current_a=5.0,
                        sink_current_a=5.0,
                        current_balance_a=0.0,
                        effective_resistance_ohm=0.02,
                        equivalent_voltage_drop_v=0.1,
                        copper_cell_count=12,
                        edge_count=14,
                        via_edge_count=1,
                        terminal_diagnostics=[
                            ElectricalTerminalDiagnostics(
                                name="U1.1",
                                net_name="VIN",
                                current_a=5.0,
                                layer="F.Cu",
                                x_mm=10.0,
                                y_mm=10.0,
                                bbox_mm=(9.0, 9.0, 11.0, 11.0),
                                cell_count=2,
                                share_pct=100.0,
                            ),
                            ElectricalTerminalDiagnostics(
                                name="C1.1",
                                net_name="VIN",
                                current_a=-5.0,
                                layer="F.Cu",
                                x_mm=35.0,
                                y_mm=35.0,
                                bbox_mm=(34.5, 34.5, 35.5, 35.5),
                                cell_count=1,
                                share_pct=62.5,
                            ),
                        ],
                        top_vias=[
                            ElectricalViaDiagnostics(
                                net_name="VIN",
                                x_mm=20.0,
                                y_mm=10.0,
                                drill_mm=0.3,
                                layers="F.Cu-B.Cu",
                                current_a=3.2,
                                power_w=0.04,
                                current_density_a_mm2=135.8,
                            )
                        ],
                        max_via_current_a=3.2,
                        max_current_density_a_mm2=42.0,
                        p99_current_density_a_mm2=24.5,
                    )
                ],
                warnings=[],
                errors=[],
                current_density_map=j_map,
            )

        orig_save_j = visualization.save_current_density_map
        orig_save_q = visualization.save_joule_loss_map
        orig_payload = visualization.build_interactive_heatmap_payload
        orig_report = thermal_report.write_html_report

        def spy_save_j(*args, **kwargs):
            captured["j_copper_mask"] = kwargs.get("copper_mask")
            return orig_save_j(*args, **kwargs)

        def spy_save_q(*args, **kwargs):
            captured["q_copper_mask"] = kwargs.get("copper_mask")
            return orig_save_q(*args, **kwargs)

        def spy_payload(*args, **kwargs):
            captured["payload_cd"] = kwargs.get("current_density_map")
            captured["payload_q"] = kwargs.get("joule_loss_map")
            return orig_payload(*args, **kwargs)

        def spy_report(*args, **kwargs):
            captured["report_pad_rth"] = kwargs.get("pad_rth_metrics")
            return orig_report(*args, **kwargs)

        monkeypatch.setattr(headless_api, "solve_electrical_heating", fake_solve_electrical)
        monkeypatch.setattr(visualization, "save_current_density_map", spy_save_j)
        monkeypatch.setattr(visualization, "save_joule_loss_map", spy_save_q)
        monkeypatch.setattr(visualization, "build_interactive_heatmap_payload", spy_payload)
        monkeypatch.setattr(thermal_report, "write_html_report", spy_report)

        res = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 1.0},
                "res": 2.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "current_enabled": True,
                "electro_thermal_coupling": False,
                "current_flows": [{"from": ["U1.1"], "to": {"C1.1": 5.0}}],
            },
            out_dir=tmp_path / "run_el",
            generate_plots=True,
            generate_html=True,
        )
        assert res["status"] == "ok"
        net0 = res["electrical"]["nets"][0]
        assert net0["p99_current_density_a_mm2"] == pytest.approx(24.5)
        assert net0["top_vias"][0]["current_density_a_mm2"] == pytest.approx(135.8)
        assert net0["terminal_diagnostics"][1]["share_pct"] == pytest.approx(62.5)
        assert "current_density_a_mm2" not in net0

        assert captured["j_copper_mask"] is not None
        assert captured["q_copper_mask"] is not None
        assert captured["payload_cd"] is not None
        assert captured["payload_q"] is not None and captured["payload_q"].ndim == 3
        assert len(captured["report_pad_rth"]) == 1

        schema_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "schema",
        )
        with open(os.path.join(schema_dir, "summary.schema.json"), "r", encoding="utf-8") as fh:
            summary_schema = json.load(fh)
        if jsonschema is not None:
            jsonschema.validate(res, summary_schema)


class TestV052HeatsinkRthSplitAndElectricalDiagnostics:
    """Tests for v0.5.2 heatsink_mask/layer_count forwarding, TIM split, and peak_gap/layer_diagnostics."""

    def test_housing_cooled_pad_rth_forwarding_and_summary_schema(
        self, sample_2layer_board_file, tmp_path, monkeypatch
    ):
        try:
            import jsonschema
        except ImportError:
            jsonschema = None
        from ThermalSim import thermal_report

        board_eco = _make_board(sample_2layer_board_file, with_eco1=True)
        captured = {"calls": []}
        orig_report = thermal_report.write_html_report

        def fake_compute_pad_rth_metrics(*args, **kwargs):
            captured["calls"].append(kwargs)
            return [
                {
                    "name": "U1.EP",
                    "power_w": 2.0,
                    "power_label": "2.000 W",
                    "t_avg_c": 65.0,
                    "t_max_c": 68.0,
                    "delta_t_avg_c": 40.0,
                    "delta_t_max_c": 43.0,
                    "rth_eff_k_w": 20.0,
                    "rth_peak_k_w": 21.5,
                    "rth_to_sink_k_w": 15.0,
                    "t_bottom_avg_c": 55.0,
                    "tim_coverage_pct": 100.0,
                    "rth_top_to_bottom_k_w": 5.0,
                    "rth_tim_k_w": 10.0,
                    "rth_self_k_w": 20.0,
                    "coupling_delta_t_c": 0.0,
                    "metric_kind": "R_th",
                    "is_isolated": True,
                }
            ]

        def spy_report(*args, **kwargs):
            captured["report_pad_rth"] = kwargs.get("pad_rth_metrics")
            return orig_report(*args, **kwargs)

        monkeypatch.setattr(headless_api, "compute_pad_rth_metrics", fake_compute_pad_rth_metrics)
        monkeypatch.setattr(thermal_report, "write_html_report", spy_report)

        res_hs = headless_api.run_headless_simulation(
            board_eco,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "use_heatsink": True,
                "pad_sink_mode": "fixed",
                "pad_sink_temp_c": 35.0,
                "pad_sink_temp_use_ambient": False,
            },
            out_dir=tmp_path / "hs_on",
            generate_plots=False,
            generate_html=True,
        )
        assert res_hs["status"] == "ok"
        assert len(captured["calls"]) == 1
        kw_hs = captured["calls"][0]
        assert kw_hs["layer_count"] == 2
        assert kw_hs["heatsink_mask"] is not None
        assert np.any(kw_hs["heatsink_mask"])

        p0 = res_hs["pad_rth"][0]
        assert p0["t_bottom_avg_c"] == pytest.approx(55.0)
        assert p0["tim_coverage_pct"] == pytest.approx(100.0)
        assert p0["rth_top_to_bottom_k_w"] == pytest.approx(5.0)
        assert p0["rth_tim_k_w"] == pytest.approx(10.0)
        assert captured["report_pad_rth"][0]["rth_top_to_bottom_k_w"] == pytest.approx(5.0)
        assert captured["report_pad_rth"][0]["rth_tim_k_w"] == pytest.approx(10.0)

        # HTML report should render the TIM split columns when forwarded
        html_text = (tmp_path / "hs_on" / "thermal_report.html").read_text(encoding="utf-8")
        assert "Top→Bot" in html_text
        assert "5.000 K/W" in html_text
        assert "10.000 K/W" in html_text

        schema_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "schema",
        )
        with open(os.path.join(schema_dir, "summary.schema.json"), "r", encoding="utf-8") as fh:
            summary_schema = json.load(fh)
        if jsonschema is not None:
            jsonschema.Draft202012Validator.check_schema(summary_schema)
            jsonschema.validate(res_hs, summary_schema)

        # Without heatsink, heatsink_mask must be None
        res_no_hs = headless_api.run_headless_simulation(
            board_eco,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "use_heatsink": False,
            },
            out_dir=tmp_path / "hs_off",
            generate_plots=False,
            generate_html=False,
        )
        assert res_no_hs["status"] == "ok"
        assert captured["calls"][1]["heatsink_mask"] is None
        assert captured["calls"][1]["layer_count"] == 2

    def test_housing_cooled_pad_rth_end_to_end_real_solver(
        self, sample_2layer_board_file, tmp_path
    ):
        try:
            import jsonschema
        except ImportError:
            jsonschema = None

        board_eco = _make_board(sample_2layer_board_file, with_eco1=True)
        res = headless_api.run_headless_simulation(
            board_eco,
            {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "use_heatsink": True,
                "pad_sink_mode": "fixed",
                "pad_sink_temp_use_ambient": True,
            },
            out_dir=tmp_path / "real_hs_e2e",
            generate_plots=False,
            generate_html=True,
        )
        assert res["status"] == "ok"
        p0 = res["pad_rth"][0]
        assert p0["t_bottom_avg_c"] is not None
        assert p0["tim_coverage_pct"] is not None and p0["tim_coverage_pct"] > 0.0
        assert p0["rth_top_to_bottom_k_w"] is not None and p0["rth_top_to_bottom_k_w"] >= 0.0
        assert p0["rth_tim_k_w"] is not None and p0["rth_tim_k_w"] > 0.0
        assert p0["rth_top_to_bottom_k_w"] + p0["rth_tim_k_w"] == pytest.approx(
            p0["rth_to_sink_k_w"], rel=1e-9
        )

        html_text = (tmp_path / "real_hs_e2e" / "thermal_report.html").read_text(encoding="utf-8")
        assert "R_th,Top→Bot" in html_text
        assert "R_th,TIM" in html_text

        schema_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "schema",
        )
        with open(os.path.join(schema_dir, "summary.schema.json"), "r", encoding="utf-8") as fh:
            summary_schema = json.load(fh)
        if jsonschema is not None:
            jsonschema.validate(res, summary_schema)

    def test_serialize_electrical_peak_gap_and_layer_diagnostics_json_safe(
        self, sample_2layer_board_file, tmp_path, monkeypatch
    ):
        from dataclasses import dataclass, field
        try:
            import jsonschema
        except ImportError:
            jsonschema = None
        import ThermalSim.electrical_solver as es_mod
        from ThermalSim.electrical_solver import (
            ElectricalNetSummary,
            ElectricalResult,
            ElectricalViaDiagnostics,
        )

        layer_diag_cls = getattr(es_mod, "ElectricalLayerDiagnostics", None)
        if layer_diag_cls is None:
            @dataclass
            class _FallbackLayerDiag:
                layer: str
                loss_w: float
                loss_share_pct: float
                p99_current_density_a_mm2: float
                max_current_density_a_mm2: float
                copper_cell_count: int
                is_via_vertical: bool = False

            layer_diag_cls = _FallbackLayerDiag

        if hasattr(ElectricalViaDiagnostics, "__dataclass_fields__") and "peak_gap" in ElectricalViaDiagnostics.__dataclass_fields__:
            via = ElectricalViaDiagnostics(
                net_name="VIN",
                x_mm=np.float64(15.0),
                y_mm=np.float64(10.0),
                drill_mm=np.float64(0.3),
                layers="F.Cu-B.Cu",
                current_a=np.float64(3.0),
                power_w=np.float64(0.025),
                current_density_a_mm2=np.float64(120.0),
                peak_gap="F.Cu -> B.Cu",
            )
        else:
            @dataclass
            class _ViaWithPeakGap(ElectricalViaDiagnostics):
                peak_gap: str = ""

            via = _ViaWithPeakGap(
                net_name="VIN",
                x_mm=np.float64(15.0),
                y_mm=np.float64(10.0),
                drill_mm=np.float64(0.3),
                layers="F.Cu-B.Cu",
                current_a=np.float64(3.0),
                power_w=np.float64(0.025),
                current_density_a_mm2=np.float64(120.0),
                peak_gap="F.Cu -> B.Cu",
            )

        @dataclass
        class _NetSummaryWithV052(ElectricalNetSummary):
            layer_diagnostics: list = field(default_factory=list)

        summary_obj = ElectricalNetSummary(
            net_key="net:1",
            net_name="VIN",
            terminal_count=2,
            total_current_a=5.0,
            total_abs_current_a=10.0,
            total_loss_w=0.4,
            max_node_power_w=0.1,
            connected_component_count=1,
            top_vias=[via],
            max_via_current_a=np.float64(3.0),
            max_current_density_a_mm2=np.float64(40.0),
            p99_current_density_a_mm2=np.float64(22.0),
        )
        if hasattr(summary_obj, "layer_diagnostics"):
            summary_obj.layer_diagnostics = [
                layer_diag_cls(
                    layer="F.Cu",
                    loss_w=np.float64(0.30),
                    loss_share_pct=np.float64(75.0),
                    p99_current_density_a_mm2=np.float64(20.0),
                    max_current_density_a_mm2=np.float64(40.0),
                    copper_cell_count=np.int64(120),
                    is_via_vertical=np.bool_(False),
                ),
                layer_diag_cls(
                    layer="Vias (vertical)",
                    loss_w=np.float64(0.10),
                    loss_share_pct=np.float64(25.0),
                    p99_current_density_a_mm2=np.float64(0.0),
                    max_current_density_a_mm2=np.float64(120.0),
                    copper_cell_count=np.int64(4),
                    is_via_vertical=np.bool_(True),
                ),
            ]
        else:
            summary_obj = _NetSummaryWithV052(
                net_key="net:1",
                net_name="VIN",
                terminal_count=2,
                total_current_a=5.0,
                total_abs_current_a=10.0,
                total_loss_w=0.4,
                max_node_power_w=0.1,
                connected_component_count=1,
                top_vias=[via],
                max_via_current_a=np.float64(3.0),
                max_current_density_a_mm2=np.float64(40.0),
                p99_current_density_a_mm2=np.float64(22.0),
                layer_diagnostics=[
                    layer_diag_cls(
                        layer="F.Cu",
                        loss_w=np.float64(0.30),
                        loss_share_pct=np.float64(75.0),
                        p99_current_density_a_mm2=np.float64(20.0),
                        max_current_density_a_mm2=np.float64(40.0),
                        copper_cell_count=np.int64(120),
                        is_via_vertical=np.bool_(False),
                    ),
                    layer_diag_cls(
                        layer="Vias (vertical)",
                        loss_w=np.float64(0.10),
                        loss_share_pct=np.float64(25.0),
                        p99_current_density_a_mm2=np.float64(0.0),
                        max_current_density_a_mm2=np.float64(120.0),
                        copper_cell_count=np.int64(4),
                        is_via_vertical=np.bool_(True),
                    ),
                ],
            )

        serialized = headless_api.serialize_electrical_net_summary(summary_obj)
        json.dumps(serialized)
        assert serialized["top_vias"][0]["peak_gap"] == "F.Cu -> B.Cu"
        assert len(serialized["layer_diagnostics"]) == 2
        row0 = serialized["layer_diagnostics"][0]
        row1 = serialized["layer_diagnostics"][1]
        assert type(row0["loss_w"]) is float
        assert type(row0["copper_cell_count"]) is int
        assert type(row1["is_via_vertical"]) is bool
        assert row1["is_via_vertical"] is True

        # End-to-end headless summary validation with peak_gap and layer_diagnostics
        board = _make_board(sample_2layer_board_file, with_eco1=False)

        def fake_solve_electrical(b, terminals, config, **kwargs):
            n = len(config.copper_ids) * config.rows * config.cols
            q = np.zeros(n, dtype=np.float64)
            q[0] = 0.4
            return ElectricalResult(
                q_joule=q,
                net_summaries=[summary_obj],
                warnings=[],
                errors=[],
            )

        monkeypatch.setattr(headless_api, "solve_electrical_heating", fake_solve_electrical)
        res = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 1.0},
                "res": 2.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "current_enabled": True,
                "electro_thermal_coupling": False,
                "current_flows": [{"from": ["U1.1"], "to": {"C1.1": 5.0}}],
            },
            out_dir=tmp_path / "run_v052_el",
            generate_plots=False,
            generate_html=True,
        )
        assert res["status"] == "ok"
        net0 = res["electrical"]["nets"][0]
        assert net0["top_vias"][0]["peak_gap"] == "F.Cu -> B.Cu"
        assert net0["layer_diagnostics"][0]["layer"] == "F.Cu"
        assert net0["layer_diagnostics"][1]["is_via_vertical"] is True

        schema_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "schema",
        )
        with open(os.path.join(schema_dir, "summary.schema.json"), "r", encoding="utf-8") as fh:
            summary_schema = json.load(fh)
        if jsonschema is not None:
            jsonschema.validate(res, summary_schema)


class TestV053CouplingBundleAndWarmStart:
    """Tests for v0.5.3 coupling-pass bundle reuse and initial_potentials forwarding."""

    def test_coupling_passes_forward_prepared_bundle_and_initial_potentials(self, monkeypatch):
        from ThermalSim.electrical_solver import ElectricalNetSummary, ElectricalResult

        board = _make_board(None, with_eco1=False)
        sentinel_bundle = object()
        pot_pass1 = {"net:1": np.array([0.1, 0.2], dtype=np.float64)}
        pot_pass2 = {"net:1": np.array([0.15, 0.25], dtype=np.float64)}
        pot_pass3 = {"net:1": np.array([0.16, 0.26], dtype=np.float64)}
        recorded_calls = []

        def spy_solve_electrical(
            b,
            terminals,
            config,
            equipotential_buses=None,
            temperature_field=None,
            prepared_bundle=None,
            initial_potentials=None,
        ):
            call_idx = len(recorded_calls) + 1
            recorded_calls.append({
                "call_idx": call_idx,
                "temperature_field": temperature_field,
                "prepared_bundle": prepared_bundle,
                "initial_potentials": initial_potentials,
            })
            n = len(config.copper_ids) * config.rows * config.cols
            q = np.zeros(n, dtype=np.float64)
            loss = {1: 2.0, 2: 2.4, 3: 2.41}[call_idx]
            q[0] = loss
            res_obj = ElectricalResult(
                q_joule=q,
                net_summaries=[ElectricalNetSummary(
                    net_key="net:1",
                    net_name="VIN",
                    terminal_count=2,
                    total_current_a=5.0,
                    total_abs_current_a=10.0,
                    total_loss_w=loss,
                    max_node_power_w=loss,
                    connected_component_count=1,
                    source_current_a=5.0,
                    sink_current_a=5.0,
                    current_balance_a=0.0,
                    effective_resistance_ohm=loss / 25.0,
                    equivalent_voltage_drop_v=loss / 5.0,
                    pad_resistance_ohm=loss / 25.0,
                    copper_cell_count=10,
                    edge_count=10,
                    via_edge_count=0,
                )],
                warnings=[],
                errors=[],
            )
            if call_idx == 1:
                res_obj.prepared_bundle = sentinel_bundle
                res_obj.potentials_by_net = pot_pass1
            elif call_idx == 2:
                # Keep prepared_bundle across pass 3 even if pass 2 omits it
                res_obj.prepared_bundle = None
                res_obj.potentials_by_net = pot_pass2
            else:
                res_obj.prepared_bundle = sentinel_bundle
                res_obj.potentials_by_net = pot_pass3
            return res_obj

        monkeypatch.setattr(headless_api, "solve_electrical_heating", spy_solve_electrical)

        res = headless_api.run_headless_simulation(
            board,
            {
                "res": 2.0,
                "amb": 25.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "current_enabled": True,
                "electro_thermal_coupling": True,
                "current_flows": [{"from": ["U1.1"], "to": {"C1.1": 5.0}}],
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "ok"
        assert len(recorded_calls) == 3

        # Pass 1: cold solve
        assert recorded_calls[0]["temperature_field"] is None
        assert recorded_calls[0]["prepared_bundle"] is None
        assert recorded_calls[0]["initial_potentials"] is None

        # Pass 2: receives Pass 1 prepared_bundle and potentials_by_net
        assert recorded_calls[1]["temperature_field"] is not None
        assert recorded_calls[1]["prepared_bundle"] is sentinel_bundle
        assert recorded_calls[1]["initial_potentials"] is pot_pass1

        # Pass 3: preserves prepared_bundle and refreshes initial_potentials from Pass 2
        assert recorded_calls[2]["temperature_field"] is not None
        assert recorded_calls[2]["prepared_bundle"] is sentinel_bundle
        assert recorded_calls[2]["initial_potentials"] is pot_pass2

        # Ensure JSON serialization remains intact (no non-JSON fields leaked into summary)
        json.dumps(res)

    def test_0_01mm_resolution_and_actionable_memory_error_handling(
        self, sample_2layer_board_file, tmp_path, monkeypatch
    ):
        """Headless validate/run accept 0.01 mm resolution and format MemoryError cleanly."""
        board = _make_board(sample_2layer_board_file, with_eco1=False)
        val = headless_api.validate_job(
            board,
            {
                "res": 0.01,
                "steady_state": True,
                "power_pads": {"U1.1": 1.0},
                "area_mode": "active",
                "area_margin_mm": 0.5,
            },
        )
        assert val["valid"] is True
        assert val["grid"]["requested_res_mm"] == pytest.approx(0.01)

        def boom(*args, **kwargs):
            raise MemoryError("Unable to allocate 357. MiB for an array with shape (93707920,)")

        monkeypatch.setattr(headless_api, "run_simulation_matrix_free", boom)
        res = headless_api.run_headless_simulation(
            board,
            {
                "res": 2.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "power_pads": {"U1.1": 1.0},
            },
            out_dir=tmp_path / "oom_out",
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "error"
        assert res["valid"] is False
        assert res["errors"][0]["code"] == "OUT_OF_MEMORY"
        msg = res["errors"][0]["message"]
        assert "Out of memory while simulating" in msg
        assert "Commit Limit" in msg or "paging file" in msg


class TestWave1ReviewFixes:
    """Regression tests for Wave 1 review fixes (#1a, #3, #4, #5, #7, #8, #9, #10)."""

    def test_get_board_bbox_prefers_board_edges_over_overhanging_silkscreen(self):
        class _EdgeBoard:
            def GetBoardEdgesBoundingBox(self):
                return EDA_RECT(0, 0, 20_000_000, 20_000_000)

            def GetBoundingBox(self):
                # Simulated overhanging F.SilkS extending to 30 mm
                return EDA_RECT(0, 0, 30_000_000, 20_000_000)

        bbox = headless_api._get_board_bbox(_EdgeBoard())
        assert bbox.GetWidth() == 20_000_000
        assert bbox.GetHeight() == 20_000_000

    def test_estimate_grid_has_no_phantom_plus4_padding(self):
        from ThermalSim.simulation_core import estimate_solver_grid

        bbox = EDA_RECT(0, 0, 20_000_000, 20_000_000)
        grid = estimate_solver_grid(
            bbox, 0.25, {"area_mode": "full", "grid_detail_level": "balanced"}, 2
        )
        assert grid.rows == 80
        assert grid.cols == 80
        assert grid.nodes == 80 * 80 * 2

    def test_transient_pulse_peak_triggers_limit_violation_even_after_cooldown(
        self, sample_2layer_board_file, tmp_path
    ):
        board = _make_board(sample_2layer_board_file)
        pwl_file = tmp_path / "pulse.pwl"
        # Short 20W pulse for 10s, then 0W cooldown until 120s
        pwl_file.write_text(
            "0.0 20.0\n10.0 20.0\n10.1 0.0\n120.0 0.0\n",
            encoding="utf-8",
        )
        res = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": str(pwl_file)},
                "steady_state": False,
                "time": 120.0,
                "res": 2.0,
                "amb": 25.0,
                "h_conv": 15.0,
                "compute_engine": "legacy",
                "limits": {"max_board_c": 45.0, "components": {"U1": 45.0}},
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["temperatures"]["peak_max_c"] > res["temperatures"]["max_c"] + 10.0
        assert res["temperatures"]["max_c"] < 45.0
        assert res["temperatures"]["peak_max_c"] > 45.0
        assert res["status"] == "limit_violation"
        assert res["limits_check"]["passed"] is False
        rules = {v["rule"] for v in res["limits_check"]["violations"]}
        assert "max_board_c" in rules
        assert "component_max_c" in rules

    def test_limits_fail_when_component_or_heatsink_target_missing(
        self, sample_2layer_board_file
    ):
        board = _make_board(sample_2layer_board_file, with_eco1=False)
        res = headless_api.run_headless_simulation(
            board,
            {
                "power_pads": {"U1.EP": 0.5},
                "res": 2.0,
                "steady_state": True,
                "compute_engine": "legacy",
                "limits": {
                    "max_heatsink_c": 100.0,
                    "components": {"NONEXISTENT_U99": 100.0},
                },
            },
            generate_plots=False,
            generate_html=False,
        )
        assert res["status"] == "limit_violation"
        assert res["limits_check"]["passed"] is False
        reasons = {(v["rule"], v.get("reason")) for v in res["limits_check"]["violations"]}
        assert ("max_heatsink_c", "heatsink_not_active") in reasons
        assert ("component_max_c", "target_not_found") in reasons

    def test_compare_runs_rejects_validate_or_missing_temperature_payloads(self):
        valid_run = {
            "command": "run",
            "temperatures": {"max_c": 60.0, "min_c": 25.0, "mean_c": 35.0, "layers": []},
        }
        validate_payload = {"command": "validate", "valid": True, "errors": [], "warnings": []}
        with pytest.raises(ValueError, match="not a simulation run summary"):
            headless_api.compare_runs(valid_run, validate_payload)
        with pytest.raises(ValueError, match="missing required 'temperatures'"):
            headless_api.compare_runs(valid_run, {"status": "ok"})

    def test_thin_tim_below_0_1mm_is_not_clamped(self):
        from ThermalSim.thermal_solver import build_heatsink_coupling_vector

        h_map = np.ones((4, 4), dtype=np.float64)
        g_010 = build_heatsink_coupling_vector(
            2, 4, 4, 1e-3, 1e-3, h_map, {"pad_th": 0.10, "pad_k": 3.0, "pad_contact_factor": 1.0}
        )
        g_002 = build_heatsink_coupling_vector(
            2, 4, 4, 1e-3, 1e-3, h_map, {"pad_th": 0.02, "pad_k": 3.0, "pad_contact_factor": 1.0}
        )
        assert float(np.sum(g_002)) == pytest.approx(5.0 * float(np.sum(g_010)), rel=1e-9)

    def test_steady_state_with_pwl_reports_transient_solver_and_clear_warning(
        self, sample_2layer_board_file, tmp_path
    ):
        board = _make_board(sample_2layer_board_file)
        pwl_file = tmp_path / "step.pwl"
        pwl_file.write_text("0.0 1.0\n5.0 2.0\n10.0 2.0\n", encoding="utf-8")
        cfg = {
            "power_pads": {"U1.EP": str(pwl_file)},
            "steady_state": True,
            "time": 10.0,
            "res": 2.0,
            "compute_engine": "legacy",
        }
        val = headless_api.validate_job(board, cfg)
        assert any(w["code"] == "STEADY_STATE_OVERRIDDEN_BY_PWL" for w in val["warnings"])
        res = headless_api.run_headless_simulation(
            board, cfg, generate_plots=False, generate_html=False
        )
        assert res["solver"]["steady_state"] is False
        assert res["solver"]["steps_total"] > 1

    def test_validate_job_warns_on_unknown_config_keys(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file)
        val = headless_api.validate_job(
            board,
            {"power_pads": {"U1.EP": 1.0}, "res": 2.0, "h_convv": 20.0},
        )
        assert val["valid"] is True
        unknown = [w for w in val["warnings"] if w["code"] == "UNKNOWN_CONFIG_KEY"]
        assert len(unknown) == 1
        assert unknown[0]["target"] == "h_convv"

    def test_sweep_reports_limit_violation_when_no_point_passes(self, sample_2layer_board_file):
        board = _make_board(sample_2layer_board_file, with_eco1=True)
        sweep = headless_api.run_parameter_sweep(
            board,
            {
                "power_pads": {"U1.EP": 4.0},
                "res": 2.0,
                "compute_engine": "legacy",
                "heatsink_rth_kw": 5.0,
                "limits": {"max_board_c": 45.0},
            },
            param="heatsink_rth_kw",
            values=[2.0, 5.0],
        )
        assert sweep["status"] == "limit_violation"
        assert sweep["first_passing_value"] is None
        assert sweep["any_passed"] is False
        assert sweep["limits_enabled"] is True

    def test_closed_enclosure_headless_with_and_without_eco1_and_schema(self, sample_2layer_board_file):
        try:
            import jsonschema
        except ImportError:
            jsonschema = None
        for with_eco1 in (True, False):
            board = _make_board(sample_2layer_board_file, with_eco1=with_eco1)
            cfg = {
                "power_pads": {"U1.EP": 2.0},
                "res": 2.0,
                "amb": 25.0,
                "h_conv": 5.0,
                "h_conv_bottom": 4.0,
                "environment_mode": "closed_enclosure",
                "pad_sink_mode": "heatsink",
                "heatsink_rth_kw": 6.0,
            }
            val = headless_api.validate_job(board, cfg)
            assert val["valid"] is True
            if not with_eco1:
                assert not any(w["code"] == "NO_ECO1_SHAPES" for w in val["warnings"])
            res = headless_api.run_headless_simulation(
                board, cfg, generate_plots=False, generate_html=False
            )
            assert res["status"] == "ok"
            hs = res["heatsink"]
            assert hs["enabled"] is True
            assert hs["environment_mode"] == "closed_enclosure"
            assert hs["temp_c"] == pytest.approx(25.0 + 6.0 * 2.0, abs=1e-4)
            assert hs["pcb_convection_power_w"] == pytest.approx(0.0, abs=1e-7)
            assert hs["heatsink_power_w"] == pytest.approx(2.0, abs=1e-4)
            assert hs["enclosure_convection_total_w"] > 0.0
            if not with_eco1:
                assert hs["pad_flux_w"] == pytest.approx(0.0, abs=1e-7)
            if jsonschema is not None:
                schema_path = os.path.join(
                    os.path.dirname(headless_api.__file__), "schema", "summary.schema.json"
                )
                with open(schema_path, "r", encoding="utf-8") as fh:
                    jsonschema.validate(res, json.load(fh))
