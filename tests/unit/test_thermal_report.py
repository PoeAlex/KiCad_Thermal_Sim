"""
Unit tests for thermal_report module.

This module tests the HTML report generation functionality.
"""

import json
import os
import re
import pytest
import tempfile

from ThermalSim.thermal_report import (
    _fmt,
    _esc,
    write_html_report,
)
from ThermalSim.visualization import build_interactive_heatmap_payload
from tests.fixtures.temperature_arrays import create_uniform_temperature


def _extract_embedded_heatmap_json(html_text):
    """Extract and parse the embedded interactive heatmap JSON payload."""
    match = re.search(
        r"<script id='interactive-heatmap-data' type='application/json'>(.*?)</script>",
        html_text,
        re.DOTALL,
    )
    assert match is not None
    return json.loads(match.group(1))


class TestFmtHelper:
    """Tests for _fmt helper function."""

    def test_none_value(self):
        """Test formatting None value."""
        assert _fmt(None) == "n/a"

    def test_float_value(self):
        """Test formatting float with 4 decimal places."""
        assert _fmt(1.23456789) == "1.2346"
        assert _fmt(0.0001) == "0.0001"
        assert _fmt(100.0) == "100.0000"

    def test_integer_value(self):
        """Test formatting integer."""
        assert _fmt(42) == "42"
        assert _fmt(0) == "0"

    def test_string_value(self):
        """Test formatting string."""
        assert _fmt("test") == "test"

    def test_with_suffix(self):
        """Test formatting with suffix."""
        assert _fmt(1.5, " mm") == "1.5000 mm"
        assert _fmt(100, " W") == "100 W"
        assert _fmt(None, " mm") == "n/a"


class TestEscHelper:
    """Tests for _esc helper function."""

    def test_normal_text(self):
        """Test that normal text passes through."""
        assert _esc("Hello World") == "Hello World"

    def test_html_special_chars(self):
        """Test HTML special character escaping."""
        assert _esc("<script>") == "&lt;script&gt;"
        assert _esc("a & b") == "a &amp; b"
        assert _esc('"quoted"') == "&quot;quoted&quot;"
        assert _esc("it's") == "it&#x27;s"

    def test_none_value(self):
        """Test escaping None."""
        assert _esc(None) == ""

    def test_empty_string(self):
        """Test escaping empty string."""
        assert _esc("") == ""


class TestWriteHtmlReport:
    """Tests for write_html_report function."""

    @pytest.fixture
    def basic_report_params(self, temp_dir):
        """Create basic parameters for report generation."""
        interactive_heatmap = build_interactive_heatmap_payload(
            create_uniform_temperature(2, 6, 8, temperature=55.0),
            amb=25.0,
            layer_names=['F.Cu', 'B.Cu'],
            res_mm=0.5,
            x_min_mm=1.0,
            y_min_mm=2.0,
            show_all=True
        )
        return {
            'settings': {
                'power_str': '1.0',
                'time': 20.0,
                'amb': 25.0,
                'thick': 1.6,
                'res': 0.5,
                'show_all': True,
                'snapshots': False,
            },
            'stack_info': {
                'board_thickness_mm': 1.6,
                'copper': [
                    {'name': 'F.Cu', 'thickness_mm': 0.035},
                    {'name': 'B.Cu', 'thickness_mm': 0.035},
                ],
            },
            'stackup_derived': {
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035],
                'gap_mm_used': [1.53],
                'gap_fallback_used': False,
            },
            'pad_power': [
                ('U1:1', 0.5),
                ('U1:2', 0.5),
            ],
            'layer_names': ['F.Cu', 'B.Cu'],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
            'interactive_heatmap': interactive_heatmap,
        }

    def test_report_file_created(self, basic_report_params):
        """Test that report file is created."""
        result = write_html_report(**basic_report_params)

        assert result is not None
        assert os.path.exists(result)
        assert result.endswith(".html")

    def test_report_contains_title(self, basic_report_params):
        """Test that report contains title."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "KiCad Thermal Sim Report" in content
        assert "Summary" in content

    def test_report_contains_settings(self, basic_report_params):
        """Test that report contains simulation settings."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "power_str" in content
        assert "1.0" in content
        assert "time" in content
        assert "20.0" in content

    def test_report_contains_pad_power(self, basic_report_params):
        """Test that report contains pad power information."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "U1:1" in content
        assert "U1:2" in content
        assert "0.5" in content

    def test_report_contains_layer_names(self, basic_report_params):
        """Test that report contains layer names."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "F.Cu" in content
        assert "B.Cu" in content

    def test_report_contains_thickness_info(self, basic_report_params):
        """Test that report contains thickness information."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "1.6" in content  # Board thickness
        assert "0.035" in content  # Copper thickness

    def test_report_with_preview_image(self, basic_report_params, temp_dir):
        """Test report with preview image path."""
        preview_path = os.path.join(temp_dir, "preview.png")
        # Create dummy file
        with open(preview_path, 'wb') as f:
            f.write(b'\x89PNG\r\n\x1a\n')  # PNG signature

        params = basic_report_params.copy()
        params['preview_path'] = preview_path

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "preview.png" in content
        assert "<img" in content
        assert "Open full-size image" in content
        assert "target='_blank'" in content

    def test_report_with_heatmap_image(self, basic_report_params, temp_dir):
        """Test report with heatmap image path."""
        heatmap_path = os.path.join(temp_dir, "heatmap.png")
        with open(heatmap_path, 'wb') as f:
            f.write(b'\x89PNG\r\n\x1a\n')

        params = basic_report_params.copy()
        params['heatmap_path'] = heatmap_path

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "heatmap.png" in content
        assert "rel='noopener'" in content

    def test_report_without_images(self, basic_report_params):
        """Test report handles missing images gracefully."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "not available" in content.lower()
        assert "Geometry Preview" in content
        assert "Final Heatmap" in content

    def test_report_with_k_norm_info(self, basic_report_params):
        """Test report with k_norm_info debug information."""
        params = basic_report_params.copy()
        params['k_norm_info'] = {
            'strategy': 'implicit_fvm_bdf2',
            'backend': 'SciPy',
            'N': 800,
            'pin_w': 1.0,
            'pout_final_w': 0.98,
            't_fr4_eff_per_plane_mm': [0.765, 0.765],
        }

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "implicit_fvm_bdf2" in content
        assert "SciPy" in content

    def test_report_with_snapshots(self, basic_report_params, temp_dir):
        """Test report with snapshot files."""
        # Create dummy snapshot files
        snap1 = os.path.join(temp_dir, "snap_01_t1.0.png")
        snap2 = os.path.join(temp_dir, "snap_02_t5.0.png")
        for path in [snap1, snap2]:
            with open(path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')

        params = basic_report_params.copy()
        params['snapshot_files'] = [(1.0, snap1), (5.0, snap2)]

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "snap_01" in content
        assert "snap_02" in content
        assert "t = 1.0 s" in content
        assert "t = 5.0 s" in content

    def test_report_html_escaping(self, basic_report_params):
        """Test that special characters are properly escaped."""
        params = basic_report_params.copy()
        params['settings'] = {
            'test_key': '<script>alert("xss")</script>',
            'another': 'a & b',
        }

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        # Should not contain unescaped script tags
        assert '<script>alert' not in content
        assert '&lt;script&gt;' in content

    def test_report_valid_html_structure(self, basic_report_params):
        """Test that report has valid HTML structure."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "<!DOCTYPE html>" in content
        assert "<html" in content
        assert "</html>" in content
        assert "<head>" in content
        assert "</head>" in content
        assert "<body>" in content
        assert "</body>" in content

    def test_report_contains_interactive_viewer_markup(self, basic_report_params):
        """Interactive heatmap viewer should be embedded in report HTML."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "interactive-heatmap-data" in content
        assert "heatmap-canvas" in content
        assert "ROI Statistics" in content
        assert "Clear all" in content
        assert "roi-apply-all-layers" in content
        assert "Apply ROI to all layers" in content
        assert "type='checkbox' checked" in content

    def test_report_embeds_parseable_heatmap_payload_for_interactivity(self, basic_report_params):
        """Interactive viewer payload should remain valid JSON in the report HTML."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        payload = _extract_embedded_heatmap_json(content)

        assert payload["visible_layer_indices"] == [0, 1]
        assert [layer["name"] for layer in payload["layers"]] == ["F.Cu", "B.Cu"]
        assert payload["layers"][0]["rows"] == 6
        assert payload["layers"][0]["cols"] == 8
        assert "&quot;" not in content
        assert "buildOptions()" in content
        assert "sel.addEventListener('change'" in content
        assert "applyToAllLayers:roiToggle?roiToggle.checked:true" in content
        assert "roi.mode==='all_layers'" in content

    def test_report_contains_collapsible_debug_sections(self, basic_report_params):
        """Debug information should remain available in collapsed detail blocks."""
        params = basic_report_params.copy()
        params['k_norm_info'] = {'backend': 'SciPy', 'steps_total': 42}
        params['snapshot_debug'] = {'snapshots_enabled': True}

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Diagnostics" in content
        assert "<details>" in content
        assert "<details open>" not in content
        assert "Solver Normalization and Debug" in content
        assert "Snapshot Debug" in content

    def test_report_contains_print_styles(self, basic_report_params):
        """Printable report CSS should be embedded."""
        result = write_html_report(**basic_report_params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "@media print" in content
        assert "viewer-controls" in content
        assert "interactive-heatmap-panel" in content
        assert "diagnostics-section" in content
        assert "print-hide-col" in content

    def test_report_snapshots_section_is_collapsible(self, basic_report_params, temp_dir):
        """Snapshots should be present behind a collapsible section."""
        snap1 = os.path.join(temp_dir, "snap_01_t1.0.png")
        with open(snap1, 'wb') as f:
            f.write(b'\x89PNG\r\n\x1a\n')

        params = basic_report_params.copy()
        params['snapshot_files'] = [(1.0, snap1)]

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Snapshots" in content
        assert "snapshot-card" in content
        assert "snap_01_t1.0.png" in content
        assert "Open snapshot" in content

    def test_report_4_layer_stackup(self, temp_dir):
        """Test report generation for 4-layer stackup."""
        params = {
            'settings': {'power_str': '1.0', 'time': 20.0},
            'stack_info': {},
            'stackup_derived': {
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035, 0.035, 0.035],
                'gap_mm_used': [0.2, 1.0, 0.2],
                'gap_fallback_used': False,
            },
            'pad_power': [('U1:1', 1.0)],
            'layer_names': ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
        }

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "F.Cu" in content
        assert "In1.Cu" in content
        assert "In2.Cu" in content
        assert "B.Cu" in content
        # Check gap interfaces
        assert "F.Cu -&gt; In1.Cu" in content or "F.Cu -> In1.Cu" in content

    def test_report_gap_fallback_indicator(self, basic_report_params):
        """Test that gap fallback is indicated when used."""
        params = basic_report_params.copy()
        params['stackup_derived']['gap_fallback_used'] = True

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "True" in content  # gap_fallback_used should appear

    def test_report_with_snapshot_debug(self, basic_report_params):
        """Test report with snapshot debug information."""
        params = basic_report_params.copy()
        params['snapshot_debug'] = {
            'snap_times': [1.0, 5.0, 10.0],
            'total_captured': 3,
        }

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Snapshot Debug" in content

    def test_report_contains_initialization_timing_debug(self, basic_report_params):
        """Initialization timing metrics should appear in diagnostics output."""
        params = basic_report_params.copy()
        params['snapshot_debug'] = {
            'init_zone_refill_s': 0.12,
            'init_geometry_maps_s': 0.34,
            'init_capacity_build_s': 0.05,
            'init_power_vector_build_s': 0.02,
            'init_stiffness_matrix_s': 0.17,
        }

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "init_zone_refill_s" in content
        assert "init_geometry_maps_s" in content
        assert "init_stiffness_matrix_s" in content

    def test_report_effective_dielectric_section(self, basic_report_params):
        """Test that effective dielectric thickness section is present."""
        params = basic_report_params.copy()
        params['k_norm_info'] = {
            't_fr4_eff_per_plane_mm': [0.765, 0.765],
        }

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Effective Dielectric Thickness" in content
        assert "0.765" in content

    def test_report_contains_current_path_diagnostics(self, basic_report_params, temp_dir):
        """Current-path diagnostics should render rich electrical metrics."""
        joule_map = os.path.join(temp_dir, "joule_loss_map.png")
        with open(joule_map, 'wb') as f:
            f.write(b'\x89PNG\r\n\x1a\n')
        params = basic_report_params.copy()
        params['k_norm_info'] = {
            'grid_requested_res_mm': 0.1,
            'grid_res_mm': 0.184475,
            'grid_auto_coarsened': True,
            'grid_expert_limits': False,
            'grid_max_cells': 200000,
            'grid_target_cells': 100000,
            'grid_rows': 259,
            'grid_cols': 394,
        }
        params['electrical_summary'] = {
            'total_loss_w': 0.233886,
            'warnings': [],
            'nets': [
                {
                    'net': 'PWR<main>',
                    'net_name': 'PWR<main>',
                    'terminal_count': 2,
                    'source_current_a': 5.0,
                    'sink_current_a': 5.0,
                    'current_balance_a': 0.0,
                    'total_abs_current_a': 10.0,
                    'total_loss_w': 0.233886,
                    'max_node_power_w': 0.000524,
                    'effective_resistance_ohm': 0.009355,
                    'equivalent_voltage_drop_v': 0.046777,
                    'pad_resistance_ohm': 0.009350,
                    'copper_cell_count': 450,
                    'edge_count': 820,
                    'via_edge_count': 0,
                    'connected_component_count': 3,
                    'terminal_diagnostics': [
                        {
                            'name': 'U1<1>',
                            'net_name': 'PWR<main>',
                            'current_a': 5.0,
                            'layer': 'F.Cu',
                            'x_mm': 10.0,
                            'y_mm': 20.0,
                            'bbox_mm': [9.5, 19.5, 1.0, 1.0],
                            'cell_count': 12,
                            'component_ids': [0],
                            'mean_potential_v': 0.046,
                        }
                    ],
                    'primitive_diagnostics': [
                        {
                            'net_name': 'PWR<main>',
                            'primitive_type': 'Track',
                            'layer': 'F.Cu',
                            'count': 1,
                            'track_length_mm': 20.0,
                            'track_width_min_mm': 2.079,
                            'track_width_avg_mm': 2.079,
                            'track_width_max_mm': 2.079,
                            'bbox_area_mm2': 41.584,
                            'mapped_cell_count': 450,
                        }
                    ],
                }
            ],
        }
        params['joule_map_path'] = joule_map

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Current Path Diagnostics" in content
        assert "Path Current" in content
        assert "Abs Current" not in content
        assert "5.0000 A" in content
        assert "R_eff" in content
        assert "V_eq" in content
        assert "0.184 mm" in content
        assert "requested: 0.100 mm" in content
        assert "auto-coarsened to 0.184 mm" in content
        assert "limit: 200000 -&gt; 100000 cells" in content
        assert "default grid limits" in content
        assert "Grid resolution was auto-coarsened" in content
        assert "Mapped KiCad Primitives" in content
        assert "joule_loss_map.png" in content
        assert "PWR&lt;main&gt;" in content
        assert "U1&lt;1&gt;" in content


class TestWriteHtmlReportEdgeCases:
    """Edge case tests for write_html_report."""

    def test_empty_pad_power_list(self, temp_dir):
        """Test report with empty pad power list."""
        params = {
            'settings': {},
            'stack_info': {},
            'stackup_derived': {
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': None,
                'copper_thickness_mm_used': [],
                'gap_mm_used': [],
                'gap_fallback_used': False,
            },
            'pad_power': [],
            'layer_names': [],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
        }

        result = write_html_report(**params)
        assert result is not None
        assert os.path.exists(result)

    def test_missing_stackup_values(self, temp_dir):
        """Test report handles missing stackup values gracefully."""
        params = {
            'settings': {},
            'stack_info': {},
            'stackup_derived': {
                'total_thick_mm_used': None,
                'stack_board_thick_mm': None,
                'copper_thickness_mm_used': [],
                'gap_mm_used': [],
                'gap_fallback_used': False,
            },
            'pad_power': [],
            'layer_names': [],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
        }

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "n/a" in content

    def test_special_characters_in_pad_names(self, temp_dir):
        """Test report with special characters in pad names."""
        params = {
            'settings': {},
            'stack_info': {},
            'stackup_derived': {
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [],
                'gap_mm_used': [],
                'gap_fallback_used': False,
            },
            'pad_power': [
                ('U1:EP<special>', 1.0),
                ('R&D:1', 0.5),
            ],
            'layer_names': [],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
        }

        result = write_html_report(**params)

        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        # Special chars should be escaped
        assert '&lt;special&gt;' in content
        assert 'R&amp;D' in content

    def test_js_escapes_special_chars_in_layer_names(self, temp_dir):
        """Interactive report JS should HTML-escape layer names in innerHTML sinks."""
        evil_names = [
            "F.Cu<img src=x onerror=alert(1)>",
            "B&Cu\"'<script>evil()</script>",
        ]
        interactive_heatmap = build_interactive_heatmap_payload(
            create_uniform_temperature(2, 4, 4, temperature=50.0),
            amb=25.0,
            layer_names=evil_names,
            res_mm=0.5,
            show_all=True,
        )
        result = write_html_report(
            settings={'time': 10.0, 'amb': 25.0, 'res': 0.5},
            stack_info={},
            stackup_derived={
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035],
                'gap_mm_used': [1.53],
                'gap_fallback_used': False,
            },
            pad_power=[],
            layer_names=evil_names,
            preview_path=None,
            heatmap_path=None,
            out_dir=temp_dir,
            interactive_heatmap=interactive_heatmap,
        )
        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        # Static HTML escapes layer names; embedded JSON escapes closing script tag
        assert "<script>evil()</script>" not in content
        assert "<img src=x onerror=alert(1)>" not in content
        assert "&lt;img src=x onerror=alert(1)&gt;" in content
        assert "B&amp;Cu" in content

        # Embedded JSON remains parseable and preserves original names as data
        payload = _extract_embedded_heatmap_json(content)
        assert [layer["name"] for layer in payload["layers"]] == evil_names

        # JS viewer defines esc() and uses it in both showTip and renderTable innerHTML sinks
        assert "function esc(s)" in content
        assert "<strong>'+esc(layer.name)+'</strong>" in content
        assert "<td>'+esc(layer.name)+'</td>" in content
        assert "+layer.name+" not in content

    def test_downsampling_notice_shown_for_large_grid_and_omitted_for_small_grid(self, temp_dir):
        """Report should display downsampling notice only when interactive payload is downsampled."""
        T_large = create_uniform_temperature(2, 500, 500, temperature=40.0)
        T_large[0, 100, 200] = 95.0
        large_payload = build_interactive_heatmap_payload(
            T_large,
            amb=25.0,
            layer_names=['F.Cu', 'B.Cu'],
            res_mm=0.1,
            show_all=True,
        )
        result_large = write_html_report(
            settings={'time': 10.0, 'amb': 25.0, 'res': 0.1},
            stack_info={},
            stackup_derived={
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035],
                'gap_mm_used': [1.53],
                'gap_fallback_used': False,
            },
            pad_power=[],
            layer_names=['F.Cu', 'B.Cu'],
            preview_path=None,
            heatmap_path=None,
            out_dir=temp_dir,
            interactive_heatmap=large_payload,
        )
        with open(result_large, 'r', encoding='utf-8') as f:
            large_html = f.read()

        assert (
            "Interactive preview downsampled 2x (250x250 from 500x500, "
            "hotspot-preserving peak pooling) for browser responsiveness."
        ) in large_html
        # Summary card still reports original simulation dimensions and resolution
        assert "500 x 500" in large_html
        assert "0.100 mm" in large_html

        small_payload = build_interactive_heatmap_payload(
            create_uniform_temperature(2, 6, 8, temperature=40.0),
            amb=25.0,
            layer_names=['F.Cu', 'B.Cu'],
            res_mm=0.5,
            show_all=True,
        )
        result_small = write_html_report(
            settings={'time': 10.0, 'amb': 25.0, 'res': 0.5},
            stack_info={},
            stackup_derived={
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035],
                'gap_mm_used': [1.53],
                'gap_fallback_used': False,
            },
            pad_power=[],
            layer_names=['F.Cu', 'B.Cu'],
            preview_path=None,
            heatmap_path=None,
            out_dir=temp_dir,
            interactive_heatmap=small_payload,
        )
        with open(result_small, 'r', encoding='utf-8') as f:
            small_html = f.read()

        assert "Interactive preview downsampled" not in small_html


class TestWriteHtmlReportDynamicHeatsink:
    """Tests for dynamic 0D heatsink and thermal pad reporting."""

    @pytest.fixture
    def base_params(self, temp_dir):
        """Create base parameters for heatsink report tests."""
        interactive_heatmap = build_interactive_heatmap_payload(
            create_uniform_temperature(2, 6, 8, temperature=55.0),
            amb=25.0,
            layer_names=['F.Cu', 'B.Cu'],
            res_mm=0.5,
            show_all=True,
        )
        return {
            'settings': {
                'power_str': '5.0',
                'time': 300.0,
                'amb': 25.0,
                'thick': 1.6,
                'res': 0.5,
                'show_all': True,
                'snapshots': False,
            },
            'stack_info': {},
            'stackup_derived': {
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035],
                'gap_mm_used': [1.53],
                'gap_fallback_used': False,
            },
            'pad_power': [('U1:EP', 5.0)],
            'layer_names': ['F.Cu', 'B.Cu'],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
            'interactive_heatmap': interactive_heatmap,
        }

    def test_dynamic_heatsink_cards_details_diagnostics_and_snapshot_stats(self, base_params):
        """Dynamic heatsink report renders summary cards, pad details, diagnostics, and snapshot column."""
        params = base_params.copy()
        params['settings'] = dict(base_params['settings'], **{
            'use_heatsink': True,
            'pad_sink_mode': 'heatsink',
            'pad_contact_factor': 0.85,
            'heatsink_rth_kw': 3.0,
            'heatsink_material': 'aluminium',
            'heatsink_mass_g': 100.0,
            'heatsink_cp_j_kgk': 897.0,
            'snapshots': True,
            'snap_count': 2,
        })
        params['k_norm_info'] = {
            'backend': 'NativeMG',
            'steps_total': 50,
            'pin_w': 5.0,
            'pout_final_w': 4.95,
            'heatsink_enabled': True,
            'heatsink_mode': 'heatsink',
            'heatsink_temp_c': 37.60,
            'heatsink_temp_rise_c': 12.60,
            'heatsink_rth_kw': 3.0,
            'heatsink_capacity_j_k': 89.7,
            'heatsink_tau_s': 269.1,
            'heatsink_power_w': 4.20,
            'heatsink_pad_flux_w': 4.25,
            'pcb_convection_power_w': 0.75,
            'heatsink_power_fraction': 4.20 / 4.95,
        }
        params['snapshot_debug'] = {
            'snapshots_enabled': True,
            'stats': [
                {
                    't': 30.0,
                    'max_top': 48.12,
                    'max_bottom': 42.34,
                    'heatsink_temp_c': 28.45,
                    'pin': 5.0,
                    'pout': 2.1,
                    'energy': 90.0,
                    'eps_rel': 0.001,
                },
                {
                    't': 300.0,
                    'max_top': 55.00,
                    'max_bottom': 50.00,
                    'heatsink_temp_c': 37.60,
                    'pin': 5.0,
                    'pout': 4.95,
                    'energy': 420.0,
                    'eps_rel': 0.0002,
                },
            ],
        }

        result = write_html_report(**params)
        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        # Summary metric cards
        assert "Heatsink Temp" in content
        assert "37.60 C" in content
        assert "+12.6 K" in content
        assert "tau 269.1 s" in content
        assert "Heat Removal Split" in content
        assert "4.20 W (84.8%)" in content
        assert "PCB air: 0.75 W (15.2%)" in content

        # Thermal Pad settings/details
        assert "Dynamic heatsink (0D)" in content
        assert "3.00 K/W" in content
        assert "Aluminium (c_p = 897.0 J/kg·K)" in content
        assert "100.0 g" in content
        assert "89.70 J/K" in content
        assert "269.1 s" in content
        assert "0.85" in content

        # Solver Summary diagnostics
        assert "Heatsink Power" in content
        assert "4.2000 W" in content
        assert "Pad-to-Heatsink Flux" in content
        assert "4.2500 W" in content
        assert "PCB Convection Power" in content
        assert "0.7500 W" in content
        assert "Heatsink Time Constant (tau)" in content

        # Snapshot Statistics column
        assert "Snapshot Statistics" in content
        assert "28.45 C" in content

    def test_zero_mass_heatsink_renders_instantaneous_tau(self, base_params):
        """Zero-mass dynamic heatsink displays instantaneous tau label."""
        params = base_params.copy()
        params['settings'] = dict(base_params['settings'], **{
            'use_heatsink': True,
            'pad_sink_mode': 'heatsink',
            'pad_contact_factor': 0.5,
            'heatsink_rth_kw': 4.0,
            'heatsink_material': 'custom',
            'heatsink_mass_g': 0.0,
            'heatsink_cp_j_kgk': 500.0,
        })
        params['k_norm_info'] = {
            'heatsink_enabled': True,
            'heatsink_mode': 'heatsink',
            'heatsink_temp_c': 41.0,
            'heatsink_temp_rise_c': 16.0,
            'heatsink_rth_kw': 4.0,
            'heatsink_capacity_j_k': 0.0,
            'heatsink_tau_s': 0.0,
            'heatsink_power_w': 4.0,
            'heatsink_pad_flux_w': 4.0,
            'pcb_convection_power_w': 1.0,
            'heatsink_power_fraction': 0.8,
        }

        result = write_html_report(**params)
        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "+16.0 K · instantaneous" in content
        assert "0.0 s (instantaneous)" in content
        assert "Custom (c_p = 500.0 J/kg·K)" in content

    def test_fixed_sink_and_no_heatsink_omit_dynamic_cards(self, base_params):
        """Fixed-sink and no-pad reports must not render dynamic heatsink summary cards."""
        # No heatsink at all
        result_none = write_html_report(**base_params)
        with open(result_none, 'r', encoding='utf-8') as f:
            content_none = f.read()
        assert "Heatsink Temp" not in content_none
        assert "Heat Removal Split" not in content_none
        assert "Thermal Pad Mode" not in content_none

        # Fixed sink mode with custom sink temperature
        params_fixed = base_params.copy()
        params_fixed['settings'] = dict(base_params['settings'], **{
            'use_heatsink': True,
            'pad_sink_mode': 'fixed',
            'pad_sink_temp_use_ambient': False,
            'pad_sink_temp_c': 40.0,
            'pad_contact_factor': 0.35,
        })
        params_fixed['k_norm_info'] = {
            'heatsink_mode': 'fixed',
            'pad_contact_factor': 0.35,
        }
        params_fixed['snapshot_debug'] = {
            'stats': [
                {
                    't': 10.0,
                    'max_top': 45.0,
                    'max_bottom': 41.0,
                    'pin': 5.0,
                    'pout': 4.0,
                    'energy': 50.0,
                    'eps_rel': 0.01,
                }
            ]
        }

        result_fixed = write_html_report(**params_fixed)
        with open(result_fixed, 'r', encoding='utf-8') as f:
            content_fixed = f.read()

        assert "Heatsink Temp" not in content_fixed
        assert "Heat Removal Split" not in content_fixed
        assert "Fixed temperature" in content_fixed
        assert "40.00 C" in content_fixed
        assert "0.35" in content_fixed
        assert "Snapshot Statistics" in content_fixed

    def test_inactive_dynamic_heatsink_shows_reason_cleanly(self, base_params):
        """Inactive dynamic heatsink (no User.Eco1 shapes) shows reason without crashing."""
        params = base_params.copy()
        params['settings'] = dict(base_params['settings'], **{
            'use_heatsink': True,
            'pad_sink_mode': 'heatsink',
            'pad_contact_factor': 0.2,
            'heatsink_rth_kw': 5.0,
            'heatsink_material': 'copper',
            'heatsink_mass_g': 50.0,
            'heatsink_cp_j_kgk': 385.0,
        })
        params['k_norm_info'] = {
            'heatsink_enabled': False,
            'heatsink_mode': 'heatsink',
            'heatsink_inactive_reason': 'No User.Eco1 thermal pad shapes found on board',
        }

        result = write_html_report(**params)
        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Heatsink Temp" not in content
        assert "Heat Removal Split" not in content
        assert "Dynamic heatsink (0D)" in content
        assert "No User.Eco1 thermal pad shapes found on board" in content
        assert "Copper (c_p = 385.0 J/kg·K)" in content

    def test_report_renders_convection_and_via_settings(self, base_params):
        """Report renders top/bottom convection and via plating/fill cleanly."""
        params = base_params.copy()
        params['settings'] = dict(base_params['settings'], **{
            'h_conv': 18.0,
            'h_conv_bottom': 2.5,
            'via_plating_um': 35.0,
            'via_fill': 'plated',
        })
        params['k_norm_info'] = {
            'h_top': 18.0,
            'h_air_bottom': 2.5,
            'via_plating_um': 35.0,
            'via_fill': 'plated',
        }
        result = write_html_report(**params)
        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Convection Top" in content
        assert "18.0 W/(m^2*K)" in content
        assert "Convection Bottom" in content
        assert "2.5 W/(m^2*K)" in content
        assert "Plated (standard)" in content
        assert "35.0 um" in content

        # Copper-filled via mode indicates plating is unused
        params_cu = base_params.copy()
        params_cu['settings'] = dict(base_params['settings'], **{
            'h_conv': 10.0,
            'via_fill': 'copper',
        })
        params_cu['k_norm_info'] = {
            'h_top': 10.0,
            'h_air_bottom': 10.0,
            'via_plating_um': 25.0,
            'via_fill': 'copper',
        }
        result_cu = write_html_report(**params_cu)
        with open(result_cu, 'r', encoding='utf-8') as f:
            content_cu = f.read()

        assert "Copper-filled" in content_cu
        assert "unused; copper-filled" in content_cu

    def test_heatsink_material_preset_overrides_stale_cp_and_subsecond_snapshots(self, base_params, temp_dir):
        """Non-custom heatsink material ignores stale heatsink_cp_j_kgk; sub-second snapshots don't collide."""
        snap_a = os.path.join(temp_dir, "snap_01_t0.02.png")
        snap_b = os.path.join(temp_dir, "snap_02_t0.05.png")
        snap_c = os.path.join(temp_dir, "snap_03_t0.125.png")
        for path in (snap_a, snap_b, snap_c):
            with open(path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')

        params = base_params.copy()
        params['settings'] = dict(base_params['settings'], **{
            'use_heatsink': True,
            'pad_sink_mode': 'heatsink',
            'heatsink_rth_kw': 4.0,
            'heatsink_material': 'copper',
            'heatsink_mass_g': 50.0,
            'heatsink_cp_j_kgk': 897.0,  # stale aluminium value left in settings
        })
        params['k_norm_info'] = {
            'heatsink_enabled': True,
            'heatsink_mode': 'heatsink',
            'heatsink_temp_c': 40.0,
        }
        params['snapshot_files'] = [(0.02, snap_a), (0.05, snap_b), (0.125, snap_c)]

        result = write_html_report(**params)
        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Copper (c_p = 385.0 J/kg·K)" in content
        assert "Copper (c_p = 897.0 J/kg·K)" not in content
        assert "t = 0.02 s" in content
        assert "t = 0.05 s" in content
        assert "t = 0.125 s" in content
        assert "payload.x_min_mm+(cell.col+0.5)*payload.res_mm" in content
        assert "payload.y_min_mm+(cell.row+0.5)*payload.res_mm" in content

    def test_v050_report_renders_coupling_sharing_top_vias_and_current_density(self, base_params, temp_dir):
        """Report embeds current_density.png, Electro-Thermal Coupling, Terminal Sharing & Voltage, and Top Vias."""
        joule_map = os.path.join(temp_dir, "joule_loss_map.png")
        j_dens_map = os.path.join(temp_dir, "current_density.png")
        for p in (joule_map, j_dens_map):
            with open(p, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')

        params = base_params.copy()
        params['joule_map_path'] = joule_map
        params['current_density_path'] = j_dens_map
        params['electrical_summary'] = {
            'total_loss_w': 1.25,
            'electro_thermal_passes': 2,
            'initial_loss_w': 1.00,
            'coupled_loss_w': 1.25,
            'warnings': [],
            'nets': [
                {
                    'net': '+12V',
                    'net_name': '+12V',
                    'terminal_count': 3,
                    'source_current_a': 10.0,
                    'sink_current_a': 10.0,
                    'current_balance_a': 0.0,
                    'total_loss_w': 1.25,
                    'max_node_power_w': 0.05,
                    'effective_resistance_ohm': 0.0125,
                    'equivalent_voltage_drop_v': 0.125,
                    'pad_resistance_ohm': None,
                    'copper_cell_count': 200,
                    'edge_count': 350,
                    'via_edge_count': 4,
                    'connected_component_count': 1,
                    'max_via_current_a': 4.85,
                    'max_current_density_a_mm2': 38.4,
                    'terminal_diagnostics': [
                        {
                            'name': 'J1.1',
                            'net_name': '+12V',
                            'bus_name': None,
                            'current_a': 10.0,
                            'layer': 'F.Cu',
                            'x_mm': 5.0,
                            'y_mm': 5.0,
                            'cell_count': 10,
                            'component_ids': [0],
                            'mean_potential_v': 0.125,
                        },
                        {
                            'name': 'U1.1',
                            'net_name': '+12V',
                            'bus_name': 'LoadBus (To)',
                            'current_a': -6.25,
                            'layer': 'F.Cu',
                            'x_mm': 15.0,
                            'y_mm': 5.0,
                            'cell_count': 8,
                            'component_ids': [0],
                            'mean_potential_v': 0.0,
                        },
                    ],
                    'top_vias': [
                        {
                            'net_name': '+12V',
                            'x_mm': 10.0,
                            'y_mm': 5.0,
                            'drill_mm': 0.3,
                            'layers': 'F.Cu-B.Cu',
                            'current_a': 4.85,
                            'power_w': 0.0142,
                        }
                    ],
                    'primitive_diagnostics': [],
                }
            ],
        }

        result = write_html_report(**params)
        with open(result, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Electro-Thermal Coupling" in content
        assert "2 passes" in content
        assert "1.0000 W -&gt; 1.2500 W" in content
        assert "Terminal Current Sharing &amp; Voltage" in content
        assert "LoadBus (To)" in content
        assert "125.000 mV" in content
        assert "-6.2500 A" in content
        assert "Top Vias by Current" in content
        assert "4.8500 A" in content
        assert "14.200 mW" in content
        assert "F.Cu-B.Cu" in content
        assert "current_density.png" in content
        assert "joule_loss_map.png" in content
        assert "38.40 A/mm^2" in content


class TestV051ReportEnhancements:
    """Tests for v0.5.1 Pad R_th/Z_th(t) table, mode switcher, and streamlined current-path diagnostics."""

    def test_pad_rth_table_steady_state_multisource_and_transient(self, temp_dir):
        interactive_heatmap = build_interactive_heatmap_payload(
            create_uniform_temperature(2, 4, 4, temperature=65.0),
            amb=25.0,
            layer_names=['F.Cu', 'B.Cu'],
            res_mm=0.5,
        )
        base_kwargs = {
            'settings': {'power_str': '5.0', 'time': 60.0, 'amb': 25.0, 'res': 0.5},
            'stack_info': {},
            'stackup_derived': {
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035],
                'gap_mm_used': [1.53],
                'gap_fallback_used': False,
            },
            'pad_power': [('U1:1', 2.0), ('U2:1', 3.0)],
            'layer_names': ['F.Cu', 'B.Cu'],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
            'interactive_heatmap': interactive_heatmap,
        }

        # Steady-state multi-source with heatsink + self R_th
        out_ss = write_html_report(
            **base_kwargs,
            pad_rth_metrics=[
                {
                    'name': 'U1:1',
                    'power_w': 2.0,
                    'power_label': '2.000 W',
                    't_avg_c': 65.0,
                    't_max_c': 70.0,
                    'delta_t_avg_c': 40.0,
                    'delta_t_max_c': 45.0,
                    'rth_eff_k_w': 20.0,
                    'rth_peak_k_w': 22.5,
                    'rth_to_sink_k_w': 12.5,
                    'rth_self_k_w': 16.0,
                    'coupling_delta_t_c': 8.0,
                    'metric_kind': 'R_th',
                    'is_isolated': False,
                },
                {
                    'name': 'U2:1',
                    'power_w': 3.0,
                    'power_label': '3.000 W',
                    't_avg_c': 73.0,
                    't_max_c': 79.0,
                    'delta_t_avg_c': 48.0,
                    'delta_t_max_c': 54.0,
                    'rth_eff_k_w': 16.0,
                    'rth_peak_k_w': 18.0,
                    'rth_to_sink_k_w': 11.0,
                    'rth_self_k_w': 13.0,
                    'coupling_delta_t_c': 9.0,
                    'metric_kind': 'R_th',
                    'is_isolated': False,
                },
            ],
        )
        with open(out_ss, 'r', encoding='utf-8') as f:
            ss_html = f.read()

        assert "Heat Source Pad Thermal Resistance" in ss_html
        assert "R_th,eff" in ss_html
        assert "R_th,peak" in ss_html
        assert "R_th,pad-&gt;sink" in ss_html
        assert "R_th,self" in ss_html
        assert "Coupling ΔT" in ss_html
        assert "20.00 K/W" in ss_html
        assert "12.50 K/W" in ss_html
        assert "16.00 K/W" in ss_html
        assert "8.00 K" in ss_html
        assert "R_th,eff = (T_avg - T_amb) / P" in ss_html

        # Transient single-source -> Z_th(t) without redundant multi-source columns
        out_tr = write_html_report(
            **base_kwargs,
            pad_rth_metrics=[
                {
                    'name': 'U1:1',
                    'power_w': 2.0,
                    'power_label': '2.000 W',
                    't_avg_c': 45.0,
                    't_max_c': 50.0,
                    'delta_t_avg_c': 20.0,
                    'delta_t_max_c': 25.0,
                    'rth_eff_k_w': 10.0,
                    'rth_peak_k_w': 12.5,
                    'rth_to_sink_k_w': None,
                    'rth_self_k_w': 10.0,
                    'coupling_delta_t_c': 0.0,
                    'metric_kind': 'Z_th(t)',
                    'is_isolated': True,
                }
            ],
        )
        with open(out_tr, 'r', encoding='utf-8') as f:
            tr_html = f.read()

        assert "Z_th(t)" in tr_html
        assert "R_th,self" not in tr_html
        assert "R_th,pad-&gt;sink" not in tr_html

    def test_interactive_mode_switcher_and_streamlined_current_path(self, temp_dir):
        import numpy as np

        T = create_uniform_temperature(2, 4, 4, temperature=50.0)
        j_map = np.zeros((2, 4, 4), dtype=np.float64)
        j_map[0, 1, 1] = 25.0
        q_map = np.zeros((2, 4, 4), dtype=np.float64)
        q_map[0, 1, 1] = 0.01

        payload = build_interactive_heatmap_payload(
            T,
            amb=25.0,
            layer_names=['F.Cu', 'B.Cu'],
            res_mm=0.5,
            current_density_map=j_map,
            joule_loss_map=q_map,
        )

        out = write_html_report(
            settings={'power_str': '1.0', 'time': 10.0, 'amb': 25.0, 'res': 0.5},
            stack_info={},
            stackup_derived={
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035],
                'gap_mm_used': [1.53],
                'gap_fallback_used': False,
            },
            pad_power=[],
            layer_names=['F.Cu', 'B.Cu'],
            preview_path=None,
            heatmap_path=None,
            out_dir=temp_dir,
            interactive_heatmap=payload,
            electrical_summary={
                'total_loss_w': 0.5,
                'warnings': [],
                'nets': [
                    {
                        'net': '+5V',
                        'net_name': '+5V',
                        'terminal_count': 2,
                        'source_current_a': 5.0,
                        'sink_current_a': 5.0,
                        'current_balance_a': 0.0,
                        'total_loss_w': 0.5,
                        'max_node_power_w': 0.01,
                        'effective_resistance_ohm': 0.02,
                        'equivalent_voltage_drop_v': 0.1,
                        'pad_resistance_ohm': 0.02,
                        'p99_current_density_a_mm2': 18.5,
                        'max_current_density_a_mm2': 25.0,
                        'copper_cell_count': 40,
                        'edge_count': 70,
                        'via_edge_count': 2,
                        'connected_component_count': 1,
                        'terminal_diagnostics': [
                            {
                                'name': 'U1.1',
                                'net_name': '+5V',
                                'bus_name': 'LoadBus (To)',
                                'current_a': -3.0,
                                'share_pct': 60.0,
                                'layer': 'F.Cu',
                                'x_mm': 5.0,
                                'y_mm': 5.0,
                                'cell_count': 4,
                                'component_ids': [0],
                                'mean_potential_v': 0.0,
                            },
                            {
                                'name': 'U1.2',
                                'net_name': '+5V',
                                'bus_name': 'LoadBus (To)',
                                'current_a': -2.0,
                                'share_pct': 40.0,
                                'layer': 'F.Cu',
                                'x_mm': 6.0,
                                'y_mm': 5.0,
                                'cell_count': 4,
                                'component_ids': [0],
                                'mean_potential_v': 0.0,
                            },
                        ],
                        'top_vias': [
                            {
                                'net_name': '+5V',
                                'x_mm': 3.0,
                                'y_mm': 5.0,
                                'drill_mm': 0.3,
                                'layers': 'F.Cu-B.Cu',
                                'current_a': 3.2,
                                'current_density_a_mm2': 142.5,
                                'power_w': 0.012,
                            },
                            {
                                'net_name': '+5V',
                                'x_mm': 4.0,
                                'y_mm': 5.0,
                                'drill_mm': 0.4,
                                'layers': 'F.Cu-B.Cu',
                                'current_a': 1.8,
                                'current_density_a_mm2': 45.0,
                                'power_w': 0.004,
                            },
                        ],
                        'primitive_diagnostics': [
                            {
                                'net_name': '+5V',
                                'primitive_type': 'Track',
                                'layer': 'F.Cu',
                                'count': 2,
                                'track_length_mm': 10.0,
                                'track_width_min_mm': 1.0,
                                'track_width_avg_mm': 1.0,
                                'track_width_max_mm': 1.0,
                                'bbox_area_mm2': 10.0,
                                'mapped_cell_count': 40,
                            }
                        ],
                    }
                ],
            },
        )
        with open(out, 'r', encoding='utf-8') as f:
            content = f.read()

        # Interactive mode switcher HTML & JS
        assert "id='heatmap-mode-select'" in content
        assert "Temperature (°C)" in content
        assert "Current Density (A/mm²)" in content
        assert "Joule Loss (mW/mm²)" in content
        assert "modeSel.addEventListener('change'" in content
        assert "PLASMA_STOPS" in content
        assert "current_density_layers" in content
        assert "joule_loss_layers" in content

        # Streamlined Current Path Diagnostics
        assert "P99 J" in content
        assert "Peak J" in content
        assert "18.50 A/mm²" in content
        assert "25.00 A/mm²" in content
        assert "Share (%)" in content
        assert "60.0%" in content
        assert "40.0%" in content
        assert "Barrel J" in content
        assert "142.50 A/mm²" in content
        assert "High (&gt;100 A/mm²)" in content
        assert "45.00 A/mm²" in content
        assert "<details><summary>Mapped KiCad Primitives (1)</summary>" in content
        assert "Current Heating" not in content


class TestV052ReportEnhancements:
    """Tests for v0.5.2 TIM R_th split columns, Top Via Peak Gap, and per-layer current diagnostics."""

    def _base_kwargs(self, temp_dir):
        interactive_heatmap = build_interactive_heatmap_payload(
            create_uniform_temperature(4, 4, 4, temperature=65.0),
            amb=25.0,
            layer_names=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            res_mm=0.5,
        )
        return {
            'settings': {'power_str': '5.0', 'time': 60.0, 'amb': 25.0, 'res': 0.5},
            'stack_info': {},
            'stackup_derived': {
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035, 0.035, 0.035],
                'gap_mm_used': [0.2, 1.06, 0.2],
                'gap_fallback_used': False,
            },
            'pad_power': [('U1:1', 2.0), ('U2:1', 1.5), ('U3:1', 1.5)],
            'layer_names': ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
            'interactive_heatmap': interactive_heatmap,
        }

    def test_pad_rth_tim_split_columns_and_omission(self, temp_dir):
        base_kwargs = self._base_kwargs(temp_dir)

        # Housing-cooled steady-state pads: Top pad, Bottom pad, and non-TIM pad
        out_tim = write_html_report(
            **base_kwargs,
            pad_rth_metrics=[
                {
                    'name': 'U1:1',
                    'power_w': 2.0,
                    'power_label': '2.000 W',
                    't_avg_c': 75.0,
                    't_max_c': 79.0,
                    'delta_t_avg_c': 50.0,
                    'delta_t_max_c': 54.0,
                    'rth_eff_k_w': 25.0,
                    'rth_peak_k_w': 27.0,
                    'rth_to_sink_k_w': 15.0,
                    't_bottom_avg_c': 62.5,
                    'tim_coverage_pct': 100.0,
                    'rth_top_to_bottom_k_w': 6.25,
                    'rth_tim_k_w': 8.75,
                    'rth_self_k_w': 20.0,
                    'coupling_delta_t_c': 10.0,
                    'metric_kind': 'R_th',
                    'is_isolated': False,
                },
                {
                    'name': 'U2:1',
                    'power_w': 1.5,
                    'power_label': '1.500 W',
                    't_avg_c': 55.0,
                    't_max_c': 57.0,
                    'delta_t_avg_c': 30.0,
                    'delta_t_max_c': 32.0,
                    'rth_eff_k_w': 20.0,
                    'rth_peak_k_w': 21.33,
                    'rth_to_sink_k_w': 6.67,
                    't_bottom_avg_c': 55.0,
                    'tim_coverage_pct': 100.0,
                    'rth_top_to_bottom_k_w': 0.0,
                    'rth_tim_k_w': 6.667,
                    'rth_self_k_w': 16.0,
                    'coupling_delta_t_c': 6.0,
                    'metric_kind': 'R_th',
                    'is_isolated': False,
                },
                {
                    'name': 'U3:1',
                    'power_w': 1.5,
                    'power_label': '1.500 W',
                    't_avg_c': 65.0,
                    't_max_c': 68.0,
                    'delta_t_avg_c': 40.0,
                    'delta_t_max_c': 43.0,
                    'rth_eff_k_w': 26.67,
                    'rth_peak_k_w': 28.67,
                    'rth_to_sink_k_w': 13.33,
                    't_bottom_avg_c': None,
                    'tim_coverage_pct': None,
                    'rth_top_to_bottom_k_w': None,
                    'rth_tim_k_w': None,
                    'rth_self_k_w': 22.0,
                    'coupling_delta_t_c': 7.0,
                    'metric_kind': 'R_th',
                    'is_isolated': False,
                },
            ],
        )
        with open(out_tim, 'r', encoding='utf-8') as f:
            tim_html = f.read()

        assert "<th>R_th,pad-&gt;sink</th><th>R_th,Top→Bot</th><th>R_th,TIM</th>" in tim_html
        assert "6.250 K/W" in tim_html
        assert "8.750 K/W" in tim_html
        assert "0.000 K/W" in tim_html
        assert "6.667 K/W" in tim_html
        assert "<td>—</td><td>—</td>" in tim_html
        assert "R_th,Top→Bot = (T_pad − T_bot) / P" in tim_html
        assert "R_th,TIM = (T_bot − T_sink) / P" in tim_html
        assert "R_th,pad→sink = R_th,Top→Bot + R_th,TIM" in tim_html

        # Transient mode uses Z_th prefix for TIM split headers
        out_tr_tim = write_html_report(
            **base_kwargs,
            pad_rth_metrics=[
                {
                    'name': 'U1:1',
                    'power_w': 2.0,
                    'power_label': '2.000 W',
                    't_avg_c': 55.0,
                    't_max_c': 58.0,
                    'delta_t_avg_c': 30.0,
                    'delta_t_max_c': 33.0,
                    'rth_eff_k_w': 15.0,
                    'rth_peak_k_w': 16.5,
                    'rth_to_sink_k_w': 7.5,
                    'rth_top_to_bottom_k_w': 3.125,
                    'rth_tim_k_w': 4.375,
                    'metric_kind': 'Z_th(t)',
                    'is_isolated': True,
                }
            ],
        )
        with open(out_tr_tim, 'r', encoding='utf-8') as f:
            tr_tim_html = f.read()

        assert "<th>Z_th,Top→Bot</th><th>Z_th,TIM</th>" in tr_tim_html
        assert "3.125 K/W" in tr_tim_html
        assert "4.375 K/W" in tr_tim_html

        # Without TIM split (all None), no extra columns or TIM note are added
        out_no_tim = write_html_report(
            **base_kwargs,
            pad_rth_metrics=[
                {
                    'name': 'U1:1',
                    'power_w': 2.0,
                    'power_label': '2.000 W',
                    't_avg_c': 65.0,
                    't_max_c': 70.0,
                    'delta_t_avg_c': 40.0,
                    'delta_t_max_c': 45.0,
                    'rth_eff_k_w': 20.0,
                    'rth_peak_k_w': 22.5,
                    'rth_to_sink_k_w': 12.5,
                    'rth_top_to_bottom_k_w': None,
                    'rth_tim_k_w': None,
                    'metric_kind': 'R_th',
                    'is_isolated': True,
                }
            ],
        )
        with open(out_no_tim, 'r', encoding='utf-8') as f:
            no_tim_html = f.read()

        assert "R_th,Top→Bot" not in no_tim_html
        assert "R_th,TIM" not in no_tim_html

    def test_top_vias_peak_gap_and_layer_diagnostics_table(self, temp_dir):
        base_kwargs = self._base_kwargs(temp_dir)
        out = write_html_report(
            **base_kwargs,
            electrical_summary={
                'total_loss_w': 0.25,
                'warnings': [],
                'nets': [
                    {
                        'net': '+12V',
                        'net_name': '+12V',
                        'terminal_count': 2,
                        'source_current_a': 5.0,
                        'sink_current_a': 5.0,
                        'current_balance_a': 0.0,
                        'total_loss_w': 0.25,
                        'max_node_power_w': 0.01,
                        'effective_resistance_ohm': 0.01,
                        'equivalent_voltage_drop_v': 0.05,
                        'pad_resistance_ohm': 0.01,
                        'p99_current_density_a_mm2': 22.0,
                        'max_current_density_a_mm2': 31.5,
                        'copper_cell_count': 120,
                        'edge_count': 210,
                        'via_edge_count': 6,
                        'connected_component_count': 1,
                        'terminal_diagnostics': [],
                        'layer_diagnostics': [
                            {
                                'layer': 'F.Cu',
                                'loss_w': 0.15,
                                'loss_share_pct': 60.0,
                                'p99_current_density_a_mm2': 24.5,
                                'max_current_density_a_mm2': 31.5,
                                'copper_cell_count': 80,
                                'is_via_vertical': False,
                            },
                            {
                                'layer': 'B.Cu',
                                'loss_w': 0.075,
                                'loss_share_pct': 30.0,
                                'p99_current_density_a_mm2': 12.1,
                                'max_current_density_a_mm2': 16.4,
                                'copper_cell_count': 40,
                                'is_via_vertical': False,
                            },
                            {
                                'layer': 'Vias (vertical)',
                                'loss_w': 0.025,
                                'loss_share_pct': 10.0,
                                'p99_current_density_a_mm2': 0.0,
                                'max_current_density_a_mm2': 85.2,
                                'copper_cell_count': 6,
                                'is_via_vertical': True,
                            },
                        ],
                        'top_vias': [
                            {
                                'net_name': '+12V',
                                'x_mm': 4.0,
                                'y_mm': 2.0,
                                'drill_mm': 0.3,
                                'layers': 'F.Cu-B.Cu',
                                'peak_gap': 'F.Cu -> In1.Cu',
                                'current_a': 2.5,
                                'current_density_a_mm2': 85.2,
                                'power_w': 0.0125,
                            },
                            {
                                'net_name': '+12V',
                                'x_mm': 5.0,
                                'y_mm': 2.0,
                                'drill_mm': 0.3,
                                'layers': 'F.Cu-B.Cu',
                                'peak_gap': '',
                                'current_a': 0.0,
                                'current_density_a_mm2': 0.0,
                                'power_w': 0.0,
                            },
                        ],
                        'primitive_diagnostics': [],
                    }
                ],
            },
        )
        with open(out, 'r', encoding='utf-8') as f:
            content = f.read()

        # Current Path Loss & Density by Copper Layer placed right after Net Path Metrics
        assert "Current Path Loss &amp; Density by Copper Layer" in content
        net_pos = content.index("Net Path Metrics")
        layer_pos = content.index("Current Path Loss &amp; Density by Copper Layer")
        term_pos = content.index("Terminal Current Sharing &amp; Voltage")
        assert net_pos < layer_pos < term_pos

        assert "<th>Net</th><th>Layer</th><th>Joule Loss</th><th>Loss Share</th><th>P99 J</th><th>Peak J</th><th>Cells</th>" in content
        assert "150.00 mW" in content
        assert "60.0%" in content
        assert "24.50 A/mm²" in content
        assert "31.50 A/mm²" in content
        assert "Vias (vertical)" in content
        assert "25.00 mW" in content
        assert "10.0%" in content
        assert "85.20 A/mm² (barrel)" in content

        # Top Vias Peak Gap column
        assert "<th>Layers</th><th>Peak Gap</th><th>Current</th>" in content
        assert "F.Cu -&gt; In1.Cu" in content
        assert "<td>F.Cu-B.Cu</td><td>—</td><td>0.0000 A</td>" in content

        # Without layer_diagnostics, table is omitted
        out_no_ld = write_html_report(
            **base_kwargs,
            electrical_summary={
                'total_loss_w': 0.1,
                'warnings': [],
                'nets': [
                    {
                        'net': 'GND',
                        'net_name': 'GND',
                        'terminal_count': 2,
                        'source_current_a': 1.0,
                        'sink_current_a': 1.0,
                        'current_balance_a': 0.0,
                        'total_loss_w': 0.1,
                        'copper_cell_count': 20,
                        'edge_count': 30,
                        'via_edge_count': 0,
                        'connected_component_count': 1,
                    }
                ],
            },
        )
        with open(out_no_ld, 'r', encoding='utf-8') as f:
            no_ld_html = f.read()
        assert "Current Path Loss &amp; Density by Copper Layer" not in no_ld_html


class TestReportOverhaulAndDocumentation:
    """Tests for redesigned report layout, editable/self-saving notes, SVG chart, and stackup diagram."""

    def _base_kwargs(self, temp_dir):
        interactive_heatmap = build_interactive_heatmap_payload(
            create_uniform_temperature(2, 4, 4, temperature=62.5),
            amb=25.0,
            layer_names=['F.Cu', 'B.Cu'],
            res_mm=0.5,
            show_all=True,
        )
        return {
            'settings': {
                'power_str': '2.5',
                'time': 30.0,
                'amb': 25.0,
                'res': 0.5,
                'snapshots': True,
                'snap_count': 3,
                'custom_debug_flag': 'raw_only_val',
            },
            'stack_info': {},
            'stackup_derived': {
                'total_thick_mm_used': 1.6,
                'stack_board_thick_mm': 1.6,
                'copper_thickness_mm_used': [0.035, 0.035],
                'gap_mm_used': [1.53],
                'gap_fallback_used': False,
            },
            'pad_power': [('U1:1', 2.5)],
            'layer_names': ['F.Cu', 'B.Cu'],
            'preview_path': None,
            'heatmap_path': None,
            'out_dir': temp_dir,
            'interactive_heatmap': interactive_heatmap,
        }

    def test_prefilled_metadata_and_markdown_notes_xss_safe(self, temp_dir):
        """Custom title, board name, version, and Markdown notes render safely with HTML escaping."""
        base = self._base_kwargs(temp_dir)
        out = write_html_report(
            **base,
            report_title="Driver Board Rev B Thermal Review",
            board_name="Driver_RevB.kicad_pcb",
            software_version="0.5.8",
            report_notes=(
                "## Conclusion\n"
                "- **Peak** is acceptable under 85 C.\n"
                "- [x] Verified `U1:1` pad power.\n"
                "<script>alert('xss')</script>\n"
            ),
        )
        with open(out, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Driver Board Rev B Thermal Review" in content
        assert "Driver_RevB.kicad_pcb" in content
        assert "ThermalSim v0.5.8" in content
        assert "<h2>Conclusion</h2>" in content
        assert "<strong>Peak</strong>" in content
        assert "<code>U1:1</code>" in content
        assert "<script>alert('xss')</script>" not in content
        assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in content

        notes_match = re.search(
            r"<script id='report-notes-data' type='application/json'>(.*?)</script>",
            content,
            re.DOTALL,
        )
        assert notes_match is not None
        notes_data = json.loads(notes_match.group(1))
        assert notes_data["title"] == "Driver Board Rev B Thermal Review"
        assert "Conclusion" in notes_data["main_notes"]

    def test_sidecar_report_notes_md_autoload_and_override(self, temp_dir):
        """report_notes.md in out_dir is loaded automatically unless report_notes overrides it."""
        sidecar = os.path.join(temp_dir, "report_notes.md")
        with open(sidecar, 'w', encoding='utf-8') as f:
            f.write("### Sidecar Note\nLoaded from disk.")

        base = self._base_kwargs(temp_dir)
        out_auto = write_html_report(**base)
        with open(out_auto, 'r', encoding='utf-8') as f:
            auto_html = f.read()
        assert "<h3>Sidecar Note</h3>" in auto_html
        assert "Loaded from disk." in auto_html

        out_override = write_html_report(**base, report_notes="Explicit override note")
        with open(out_override, 'r', encoding='utf-8') as f:
            override_html = f.read()
        assert "Explicit override note" in override_html
        assert "Sidecar Note" not in override_html

    def test_self_saving_and_export_controls_present(self, temp_dir):
        """Report embeds Edit Notes, Save HTML, Export Notes (.md), and showSaveFilePicker."""
        out = write_html_report(**self._base_kwargs(temp_dir))
        with open(out, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Edit Notes" in content
        assert "Save HTML" in content
        assert "Export Notes (.md)" in content
        assert "showSaveFilePicker" in content
        assert "cachedFileHandle" in content
        assert "saveReportHtml" in content
        assert "autoSaveTimer" in content
        assert "beforeunload" in content
        assert "evt.ctrlKey || evt.metaKey" in content
        assert "report-notes-data" in content
        assert "&quot;" not in content

    def test_transient_svg_chart_rendered_only_with_enough_points(self, temp_dir):
        """Inline SVG transient chart renders with >=2 stats points and omits with <2."""
        base = self._base_kwargs(temp_dir)

        out_single = write_html_report(
            **base,
            snapshot_debug={'stats': [{'t': 5.0, 'max_top': 40.0, 'max_bottom': 35.0}]},
        )
        with open(out_single, 'r', encoding='utf-8') as f:
            single_html = f.read()
        assert "Transient Temperature Trajectory" not in single_html

        out_multi = write_html_report(
            **base,
            snapshot_debug={
                'stats': [
                    {'t': 0.0, 'max_top': 25.0, 'max_bottom': 25.0, 'heatsink_temp_c': 25.0},
                    {'t': 10.0, 'max_top': 52.0, 'max_bottom': 41.0, 'heatsink_temp_c': 31.0},
                    {'t': 30.0, 'max_top': 62.5, 'max_bottom': 48.0, 'heatsink_temp_c': 36.5},
                ]
            },
        )
        with open(out_multi, 'r', encoding='utf-8') as f:
            multi_html = f.read()
        assert "Transient Temperature Trajectory" in multi_html
        assert "<svg viewBox='0 0 760 240'" in multi_html
        assert "Top Max" in multi_html
        assert "Bottom Max" in multi_html
        assert "Heatsink Temp" in multi_html

    def test_stackup_diagram_and_conditional_electrical_and_setup(self, temp_dir):
        """Stackup diagram renders, empty electrical section is omitted, and raw settings stay in diagnostics."""
        base = self._base_kwargs(temp_dir)
        out_thermal_only = write_html_report(**base)
        with open(out_thermal_only, 'r', encoding='utf-8') as f:
            t_html = f.read()

        assert "Stackup Cross-Section" in t_html
        assert "Dielectric Gap 1" in t_html
        assert "id='sec-electrical'" not in t_html
        assert "href='#sec-electrical'" not in t_html
        assert "Simulation Setup" in t_html
        assert "Simulation Inputs (Raw Settings)" in t_html
        assert "custom_debug_flag" in t_html

    def test_custom_stackup_override_row_and_header_pill(self, temp_dir):
        """Custom stackup override renders No by default and Yes + header pill when active."""
        base = self._base_kwargs(temp_dir)
        out_default = write_html_report(**base)
        with open(out_default, 'r', encoding='utf-8') as f:
            default_html = f.read()
        assert "Custom stackup override" in default_html
        assert "<td>Custom stackup override</td><td>No</td>" in default_html
        assert "Custom Stackup</span>" not in default_html

        custom_params = dict(base)
        custom_params['stackup_derived'] = dict(base['stackup_derived'], custom_stackup_used=True)
        out_custom = write_html_report(**custom_params)
        with open(out_custom, 'r', encoding='utf-8') as f:
            custom_html = f.read()
        assert "<td>Custom stackup override</td><td>Yes</td>" in custom_html
        assert "Custom Stackup</span>" in custom_html

    def test_extract_and_patch_report_notes_preserves_rois(self, temp_dir):
        """extract_report_notes and patch_report_notes update notes in-place and preserve ROIs."""
        from ThermalSim.thermal_report import extract_report_notes, patch_report_notes

        base = self._base_kwargs(temp_dir)
        out = write_html_report(
            **base,
            report_title="Orig Title",
            report_author="A. Eng",
            report_revision="v1",
            report_notes="Initial body",
        )
        assert "A. Eng" in open(out, encoding="utf-8").read()
        assert "v1" in open(out, encoding="utf-8").read()

        sample_rois = [{"id": 1, "label": "IC1", "col0": 0, "row0": 0, "col1": 2, "row1": 2, "mode": "all_layers", "layerIndex": None}]
        updated = patch_report_notes(
            out,
            title="Patched Title",
            author="B. Eng",
            revision="v2",
            main_notes="## Patched\n- Item 1",
            rois=sample_rois,
        )
        assert updated["title"] == "Patched Title"
        assert updated["saved_at"]

        # Subsequent patch without rois preserves existing rois
        updated2 = patch_report_notes(out, main_notes="## Patched Again\n- Item 2")
        assert updated2["rois"] == sample_rois
        assert updated2["author"] == "B. Eng"

        extracted = extract_report_notes(out)
        assert extracted["rois"] == sample_rois
        assert "Patched Again" in extracted["main_notes"]
        assert os.path.isfile(os.path.join(temp_dir, "report_notes.md"))

    def test_report_edit_server_get_post_auth_and_traversal(self, temp_dir):
        """ReportEditServer injects live-save meta, validates token on POST /save, and blocks traversal."""
        import urllib.request
        import urllib.error
        from ThermalSim.thermal_report import ReportEditServer

        out = write_html_report(**self._base_kwargs(temp_dir), report_notes="Before edit")
        saved_callbacks = []
        srv = ReportEditServer(on_saved=lambda p, n: saved_callbacks.append((p, n)))
        try:
            url = srv.register_report(out)
            with urllib.request.urlopen(url, timeout=5) as resp:
                served_html = resp.read().decode("utf-8")
            assert "thermalsim-live-save" in served_html
            assert srv.token in served_html

            save_url = url.rsplit("/", 1)[0] + "/save"
            new_html = "<!DOCTYPE html><html><head></head><body><p>After edit</p></body></html>"
            body = json.dumps({"html": new_html, "notes": {"main_notes": "After edit", "saved_at": "2026-12-09 19:00"}}).encode("utf-8")

            # Missing/bad token rejected with 403
            bad_req = urllib.request.Request(save_url, data=body, method="POST", headers={"Content-Type": "application/json", "X-ThermalSim-Token": "wrong"})
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(bad_req, timeout=5)
            assert exc_info.value.code == 403

            # Valid token saves atomically and strips live-save meta
            ok_req = urllib.request.Request(save_url, data=body, method="POST", headers={"Content-Type": "application/json", "X-ThermalSim-Token": srv.token})
            with urllib.request.urlopen(ok_req, timeout=5) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
            assert res_json["ok"] is True
            assert len(saved_callbacks) == 1
            on_disk = open(out, encoding="utf-8").read()
            assert "After edit" in on_disk
            assert "thermalsim-live-save" not in on_disk
        finally:
            srv.stop()

    def test_per_pad_transient_chart_with_hotspot_avg_toggle_and_legend(self, temp_dir):
        """Interactive per-pad transient chart renders controls, SVG, legend, and omits when empty."""
        base = self._base_kwargs(temp_dir)

        out_none = write_html_report(**base, pad_transient_history=None)
        with open(out_none, 'r', encoding='utf-8') as f:
            assert "Per-Pad Transient Temperature" not in f.read()

        out_short = write_html_report(
            **base,
            pad_transient_history={"times_s": [0.0], "pads": [{"name": "U1:EP", "max_c": [25.0], "avg_c": [25.0]}]},
        )
        with open(out_short, 'r', encoding='utf-8') as f:
            assert "Per-Pad Transient Temperature" not in f.read()

        pad_hist = {
            "times_s": [0.0, 5.0, 15.0, 30.0],
            "pads": [
                {"name": "U1:EP", "max_c": [25.0, 48.2, 66.4, 78.5], "avg_c": [25.0, 44.1, 61.2, 73.4]},
                {"name": "U2:EP", "max_c": [25.0, 39.0, 52.1, 62.0], "avg_c": [25.0, 36.5, 48.9, 57.8]},
            ],
        }
        out_chart = write_html_report(**base, pad_transient_history=pad_hist)
        with open(out_chart, 'r', encoding='utf-8') as f:
            content = f.read()

        assert "Per-Pad Transient Temperature" in content
        assert "id='pad-transient-svg'" in content
        assert "Hotspot (Max)" in content
        assert "Average (Avg)" in content
        assert "id='pad-legend-all'" in content
        assert "id='pad-legend-none'" in content
        assert "id='pad-export-csv'" in content
        assert "Export CSV" in content
        assert "id='pad-transient-legend'" in content
        assert "&quot;" not in content

        m = re.search(
            r"<script id='pad-transient-data' type='application/json'>(.*?)</script>",
            content,
            re.DOTALL,
        )
        assert m is not None
        parsed = json.loads(m.group(1))
        assert parsed["times_s"] == [0.0, 5.0, 15.0, 30.0]
        assert [p["name"] for p in parsed["pads"]] == ["U1:EP", "U2:EP"]

    def test_closed_enclosure_report_rendering(self, tmp_path):
        from ThermalSim.thermal_report import write_html_report

        out_path = write_html_report(
            settings={
                "amb": 25.0,
                "res": 0.5,
                "steady_state": True,
                "h_conv": 5.0,
                "h_conv_bottom": 4.0,
                "environment_mode": "closed_enclosure",
                "use_heatsink": True,
                "pad_sink_mode": "heatsink",
                "heatsink_rth_kw": 8.0,
                "heatsink_mass_g": 100.0,
                "heatsink_material": "aluminium",
            },
            stack_info={"layers": 2},
            stackup_derived={"total_thickness_mm": 1.6},
            pad_power=[("U1.EP", 2.0)],
            layer_names=["F.Cu", "B.Cu"],
            preview_path=None,
            heatmap_path=None,
            k_norm_info={
                "environment_mode": "closed_enclosure",
                "heatsink_enabled": True,
                "heatsink_mode": "heatsink",
                "heatsink_temp_c": 41.0,
                "heatsink_temp_rise_c": 16.0,
                "heatsink_rth_kw": 8.0,
                "heatsink_capacity_j_k": 89.7,
                "heatsink_tau_s": 717.6,
                "heatsink_power_w": 2.0,
                "heatsink_pad_flux_w": 1.4,
                "heatsink_total_flux_w": 2.0,
                "enclosure_convection_top_w": 0.4,
                "enclosure_convection_bottom_w": 0.2,
                "enclosure_convection_total_w": 0.6,
                "pcb_convection_power_w": 0.0,
                "heatsink_power_fraction": 1.0,
                "pin_w": 2.0,
                "pout_final_w": 2.0,
            },
            out_dir=str(tmp_path),
        )
        with open(out_path, "r", encoding="utf-8") as fh:
            html = fh.read()
        assert "Closed Enclosure" in html
        assert "Enclosure Temp" in html
        assert "TIM pad: 1.40 W" in html
        assert "Internal top/bot: 0.60 W" in html
        assert "Thermal Pad / Enclosure" in html
        assert "Internal Top -&gt; Enclosure" in html
