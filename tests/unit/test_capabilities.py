"""
Unit tests for capabilities module.

This module tests the feature detection functionality.
"""

import pytest
import sys
import importlib


class TestCapabilityFlags:
    """Tests for capability flag detection."""

    def test_has_libs_is_boolean(self):
        """Test that HAS_LIBS is a boolean value."""
        from ThermalSim.capabilities import HAS_LIBS
        assert isinstance(HAS_LIBS, bool)

    def test_has_native_core_is_boolean(self):
        """Test that HAS_NATIVE_CORE is a boolean value."""
        from ThermalSim.capabilities import HAS_NATIVE_CORE
        assert isinstance(HAS_NATIVE_CORE, bool)

    def test_has_native_mg_is_boolean(self):
        """Test that HAS_NATIVE_MG is a boolean value."""
        from ThermalSim.capabilities import HAS_NATIVE_MG
        assert isinstance(HAS_NATIVE_MG, bool)

    def test_has_native_compact_is_boolean(self):
        """Test that HAS_NATIVE_COMPACT is a boolean value."""
        from ThermalSim.capabilities import HAS_NATIVE_COMPACT
        assert isinstance(HAS_NATIVE_COMPACT, bool)

    def test_has_native_pcg_is_boolean(self):
        """Test that HAS_NATIVE_PCG is a boolean value."""
        from ThermalSim.capabilities import HAS_NATIVE_PCG
        assert isinstance(HAS_NATIVE_PCG, bool)

    def test_has_native_zline_is_boolean(self):
        """Test that HAS_NATIVE_ZLINE is a boolean value."""
        from ThermalSim.capabilities import HAS_NATIVE_ZLINE
        assert isinstance(HAS_NATIVE_ZLINE, bool)

    def test_has_native_csr_is_boolean(self):
        """Test that HAS_NATIVE_CSR is a boolean value."""
        from ThermalSim.capabilities import HAS_NATIVE_CSR
        assert isinstance(HAS_NATIVE_CSR, bool)

    def test_has_numba_is_boolean(self):
        """Test that HAS_NUMBA is a boolean value."""
        from ThermalSim.capabilities import HAS_NUMBA
        assert isinstance(HAS_NUMBA, bool)

    def test_has_numpy_is_boolean(self):
        """Test that HAS_NUMPY is a boolean value."""
        from ThermalSim.capabilities import HAS_NUMPY
        assert isinstance(HAS_NUMPY, bool)

    def test_has_scipy_is_boolean(self):
        """Test that HAS_SCIPY is a boolean value."""
        from ThermalSim.capabilities import HAS_SCIPY
        assert isinstance(HAS_SCIPY, bool)

    def test_has_matplotlib_is_boolean(self):
        """Test that HAS_MATPLOTLIB is a boolean value."""
        from ThermalSim.capabilities import HAS_MATPLOTLIB
        assert isinstance(HAS_MATPLOTLIB, bool)

    def test_has_wx_is_boolean(self):
        """Test that HAS_WX is a boolean value."""
        from ThermalSim.capabilities import HAS_WX
        assert isinstance(HAS_WX, bool)

    def test_has_libs_is_composite(self):
        """Test that HAS_LIBS is the AND of required flags (numpy, matplotlib, wx)."""
        from ThermalSim.capabilities import (
            HAS_LIBS, HAS_NUMPY, HAS_MATPLOTLIB, HAS_WX
        )
        expected = HAS_NUMPY and HAS_MATPLOTLIB and HAS_WX
        assert HAS_LIBS == expected

    def test_capabilities_without_scipy(self, monkeypatch):
        """Test that missing scipy sets HAS_SCIPY=False without marking core libs missing."""
        import builtins
        import ThermalSim.capabilities as capabilities

        real_import = builtins.__import__

        def _block_scipy(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "scipy" or name.startswith("scipy."):
                raise ImportError("Simulated missing scipy")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setitem(sys.modules, "scipy", None)
        monkeypatch.setattr(builtins, "__import__", _block_scipy)
        try:
            reloaded = importlib.reload(capabilities)
            assert reloaded.HAS_SCIPY is False
            assert reloaded.HAS_LIBS == (
                reloaded.HAS_NUMPY and reloaded.HAS_MATPLOTLIB and reloaded.HAS_WX
            )
            missing_names = [imp for imp, _ in reloaded.get_missing_packages()]
            assert "scipy" not in missing_names
        finally:
            monkeypatch.undo()
            importlib.reload(capabilities)

    def test_has_libs_reflects_imports(self):
        """Test that HAS_LIBS reflects actual import availability."""
        from ThermalSim.capabilities import HAS_LIBS

        # In test environment, numpy and matplotlib should be available
        # (they're dependencies for the solver tests)
        try:
            import numpy
            import matplotlib
            numpy_available = True
        except ImportError:
            numpy_available = False

        # HAS_LIBS should reflect availability
        if numpy_available:
            # Note: wx might not be available in test environment
            # so we just verify the flag is set
            assert isinstance(HAS_LIBS, bool)


class TestGranularFlags:
    """Tests for granular dependency flags."""

    def test_numpy_flag_matches_import(self):
        """Test that HAS_NUMPY matches actual numpy availability."""
        from ThermalSim.capabilities import HAS_NUMPY
        try:
            import numpy
            assert HAS_NUMPY is True
        except ImportError:
            assert HAS_NUMPY is False

    def test_scipy_flag_matches_import(self):
        """Test that HAS_SCIPY matches actual scipy availability."""
        from ThermalSim.capabilities import HAS_SCIPY
        try:
            import scipy
            assert HAS_SCIPY is True
        except ImportError:
            assert HAS_SCIPY is False

    def test_matplotlib_flag_matches_import(self):
        """Test that HAS_MATPLOTLIB matches actual matplotlib availability."""
        from ThermalSim.capabilities import HAS_MATPLOTLIB
        try:
            import matplotlib
            assert HAS_MATPLOTLIB is True
        except ImportError:
            assert HAS_MATPLOTLIB is False


class TestGetMissingPackages:
    """Tests for get_missing_packages function."""

    def test_returns_list(self):
        """Test that get_missing_packages returns a list."""
        from ThermalSim.capabilities import get_missing_packages
        result = get_missing_packages()
        assert isinstance(result, list)

    def test_returns_tuples(self):
        """Test that each entry is a (import_name, pip_name) tuple."""
        from ThermalSim.capabilities import get_missing_packages
        result = get_missing_packages()
        for item in result:
            assert isinstance(item, tuple)
            assert len(item) == 2

    def test_empty_when_all_installed(self):
        """Test that list is empty when required core deps are installed."""
        from ThermalSim.capabilities import get_missing_packages, HAS_NUMPY, HAS_MATPLOTLIB
        result = get_missing_packages()
        if HAS_NUMPY and HAS_MATPLOTLIB:
            assert result == []

    def test_contains_numpy_when_missing(self):
        """Test that numpy is listed when missing."""
        from ThermalSim import capabilities
        original = capabilities.HAS_NUMPY
        try:
            capabilities.HAS_NUMPY = False
            result = capabilities.get_missing_packages()
            assert ("numpy", "numpy") in result
        finally:
            capabilities.HAS_NUMPY = original

    def test_does_not_require_scipy(self):
        """Test that scipy is optional and never listed in missing packages."""
        from ThermalSim import capabilities
        orig_np = capabilities.HAS_NUMPY
        orig_sp = capabilities.HAS_SCIPY
        orig_mpl = capabilities.HAS_MATPLOTLIB
        try:
            capabilities.HAS_NUMPY = True
            capabilities.HAS_SCIPY = False
            capabilities.HAS_MATPLOTLIB = True
            result = capabilities.get_missing_packages()
            assert result == []
        finally:
            capabilities.HAS_NUMPY = orig_np
            capabilities.HAS_SCIPY = orig_sp
            capabilities.HAS_MATPLOTLIB = orig_mpl

    def test_contains_matplotlib_when_missing(self):
        """Test that matplotlib is listed when missing."""
        from ThermalSim import capabilities
        original = capabilities.HAS_MATPLOTLIB
        try:
            capabilities.HAS_MATPLOTLIB = False
            result = capabilities.get_missing_packages()
            assert ("matplotlib", "matplotlib") in result
        finally:
            capabilities.HAS_MATPLOTLIB = original

    def test_all_missing(self):
        """Test that numpy and matplotlib are listed when missing (never scipy)."""
        from ThermalSim import capabilities
        orig_np = capabilities.HAS_NUMPY
        orig_sp = capabilities.HAS_SCIPY
        orig_mpl = capabilities.HAS_MATPLOTLIB
        try:
            capabilities.HAS_NUMPY = False
            capabilities.HAS_SCIPY = False
            capabilities.HAS_MATPLOTLIB = False
            result = capabilities.get_missing_packages()
            assert len(result) == 2
            pip_names = [pip for _, pip in result]
            assert "numpy" in pip_names
            assert "matplotlib" in pip_names
            assert "scipy" not in pip_names
        finally:
            capabilities.HAS_NUMPY = orig_np
            capabilities.HAS_SCIPY = orig_sp
            capabilities.HAS_MATPLOTLIB = orig_mpl

    def test_does_not_include_wx(self):
        """Test that wx is never in the missing packages (not pip-installable in KiCad)."""
        from ThermalSim.capabilities import get_missing_packages
        result = get_missing_packages()
        import_names = [imp for imp, _ in result]
        assert "wx" not in import_names


class TestGetCapabilitiesSummary:
    """Tests for get_capabilities_summary function."""

    def test_returns_string(self):
        """Test that summary is a string."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert isinstance(result, str)

    def test_contains_header(self):
        """Test that summary contains header."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "ThermalSim Capabilities" in result

    def test_contains_individual_flags(self):
        """Test that summary mentions each individual dependency."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "numpy" in result
        assert "scipy" in result
        assert "matplotlib" in result
        assert "wx" in result

    def test_contains_composite_flag(self):
        """Test that summary mentions composite flag."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "Core libs (all)" in result

    def test_contains_native_core_status(self):
        """Test that summary mentions the native matrix-free CPU core."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "Native matrix-free CPU core" in result

    def test_contains_native_mg_status(self):
        """Test that summary mentions the native multigrid V-cycle."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "Native multigrid V-cycle" in result

    def test_contains_native_compact_status(self):
        """Test that summary mentions the compact low-RAM multigrid core."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "Compact low-RAM multigrid core" in result

    def test_contains_native_pcg_status(self):
        """Test that summary mentions the native fused PCG kernels."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "Native fused PCG kernels" in result

    def test_contains_native_zline_status(self):
        """Test that summary mentions the native Red-Black Z-line smoother."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "Native Red-Black Z-line smoother" in result

    def test_contains_native_csr_status(self):
        """Test that summary mentions the native CSR electrical kernels."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "Native CSR electrical kernels" in result

    def test_contains_numba_status(self):
        """Test that summary mentions Numba."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert "Numba" in result or "numba" in result.lower()

    def test_shows_available_or_not(self):
        """Test that summary shows Available/Not available status."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        # Should contain either "Available" or "Not available"
        assert "Available" in result or "available" in result.lower()

    def test_multiline_output(self):
        """Test that summary is multiline."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        lines = result.split('\n')
        assert len(lines) >= 5  # Header + numpy + scipy + matplotlib + wx + composite


class TestCapabilityFlagsConsistency:
    """Tests for consistency between flags and summary."""

    def test_libs_flag_matches_summary(self):
        """Test that HAS_LIBS flag matches summary text."""
        from ThermalSim.capabilities import HAS_LIBS, get_capabilities_summary
        summary = get_capabilities_summary()

        for line in summary.split('\n'):
            if 'Core libs (all)' in line:
                if HAS_LIBS:
                    assert 'Available' in line and 'Not' not in line.split('Available')[0][-5:]
                else:
                    assert 'Not available' in line
                break

    def test_native_core_flag_matches_summary(self):
        """Test that HAS_NATIVE_CORE flag matches summary text."""
        from ThermalSim.capabilities import HAS_NATIVE_CORE, get_capabilities_summary
        summary = get_capabilities_summary()

        for line in summary.split('\n'):
            if 'Native matrix-free CPU core' in line:
                if HAS_NATIVE_CORE:
                    assert 'Available' in line
                else:
                    assert 'Not available' in line
                break

    def test_native_mg_flag_matches_summary(self):
        """Test that HAS_NATIVE_MG flag matches summary text."""
        from ThermalSim.capabilities import HAS_NATIVE_MG, get_capabilities_summary
        summary = get_capabilities_summary()

        for line in summary.split('\n'):
            if 'Native multigrid V-cycle' in line:
                if HAS_NATIVE_MG:
                    assert 'Available' in line
                else:
                    assert 'Not available' in line
                break

    def test_native_compact_flag_matches_summary(self):
        """Test that HAS_NATIVE_COMPACT flag matches summary text."""
        from ThermalSim.capabilities import HAS_NATIVE_COMPACT, get_capabilities_summary
        summary = get_capabilities_summary()

        for line in summary.split('\n'):
            if 'Compact low-RAM multigrid core' in line:
                if HAS_NATIVE_COMPACT:
                    assert 'Available' in line
                else:
                    assert 'Not available' in line
                break

    def test_native_pcg_flag_matches_summary(self):
        """Test that HAS_NATIVE_PCG flag matches summary text."""
        from ThermalSim.capabilities import HAS_NATIVE_PCG, get_capabilities_summary
        summary = get_capabilities_summary()

        for line in summary.split('\n'):
            if 'Native fused PCG kernels' in line:
                if HAS_NATIVE_PCG:
                    assert 'Available' in line
                else:
                    assert 'Not available' in line
                break

    def test_native_csr_flag_matches_summary(self):
        """Test that HAS_NATIVE_CSR flag matches summary text."""
        from ThermalSim.capabilities import HAS_NATIVE_CSR, get_capabilities_summary
        summary = get_capabilities_summary()

        for line in summary.split('\n'):
            if 'Native CSR electrical kernels' in line:
                if HAS_NATIVE_CSR:
                    assert 'Available' in line
                else:
                    assert 'Not available' in line
                break

    def test_numba_flag_matches_summary(self):
        """Test that HAS_NUMBA flag matches summary text."""
        from ThermalSim.capabilities import HAS_NUMBA, get_capabilities_summary
        summary = get_capabilities_summary()

        for line in summary.split('\n'):
            if 'Numba' in line or 'numba' in line.lower():
                if HAS_NUMBA:
                    assert 'Available' in line
                else:
                    assert 'Not available' in line
                break


class TestModuleImportBehavior:
    """Tests for module import behavior."""

    def test_module_importable(self):
        """Test that capabilities module is importable."""
        import ThermalSim.capabilities as capabilities
        assert capabilities is not None

    def test_reimport_stable(self):
        """Test that reimporting gives same flags."""
        from ThermalSim.capabilities import (
            HAS_LIBS, HAS_NATIVE_CORE, HAS_NATIVE_MG, HAS_NATIVE_COMPACT, HAS_NATIVE_PCG, HAS_NATIVE_ZLINE, HAS_NATIVE_CSR, HAS_NUMBA
        )

        # Reimport
        import ThermalSim.capabilities as capabilities
        importlib.reload(capabilities)

        from ThermalSim.capabilities import HAS_NATIVE_CORE as HAS_NATIVE_CORE2
        from ThermalSim.capabilities import HAS_NATIVE_MG as HAS_NATIVE_MG2
        from ThermalSim.capabilities import HAS_NATIVE_COMPACT as HAS_NATIVE_COMPACT2
        from ThermalSim.capabilities import HAS_NATIVE_PCG as HAS_NATIVE_PCG2
        from ThermalSim.capabilities import HAS_NATIVE_ZLINE as HAS_NATIVE_ZLINE2
        from ThermalSim.capabilities import HAS_NATIVE_CSR as HAS_NATIVE_CSR2
        from ThermalSim.capabilities import HAS_NUMBA as HAS_NUMBA2

        assert HAS_NATIVE_CORE == HAS_NATIVE_CORE2
        assert HAS_NATIVE_MG == HAS_NATIVE_MG2
        assert HAS_NATIVE_COMPACT == HAS_NATIVE_COMPACT2
        assert HAS_NATIVE_PCG == HAS_NATIVE_PCG2
        assert HAS_NATIVE_ZLINE == HAS_NATIVE_ZLINE2
        assert HAS_NATIVE_CSR == HAS_NATIVE_CSR2
        assert HAS_NUMBA == HAS_NUMBA2

    def test_attributes_exist(self):
        """Test that expected attributes exist in module."""
        import ThermalSim.capabilities as capabilities

        assert hasattr(capabilities, 'HAS_LIBS')
        assert hasattr(capabilities, 'HAS_NUMPY')
        assert hasattr(capabilities, 'HAS_SCIPY')
        assert hasattr(capabilities, 'HAS_MATPLOTLIB')
        assert hasattr(capabilities, 'HAS_WX')
        assert hasattr(capabilities, 'HAS_NUMBA')
        assert hasattr(capabilities, 'HAS_NATIVE_CORE')
        assert hasattr(capabilities, 'HAS_NATIVE_MG')
        assert hasattr(capabilities, 'HAS_NATIVE_COMPACT')
        assert hasattr(capabilities, 'HAS_NATIVE_PCG')
        assert hasattr(capabilities, 'HAS_NATIVE_ZLINE')
        assert hasattr(capabilities, 'HAS_NATIVE_CSR')
        assert hasattr(capabilities, 'get_capabilities_summary')
        assert hasattr(capabilities, 'get_missing_packages')


class TestEdgeCases:
    """Edge case tests for capabilities module."""

    def test_summary_not_empty(self):
        """Test that summary is not empty."""
        from ThermalSim.capabilities import get_capabilities_summary
        result = get_capabilities_summary()
        assert len(result) > 0

    def test_summary_no_exceptions(self):
        """Test that getting summary doesn't raise exceptions."""
        from ThermalSim.capabilities import get_capabilities_summary
        try:
            result = get_capabilities_summary()
            assert result is not None
        except Exception as e:
            pytest.fail(f"get_capabilities_summary raised exception: {e}")

    def test_missing_packages_no_exceptions(self):
        """Test that get_missing_packages doesn't raise exceptions."""
        from ThermalSim.capabilities import get_missing_packages
        try:
            result = get_missing_packages()
            assert result is not None
        except Exception as e:
            pytest.fail(f"get_missing_packages raised exception: {e}")

    def test_flags_accessible_as_module_attributes(self):
        """Test that flags can be accessed as module attributes."""
        import ThermalSim.capabilities as capabilities

        assert capabilities.HAS_LIBS in [True, False]
        assert capabilities.HAS_NUMPY in [True, False]
        assert capabilities.HAS_SCIPY in [True, False]
        assert capabilities.HAS_MATPLOTLIB in [True, False]
        assert capabilities.HAS_WX in [True, False]
        assert capabilities.HAS_NUMBA in [True, False]
        assert capabilities.HAS_NATIVE_CORE in [True, False]
        assert capabilities.HAS_NATIVE_MG in [True, False]
        assert capabilities.HAS_NATIVE_COMPACT in [True, False]
        assert capabilities.HAS_NATIVE_PCG in [True, False]
        assert capabilities.HAS_NATIVE_ZLINE in [True, False]
        assert capabilities.HAS_NATIVE_CSR in [True, False]
