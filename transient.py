"""Time-dependent power sources shared by the GUI and headless workflows."""

import numpy as np


def with_joule(base, losses):
    """Keep the PWL quadrature and breakpoints when adding static DC losses."""
    def power(t):
        return base(t) + losses
    if hasattr(base, "breakpoints"):
        power.breakpoints = base.breakpoints
    if hasattr(base, "step_average"):
        power.step_average = lambda a, b: base.step_average(a, b) + losses
    return power


class ThermalFeedback:
    """Explicit temperature feedback, refreshing DC paths after 2 K of local drift."""

    def __init__(self, initial, solve, amb):
        self.initial = self.last = initial
        self.solve = solve
        self.reference = float(amb)
        self.passes = 1
        q_init = getattr(initial, "q_joule", None)
        self._active_mask = (np.asarray(q_init) > 0.0) if q_init is not None and np.any(q_init) else None

    def update(self, temperature):
        if self._active_mask is not None and self._active_mask.shape == temperature.shape:
            ref = self.reference if np.isscalar(self.reference) else self.reference[self._active_mask]
            drift = float(np.max(np.abs(temperature[self._active_mask] - ref)))
        else:
            drift = float(np.max(np.abs(temperature - self.reference)))
        if drift >= 2.0:
            result = self.solve(temperature, self.last)
            if not result.valid:
                raise ValueError("Transient DC solve failed: " + ", ".join(result.errors))
            self.last = result
            self.reference = temperature.copy()
            self.passes += 1
        return self.last.q_joule - self.initial.q_joule


class Junction:
    """One thermal RC between the die and weighted pads, eliminated implicitly."""

    def __init__(self, desc, pad, source, ambient):
        self.name = str(desc.get("name") or f"{desc.get('ref', '')}.{desc.get('pad', '')}")
        self.idx, self.w = pad.indices, pad.weights
        self.r = desc.get("rth_jc_k_w")
        self.c = float(desc.get("junction_capacity_j_k", 0) or 0)
        if self.c < 0 or not np.isfinite(self.c) or (self.c and not self.r):
            raise ValueError("Junction capacity requires positive RθJC and finite C ≥ 0.")
        self.source = source
        self.t = self.prev = float(ambient)
        self.history = []
        self.prev_power = 0.

    def prepare(self, rhs, t, dt, bdf):
        from .simulation_core import _pwl_interval_average
        kind, data = self.source
        avg = float(data) if kind == "const" else _pwl_interval_average(*data, t, t + dt)
        power = 1.5 * avg - 0.5 * self.prev_power if bdf else avg
        self.prev_power = avg
        history = (2 * self.t - .5 * self.prev if bdf else self.t) * self.c / dt
        self.alpha = 1 / (1 + self.r * self.c * (1.5 if bdf else 1.) / dt)
        self.offset = (power + history) * self.alpha
        rhs[self.idx] += (self.offset - power) * self.w

    def record(self, t, pad_temp):
        if self.r is None:
            return
        if self.c:
            if t > 0:
                self.prev, self.t = self.t, self.alpha * pad_temp + self.r * self.offset
        else:
            kind, data = self.source
            power = float(data) if kind == "const" else float(np.interp(t, *data))
            self.t = pad_temp + self.r * (0 if t == 0 and kind == "const" else power)
        self.history.append(self.t)


def prepare_transient(config, descriptors, pads, sources, settings, electrical,
                      solve_dc, board, terminals, dc_config, buses):
    if config.steady_state:
        return
    config.track_component_peaks = bool((settings.get("limits") or {}).get("components"))
    config.junctions = [
        Junction(desc, pad, source, config.amb)
        for desc, pad, source in zip(descriptors, pads, sources)
        if pad.indices.size
    ]
    if electrical is None or not settings.get("electro_thermal_coupling", True):
        return
    if electrical.q_joule is None or not electrical.total_loss_w:
        return

    def solve(field, previous):
        from .simulation_core import call_with_supported_kwargs
        return call_with_supported_kwargs(solve_dc, board, terminals, dc_config, optional_kwargs={
            "temperature_field": field,
            "equipotential_buses": buses or None,
            "prepared_bundle": getattr(previous, "prepared_bundle", None),
            "initial_potentials": getattr(previous, "potentials_by_net", None),
            "keep_bundle": field.size < 10_000_000,
        })
    config.feedback = ThermalFeedback(electrical, solve, config.amb)
    config.early_stop = False


def apply_junction_metrics(metrics, history, amb):
    if not history:
        return
    probes = history.get("pads") or []
    by_name = {}
    for probe in probes:
        name = probe.get("name")
        if name is not None:
            by_name.setdefault(name, []).append(probe)
    for idx, row in enumerate(metrics):
        name = row.get("name")
        if name in by_name and by_name[name]:
            probe = by_name[name].pop(0)
        elif idx < len(probes):
            probe = probes[idx]
        else:
            continue
        if not probe.get("tj_c"):
            continue
        row["t_j_c"] = probe["tj_c"][-1]
        row["delta_t_j_c"] = row["t_j_c"] - amb
        row["peak_t_j_c"] = max(probe["tj_c"])
        row["peak_t_j_time_s"] = history["times_s"][int(np.argmax(probe["tj_c"]))]
        row["junction_capacity_j_k"] = probe.get("junction_capacity_j_k", 0.)
        if row["junction_capacity_j_k"]:
            row["rth_ja_k_w"] = None
