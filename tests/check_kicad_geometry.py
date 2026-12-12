"""Run directly with KiCad Python to exercise real polygons and connectivity."""
import importlib
import math
import os
from pathlib import Path
import sys

import pcbnew as k

os.environ["THERMALSIM_HEADLESS"] = "1"
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
api = importlib.import_module(root.name + ".headless_api")
geometry = importlib.import_module(root.name + ".geometry_mapper")


def point(x, y):
    return k.VECTOR2I(k.FromMM(x), k.FromMM(y))


def board(*, hole=False, strip=False, gap=0):
    pcb = k.BOARD()

    def rect(x, y, w, h):
        shape = k.PCB_SHAPE(pcb)
        shape.SetShape(k.SHAPE_T_RECT)
        shape.SetStart(point(x, y))
        shape.SetEnd(point(x + w, y + h))
        shape.SetLayer(k.Edge_Cuts)
        shape.SetWidth(k.FromMM(.05))
        pcb.Add(shape)

    rect(50, 50, 30 if strip else 20, 10 if strip else 20)
    if hole:
        rect(55, 55, 10, 10)
    net = k.NETINFO_ITEM(pcb, "LOAD")
    pcb.Add(net)
    pads = [("J1", 55, 55), ("J2", 75, 55)] if strip else [("H1", 52.5, 60)]
    for ref, x, y in pads:
        fp = k.FOOTPRINT(pcb)
        fp.SetReference(ref)
        fp.SetPosition(point(x, y))
        pad = k.PAD(fp)
        pad.SetNumber("1")
        pad.SetShape(k.PAD_SHAPE_RECT)
        pad.SetAttribute(k.PAD_ATTRIB_SMD)
        pad.SetLayerSet(pad.SMDMask())
        pad.SetSize(point(1, 1))
        pad.SetPosition(point(x, y))
        pad.SetNet(net)
        fp.Add(pad)
        pcb.Add(fp)

    if strip:
        # Rounded track ends add half the trace width at both sides.
        segments = [(55, 64.5 - gap/2), (65.5 + gap/2, 75)] if gap else [(55, 75)]
        for a, b in segments:
            track = k.PCB_TRACK(pcb)
            track.SetStart(point(a, 55))
            track.SetEnd(point(b, 55))
            track.SetWidth(k.FromMM(1))
            track.SetLayer(k.F_Cu)
            track.SetNet(net)
            pcb.Add(track)
    return pcb


def solve(pcb, **kwargs):
    job = dict(res=.25, h_conv=10., h_conv_bottom=0., amb=25.,
               power_pads={"H1.1": .1}, use_heatsink=False, steady_state=True)
    job.update(kwargs)
    return api.run_headless_simulation(pcb, job, generate_plots=False, generate_html=False)


def check():
    for hole, area in [(False, 400.), (True, 300.)]:
        result = solve(board(hole=hole))
        # Equal weighted layer means for this uniform, one-sided convection case.
        expected = 25. + .1 / (10. * area * 1e-6)
        mean = result["temperatures"]["mean_c"]
        assert math.isclose(mean, expected, abs_tol=.01), (mean, expected)
        print(f"{area:g} mm², mean {mean:.3f} °C")

    for gap in (0., .14):
        result = solve(board(strip=True, gap=gap), res=.5, power_pads=[],
                       current_enabled=True, current_flows=[
                           {"from": "J1.1", "to": "J2.1", "current_a": 1.25}])
        if gap:
            assert any("not electrically connected" in e["message"] for e in result["errors"])
        else:
            assert result["electrical"]["total_loss_w"] > 0
        print(f"{gap:g} mm gap, {result['status']}")

    pcb = board()
    circle = k.PCB_SHAPE(pcb)
    circle.SetShape(k.SHAPE_T_CIRCLE)
    circle.SetLayer(k.Eco1_User)
    circle.SetCenter(point(60, 60))
    circle.SetEnd(point(65, 60))
    circle.SetWidth(0)
    pcb.Add(circle)
    grid = geometry.build_geometry_state(pcb, [k.F_Cu, k.B_Cu], 200, 200, 50, 50, .1,
                                         {"area_mode": "full", "use_heatsink": True})
    area = float(grid.heatsink_mask.sum()) * .01
    assert math.isclose(area, math.pi * 25., rel_tol=.005), area
    print(f"Circular contact {area:.3f} mm²")


if __name__ == "__main__":
    check()
