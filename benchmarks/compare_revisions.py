"""Linux headless benchmark. Run once per sample from the boards' parent directory."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["THERMALSIM_HEADLESS"] = "1"

import pcbnew as k


def strip_board():
    """Two SMD terminals joined by 20 mm of 1 mm copper."""
    def pt(x, y):
        return k.VECTOR2I(k.FromMM(x), k.FromMM(y))

    board = k.BOARD()
    outline = k.PCB_SHAPE(board)
    outline.SetShape(k.SHAPE_T_RECT)
    outline.SetStart(pt(50, 50))
    outline.SetEnd(pt(80, 60))
    outline.SetLayer(k.Edge_Cuts)
    outline.SetWidth(k.FromMM(.05))
    board.Add(outline)
    net = k.NETINFO_ITEM(board, "LOAD")
    board.Add(net)
    for ref, x in (("J1", 55), ("J2", 75)):
        fp = k.FOOTPRINT(board)
        fp.SetReference(ref)
        fp.SetPosition(pt(x, 55))
        pad = k.PAD(fp)
        pad.SetNumber("1")
        pad.SetShape(k.PAD_SHAPE_RECT)
        pad.SetAttribute(k.PAD_ATTRIB_SMD)
        pad.SetLayerSet(pad.SMDMask())
        pad.SetSize(pt(1, 1))
        pad.SetPosition(pt(x, 55))
        pad.SetNet(net)
        fp.Add(pad)
        board.Add(fp)
    track = k.PCB_TRACK(board)
    track.SetStart(pt(55, 55))
    track.SetEnd(pt(75, 55))
    track.SetWidth(k.FromMM(1))
    track.SetLayer(k.F_Cu)
    track.SetNet(net)
    board.Add(track)
    return board


def load_case(case):
    if case == "dc":
        flow = {"from": "J1.1", "to": "J2.1", "current_a": 6.}
        return strip_board(), dict(current_enabled=True, current_flows=[flow],
                                   electro_thermal_coupling=True, power_pads=[],
                                   use_heatsink=False, amb=25.)
    files = {
        "an": "AN4867_L9960_ThermalTest/AN4867_L9960.kicad_pcb",
        "paper": "PaperNode-S3/kicad/PaperNode_S3.kicad_pcb",
        "esp": "ESP32_RGB/ESP32_RGB.kicad_pcb",
    }
    board = k.LoadBoard(files[case])
    if case == "an":
        return board, dict(amb=115., thick=1.6, h_conv=10., use_heatsink=True,
                           pad_th=1., pad_k=3., power_pads={"U1.37": 5.})
    pads = {"U2.17": .75} if case == "paper" else {"U2.1": .1}
    return board, dict(amb=25., use_heatsink=False, power_pads=pads)


def memory():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:")):
            key, value, _ = line.split()
            fields[key[:-1]] = int(value) / 1024
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("case", choices=["an", "esp", "paper", "dc"])
    parser.add_argument("mm", type=float)
    parser.add_argument("--seconds", type=float, default=0., help="0 for steady state")
    args = parser.parse_args()
    root = args.checkout.resolve()
    sys.path.insert(0, str(root.parent))
    api = importlib.import_module(root.name + ".headless_api")
    if not (api.HAS_NATIVE_COMPACT and api.HAS_NATIVE_MG):
        raise RuntimeError("Missing native library")
    board, job = load_case(args.case)
    job.update(grid_detail_level="custom", grid_node_budget=24000000,
               res=args.mm, area_mode="full", steady_state=not args.seconds,
               time=args.seconds or 120.)
    info = dict(version=root.name, case=args.case, mm=args.mm, seconds=args.seconds)
    solve = api.run_simulation_matrix_free

    def measured(config, operator, *a, **kw):
        info.update(nodes=operator.shape[0], operator=type(operator).__name__)
        result = solve(config, operator, *a, **kw)
        info.update(steps=result.step_counter, iterations=result.k_norm_info.get("avg_pcg_iterations"))
        return result

    api.run_simulation_matrix_free = measured
    before = memory()
    start = time.perf_counter()
    result = api.run_headless_simulation(board, job, generate_plots=False, generate_html=False)
    elapsed = time.perf_counter() - start
    after = memory()
    if result["status"] != "ok":
        raise RuntimeError(result["errors"])
    info.update(elapsed=elapsed, peak=after["VmHWM"], base=before["VmRSS"],
                extra=after["VmHWM"]-before["VmRSS"], swap=after["VmSwap"],
                tmax=result["temperatures"]["max_c"])
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
