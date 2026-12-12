# KiCad Thermal Sim - Fast Multi-Layer Copper Thermal Simulation for KiCad

![Simulation results](docs/images/result.png "6-layer thermal simulation results")

**KiCad Thermal Sim** is a lightweight KiCad 9.0 & 10.0 PCB Editor plugin for fast, layout-oriented **heat spreading simulation across all copper layers** (`F.Cu` to `B.Cu`, including inner layers).

This is **not** a full 3D CFD/FEA solver. It is intended as a practical engineering tool to quickly answer:

- Where are the **hotspots** on each copper layer?
- How much do **copper pours/planes** and **via stitching** help?
- Which layout variant is **better** in an A/B comparison?
- How does heat distribute through the **stackup**?
- How much extra heat is created by **DC current flow** in copper?
- Which grid settings were actually used when automatic coarsening protects runtime?

---

## What It Simulates

- **2D in-plane conduction** on each copper layer using exact harmonic series Cu/FR4 sheet conductances (including parallel FR4 on copper cells) and continuous sub-grid trace mapping.
- **Vertical coupling** between adjacent copper layers through FR4 and via enhancement.
- **Direct Steady-State (final temperature)** with Full-Multigrid (FMG) warm start and live PCG convergence progress, solving $K \cdot T = Q + b$ directly in a single solve for constant heat sources.
- **Geometric multi-phase transient time integration** (5-phase geometrically growing BDF2 stepping — 5–8x faster on long transients — with linear PCG warm-start extrapolation, PWL breakpoint alignment and step-averaged power integration, and lossless early steady-state stop).
- **Native C++/OpenMP v6 Compact Low-RAM & Electrical CSR Core** (`thermalsim_core.dll`, `libthermalsim_core.so`, `libthermalsim_core.dylib`) solving **6M-node steady-state boards in ~5 s at ~725 MB Peak RSS**, with on-the-fly Level-0 mask+LUT evaluation, fused single-pass stencil loops, mixed-precision `float32` multigrid V-cycles with a symmetric Red-Black Z-line Thomas smoother, OpenMP CSR electrical kernels, 64-thread OpenMP cap, x86-64 AVX2/FMA optimization, and automatic pure-NumPy fallback (zero runtime SciPy dependency).
- **Manual power injection** from explicitly configured **Heat Sources** (single pads or multi-pad **heat-source groups** with `Area`-weighted or `Equal` distribution, constant power or time-varying **PWL power profiles**, and optional **`R_th,jc`** coupled as a 0D junction node in the solver for physically consistent **`T_j`** and **`R_th,ja`** estimation) with **exact KiCad 9/10 pad rasterization** (`GetLayerSet()` `B.Cu` SMD pads, multi-layer PTH power injection across spanned copper layers, rotated & offset pads, and zero FR4 power bleed).
- Optional **DC current-flow heating** with Pad-to-Pad flows (`1->1`, `1->N`, `N->M`), **Equipotential** natural copper current sharing, sub-grid narrow trace resistance correction, and **temperature-dependent electro-thermal coupling** ($\rho_{\text{Cu}}(T)$), accelerated by Geometric-Aggregation Multigrid PCG, per-net tight 2D bounding-box cropping, parallel multi-net solving, and coupling-pass geometry bundle reuse with potential warm-start.
- **Convection** to ambient on top and bottom outer surfaces.
- Optional **Thermal Pad (`User.Eco1`)** geometry with **Fixed temperature** (exact energy balance against `pad_sink_temp_c`) or **Dynamic heatsink (0D)** ($R_{\text{th}}$, mass/material presets, live $C_{\text{hs}}$ & $\tau$, plus **Heatsink Temp** and **Heat Removal Split** in reports).
- **Calibrated RAM & runtime estimates** across Compact Native C++ and Legacy solver modes (~55–85 MB per 1M thermal nodes, ~85–130 MB/M with Current Heating; 93.7M nodes in ~4.75–5.0 GB RAM, −240 MiB Peak RAM in v0.5.6).
- **Fast scanline zone polygon rasterization** and **continuous cancellable progress** (with elapsed time and English phase ETA) across both **Preview** and **Run**.
- Current-path diagnostics: Euclidean ($\sqrt{I_x^2 + I_y^2}$) copper current density (`A/mm²`) with `P99` & peak metrics, per-layer loss & density breakdown, effective resistance, equivalent voltage drop, terminal current sharing (`Share %`) & potentials (`mV`), **Top Vias by Current** (with `Peak Gap` & barrel `A/mm²` overload diagnostics), **Joule loss map**, and **Current density map (`A/mm²`)**.
- Per-pad **Thermal Resistance (`R_th` / `Z_th(t)`)** reporting in both HTML reports and `summary.json` (`R_th,eff`, `R_th,peak`, `R_th,pad->sink`, housing-cooled `R_th,Top->Bot` / `R_th,TIM` split, and exact isolated `R_th,self` + `Coupling ΔT` thermal crosstalk).
- Persistent compressed `.npz` disk geometry cache and hotspot-preserving downsampled HTML interactive heatmaps for million-node grids.
- **Headless CLI & AI Agent JSON API** (`inspect`, `validate`, `run`, `sweep`, `compare`, `summary.json`, `schema/*.json`).

### Branch 6a3

Run the unit tests with `python -m pytest`. With the KiCad Python bindings installed, run `python tests/check_kicad_geometry.py` for the analytical board-area comparison, track gap and circular contact checks.

- **Board geometry.** Close the Edge.Cuts contour. The solver excludes voids and uses cell coverage for partial edges and Eco1 contacts. Nonrectangular boundaries use 8 × 8 samples per cell. Narrow traces use an approximate copper fraction. Via conductance accounts for the distance between copper midplanes. Board heat capacity excludes the displaced material.
- **Resolution.** Verify narrow gaps, parallel routes, thermal bottlenecks and small contacts by refining the grid. A connected net can still acquire a shorter path on a coarse grid. For fractional geometry, via corrections and custom materials, the native solver now shares identical vertical columns without rounding the physical coefficients. Rebuild the native core after switching branches. Older libraries and unusually diverse column profiles use the higher-memory structured solver automatically.
- **Memory.** The preflight estimate includes extra workspace for transient runs. On Linux and Windows a warning appears if the upper estimate exceeds 80% of currently available RAM. It does not change the mesh. The [memory benchmark](benchmarks/6a3.md) records the first round of optimizations.
- **Speed.** The solver accounts for larger in-plane cell spacing on multigrid auxiliary levels. New native kernels rasterize polygon spans and update PCG search directions directly from multigrid buffers. The fine grid and convergence tolerances are unchanged. See the [speed benchmark](benchmarks/6a3_speed.md) for the current timing, peak memory and temperature comparisons.
- **Stackup.** Enter positive SI values under Material overrides. The optional JSON `materials` keys are `k_cu`, `k_fr4_xy`, `k_fr4_z` (W/m·K), `rho_cu`, `rho_fr4` (kg/m³), `cp_cu` and `cp_fr4` (J/kg·K). In-plane FR4 conductivity defaults to the through-plane value.
- **Junction model.** Use junction-to-case resistance on the pad side. A positive `junction_capacity_j_k` in J/K adds one lumped thermal mass and requires positive `rth_jc_k_w`. Zero or omitted capacity gives the instantaneous estimate. A single RC is an approximation to package dynamics.
- **Peaks.** Limits and summary cards use solved time steps, including PWL breakpoints. Layer maps and `t_j_c` describe the final state. Transient source metrics include `peak_t_j_c` and `peak_t_j_time_s`. Refine the time and spatial discretization when evaluating short pulses.

### What's New in v0.6.1

- **Closed Enclosure Mode (`environment_mode`)**:
  - New **Environment** selector (`Open air (to ambient)` vs. `Closed enclosure (to sink/housing)`) in **Advanced -> Solver** and `--environment-mode` CLI flag.
  - In **Closed enclosure** mode, top (`h_conv`) and uncovered bottom (`h_conv_bottom`) surfaces couple internally to the 0D enclosure/heatsink sink node (or fixed enclosure temperature) instead of leaking directly to ambient air, guaranteeing 100% of PCB heat flows through the enclosure (`T_hs = T_amb + R_th,hs * P_total`). Works both with and without a TIM pad.
  - HTML report and `summary.json` break down heat transfer into TIM pad vs. internal top/bottom enclosure convection.
- **Specific Blocking Input Feedback**:
  - Per-field GUI validation (`get_values_with_errors()`) and detailed preflight messages identify exact invalid fields, missing pad names, unbalanced current nets (with amp imbalance), invalid power/PWL sources, and unwritable output paths in the footer and Run button tooltip.
- **Automatic Settings Snapshot per Run**:
  - Every GUI and headless simulation run automatically saves `thermal_sim_settings.json` inside its output directory alongside the report and results (including live-edited report notes).

### What's New in v0.6.0

- **Multi-Pad Heat-Source Groups & Coupled 0D Junction Nodes (`R_th,jc` / `T_j`)**:
  - Group multiple pads of a component into a single heat source (**Area-weighted** or **Equal** power distribution, **Group / Ungroup**, and **Pick Pads...**).
  - Optional **`R_th,jc`** (K/W) couples a lumped **0D junction node** directly in the solver matrix across the source's pad(s), distributing heat according to local thermal resistance so `T_j > T_pad,max` holds physically without uniform-flux hotspot artifacts (`R_th,jc` remains completely optional; leaving it blank preserves standard uniform-flux heating).
  - Reports **`T_j`**, **`R_th,ja`**, **`Max Junction (T_j)`**, transient **`T_j(t)`** curves, and enforces **`limits.max_tj_c`** in CLI/headless runs.
- **HTML Report Overhaul & Editable Notes**:
  - Visual stackup diagram, **Custom Stackup** header pill, interactive per-pad transient temperature chart (**Hotspot / Average / Junction (`T_j`)** toggle, legend filtering, and CSV export), and editable self-saving report notes (`Ctrl+S`, file-handle caching, auto-save).
  - In-dialog **Report Notes** tab (stays editable while a simulation runs via the inline footer progress bar) and **Edit Report** live-save server.
- **Custom Stackup Override**:
  - Dedicated **Stackup** tab to inspect and override per-layer copper and dielectric thicknesses when board stackup metadata is missing or needs what-if adjustment.
- **Wave 1 Physics & CLI/API Fixes**:
  - Prefer `GetBoardEdgesBoundingBox()` over `GetBoundingBox()`, track transient `T_peak` across all time steps for `limits_check`, lower minimum TIM thickness to `1 µm`, and enforce strict `schema/job.schema.json` validation.

### What's New in v0.5.7

- **Zero-SciPy Runtime**: Removed the runtime `scipy` dependency — only `numpy` and `matplotlib` are required for all thermal, electrical, and headless workflows.
- **Native C++/OpenMP v6 ABI (CSR Electrical Kernels)**: Added OpenMP-parallel CSR electrical kernels (`connected_components`, `spmv`, `jacobi_smooth`, `galerkin_coarsen`) with pure-NumPy fallbacks and dense `np.linalg.cholesky` / `np.linalg.solve` for small nets and coarsest multigrid levels.
- **Unified Matrix-Free Thermal Solver**: Consolidated thermal solving on the matrix-free structured solver with pure-NumPy Cholesky coarse solve, eliminating `scipy.sparse` matrices while preserving full CLI, GUI, and `summary.json` compatibility.

### What's New in v0.5.6

- **Native C++/OpenMP v5 ABI**: Added symmetric Red-Black Z-line Thomas smoother (`thermalsim_rbgs_zline_compact_f32` / `thermalsim_rbgs_zline_f32`) for stronger vertical multigrid coupling across thin FR4 layers.
- **Fused Single-Pass Stencil & Lower Peak RAM**: Combined compact stencil application into a fused single-pass loop, cutting Peak RAM by **240 MiB** at **93.7M** nodes.
- **64-Thread OpenMP Cap & AVX2/FMA Flags**: Capped OpenMP worker pools at 64 threads to prevent high-core-count contention and enabled x86-64 AVX2/FMA flags (`/arch:AVX2` / `-mavx2 -mfma`) in `native/CMakeLists.txt`.

---

## Installation

Compatible with **KiCad 9.0** and **KiCad 10.0** on Windows, Linux, and macOS.

### Option A: KiCad Plugin Manager

1. Download the latest `ThermalSim-vX.Y.Z.zip` from the [Releases](https://github.com/PoeAlex/KiCad_Thermal_Sim/releases) page.
2. In KiCad 9.0 or 10.0, open **Plugin and Content Manager**.
3. Click **Install from File...** and select the downloaded ZIP.
4. Restart KiCad.
5. On first run, the plugin detects missing dependencies and offers to install them automatically.

### Option B: Manual Copy

1. Download or clone this repository.
2. Copy the plugin folder (containing `__init__.py`, `thermal_plugin.py`, and the other `.py` modules, plus the optional native shared library if built) into KiCad's plugin directory for your version (`9.0` or `10.0`):

   - **Windows**:
     - KiCad 9.0: `%APPDATA%\kicad\9.0\scripting\plugins\`
     - KiCad 10.0: `%APPDATA%\kicad\10.0\scripting\plugins\`
   - **Linux**:
     - KiCad 9.0: `~/.local/share/kicad/9.0/scripting/plugins/`
     - KiCad 10.0: `~/.local/share/kicad/10.0/scripting/plugins/`
   - **macOS**:
     - KiCad 9.0: `~/Library/Application Support/kicad/9.0/scripting/plugins/`
     - KiCad 10.0: `~/Library/Application Support/kicad/10.0/scripting/plugins/`

3. Restart KiCad.
4. On first run, the plugin offers to install missing packages (`numpy`, `matplotlib`) automatically.

Alternatively, install packages manually in the **KiCad 9.0 / 10.0 Command Prompt** (or your system Python on Linux):

```bash
pip install numpy matplotlib
```

Run the plugin in PCB Editor via **Tools -> External Plugins -> 2.5D Thermal Sim**.

---

## Quick Start

1. Open your PCB in **KiCad PCB Editor**.
2. Select one or more pads if you want to pre-fill manual heat sources.
3. Run **Tools -> External Plugins -> 2.5D Thermal Sim**.
4. Use **Heat Sources** to add pads that dissipate manual power, then enter constant W values or PWL file paths.
5. Choose **Steady-state (final temperature)** or set **Duration**, **Ambient**, and **Resolution** on the **Overview** tab.
6. Optionally use **Current Heating** to add source/sink pads and per-pad currents for copper `I^2R` heating.
7. Optionally use **Advanced** for the simulation area, thermal pad, convection, and solver settings.
8. Click **Preview** to check the mapped geometry, then **Run**.

![GUI overview tab](docs/images/gui_sim.png "Overview tab")

![GUI heat sources tab](docs/images/gui_powerpads.png "Heat Sources tab")

![GUI current heating tab](docs/images/gui_current-paths.png "Current Heating tab")

![GUI advanced tab](docs/images/gui_adv.png "Advanced tab")

---

## GUI Settings

The resizable dialog keeps board context and live preflight status visible above and below compact tabs:

- **Overview** - steady-state toggle, duration, ambient temperature, target cell size, compute budget, live cost estimate, output, and collapsible board details.
- **Heat Sources** - single-pad or grouped multi-pad heat sources (`Area` / `Equal` distribution) with constant W, PWL profiles, and optional `R_th,jc` (K/W) for coupled 0D junction temperature (`T_j`) estimation.
- **Current Heating** - DC current source/sink terminals for Joule heating.
- **Stackup** - detected copper/dielectric stackup with optional custom thickness overrides.
- **Report Notes** - live-editable simulation notes (remains editable while solving via the inline footer progress bar) synced with the HTML report.
- **Advanced** - collapsible simulation-area, thermal-pad, and solver settings.

The header summarizes the board, copper-layer count, heat sources, and current-balance state. The fixed footer shows the requested versus actual grid, readiness warnings, and the main **Preview** and **Run Simulation** actions. Help and settings import/export are available from **More**. After a successful run, the dialog retains maximum temperature, elapsed time, and shortcuts to the report and output folder.

### Overview Tab

#### Board Info

Shows detected copper layers with thicknesses and dielectric gaps parsed from the board stackup. Pads selected when the dialog opened are shown only as a convenience; simulation roles are configured in **Heat Sources** and **Current Heating**.

#### Main Settings

- **Steady-state (final temperature)** - solves $K \cdot T = Q + b$ directly in a single solve for constant heat sources (with FMG warm start and live PCG convergence progress), skipping transient time stepping and solving million-node multilayer PCBs in ~1–5 seconds. This is the default for new boards. Disable it for transient analysis. A PWL source automatically selects transient mode.
- **Duration (sec)** - total simulated time in transient mode. Transient BDF2 uses geometric multi-phase time stepping (`Auto`, 5–8x faster on long transients), linear PCG warm-start extrapolation, and lossless early steady-state stop when temperatures have converged.
- **Ambient Temp (C)** - reference temperature. Results are relative to ambient.
- **Target Cell Size (mm)** - desired spatial grid size (`0.01`–`10.0 mm` in the GUI). Smaller values improve hotspot and trace localization but increase runtime.
- **Compute Budget** - based on total solver nodes across all copper layers, with an **85% auto-coarsening target** when a requested resolution exceeds the budget:
  - **Fast** - up to **1M** nodes
  - **Balanced** (default) - up to **3M** nodes
  - **Detailed** - up to **8M** nodes
  - **Very detailed** - up to **16M** nodes
  - **Custom** - explicit upper limit up to **400M** nodes (~55–85 MB per 1M thermal nodes with the Compact Native C++ core, ~85–130 MB/M with Current Heating; values above 25M can use several GB of RAM)

The live estimate shows requested versus actual cell size, grid dimensions, total nodes, approximate resolvable feature size, calibrated memory range, and a relative runtime class. For large boards, ThermalSim automatically coarsens the requested cell size toward 85% of the selected budget so you keep most of your chosen detail while staying within limits. The report records the requested and actual resolution, compute budget, and simulated board fraction.

#### Output

- **Show All Layers** - display results for all copper layers.
- **Save Snapshots** - store intermediate temperature images (transient mode).
- **Snapshot Count** - number of intermediate snapshots (transient mode).
- **Output Folder** - where the timestamped result folder is created.

#### Settings Files

- **Load Settings...** - load a JSON settings file from any folder and apply it to the open dialog.
- **Save Settings...** - save the current dialog values as a JSON settings file.

Automatic settings are kept in the user's ThermalSim configuration directory under `boards/`, keyed by the full board path. Running an unsaved board does not create shared defaults. After a rename, use **Load Settings** to recover an earlier run's settings.

### Heat Sources Tab

Manual pad power is configured separately from current-flow terminals.

1. Select pads in KiCad.
2. Click **Add each** for one source per pad or **Add as Group** to share a single power across pads.
3. Double-click the W or RθJC cell to edit it. Double-click the source name for distribution, resistance and optional junction heat capacity.
4. Use **Apply** for selected rows or **All rows** to deliberately fill the table. A single source is targeted automatically. Use semicolons to separate values when entering decimal commas.
5. **Undo** and **Redo** restore up to 50 table changes independently for sources and flows. Grouping preserves original constant powers. Editing the total rescales them proportionally on ungrouping. Keep PWL profiles and dynamic junctions separate.

The Heat Sources table is:

| Column | Meaning |
|--------|---------|
| Pad | Footprint/pad name |
| Net | KiCad net name |
| Layer | Pad layer |
| Power W/PWL | Constant W value or PWL file path |

Accepted power entries:

| Entry | Meaning |
|-------|---------|
| `1.0` | 1 W constant on selected/listed power pads |
| `1,0; 0,5; 2,0` | Per-pad constant power in table order |
| `C:\sim\ramp.pwl` | Same PWL profile for selected/listed pads |
| `1.0; C:\sim\ramp.pwl` | Pad 1 = 1 W constant, Pad 2 = PWL file |

For backward compatibility, pads selected before opening the dialog pre-fill the Heat Sources table when no saved `power_pads` setting exists.

#### PWL File Format

PWL files are LTspice-style text files with two columns:

```text
; Comment lines start with ; or *
; Time(s)  Power(W)
0.0        0.0
0.001      1.0
0.005      2.5
0.010      2.5
0.020      0.0
```

- Time is in seconds.
- Power is in watts.
- Time values must be monotonically increasing.
- Power is linearly interpolated between points and held at the first/last value outside the defined range.

### Current Heating Tab

Enable current heating to calculate copper `I^2R` losses from **Pad-to-Pad Current Flows** (`1->1`, `1->N`, `N->M`, and multiple superposed flows on the same net):

1. Select two same-net pads in KiCad and click **1 → 1 from KiCad**, check the direction and enter the total current. Use **Swap ends** to reverse the flow. Alternatively click **New Flow** and add **From (Source)** and **To (Sink)** pads using **Add Selected** (from KiCad selection) or **Pick...** (browse all board pads filtered by net directly inside the dialog).
2. Choose how current is distributed on each side:
   - **Equipotential (Auto)** — models parallel pins tied by a low-impedance external bus/package lead (`EquipotentialBus`), letting the solver compute **natural copper-resistance current sharing** and per-pad currents automatically.
   - **Equal Split** — divides the total flow current evenly across the listed pads.
   - **Fixed per Pad** — assigns explicit per-pad currents (e.g. `3, 3, 3 A` across 3 sink pads), automatically balancing the total flow current on the opposite side with no manual `+`/`-` sign math.
3. Both ends default to automatic current sharing. A fixed per-pad list determines the total. The solver checks terminal connectivity through KiCad before rasterization and accounts for explicit external buses. With thermal feedback enabled, DC losses are refreshed after 2 K of local drift during transient runs. Steady runs iterate up to three passes.

Current heating is additive with **Heat Sources**:

```text
total heat = manual pad power + calculated Joule copper loss
```

Power pads and current terminals may be different pads. Area limiting remains available with current heating: ThermalSim includes every pad, track, via/PTH, and filled zone belonging to the active current nets, then expands that geometry by the configured thermal margin. A large active plane may therefore require almost the full board.

The report shows **Path Current** as the useful current value. For a `+5 A` source and a `-5 A` sink, the path current is `5 A`. The internal sum of absolute terminal currents (`10 A` in that example) is kept only in raw diagnostics. Legacy `current_groups` configs are automatically migrated when loaded.

### Advanced Tab

#### Geometry Filters

- **Ignore Traces** - exclude copper traces from the conductivity map; zones, pours, and pads still contribute.
- **Limit to Active Sources and Current Paths** - crop the rectangular solver domain around heat sources and complete active current-net geometry.
- **Thermal Margin (mm)** - additional board area around sources and current paths. A practical starting point is 10-30 mm.

The preflight status shows the effective dimensions and percentage of the board. All copper inside the rectangular domain remains part of the thermal model. If active-net geometry cannot be inspected safely, ThermalSim falls back to the full board and reports a warning.

#### Thermal Pad (`User.Eco1`)

- **Enable Pad Simulation** - treat `User.Eco1` geometry as a thermal interface zone with enhanced bottom-side heat removal.
- **Pad Thickness (mm)** - thermal interface thickness.
- **Pad Cond. (W/mK)** - thermal interface conductivity.
- **Pad Heat Cap. (J/m2K)** - additional areal heat capacity.
- **Contact factor** - effective interface contact factor (`0.05`–`1.0`, default `0.2`).
- **Sink model** - choose between two thermal boundary models:
  - **Fixed temperature** - couples the thermal pad to ambient or a custom fixed sink temperature (infinite thermal mass).
  - **Dynamic heatsink (0D)** - couples the thermal pad to a lumped 0D heatsink node with heatsink-to-ambient thermal resistance ($R_{\text{th}}$ in K/W) and optional thermal mass from weight (g) and material preset (**Aluminium**, **Copper**, **Steel**, **Magnesium**, or **Custom** $c_p$). The GUI shows live thermal capacity ($C_{\text{hs}}$) and time constant ($\tau = R_{\text{th}} \cdot C_{\text{hs}}$); setting mass to `0 g` models an instantaneous heatsink. Reports include the heatsink temperature and heatsink-vs-PCB-air heat removal split.

#### Solver

- **Convection top (W/m2K)** - effective top-surface heat transfer coefficient (convection + radiation: insulated ~0–2, still air ~8–12, fan ~25–100; minimum `0.0`). Default is `10.0`.
- **Convection bottom (W/m2K)** - effective bottom-surface heat transfer coefficient (convection + radiation; minimum `0.0`). Default is `10.0` (in headless/legacy configs, omitting `h_conv_bottom` falls back to `h_conv`).
- **Via plating (um)** - via and PTH barrel copper plating wall thickness (`5.0`–`100.0 um`, default `25.0 um`). Automatically disabled when **Copper-filled** is selected. ThermalSim reads actual KiCad drill diameters (`GetDrillValue()` / `GetDrillSize()`) and computes resolution-invariant physical barrel conductance across all grid cell sizes, with additive overlapping-via accumulation, per-layer-gap blind/buried via isolation, copper-midplane-to-midplane barrel length, and empty-layer via-to-via isolation.
- **Via fill** - choose between **Plated (standard)** (hollow/resin-filled plated barrel) and **Copper-filled** (solid copper VIPPO barrel).
- **PCB Thickness (mm)** - overall board thickness. Automatically filled and locked from the parsed PCB stackup when available; editable only as a fallback when the board file has no stackup thickness.
- **Compute Engine** - `Auto` selects the matrix-free CPU engine (with FMG-warm-started geometric multigrid PCG) for larger jobs (starting at 50k nodes when the Native C++/OpenMP v6 Compact Low-RAM core is active, or 250k nodes without it) and uses pure-NumPy dense/CG solving for small jobs. Both engines remain manually selectable.
- **Time Stepping** - `Auto` selects 5-phase geometric BDF2 stepping on matrix-free transient runs (5–8x faster on long transients with lossless steady-state convergence), alongside `Legacy 3-phase`, `2-phase`, and `Uniform BDF2`.
- **Capabilities** - detected solver backend, including the Native C++/OpenMP v6 Compact Low-RAM, Fused PCG, and Electrical CSR core (`thermalsim_core.dll`, `libthermalsim_core.so`, or `libthermalsim_core.dylib`).

The **Balanced** compute budget (3M nodes) is the default. Presets use total solver nodes, so a four-layer board automatically receives fewer 2D cells than a two-layer board at the same budget. When auto-coarsening is needed, ThermalSim targets 85% of the budget so headroom is preserved without sacrificing unnecessary resolution.

The fast engine applies the finite-volume operator on the uniform multilayer grid without constructing a large global COO/CSR matrix. Native runs use the **Native C++/OpenMP v6 Compact Low-RAM & Fused PCG Core** — evaluating Level-0 stencil conductances and capacities on the fly from compact `bool`/`float32` masks and per-layer lookup tables (LUTs), running a fused single-pass stencil loop and mixed-precision `float32` multigrid V-cycle preconditioners (symmetric Red-Black Z-line Thomas smoother) inside a fused `float64` outer PCG loop (`6M` nodes steady-state in ~5 s at ~725 MB Peak RSS; `25M+` nodes in ~2 GB RAM; `93.7M` nodes with −240 MiB Peak RAM reduction), and releasing solver scratch/operator caches automatically after each run (and in-memory caches when the dialog closes). Reports show the total grid nodes, PCG iterations, and residual.

---

## Preview

The **Preview** button generates a geometry visualization showing copper distribution, power/current pad locations, via regions, and the effective simulation-area boundary on each layer. Its header reports the cropped dimensions and percentage of the board.

ThermalSim uses the copper-zone fills already stored by KiCad. If zones are stale or unfilled, press **B** in PCB Editor before Preview or Run. The plugin does not refill zones automatically because this can block the interface for minutes on large boards and is unstable in some KiCad builds.

Rasterized board geometry is cached on disk using safe compressed `.npz` archives (no pickle), so repeated previews and parameter sweeps on the same board skip redundant geometry rasterization.

![Preview](docs/images/preview.png "KiCad editor with geometry preview")

---

## Report Output

Each run creates a timestamped result folder, for example `Thermalsim_20260426_111121/`.

Typical files:

- `thermal_report.html` - main report with summary cards (including **Max Junction (T_j)**, **Heatsink Temp** & **Heat Removal Split**), **Custom Stackup** header pill, visual stackup diagram, per-pad **`R_th` / `Z_th(t)`** thermal resistance table, interactive per-pad transient chart (**Hotspot / Average / Junction (`T_j`)** toggle, legend filtering, CSV export), editable self-saving notes (`Ctrl+S`), settings, diagnostics, images, and an interactive ROI viewer switching cleanly between **Temperature (°C)**, **Current Density (A/mm²)**, and **Joule Loss (mW/mm²)**.
- `thermal_preview.png` - mapped geometry preview.
- `thermal_stackup.png` or `thermal_final.png` - final temperature heatmap.
- `joule_loss_map.png` - masked, auto-cropped, P99-scaled current-induced copper loss map (with copper underlay) when current heating is active.
- `current_density.png` - masked, auto-cropped, P99-scaled per-layer Euclidean DC current density map (`A/mm²`, with copper underlay and both `P99` and `Peak` labels) when current heating is active.
- `snap_*.png` - optional time-series snapshots (transient mode).
- `summary.json` - semantic machine-readable summary (written by `headless_api` / CLI).

![HTML Thermal Report](docs/images/report.png "Interactive HTML Thermal Report with Heatsink Summary Cards")

### Current Path Diagnostics

When current heating is enabled, the HTML report includes **Current Path Diagnostics**:

- **Copper Loss** - total calculated Joule heating for active nets (plus **Electro-Thermal Coupling** pass count and `initial -> coupled` loss when active).
- **R_eff** - effective resistance, computed from `P / I_source^2`.
- **V_eq** - equivalent voltage drop, computed from `P / I_source`.
- **Source/Sink Current** - source and sink totals per active net.
- **Path Current** - useful current value for the path, not the doubled absolute terminal sum.
- **P99 & Max Current Density** & **Peak Via Current** - Euclidean `P99` and peak `A/mm²` plus highest loaded via current across active nets.
- **Net Path Metrics** - terminals, balance, loss, resistance, voltage drop, `P99 J` / `Peak J`, cell count, edge count, via edges, and copper islands.
- **Current Path Loss & Density by Copper Layer** - per-layer (and vertical via) Joule loss (`mW`), loss share (`%`), `P99 J`, peak `J`, and copper cell count.
- **Terminal Current Sharing & Voltage** - pad name, net, bus/role, actual solved current (`A`), **`Share (%)`** for equipotential buses, potential (`mV`), matched grid cells, and island IDs.
- **Top Vias by Current** - top 15 vias sorted by current (`A`) with coordinates, drill, spanned layers, **`Peak Gap`** (dominant layer transition), barrel current density (**`Barrel J`** in `A/mm²`), overload **Status** (`OK` vs `High (>100 A/mm²)`), and Joule power (`mW`).
- **Mapped KiCad Primitives** - collapsible summary of pads, tracks, vias/PTHs, zones, track length, and width distribution.
- **Joule Loss Map** & **Current Density Map** - per-layer static maps with neutral masked non-copper background, optional copper underlay, auto-crop around active current paths, and robust `P99` color scaling (`extend="max"`).

The report records requested and actual grid resolution, grid size, compute-budget preset, node budget, and the simulated percentage of the board.

---

## Headless CLI & AI Agent Automation

ThermalSim provides a zero-GUI headless CLI and Python API (`headless_api.py`) for AI agents, design-space sweeps, and CI checks. Every CLI command writes **pure JSON to `stdout`** (diagnostic logs go to `stderr`) and requires **no `wxPython` or display server**.

Invoke via module (from the plugin parent directory or with `PYTHONPATH` pointing to the KiCad plugins folder) or directly via `thermalsim_cli.py`:

```bash
python3 -m KiCad_Thermal_Sim <command> ...
# or directly from the repository root:
python3 thermalsim_cli.py <command> ...
```

### Subcommands

1. **`inspect`** — discover stackup, board bounds, zones, `User.Eco1` thermal pads, thermal candidate pads, and solver capabilities:

   ```bash
   python3 -m KiCad_Thermal_Sim inspect board.kicad_pcb --pretty
   ```

2. **`validate`** — preflight-check a job config or CLI flags without running the solver (returns structured errors such as `PAD_NOT_FOUND` with available pad hints):

   ```bash
   python3 -m KiCad_Thermal_Sim validate board.kicad_pcb \
     --pad U1.37=5 --steady-state --amb 115
   ```

3. **`run`** — run a simulation, check thermal limits, and write `summary.json` (plus optional HTML report/plots):

   ```bash
   python3 -m KiCad_Thermal_Sim run board.kicad_pcb \
     --pad U1.37=5 --steady-state --amb 115 \
     --heatsink-rth 3.0 --heatsink-mass 100 --contact-factor 1.0 \
     --limit-board 160 --limit-comp "U1=160" --no-plots --out ./out_a
   ```

4. **`sweep`** — sweep a thermal/design parameter while reusing cached board geometry (defaults to `--no-plots` for speed):

   ```bash
   python3 -m KiCad_Thermal_Sim sweep board.kicad_pcb \
     --param heatsink_rth_kw --values 1,3,5,10 \
     --pad U1.37=5 --amb 115 --steady-state --limit-board 155 --out ./sweep_out
   ```

5. **`compare`** — diff two run directories or `summary.json` files (`delta = B - A` for board, heatsink, layer, and component temperatures plus limit changes):

   ```bash
   python3 -m KiCad_Thermal_Sim compare ./out_a ./out_b --pretty
   ```

### Exit Codes

| Exit Code | Meaning |
|-----------|---------|
| `0` | Success (validation passed, or simulation passed all configured thermal limits) |
| `1` | Unexpected runtime error (`status: "error"`) |
| `2` | Validation error or invalid CLI/config arguments (`valid: false` or `status: "validation_error"`) |
| `3` | Simulation succeeded, but one or more thermal limits were violated (`status: "limit_violation"`) |

### Schemas & `summary.json`

- Input job schema: [`schema/job.schema.json`](schema/job.schema.json) (JSON Schema Draft 2020-12; can be passed via `--config job.json` and overridden with CLI flags).
- Output summary schema: [`schema/summary.schema.json`](schema/summary.schema.json).
- Every `run` writes `summary.json` containing global/per-layer `temperatures`, `heatsink` metrics, per-pad `pad_rth` (`R_th` / `Z_th(t)`, housing-cooled `rth_top_to_bottom_k_w` / `rth_tim_k_w` / `t_bottom_avg_c` / `tim_coverage_pct`, plus exact isolated `rth_self_k_w` when legacy steady-state has `<= 12` pads or `compute_self_rth: true`), `components` & `top_components`, spatially separated `hotspots` with `nearest_component` attribution, `limits_check` pass/fail details, `electrical` metrics (`p99_current_density_a_mm2`, `layer_diagnostics`, via `current_density_a_mm2` & `peak_gap`, terminal `share_pct`), and `solver` diagnostics.

---

## How to Interpret Results

This tool is most reliable for:

- **Relative comparisons** between layout variants.
- **Hotspot locations**.
- Trends from more copper, more vias, wider traces, or better spreading.
- Order-of-magnitude current-path loss and resistance diagnostics.

Absolute temperatures are **estimates** and depend strongly on modeling assumptions, grid resolution, board environment, airflow, and component/package thermal paths.

---

## Architecture

The plugin is split into focused modules:

| Module | Purpose |
|--------|---------|
| `simulation_core.py` | Zero-`wx` single source of truth for board area/grid estimation, calibrated RAM/runtime cost estimation, stackup thickness derivation, capacity assembly, and multi-layer PTH/SMD sparse pad power distribution |
| `capabilities.py` | Runtime detection of `numpy`, `matplotlib`, `wx`, optional `scipy`, and the Native C++/OpenMP v6 core |
| `dependency_installer.py` | Auto-install dialog for missing packages via pip |
| `stackup_parser.py` | Parse copper/dielectric layers from `.kicad_pcb` S-expressions |
| `gui_dialogs.py` | wxPython dialog for simulation parameters |
| `geometry_mapper.py` | Accurately rasterize continuous sub-grid tracks, arcs, rotated/offset SMD & THT pads (`GetLayerSet()`), vias, and fast scanline filled zones |
| `electrical_solver.py` | Solve DC current flow (including arc-accurate `PCB_ARC` discretization, stackup `gap_m` via coupling, 12-level `int64` Geometric-Aggregation `float32` Galerkin Multigrid PCG accelerated by Native C++/OpenMP v6 CSR kernels with pure-NumPy fallback, dense `np.linalg.cholesky`/`np.linalg.solve` for `<= 1500`-node nets and coarsest MG levels, per-net tight 2D bbox cropping, RAM-aware parallel multi-net solving, and bundle reuse + warm-start across coupling passes) and convert copper losses to heat sources |
| `thermal_solver.py` | Direct steady-state, FMG-preconditioned PCG, geometric transient BDF2 (with exact harmonic Cu/FR4 sheet conductance, PWL breakpoint/step-average integration, and exact fixed-sink energy balance), and Dynamic 0D Heatsink (Sherman-Morrison) solvers |
| `native_core.py` | Cross-platform loader (`ctypes`) for the optional Native C++/OpenMP v6 Compact Low-RAM, Fused PCG, & Electrical CSR core |
| `native/thermalsim_core.cpp` | C++/OpenMP v6 fused single-pass stencil, symmetric Red-Black Z-line Thomas smoother, mixed-precision `float32` multigrid, fused `float64` PCG, and OpenMP CSR electrical kernels |
| `workflow.py` | Safe compressed `.npz` disk geometry caching, operator caching, and preflight state |
| `pwl_parser.py` | Parse LTspice-style PWL power profiles |
| `visualization.py` | Generate fast PNG thermal plots, previews, hotspot-preserving interactive heatmaps, and Joule loss maps |
| `thermal_report.py` | Generate the HTML report |
| `thermal_plugin.py` | Orchestrate workflow, background progress/ETA, and KiCad ActionPlugin integration |
| `headless_api.py` | Zero-GUI headless API (`inspect`, `validate`, `run`, `sweep`, `compare`) and semantic `summary.json` builder |
| `thermalsim_cli.py` | Agent-friendly JSON CLI entrypoint with strict stdout/stderr separation and semantic exit codes |
| `__main__.py` | Module entrypoint for `python3 -m KiCad_Thermal_Sim` |
| `schema/` | JSON Schemas (`job.schema.json`, `summary.schema.json`) for headless automation |

---

## Limitations

- Package thermal behavior is optional and simplified: setting `R_th,jc` couples a lumped 0D junction node across the configured pad(s) for steady-state and quasi-static transient `T_j` estimation, rather than modeling full 3D package geometry, bond-wire/die-attach capacitances, or top-of-case heat paths.
- Convection is simplified as uniform top and bottom ambient coupling (`h_conv` and `h_conv_bottom`, lumping linearized radiation).
- Nonlinear $T^4$ radiation is not modeled explicitly.
- Current-flow heating is static DC only; copper resistivity (`alpha_Cu = 0.00393 /K`) is coupled iteratively to the solved 3D temperature field (`electro_thermal_coupling = true`), while AC effects and skin effect are not modeled.
- Sub-grid narrow trace correction (`width / res`) preserves resistance accuracy for narrow tracks, though very small pads or complex bottlenecks still benefit from finer grids.
- Very fine requested resolutions may be auto-coarsened when the selected compute budget is exceeded.
- Via and PTH thermal/electrical coupling uses physical barrel geometry from KiCad drill sizes and `via_plating_um`/`via_fill`, distributed conservatively over grid cells.
- Results depend strongly on **Target Cell Size**, **Compute Budget**, and the selected simulation area and thermal margin.
- Thermal Pad (`User.Eco1`) is a simplification of real contact pressure, interface quality, and sink temperature.

---

## Suggested Workflow

1. Add manual dissipating components in **Heat Sources**.
2. Add source/sink terminals in **Current Heating** only when copper `I^2R` heating matters.
3. Press **B** in PCB Editor so every copper zone has a current fill.
4. Enable **Steady-state (final temperature)** for fast constant-power design iterations, or set **Duration** for transient/PWL studies.
5. Enable **Limit to Active Sources and Current Paths** and start with a moderate thermal margin, for example 20 mm.
6. Check the effective board percentage; active current nets are always included completely.
7. Tune **Target Cell Size** until hotspots and current-path metrics are stable. Try 0.5 mm, then 0.3 mm.
8. Increase the **Compute Budget** only after checking the live node, memory, and runtime estimate.
9. Save JSON settings for repeatable project comparisons.
10. Compare layout variants using the same settings and validate important designs with measurement or a full 3D thermal workflow.

---

## Building the Native C++/OpenMP v6 Compact Low-RAM, Fused PCG & Electrical CSR Core

The optional native C++/OpenMP v6 core accelerates matrix-free stencil evaluation (fused single-pass loop), geometric multigrid V-cycles (with symmetric Red-Black Z-line Thomas smoothing), fused `float64` PCG vector/dot kernels, and OpenMP CSR electrical kernels across up to 64 CPU threads with x86-64 AVX2/FMA vectorization while minimizing peak RAM (`6M` nodes steady-state in ~5 s at ~725 MB Peak RSS; −240 MiB Peak RAM at `93.7M` nodes):

- **On-the-fly Level-0 mask + LUT evaluation** avoids allocating dense 3D `float64` conductance (`gx`/`gy`/`gz`), capacity (`C`), boundary (`b`), and convection (`hA`) arrays.
- **Mixed-precision multigrid with FMG warm start** runs `float32` V-cycle smoothing, restriction, and prolongation inside a fused `float64` outer PCG loop (`apply_compact_dot_native`, `pcg_update_xr_norm2_native`, `pcg_update_p_native`, `f64_to_f32_native`, `f32_to_f64_dot_native`).
- **Automatic post-run cache cleanup** frees native scratch buffers and operator caches after each solve, and releases in-memory caches when the plugin dialog closes.

Without the native library, the same fast-engine interface runs seamlessly on pure NumPy (with zero runtime `scipy` requirement).

### Windows (CMake / MSVC)

Install Visual Studio Build Tools with the C++ workload, then run:

```bash
cmake -S native -B native/build
cmake --build native/build --config Release
```

This produces `native/bin/thermalsim_core.dll`.

### Linux (CMake or `g++`)

Using CMake:

```bash
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build
```

Or directly with `g++`:

```bash
mkdir -p native/bin
g++ -O3 -fno-fast-math -fopenmp -shared -fPIC -std=c++17 native/thermalsim_core.cpp -o native/bin/libthermalsim_core.so
```

This produces `native/bin/libthermalsim_core.so`.

### macOS (CMake or `clang++`)

Using CMake (install `libomp` via Homebrew for OpenMP multithreading):

```bash
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build
```

Or directly with `clang++`:

```bash
mkdir -p native/bin
clang++ -O3 -fno-fast-math -shared -fPIC -std=c++17 native/thermalsim_core.cpp -o native/bin/libthermalsim_core.dylib
```

This produces `native/bin/libthermalsim_core.dylib`.

Any built binaries in `native/bin/` (`thermalsim_core.dll`, `libthermalsim_core.so`, `libthermalsim_core.dylib`) are packaged automatically by `build_pcm_package.py`.

---

## Testing

Run the test suite from the repository root:

```bash
python3 run_tests.py -v
```

Run the synthetic large-grid benchmark without a proprietary board file:

```bash
python3 benchmarks/benchmark_fast_engine.py --nodes 10000000 --layers 4 --solve-steps 3
```

Legacy matrix construction is automatically skipped above the configured safety limit. The benchmark reports grid node counts, operator build times, solve time, iteration counts, and process memory.

Useful test variants:

```bash
python3 run_tests.py -k "test_thermal_solver"
python3 run_tests.py -m physics
python3 run_tests.py --cov=ThermalSim
```

### Real KiCad Benchmark

Use KiCad's bundled Python (KiCad 9.0 or 10.0) to benchmark a real board without saving or modifying it:

```powershell
& "C:\Program Files\KiCad\10.0\bin\python.exe" benchmarks\benchmark_real_board.py `
  "C:\path\to\board.kicad_pcb" --scenario thermal --time-stepping auto
```

On Linux (using system Python with KiCad 9.0/10.0 `pcbnew`):

```bash
THERMALSIM_HEADLESS=1 python3 benchmarks/benchmark_real_board.py \
  /path/to/board.kicad_pcb --scenario thermal --time-stepping auto
```

Set `THERMALSIM_HEADLESS=1` when importing ThermalSim as a library outside PCB Editor. This prevents ActionPlugin registration while keeping the solver and board readers available.

---

## License / Disclaimer

MIT License

This plugin provides engineering estimates intended for fast iteration and comparative analysis. For safety-critical or thermally constrained designs, validate with measurement and/or a full 3D thermal tool.
