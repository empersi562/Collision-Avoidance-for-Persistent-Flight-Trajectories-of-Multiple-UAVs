# Collision-Avoidance-for-Persistent-Flight-Trajectories-of-Multiple-UAVs
Repository to compliment capstone project of the same name. Meant to help the next researchers with where to continue.

# Multi-UAV Collision Avoidance Framework

> **Three collision-avoidance techniques (Retime, Dodge, Exchange) for UAV swarms flying persistent, reward-maximizing tours**

This repository implements the algorithms and simulation framework described in the capstone project **"Collision Avoidance Techniques for Persistent Flight Trajectories of Multiple UAVs"** (Ethan M. Persi, Loyola Marymount University, 2026).

It continues the [Multi-UAV Potential Game Framework](https://github.com/Intemnets-Lab/Multi-UAV-Potential-Games). That project assigns waypoint tours to a swarm of UAVs so that the swarm earns the highest **reward rate**, but it never checks whether the UAVs collide. This project takes those tours and removes the collisions while keeping as much of the reward rate as possible.

### 🎯 What does it do?

Takes the tours produced by `Games.py` for **3–10 UAVs** on a 13 × 13 grid and:

- **Detects every collision exactly.** Each UAV is a cylinder, and a collision is one contact episode between two cylinders. The overlap window is solved in closed form, so a fast crossing is never missed.
- **Classifies each collision** as a *waypoint* collision (a UAV is at one of its own waypoints during the contact) or a *traveling* collision.
- **Resolves collisions with three independent techniques**, each allowed to change only one thing:

| Technique | Changes | Never changes |
|---|---|---|
| **Retime** (Alg. 1) | *When* a UAV takes off (ground hold) | Path, assignment, speed |
| **Dodge** (Alg. 2) | *Where* a UAV flies (lateral dogleg) | Takeoff time, assignment |
| **Exchange** (Alg. 3) | *Which* waypoints a UAV visits, and in what order | Takeoff time, path shape |

- **Benchmarks all three** on the same 100 scenarios per fleet size and per takeoff interval (0 s, 5 s, 10 s), and writes Excel workbooks, box plots and scatter plots.

### 🚀 Why use this framework?

- ✅ **The same detector in every algorithm.** All three scripts and the batch runner count exactly the same collision records, so differences between techniques come from the resolver alone.
- ✅ **A strict acceptance test.** A change is kept only if the total number of collisions *decreases* and no pair of UAVs that was collision-free *starts* colliding.
- ✅ **Reward rate is measured the way `Games.py` measures it**: (reward of the distinct waypoints) × laps / airborne time.
- ✅ **Reproducible**: pure-Python scenario scripts (standard library only), resumable batch runs, and raw data plus formulas in every workbook.

---

## 📦 Quick Start (2 minutes)

### Prerequisites

- **Python 3.10+**
- **pip** and **Git**
- Excel or LibreOffice to open the result workbooks (optional)

### Step 1: Clone the Repository

```bash
git clone https://github.com/<empersi562>/Multi-UAV-Collision-Avoidance.git
cd Multi-UAV-Collision-Avoidance
```

### Step 2: Install Dependencies

```bash
# Create and activate a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

The three scenario scripts need only the standard library. `openpyxl` is needed by the batch runner, and `matplotlib` and `numpy` are needed for plots.

### Step 3: Try One Algorithm on a Small Scenario

```bash
cd CA
python retime_scenario_Alg1.py   --num_uavs 4 --seed conflict --plot
python dodge_scenario_Alg2.py    --num_uavs 4 --seed conflict --plot
python exchange_scenario_Alg3.py --num_uavs 4 --seed conflict --plot
```

Each script prints the scenario, every collision with its type, each move the resolver makes, the reward rate before and after, and the tours before and after. `--plot` draws the proposed and resolved tours (add `--save tours.png` to write the figure to a file instead).

### Step 4: Run the Benchmark on Games.py Tours

```bash
cd CA
python run_simulations.py \
    --sequence_files "Inputs/sequences/UAVs3_*_sequences.xlsx" \
    --reward_files   "Inputs/waypoints/UAVs3_*_waypoints.xlsx" \
    --launch_interval 0 \
    --output Results/launch_0s/3_UAV_Results_0s_interval.xlsx
```

This runs Retime, Dodge and Exchange on all 100 `SimRun` sheets of the 3-UAV file (about 2–3 minutes on 2 cores). Add `--sim_run 1-10` for a quick test. Press **Ctrl-C** at any time and re-run the same command to resume from the checkpoint.

An existing workbook is never overwritten: a new run is saved as `…_v2.xlsx`, `…_v3.xlsx`, and so on. Pass `--overwrite` to replace it.

### Step 5: Run Everything and Make the Plots

```bash
cd CA
./Simulation.sh          # macOS/Linux
.\Simulation.ps1         # Windows PowerShell
```

The batch script runs every `Inputs/sequences/UAVs<N>_…_sequences.xlsx` file at takeoff intervals of 0, 5 and 10 s and then calls `make_plots.py`. You can also make the plots on their own:

```bash
python make_plots.py                     # vector PDFs in Results/Figures
python make_plots.py --format png --font_size 9
```

---

## 🛩️ Simulation Environment

| Parameter | Value |
|---|---|
| Grid | 13 × 13 cells; the depot is at the south-west corner and every other cell is a waypoint |
| Waypoint spacing | 92.608 m (read from the `Games.py` waypoint file) |
| Altitude | 120 m, uniform |
| UAV model | Parrot ANAFI Ai: 16 m/s cruise, 1920 s (32 min) endurance |
| Tour shape | depot → sequence × *m* → depot, with *m* as large as the endurance allows |
| Waypoint reward | Per `SimRun` sheet of the `Games.py` waypoint file |
| Takeoff | UAV *i* leaves the depot at *i* × `--launch_interval` (0, 5 or 10 s) |

## 💥 Collision Model

<p align="center"><img src="docs/images/Collision_Model_Visual.png" width="720"></p>

- **Cylinder overlap.** Two UAVs collide while their centres are closer than **h = 50 m** horizontally **and** **v = 15 m** vertically *at the same instant* (`--uav_space 0:50:15`). Passing through the same airspace at different times is not a collision.
- **One collision = one contact episode.** A collision begins when a pair goes from no contact to contact, and lasts until they separate, however many waypoints they pass in between.
- **Waypoint vs. traveling.** A collision is a *waypoint* collision if, at some moment during the contact, at least one of the two UAVs passes through a waypoint of its own sequence. Otherwise it is a *traveling* collision. As in `Games.py`, UAVs do not hover.
- **Depot zone (40 m).** Contact that begins inside the depot zone is takeoff and landing traffic and is never counted. A contact that begins outside the zone and runs into it is trimmed to its outside part.
- **Exact detection.** The timeline is cut at every waypoint of both UAVs. Within each slice both fly straight at constant speed, so the overlap window is the root interval of a quadratic. There is no time-stepping.

## 🧠 The Three Algorithms

All three use the same loop: detect collisions → take the **earliest** one → the lower-priority UAV (by UAV ID) is the **mover** and the other is the **keeper** → try candidate changes for the mover → keep the first (or best) one that passes the acceptance test → repeat. If no candidate passes, the resolver reports the collision as unresolved and stops.

**Acceptance test (all algorithms):** the total number of collisions must strictly decrease, and no new pair of UAVs may start colliding.

### Algorithm 1: Retime

<p align="center"><img src="docs/images/Retime_Visual.png" width="620"></p>

The mover waits on the ground for δ, 2δ, 3δ, … up to Δ<sub>max</sub>, and the shortest hold that passes the test is kept. Paths, assignments and speeds never change, so **the reward rate is unchanged**.

| Parameter | Flag | Default |
|---|---|---|
| Hold step δ | `--delay_step` | 5 s |
| Longest hold Δ<sub>max</sub> | `--max_delay` | 60 s |

### Algorithm 2: Dodge

<p align="center"><img src="docs/images/Dodge_Visual.png" width="620"></p>

The mover flies a lateral dogleg around the conflict point: it leaves its track a lead-in distance ℓ before the conflict, flies out to an apex offset ±d, and rejoins ℓ after it. Candidates are tried in order of added path length, 2(√(ℓ² + d²) − ℓ).

| Parameter | Flag | Default |
|---|---|---|
| Offsets d = μh, μ ∈ 𝓜 | — | 𝓜 = {1, 1.5, 2, 3, 4, 6, 8} |
| Lead-ins ℓ ∈ 𝓛 | — | 𝓛 = {600, 300, 150, 75, 40} m |
| Largest offset d<sub>max</sub> | `--max_lateral_offset` | 400 m |
| Waypoint guard g | `--waypoint_guard` | 25 m |
| Stay inside the grid | `--no_bounds` to disable | on |

Dodge does not reroute when the conflict lies within g = 25 m of one of the mover's waypoints, because a dogleg there would skip the waypoint visit (each visit earns reward). It also rejects any dogleg that would leave the grid.

### Algorithm 3: Exchange

<p align="center"><img src="docs/images/Exchange_Phase1_Visual.png" width="620"></p>
<p align="center"><img src="docs/images/Exchange_Phase2_Visual.png" width="620"></p>

- **Phase I (exchange):** the mover and keeper test trades of one waypoint each. Among the trades that pass the acceptance test and lose no more than λ of the fleet reward rate, the one that leaves the fewest collisions is kept.
- **Phase II (reorder):** if no trade is kept, the mover tries visiting its own waypoints in a different order, richest orders first, under the same rules.

After every change the number of laps *m* is re-fitted to the endurance limit.

| Parameter | Flag | Default |
|---|---|---|
| Reward-rate loss allowed per accepted change λ | `--max_reward_loss` | 0.15 |
| Largest sequence that is reordered n<sub>max</sub> | `--max_reorder_waypoints` | 6 |
| Reorders checked per collision N<sub>cand</sub> | `--max_reorder_candidates` | 24 |

All resolvers stop after `--max_rounds` moves (default 60 in the batch runner).

---

## 📊 Results

Mean over the runs that started with at least one collision (100 `SimRun` sheets per fleet size; fleets of 3–10 UAVs pooled):

| Takeoff interval | Technique | Mean collisions cleared | Runs fully cleared | Mean reward-rate loss | Largest loss |
|---|---|---|---|---|---|
| 0 s | Retime | 87.9 % | 78.6 % | 0 % | 0 % |
| 0 s | Dodge | 38.1 % | 27.6 % | 0.03 % | 0.54 % |
| 0 s | Exchange | 43.8 % | 33.0 % | 5.86 % | 34.95 % |
| 5 s | Retime | 79.0 % | 69.6 % | 0 % | 0 % |
| 5 s | Dodge | 21.2 % | 15.0 % | 0.02 % | 0.64 % |
| 5 s | Exchange | 43.8 % | 34.8 % | 6.44 % | 27.33 % |
| 10 s | Retime | 79.5 % | 70.1 % | 0 % | 0 % |
| 10 s | Dodge | 26.1 % | 20.0 % | 0.03 % | 0.49 % |
| 10 s | Exchange | 44.3 % | 34.7 % | 6.30 % | 28.57 % |

**Main takeaways**

- **Retime performed best overall.** It cleared the most collisions with no loss of reward rate.
- **Dodge lost almost no reward rate but cleared few collisions.** Its effectiveness falls steadily as the fleet grows.
- **Exchange cleared more collisions than Dodge but lost the most reward rate**, despite being the most complex algorithm.

<p align="center">
<img src="docs/images/results/Retime_Boxplot_0s.png" width="32%">
<img src="docs/images/results/Dodge_Boxplot_0s.png" width="32%">
<img src="docs/images/results/Exchange_Boxplot_0s.png" width="32%">
<br>
<img src="docs/images/results/Retime_Scatterplot_0s.png" width="32%">
<img src="docs/images/results/Dodge_Scatterplot_0s.png" width="32%">
<img src="docs/images/results/Exchange_Scatterplot_0s.png" width="32%">
<br><em>Simultaneous takeoff (0 s): collisions cleared per run (top) and cleared vs. reward rate lost (bottom) for Retime, Dodge and Exchange.</em>
</p>

All 18 figures (three techniques × box/scatter × three intervals) are in `CA/Results/Figures/` as vector PDFs sized for an IEEE two-column paper.

---

## 📂 Project Structure

```
Multi-UAV-Collision-Avoidance/
├── README.md
├── LICENSE
├── requirements.txt
├── docs/images/                      # figures used in this README
└── CA/
    ├── retime_scenario_Alg1.py       # Algorithm 1: Retime (ground hold)
    ├── dodge_scenario_Alg2.py        # Algorithm 2: Dodge (lateral dogleg)
    ├── exchange_scenario_Alg3.py     # Algorithm 3: Exchange (trade / reorder)
    ├── run_simulations.py            # batch runner -> Excel workbook
    ├── make_plots.py                 # box plots and scatter plots
    ├── Simulation.sh / Simulation.ps1  # run every input file x every interval
    ├── Inputs/
    │   ├── sequences/                # Games.py *_sequences.xlsx (tours)
    │   └── waypoints/                # Games.py *_waypoints.xlsx (rewards)
    └── Results/
        ├── launch_0s/  launch_5s/  launch_10s/   # <N>_UAV_Results_<T>s_interval.xlsx
        ├── Summary/UAV_Boxplots_Scatter.xlsx     # combined data + Excel charts
        └── Figures/                              # 18 vector PDFs
```

## File 1–3: The Scenario Scripts

`retime_scenario_Alg1.py`, `dodge_scenario_Alg2.py` and `exchange_scenario_Alg3.py` are standalone (standard library only; `matplotlib` only for `--plot`). They share an identical model, detector and command-line interface, and differ only in the resolver.

**Shared options**

| Group | Options |
|---|---|
| Grid | `--grid_height`, `--grid_width`, `--grid_spacing` (92.6 m), `--altitude` (120 m) |
| Fleet | `--num_uavs N` with `--seed S` (an integer, `random` or `conflict`), or `--sequences '1,5,9;3,7,11;0,2'` (one waypoint list per UAV, flown in that order); `--waypoints_per_uav`, `--first_waypoints` |
| Flight | `--speed` (16 m/s), `--max_flight_time` (1920 s), `--launch_interval` (10 s) |
| Reward | `--reward_min`, `--reward_max`, `--zero_prob`, `--zero_unassigned` |
| Collision | `--uav_space 0:HORIZ:VERT` (default `0:50:15`) |
| Output | `--plot`, `--save FILE`, `--quiet` |

**Core pieces (identical in all three files)**

- `UAVAgent`: a UAV flying depot → sequence × *m* → depot at constant speed.
- `detect_conflicts()`: the exact cylinder-overlap detector, one `Conflict` per contact episode.
- `collision_kind()`: classifies a collision as waypoint or traveling.
- `_progress_of()`: the acceptance test shared by every resolver.
- `reward_rate()`: `Games.py`'s reward × laps / airborne time.
- `resolve_retime()`, `resolve_reroute()` and `resolve_reorder_exchange()`: the three resolvers.

## File 4: run_simulations.py

Runs all three algorithms on the **identical** starting fleet (checked for every run) and writes one workbook.

**Inputs.** Each `SimRun` sheet of a `Games.py` sequence file becomes one run, built from the row with the highest `negotiation_round`. Waypoint rewards come from the matching `Games.py` waypoint file (paired by `UAVs<N>_GRID<G>` in the filename). Fleet size, grid, endurance and speed are read from the filename. Without sequence files it runs seeds instead (`--num_uavs 4 --seed_start 1 --seed_end 100`).

**Workbook tabs**

| Tab | Contents |
|---|---|
| `Exchange Reorder`, `Dodge`, `Retime` | One row per UAV per run: original and new sequence, *m*, reward rate, and every collision as `U0, U1 ; 27.5s ; waypoint w45` |
| `Runs` | One row per run: collisions before/after (total, waypoint, traveling), time in contact, reward sums, loss and % cleared (formulas) |
| `Analysis` | Statistics over all runs (formulas), plus the definitions and settings used |
| `Scenarios` | The exact arguments each run was built from |

**Main options:** `--sequence_files`, `--reward_files`, `--sim_run`, `--launch_interval`, `--workers`, `--output`, `--overwrite`, `--fresh`, plus every resolver setting listed above.

## File 5: make_plots.py

Rebuilds the figures from the **raw** workbook data, so it does not depend on Excel recalculating formulas:

- Collisions cleared = 1 − (collisions after / collisions before). Runs with no collisions before are left out.
- Reward rate lost = 1 − (new fleet reward rate / original fleet reward rate).

Boxes span Q1–Q3, the line is the median, whiskers reach the furthest run within 1.5 × IQR, dots are outliers, and the square is the mean. Options: `--results_dir`, `--out_dir`, `--font_size`, `--format pdf|png|svg`.

---

## 📥 Input Data

The input tours come from `Games.py` in the [Multi-UAV Potential Game Framework](https://github.com/Intemnets-Lab/Multi-UAV-Potential-Games). Each fleet size needs two files from the same `Games.py` run:

- `UAVs<N>_GRID13_1920_16_<strategy>_sequences.xlsx`, placed in `CA/Inputs/sequences/`
- `UAVs<N>_GRID13_waypoints.xlsx`, placed in `CA/Inputs/waypoints/`

This repository includes the 3-UAV pair. The published results used these strategies:

| UAVs | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| Strategy | ModeRG_Random | ModeRG_Random | ModeRG_Random | ModeGR_Random | ModeRR_Random | ModeGR_Random | ModeRR_Random | ModeGR_Sequential |

The exact waypoint lists of every run are also recorded in the `Scenarios` tab of each result workbook.

---

## ⚠️ Known Limitations

- **Each resolver stops at the first collision it cannot resolve.** Every later collision in that run stays unresolved, even if it could have been fixed.
- **5 s and 10 s results were produced before the depot rule.** Those workbooks were generated by an earlier version of the scripts that counted a contact beginning inside the depot zone once it left the zone. The 0 s results use the code in this repository. Re-running the 5 s and 10 s cases with this code gives slightly different collision counts.
- **λ applies per accepted change**, so Exchange's total reward-rate loss in one run can exceed 15 %.
- **Exchange Phase II rejects a reorder that clears every collision.** `_progress_of` returns the number of remaining collisions, and the check `if _progress_of(...)` treats 0 as failure. The intended test is `is not None`. It is left unchanged so that the code matches the published results.
- **Exchange Phase I tie-break:** among trades that leave the same number of collisions, the one with the *lower* reward rate is kept.
- **Phase II candidates are capped** at `--max_reorder_candidates`, and sequences longer than `--max_reorder_waypoints` are never reordered.
- **Dodge does not re-check endurance** after adding a detour.
- **Priority is by UAV ID only.** Choosing the mover more intelligently is a natural next step.

---

## 🤖 AI Acknowledgement

Claude (Anthropic) was used to write the code in this repository. For each change, the author wrote a prompt describing one specific change, such as a new collision definition or a new parameter, and asked Claude to make that change while leaving the rest of the code as it was. Each modified script was saved as a new version.

The ideas behind the algorithms came from the author (Retime), from *Algorithm for Energy Efficient Inter-UAV Collision Avoidance*, which uses a potential field method (Dodge), and from the author's advisor (Exchange). The advisor also suggested later changes to how each algorithm works and to its parameters.

## 📝 Citation

```bibtex
@misc{persi2026collision,
  author       = {Persi, Ethan M.},
  title        = {Collision Avoidance Techniques for Persistent Flight Trajectories of Multiple {UAVs}},
  howpublished = {Capstone project, Loyola Marymount University},
  year         = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
