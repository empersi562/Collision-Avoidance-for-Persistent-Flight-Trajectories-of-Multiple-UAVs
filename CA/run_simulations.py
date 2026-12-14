r"""
RUN SIMULATIONS -- run Retime, Dodge and Exchange over a set of scenarios and
collect the results in one Excel workbook.

TWO WAYS TO SUPPLY THE SCENARIOS

  1. SEQUENCE FILES (waypoints come from Games.py-style _sequences.xlsx files)

        python run_simulations.py --sequence_files UAVs3_GRID13_1920_16_cluster_ga_sequences.xlsx
        python run_simulations.py --sequence_files "results/*_sequences.xlsx"

     EVERY SimRun sheet of a file is run (SimRun1 ... SimRun100). From each
     sheet the row with the HIGHEST negotiation_round is used, so a 100-sheet
     file gives 100 runs. Use --sim_run 7, --sim_run 1-20 or --sim_run 1,5,9-11
     to run only some sheets. Waypoints are read from the UAV0, UAV1, ... columns as
     numbers separated by dashes (30-44-56-...), and each UAV flies its list in
     exactly the order given. Waypoint k in the file is WPk on the grid: both
     Games.py and the scenario scripts number a grid row-major from the
     bottom-left, skipping the depot at (0, 0), so the numbering already agrees.

     Fleet size, grid size, endurance and speed are read from the file NAME
     (UAVs3_GRID13_1920_16_... -> 3 UAVs, 13 columns, 1920 s, 16 m/s). Pass
     --grid_height / --grid_width / --speed / --max_flight_time to override, and
     pass them explicitly when a file is named differently.

  2. SEEDS (the original mode -- the scripts deal the waypoints themselves)

        python run_simulations.py --num_uavs 3 --waypoints_per_uav 3
        python run_simulations.py --num_uavs 4 --seed_start 1 --seed_end 100

     Everything else is held fixed and only the seed changes, from --seed_start
     to --seed_end (default 1..100). Seed N here is exactly seed N on the
     command line of any of the three scripts, so any row can be reproduced.

In both modes every other option the three scripts accept (--uav_space,
--reward_min/max, --zero_prob, --zero_unassigned, --altitude, --grid_spacing,
...) is accepted here and held FIXED across the whole batch.

Put this file in the same folder as retime_scenario_Alg1.py,
dodge_scenario_Alg2.py and exchange_scenario_Alg3.py (or pass --scripts_dir).

reward IN SEQUENCE-FILE MODE
    A sequence file gives the waypoint ASSIGNMENT, not the waypoint values. The
    values come from the matching Games.py waypoint file:

        python run_simulations.py --sequence_files "seq/*_sequences.xlsx" \
                                  --reward_files "wp/*_waypoints.xlsx"

    A waypoint file (UAVs<n>_GRID<g>_waypoints.xlsx) has one sheet per SimRun
    with the columns Waypoint, reward, X, Y. Sheet SimRunK gives the reward of
    every waypoint for run SimRunK, and each tour's reward rate is computed
    from it as Games.py does:  (reward of the distinct waypoints) x mj / time.
    The X/Y columns also give the grid spacing Games.py used, and the simulator
    adopts it (override with --grid_spacing).
    Files are paired by fleet size and grid in the name (and by strategy when
    the name has one); use --pair_by_order to pair them by position instead.

    Without --reward_files the values are drawn by the scripts' own rule from
    --reward_seed (default 1), as before.

WHAT IT PRODUCES
    One workbook with the tabs
        Exchange Reorder, Dodge, Retime   raw per-UAV data, one row per UAV per
                                          run, in the layout of Simulation_Tester.xlsx
        Runs                              one row per run: collision counts (total
                                          and by type) and reward totals (formulas)
        Analysis                          the after-all-runs statistics (formulas),
                                          plus the definitions and settings used

    COLLISION = two UAV cylinders overlapping (centres closer than 50 m
    horizontally and 15 m vertically at the same instant; --uav_space). One
    collision is one CONTACT EPISODE: it starts when a pair goes from no contact
    to contact and ends when they separate, however many waypoints they pass in
    between. The workbook counts exactly the records the algorithms count, using
    the scripts' own detect_conflicts() and collision_kind().
    Each collision is listed as  'U0, U1 ; 27.5s ; waypoint w45'  -- the pair,
    the moment contact began, and the TYPE: 'waypoint' when at least one of the
    two UAVs is at a waypoint of its own sequence during the contact (named;
    several are joined by '/'), 'traveling' otherwise. The model has no hover
    time (as in Games.py), so "at a waypoint" means passing through it.
    Takeoffs are staggered: UAV i leaves the depot at i x --launch_interval
    seconds (default 10; give 0 to launch everyone at t = 0 as Games.py does).
    Exchange and Dodge never change a departure time; Retime may delay one (its
    ground hold, up to --max_delay), so the Retime tab lists each UAV's takeoff
    time before and after, next to mj. Times are on the mission clock.

    Every tab reads Original Sequence | Original mj ... New Sequence | New mj,
    so each mj sits beside its own sequence, followed by the reward rates.

    The simulator writes RAW data only. Collision Percentage cleared, Global
    reward Change and the other statistics are Excel formulas over that raw data.

LONG RUNS ARE SAFE TO INTERRUPT
    Each finished run is appended to <output>.checkpoint.jsonl immediately.
    Press Ctrl-C at any time and re-run the SAME command: finished runs are
    skipped and the workbook is rebuilt from everything collected so far. If the
    settings differ from the checkpoint, the run stops rather than mix results
    (use --fresh to discard the checkpoint, or choose another --output).

    Use --workers to spread runs over CPU cores.

VERSION HISTORY
    A finished workbook is never overwritten: if Results.xlsx already exists
    the new one is saved as Results_v2.xlsx, then Results_v3.xlsx, and so on.
    Pass --overwrite to replace the existing file instead. Give each experiment
    its own --output name to keep different studies apart. (The resume
    checkpoint is shared by all versions of one --output name; use --fresh to
    start a run over.)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import importlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

MODULES = {"retime": "retime_scenario_Alg1",
           "dodge": "dodge_scenario_Alg2",
           "exchange": "exchange_scenario_Alg3"}
ALGOS = [("exchange", "Exchange"), ("dodge", "Dodge"), ("retime", "Retime")]
CELL_LIMIT = 32000          # Excel allows 32,767 characters in one cell

# Collision types -- the scripts define them (collision_kind); these are the
# workbook labels.
AT_WP = "waypoint"
TRAVELING = "traveling"
KINDS = [AT_WP, TRAVELING]

# --------------------------------------------------------------------------- #
# Reading a Games.py-style _sequences.xlsx file
# --------------------------------------------------------------------------- #
def parse_file_meta(path: Path) -> dict:
    """Fleet size, grid, endurance and speed out of a Games.py sequence filename.

    Games.py writes
        UAVs{num_uavs}_GRID{grid_width}_{max_flight_time}_{speed}_{strategy}_sequences.xlsx
    so 'UAVs3_GRID13_1920_16_cluster_ga_sequences.xlsx' means 3 UAVs on a
    13-wide grid, 1920 s of endurance at 16 m/s. The pattern is matched
    ANYWHERE in the name, so an upload prefix ('c872d9d2-UAVs3_GRID13_...')
    does not hide it. Anything not found is left out and must come from the
    command line.
    """
    m = re.search(r"UAVs(\d+)_GRID(\d+)(?:_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?))?",
                  path.name)
    if not m:
        return {}
    out = {"num_uavs": int(m.group(1)), "grid": int(m.group(2))}
    if m.group(3) is not None:
        out["max_flight_time"], out["speed"] = m.group(3), m.group(4)
    return out


def _sheet_order(name: str) -> tuple:
    """Sort key putting SimRun2 before SimRun10 and unnumbered sheets first."""
    m = re.search(r"(\d+)\s*$", name)
    return (1, int(m.group(1))) if m else (0, 0)


def _waypoints(cell) -> list[int]:
    """'30-44-56-' or '30,44,56' or a bare number -> [30, 44, 56].

    Dashes are the documented separator; commas and whitespace are accepted
    too, and a trailing separator is ignored.
    """
    if cell is None:
        return []
    if isinstance(cell, (int, float)):
        return [int(cell)]
    parts = [p for p in re.split(r"[-,\s]+", str(cell).strip()) if p]
    bad = [p for p in parts if not re.fullmatch(r"\d+", p)]
    if bad:
        raise ValueError(f"waypoint list has non-numeric entries {bad[:3]}")
    return [int(p) for p in parts]


def parse_sim_runs(text: str | None) -> set[int] | None:
    """'7' -> {7}; '1-20' -> {1..20}; '1,5,9-11' -> {1,5,9,10,11}; None -> all."""
    if text is None:
        return None
    out: set[int] = set()
    for part in str(text).split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not m:
            raise ValueError(f"--sim_run {text!r}: use N, A-B or a comma list")
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        out |= set(range(lo, hi + 1))
    return out


def _read_sheet(ws, name: str, fname: str) -> dict:
    """One SimRun sheet -> the sequence set in its highest negotiation_round."""
    rows = [r for r in ws.iter_rows(values_only=True) if any(
        v is not None for v in r)]
    if len(rows) < 2:
        raise ValueError(f"sheet {name!r} has no data rows")
    header = [str(h).strip() if h is not None else "" for h in rows[0]]

    uav_cols = sorted(((int(re.fullmatch(r"UAV_?(\d+)", h).group(1)), i)
                       for i, h in enumerate(header)
                       if re.fullmatch(r"UAV_?(\d+)", h)))
    if not uav_cols:
        raise ValueError(f"sheet {name!r} has no UAV0, UAV1, ... columns "
                         f"(headers: {header[:8]})")

    # Highest negotiation_round, or simply the last data row when there is no
    # such column.
    try:
        rcol = header.index("negotiation_round")
        def _num(r):                      # '10' (text) must beat '9'
            try:
                return (1, float(r[rcol]))
            except (TypeError, ValueError):
                return (0, 0.0)
        body = max(rows[1:], key=_num)
        rnd = body[rcol]
    except ValueError:
        body, rnd = rows[-1], None

    sequences = []
    for idx, col in uav_cols:
        seq = _waypoints(body[col] if col < len(body) else None)
        if not seq:
            raise ValueError(f"{fname}: sheet {name!r} UAV{idx} has no waypoints")
        sequences.append(seq)
    return {"sequences": sequences, "sheet": name, "round": rnd,
            "counts": [len(s) for s in sequences],
            "max_wp": max(w for s in sequences for w in s)}


def read_sequence_sheets(path: Path, sim_runs: set[int] | None = None) -> list[dict]:
    """EVERY SimRun sheet of one workbook, in SimRun1, SimRun2, ... order.

    Inside each sheet the row with the highest negotiation_round is used, so
    a 100-sheet file gives 100 sequence sets. The workbook is opened once.
    sim_runs (from --sim_run) keeps only the listed SimRun numbers. Sheets that
    are not numbered SimRun sheets (a summary tab, say) are skipped whenever the
    file has any numbered ones.
    """
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    numbered = [n for n in wb.sheetnames if re.search(r"\d+\s*$", n)]
    names = sorted(numbered or wb.sheetnames, key=_sheet_order)
    if sim_runs is not None:
        names = [n for n in names if _sheet_order(n)[1] in sim_runs]
        if not names:
            raise ValueError(f"{path.name}: no sheet matches --sim_run "
                             f"(sheets: {wb.sheetnames[0]}..{wb.sheetnames[-1]})")
    out = []
    for n in names:
        try:
            out.append(_read_sheet(wb[n], n, path.name))
        except ValueError as e:
            raise ValueError(f"{path.name}: {e}") from None
    return out


# --------------------------------------------------------------------------- #
# Reading a Games.py reward-per-waypoint file
# --------------------------------------------------------------------------- #
def _find_col(header: list[str], names: tuple[str, ...]) -> int | None:
    low = [h.lower() for h in header]
    for n in names:
        if n in low:
            return low.index(n)
    return None


def read_reward_sheets(path: Path, sheets: set[str] | None = None
                        ) -> dict[str, dict]:
    """reward of every waypoint for each SimRun sheet of one workbook:
    {sheet: {"values": [...], "spacing": metres or None}}.

    Games.py writes this file next to the sequences (UAV{n}_GRID{g}_waypoints
    .xlsx): one sheet per SimRun with the columns Waypoint, reward, X, Y. The
    list for a sheet is indexed by waypoint number, so values[k] is the reward
    of WPk. Waypoints the sheet does not list are worth 0. The X and Y columns
    also carry the grid spacing Games.py used (waypoint 0 is one cell from the
    depot at the origin), which is returned so the simulator can use the very
    same grid -- 92.608 m, say, rather than the scripts' 92.6 m default.
    """
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out: dict[str, dict] = {}
    for name in wb.sheetnames:
        if sheets is not None and name not in sheets:
            continue
        rows = [r for r in wb[name].iter_rows(values_only=True)
                if any(v is not None for v in r)]
        if not rows:
            raise ValueError(f"{path.name}: sheet {name!r} is empty")
        header = [str(h).strip() if h is not None else "" for h in rows[0]]
        wcol = _find_col(header, ("waypoint", "wp", "waypoint_id", "index", "id"))
        vcol = _find_col(header, ("reward", "revenue", "value"))   # older files say Revenue
        if wcol is None or vcol is None:
            if _find_col(header, ("negotiation_round",)) is not None:
                raise ValueError(
                    f"{path.name} holds one reward RATE per UAV per negotiation "
                    f"round (columns {header[:5]}), not the reward of each "
                    f"waypoint. Pass the file with Waypoint and reward columns "
                    f"-- Games.py writes it as UAVs<n>_GRID<g>_waypoints.xlsx.")
            raise ValueError(f"{path.name}: sheet {name!r} needs 'Waypoint' and "
                             f"'reward' columns (found {header[:6]})")
        xcol = _find_col(header, ("x",))
        ycol = _find_col(header, ("y",))
        table: dict[int, float] = {}
        xy: dict[int, tuple[float, float]] = {}
        for r in rows[1:]:
            if wcol >= len(r) or r[wcol] is None:
                continue
            v = r[vcol] if vcol < len(r) else None
            wk = int(float(r[wcol]))
            table[wk] = 0.0 if v is None else float(v)
            if (xcol is not None and ycol is not None and xcol < len(r)
                    and ycol < len(r) and r[xcol] is not None and r[ycol] is not None):
                xy[wk] = (float(r[xcol]), float(r[ycol]))
        spacing = None
        if 0 in xy and 1 in xy:                    # WP0, WP1: adjacent cells
            d = ((xy[1][0] - xy[0][0]) ** 2 + (xy[1][1] - xy[0][1]) ** 2) ** 0.5
            spacing = round(d, 3) if d > 0 else None
        out[name] = {"values": [table.get(k, 0.0)
                                for k in range((max(table) + 1) if table else 0)],
                     "spacing": spacing}
    return out


def _strategy_of(name: str) -> str:
    """'UAVs3_GRID13_1920_16_ModeRG_Random_sequences.xlsx' -> 'ModeRG_Random'."""
    m = re.search(r"UAVs\d+_GRID\d+_(?:\d+(?:\.\d+)?_\d+(?:\.\d+)?_)?(.+?)"
                  r"(?:_sequences)?\.xlsx$", name, re.I)
    return m.group(1).lower() if m else ""


def pair_reward_files(seq_paths: list[Path], rev_paths: list[Path],
                       by_order: bool) -> dict[Path, Path]:
    """Match each sequence file to the reward file written with it.

    Games.py names both after the same run (UAVs3_GRID13_...), so a reward
    file belongs to a sequence file when fleet size and grid agree; when the
    name also carries the sequence file's strategy (ModeRG_Random) that file
    is preferred. Two equally good candidates are an error rather than a
    guess -- pair them by position with --pair_by_order.
    """
    if by_order:
        if len(seq_paths) != len(rev_paths):
            raise SystemExit(f"--pair_by_order needs as many reward files as "
                             f"sequence files ({len(rev_paths)} vs {len(seq_paths)})")
        return dict(zip(seq_paths, rev_paths))
    key = lambda p: (lambda m: m.groups() if m else None)(
        re.search(r"UAVs(\d+)_GRID(\d+)", p.name))
    pairs: dict[Path, Path] = {}
    for sp in seq_paths:
        cands = [rp for rp in rev_paths if key(rp) is not None and key(rp) == key(sp)]
        if not cands:
            raise SystemExit(f"{sp.name}: no reward file with the same UAVs/GRID "
                             f"among {[r.name for r in rev_paths]} (use "
                             f"--pair_by_order to match by position)")
        strat = _strategy_of(sp.name)
        score = lambda rp: int(bool(strat) and strat in rp.name.lower())
        best = max(score(c) for c in cands)
        top = [c for c in cands if score(c) == best]
        if len(top) > 1:
            raise SystemExit(f"{sp.name}: {len(top)} reward files fit equally "
                             f"({[t.name for t in top]}). Use --pair_by_order, or "
                             f"pass only the matching file.")
        pairs[sp] = top[0]
    return pairs


def job_argv(job: dict, base_argv: list[str], ns) -> list[str]:
    """The command line the three scripts are given for one job.

    Derived values go first and the user's own arguments last, so anything
    typed on this script's command line overrides what a filename implied.
    """
    launch = ["--launch_interval", f"{ns.launch_interval:g}"]
    if job["mode"] == "seed":
        return [*launch, *base_argv, "--seed", str(job["seed"])]

    info = job["info"]
    meta = parse_file_meta(Path(job["path"]))
    grid = ns.grid_size or meta.get("grid")
    if grid is None and not any(a.startswith("--grid_width") for a in base_argv):
        raise ValueError(f"{Path(job['path']).name}: cannot tell the grid size from "
                         f"the filename -- pass --grid_size (or --grid_width "
                         f"and --grid_height)")
    derived: list[str] = []
    if grid is not None:
        derived += ["--grid_height", str(grid), "--grid_width", str(grid)]
    if job.get("spacing"):
        derived += ["--grid_spacing", str(job["spacing"])]
    # UAV i takes off at i x launch_interval (--launch_interval, default 10 s).
    # Only Retime may later move a takeoff (its ground hold).
    derived += launch
    if "speed" in meta:
        derived += ["--speed", meta["speed"],
                    "--max_flight_time", meta["max_flight_time"]]
    spec = ";".join(",".join(str(w) for w in s) for s in info["sequences"])
    # --seed only drives the reward draw here: --sequences fixes the fleet.
    return [*derived, "--sequences", spec, "--seed", str(ns.reward_seed),
            *base_argv]


# --------------------------------------------------------------------------- #
# Helpers shared by the worker and the writer
# --------------------------------------------------------------------------- #
def _num(uid: str) -> int:
    """'UAV12' -> 12."""
    return int(re.search(r"\d+", uid).group())


def _load(scripts_dir: str) -> dict:
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        return {k: importlib.import_module(v) for k, v in MODULES.items()}
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"cannot import {e.name!r}: put retime_scenario_Alg1.py, "
            f"dodge_scenario_Alg2.py and exchange_scenario_Alg3.py in the same "
            f"folder as run_simulations.py, or pass --scripts_dir")


def _setup(mod, argv: list[str]):
    """The module's own Setup -- the same code path as that script's own
    command line."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mod.add_common_arguments(ap)
    return mod.setup_from_args(ap.parse_args(argv))


def _label(mod, setup, p) -> str:
    """Waypoint label in the workbook's style: 'WP18' -> 'w18'."""
    lab = mod.waypoint_label(p, setup.waypoints)
    return "w" + lab[2:] if lab.startswith("WP") else lab


def _sequence(mod, setup, seq) -> str:
    return ",".join(_label(mod, setup, p) for p in seq)


def collision_entry(c, ctx: dict) -> tuple[float, str]:
    """ONE collision (one contact episode) -> (time contact began, type text).

    The type comes from the scenario module's own collision_kind(), so the
    workbook and the algorithms classify identically: 'waypoint w45' (or
    'waypoint w45/w46' when the contact spans several) when at least one UAV
    is at a waypoint of its own sequence during the contact, else 'traveling'.
    """
    kind, hits = ctx["mod"].collision_kind(c, ctx["agents"], ctx["waypoints"])
    if kind != ctx["mod"].WAYPOINT_COLLISION:
        return c.t_enter, TRAVELING
    labs: list[str] = []
    for _, _, p in hits:
        lab = ctx["labels"].get(ctx["mod"].wp_key(p), "?")
        if lab not in labs:
            labs.append(lab)
    return c.t_enter, f"{AT_WP} {'/'.join(labs)}"


def _ctx(agents, mod, setup) -> dict:
    """What collision_entry needs: the module, the agents the collisions refer
    to, and the label of every grid waypoint under the module's own key."""
    return {"mod": mod, "agents": list(agents), "waypoints": setup.waypoints,
            "labels": {mod.wp_key(w): f"w{i}" for i, w in enumerate(setup.waypoints)}}


def _pairs_for(conflicts, idx: int, ctx: dict) -> str:
    """Every collision involving UAV `idx`, one entry each, as
    'U1, U2 ; 100.0s ; type' -- the pair, when contact began, and whether it is
    a waypoint or traveling collision -- joined by ' | ', earliest first.
    'N/A' when it has none."""
    timed = []
    for c in conflicts:
        a, b = sorted((_num(c.a), _num(c.b)))
        if idx in (a, b):
            t, where = collision_entry(c, ctx)
            timed.append((t, f"U{a}, U{b} ; {t:.1f}s ; {where}"))
    items = [text for _, text in sorted(timed, key=lambda x: x[0])]
    if not items:
        return "N/A"
    out, used = [], 0
    for k, it in enumerate(items):
        add = len(it) + (3 if out else 0)
        if used + add > CELL_LIMIT:
            out.append(f"... (+{len(items) - k} more)")
            break
        out.append(it)
        used += add
    return " | ".join(out)


def _kind_counts(conflicts, ctx: dict) -> dict:
    """Collisions by type -- one count per collision (contact episode)."""
    out = {k: 0 for k in KINDS}
    for c in conflicts:
        _, where = collision_entry(c, ctx)
        out[AT_WP if where.startswith(AT_WP) else TRAVELING] += 1
    return out


def _time_in_collision(conflicts) -> float:
    """Seconds of cylinder overlap: the summed contact windows."""
    return sum(c.duration for c in conflicts)


# --------------------------------------------------------------------------- #
# One job, all three algorithms (runs inside a worker process)
# --------------------------------------------------------------------------- #
def run_one(job: dict, argv: list[str], knobs: dict, scripts_dir: str) -> dict:
    t0 = time.time()
    try:
        mods = _load(scripts_dir)
        setups = {k: _setup(m, argv) for k, m in mods.items()}
        if job.get("values") is not None:
            # Waypoint values come from the Games.py waypoint file instead of
            # the scripts' own random draw. Each script keys its table by
            # coordinate, so build it with that script's own wp_key.
            for k, m in mods.items():
                st = setups[k]
                st.values = {m.wp_key(st.waypoints[i]): float(v)
                             for i, v in enumerate(job["values"])
                             if i < len(st.waypoints)}

        # The three scripts share one setup block, so they must start from the
        # identical fleet and reward table. Check it rather than assume it.
        def signature(k):
            s, m = setups[k], mods[k]
            return [(u.uid, tuple(u.sequence), round(m.reward_rate(u, s.values), 9),
                     u.start_time, u.mj) for u in s.agents]
        ref = signature("exchange")
        for k in ("retime", "dodge"):
            if signature(k) != ref:
                raise RuntimeError(f"{k} and exchange built different starting "
                                   f"fleets for {job['label']}")

        ex, base = mods["exchange"], setups["exchange"]
        before = ex.detect_conflicts(base.agents, base.uav_space)
        ctx0 = _ctx(base.agents, ex, base)
        res = {"key": job["key"], "label": job["label"], "source": job["source"],
               "note": job.get("note", ""),
               "before": {"count": len(before),
                          "time": round(_time_in_collision(before), 2),
                          "kinds": _kind_counts(before, ctx0)},
               "uavs": [{"id": _num(u.uid),
                         "seq": _sequence(ex, base, u.sequence),
                         "rev": ex.reward_rate(u, base.values),
                         "mj": u.mj, "start": u.start_time,
                         "coll": _pairs_for(before, _num(u.uid), ctx0)}
                        for u in base.agents]}
        res["uavs"].sort(key=lambda r: r["id"])

        def summarise(kind, resolved):
            m, s = mods[kind], setups[kind]
            after = m.detect_conflicts(resolved, s.uav_space)
            ctx1 = _ctx(resolved, m, s)
            orig = {u.uid: u for u in s.agents}
            rows = []
            for u in resolved:
                o, i = orig[u.uid], _num(u.uid)
                row = {"id": i, "coll_after": _pairs_for(after, i, ctx1),
                       "new_rev": m.reward_rate(u, s.values),
                       "new_mj": u.mj}
                if kind == "exchange":
                    row["new_seq"] = _sequence(m, s, u.sequence)
                elif kind == "dodge":
                    row["added"] = m.tour_length(u) - m.tour_length(o)
                else:
                    row["shift"] = u.end_time - o.end_time
                    row["new_start"] = u.start_time
                rows.append(row)
            rows.sort(key=lambda r: r["id"])
            kinds = _kind_counts(after, ctx1)
            return {"after_count": len(after),
                    "after_time": round(_time_in_collision(after), 2),
                    "kinds": kinds, "rows": rows}

        s = setups["exchange"]
        resolved, _ = mods["exchange"].resolve_reorder_exchange(
            s.agents, s.uav_space, values=s.values,
            max_reward_loss=knobs["max_reward_loss"],
            max_reorder_waypoints=knobs["max_reorder_waypoints"],
            max_reorder_candidates=knobs["max_reorder_candidates"],
            max_rounds=knobs["max_rounds"], verbose=False)
        res["exchange"] = summarise("exchange", resolved)

        s = setups["dodge"]
        resolved, _ = mods["dodge"].resolve_reroute(
            s.agents, s.uav_space, values=s.values,
            max_lateral_offset=knobs["max_lateral_offset"],
            waypoint_guard=knobs["waypoint_guard"],
            bounds=None if knobs["no_bounds"] else s.bounds,
            max_rounds=knobs["max_rounds"], verbose=False)
        res["dodge"] = summarise("dodge", resolved)

        s = setups["retime"]
        resolved, _ = mods["retime"].resolve_retime(
            s.agents, s.uav_space, values=s.values,
            max_delay=knobs["max_delay"],
            delay_step=knobs["delay_step"], max_rounds=knobs["max_rounds"],
            verbose=False)
        res["retime"] = summarise("retime", resolved)

        res["seconds"] = round(time.time() - t0, 1)
        return res
    except (Exception, SystemExit):
        return {"key": job["key"], "label": job["label"], "source": job["source"],
                "error": traceback.format_exc(limit=4),
                "seconds": round(time.time() - t0, 1)}


def prepare(job: dict, base_argv: list[str], ns) -> tuple[dict, list[str]]:
    """Resolve one job to its script arguments, annotating where they came
    from. Raises if the job cannot be built."""
    argv = job_argv(job, base_argv, ns)
    if job["mode"] == "file":
        info = job["info"]
        rnd = "" if info["round"] is None else f", negotiation_round {info['round']}"
        note = (f"{info['sheet']}{rnd}; "
                f"{len(info['sequences'])} UAVs with "
                f"{'/'.join(str(c) for c in info['counts'])} waypoints")
        if job.get("values") is not None:
            if info["max_wp"] >= len(job["values"]):
                raise ValueError(
                    f"{job['rev_label']} lists reward for {len(job['values'])} "
                    f"waypoints (0..{len(job['values']) - 1}) but the sequence "
                    f"uses WP{info['max_wp']}")
            note += f"; reward from {job['rev_label']}"
            if job.get("spacing"):
                note += f", grid spacing {job['spacing']:g} m"
        job = {**job, "note": note}
    return job, argv


# --------------------------------------------------------------------------- #
# The workbook
# --------------------------------------------------------------------------- #
def build_workbook(results: list[dict], failed: list[dict], meta: dict,
                   path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.workbook.properties import CalcProperties

    F = Font(name="Arial", size=10)
    FB = Font(name="Arial", size=10, bold=True)
    HEAD = PatternFill("solid", start_color="D9D9D9")

    wb = Workbook()
    wb.remove(wb.active)
    wb.calculation = CalcProperties(fullCalcOnLoad=True)   # Excel computes on open

    def sheet(name, headers, widths):
        ws = wb.create_sheet(name)
        ws.append(headers)
        for c in ws[1]:
            c.font, c.fill = FB, HEAD
            c.alignment = Alignment(vertical="center")
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        ws.freeze_panes = "C2"
        return ws

    def finish(ws, formats):
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.font = F
        for col, fmt in formats.items():
            for c in ws[col][1:]:
                c.number_format = fmt

    # ---- Exchange Reorder (headers as in Simulation_Tester.xlsx) ----------
    ws = sheet("Exchange Reorder",
               ["Run", "Source", "UAV ID", "Original Sequence", "Original mj",
                "Original reward (reward / s)", "Colliding Pair before",
                "New Sequence", "New mj", "New reward Rate (reward / s)",
                "Colliding Pair after"],
               [7, 26, 8, 30, 12, 30, 50, 30, 12, 32, 50])
    for r in results:
        after = {x["id"]: x for x in r["exchange"]["rows"]}
        for u in r["uavs"]:
            a = after[u["id"]]
            ws.append([r["key"], r["label"], u["id"], u["seq"], u["mj"],
                       round(u["rev"], 6), u["coll"], a["new_seq"], a["new_mj"],
                       round(a["new_rev"], 6), a["coll_after"]])
    finish(ws, {"E": "0", "F": "0.0000", "I": "0", "J": "0.0000"})
    EX = {"rev": "F", "new_rev": "J"}

    # ---- Dodge / Retime: same layout as the Exchange tab --------------------
    # Original Sequence | Original mj ... New Sequence | New mj, so each mj sits
    # beside its own sequence. These two algorithms never change WHICH waypoints
    # are flown or in what order, so the New Sequence equals the original.
    def algo_sheet(name, kind, moved_header, key, fmt, takeoff=False):
        head = ["Run", "Source", "UAV ID", "Original Sequence", "Original mj"]
        widths = [7, 26, 8, 30, 12]
        if takeoff:                       # Retime: takeoff time beside each mj
            head += ["Original Takeoff Time (s)"]
            widths += [16]
        head += ["Original reward (reward / s)", "Colliding Pair before",
                 "New Sequence", "New mj"]
        widths += [30, 50, 30, 12]
        if takeoff:
            head += ["New Takeoff Time (s)"]
            widths += [16]
        head += ["New reward Rate (reward / s)", moved_header, "Colliding Pair after"]
        widths += [32, 16, 50]
        ws = sheet(name, head, widths)
        L = {h: get_column_letter(i) for i, h in enumerate(head, 1)}
        for r in results:
            after = {x["id"]: x for x in r[kind]["rows"]}
            for u in r["uavs"]:
                a = after[u["id"]]
                row = [r["key"], r["label"], u["id"], u["seq"], u["mj"]]
                if takeoff:
                    row += [round(u["start"], 2)]
                row += [round(u["rev"], 6), u["coll"], u["seq"], a["new_mj"]]
                if takeoff:
                    row += [round(a["new_start"], 2)]
                row += [round(a["new_rev"], 6), round(a[key], 2), a["coll_after"]]
                ws.append(row)
        fm = {L["Original mj"]: "0", L["Original reward (reward / s)"]: "0.0000",
              L["New mj"]: "0", L["New reward Rate (reward / s)"]: "0.0000",
              L[moved_header]: fmt}
        if takeoff:
            fm[L["Original Takeoff Time (s)"]] = "0.0"
            fm[L["New Takeoff Time (s)"]] = "0.0"
        finish(ws, fm)
        return {"rev": L["Original reward (reward / s)"],
                "new_rev": L["New reward Rate (reward / s)"],
                "moved": L[moved_header]}

    COLS = {"exchange": EX,
            "dodge": algo_sheet("Dodge", "dodge", "Added Distance", "added", '0" m"'),
            "retime": algo_sheet("Retime", "retime", "Shifted time", "shift",
                                 '0.0"s"', takeoff=True)}

    # ---- Runs: one row per run -------------------------------------------
    # Columns are generated, so a formula never hardcodes a letter.
    spec: list[tuple[str, str, str]] = [        # (key, header, number format)
        ("key", "Run", "0"),
        ("label", "Source", "@"),
        ("before", "Collisions before (#)", "0"),
        ("before_wp", "Waypoint collisions before (#)", "0"),
        ("before_tr", "Traveling collisions before (#)", "0"),
        ("before_time", "Time in contact before (s)", "0.0"),
    ]
    for k, title in ALGOS:
        spec += [
            (f"{k}_after", f"{title}: collisions after (#)", "0"),
            (f"{k}_wp", f"{title}: waypoint collisions after (#)", "0"),
            (f"{k}_tr", f"{title}: traveling collisions after (#)", "0"),
            (f"{k}_time", f"{title}: time in contact after (s)", "0.0"),
            (f"{k}_rev0", f"{title}: sum original reward (reward / s)", "0.0000"),
            (f"{k}_rev1", f"{title}: sum new reward (reward / s)", "0.0000"),
            (f"{k}_loss", f"{title}: reward loss", "0.00%"),
            (f"{k}_clear", f"{title}: collision percentage cleared", "0.0%"),
        ]
        if k == "dodge":
            spec += [("dodge_moved", "Dodge: total added distance (m)", "0.0")]
        if k == "retime":
            spec += [("retime_moved", "Retime: total shifted time (s)", "0.0")]
    col = {k: get_column_letter(i) for i, (k, _, _) in enumerate(spec, 1)}

    ws = sheet("Runs", [h for _, h, _ in spec], [7, 26] + [20] * (len(spec) - 2))
    ws.row_dimensions[1].height = 56
    for c in ws[1]:
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for i, r in enumerate(results):
        n = i + 2
        row = {"key": r["key"], "label": r["label"],
               "before": r["before"]["count"],
               "before_wp": r["before"]["kinds"][AT_WP],
               "before_tr": r["before"]["kinds"][TRAVELING],
               "before_time": r["before"]["time"]}
        for k, title in ALGOS:
            a = r[k]
            sheet_q = "'Exchange Reorder'" if k == "exchange" else title
            rev0, rev1 = COLS[k]["rev"], COLS[k]["new_rev"]
            sumif = (lambda c_: f"=SUMIFS({sheet_q}!${c_}:${c_},"
                                f"{sheet_q}!$A:$A,${col['key']}{n})")
            row.update({
                f"{k}_after": a["after_count"],
                f"{k}_wp": a["kinds"][AT_WP],
                f"{k}_tr": a["kinds"][TRAVELING],
                f"{k}_time": a["after_time"],
                f"{k}_rev0": sumif(rev0), f"{k}_rev1": sumif(rev1),
                f"{k}_loss": f'=IF({col[f"{k}_rev0"]}{n}=0,"N/A",'
                             f'1-({col[f"{k}_rev1"]}{n}/{col[f"{k}_rev0"]}{n}))',
                f"{k}_clear": f'=IF(${col["before"]}{n}=0,"N/A",'
                              f'1-({col[f"{k}_after"]}{n}/${col["before"]}{n}))'})
            if k in ("dodge", "retime"):
                row[f"{k}_moved"] = sumif(COLS[k]["moved"])
        ws.append([row[k] for k, _, _ in spec])
    finish(ws, {col[k]: f for k, _, f in spec if k != "label"})

    # ---- Analysis: computed over all runs ---------------------------------
    ws = sheet("Analysis", ["Metric", "Exchange Reorder", "Dodge", "Retime"],
               [58, 20, 20, 20])
    ws.freeze_panes = "B2"
    LET = {k: L for (k, _), L in zip(ALGOS, "BCD")}
    R = lambda k: f"Runs!{col[k]}:{col[k]}"            # a whole Runs column
    metrics = [  # (label, formula(algo key, sheet column letter, row), format)
        ("Runs simulated", lambda k, L, r: f"=COUNT({R('key')})", "0"),
        ("Runs with at least one collision",
         lambda k, L, r: f'=COUNTIF({R("before")},">0")', "0"),
        ("Runs where every collision was cleared",
         lambda k, L, r: f'=COUNTIFS({R("before")},">0",{R(k + "_after")},0)', "0"),
        ("Share of colliding runs fully cleared",
         lambda k, L, r: f'=IF({L}3=0,"N/A",{L}4/{L}3)', "0.0%"),
        ("Collisions before (all runs)",
         lambda k, L, r: f"=SUM({R('before')})", "0"),
        ("Collisions after (all runs)",
         lambda k, L, r: f'=SUM({R(k + "_after")})', "0"),
        ("Collision Percentage cleared (all runs pooled)",
         lambda k, L, r: f'=IF({L}6=0,"N/A",1-({L}7/{L}6))', "0.0%"),
        ("Collision Percentage cleared (mean of colliding runs)",
         lambda k, L, r: f'=IFERROR(AVERAGE({R(k + "_clear")}),"N/A")', "0.0%"),
        ("Waypoint collisions, before -> after",
         lambda k, L, r: f'=SUM({R("before_wp")})&" -> "&SUM({R(k + "_wp")})', "@"),
        ("Traveling collisions, before -> after",
         lambda k, L, r: f'=SUM({R("before_tr")})&" -> "&SUM({R(k + "_tr")})', "@"),
        ("Time in contact before (s, all runs)",
         lambda k, L, r: f"=SUM({R('before_time')})", "0.0"),
        ("Time in contact after (s, all runs)",
         lambda k, L, r: f'=SUM({R(k + "_time")})', "0.0"),
        ("Sum reward before (reward / s)",
         lambda k, L, r: f'=SUM({R(k + "_rev0")})', "0.0000"),
        ("Sum reward after (reward / s)",
         lambda k, L, r: f'=SUM({R(k + "_rev1")})', "0.0000"),
        ("Global reward Change (loss)",
         lambda k, L, r: f'=IF({L}{r-2}=0,"N/A",1-({L}{r-1}/{L}{r-2}))', "0.00%"),
        ("Mean per-run reward loss",
         lambda k, L, r: f'=IFERROR(AVERAGE({R(k + "_loss")}),"N/A")', "0.00%"),
        ("Mean added distance per run (m)",
         lambda k, L, r: (f'=IFERROR(AVERAGE({R("dodge_moved")}),"N/A")'
                          if k == "dodge" else "n/a"), "0.0"),
        ("Mean shifted time per run (s)",
         lambda k, L, r: (f'=IFERROR(AVERAGE({R("retime_moved")}),"N/A")'
                          if k == "retime" else "n/a"), "0.0"),
        ("Launch interval (s): UAV i takes off at i x this",
         lambda k, L, r: meta["launch_interval"], "0.0"),
    ]
    for i, (label, fn, fmt) in enumerate(metrics):
        r = i + 2
        ws.cell(r, 1, label)
        for (k, _), L in zip(ALGOS, "BCD"):
            cell = ws[f"{L}{r}"]
            cell.value = fn(k, L, r)
            cell.number_format = fmt
            cell.alignment = Alignment(horizontal="right")
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.font = F

    notes = [
        "",
        "DEFINITIONS AND SETTINGS",
        "Collision: two UAV cylinders overlapping -- centres closer than the --uav_space "
        "distances (default 50 m horizontally AND 15 m vertically) at the same instant. ONE "
        "collision is ONE contact episode: it begins when the pair goes from no contact to "
        "contact and ends when they separate, however long it lasts and however many "
        "waypoints they pass. The algorithms count exactly these records (detect_conflicts) "
        "and accept a move only if the count falls and no new pair starts colliding.",
        "    waypoint wN -- at some moment during the contact, at least one of the two UAVs is "
        "at a waypoint of its OWN sequence (named, w45 = WP45; several joined by '/'). The "
        "model has no hover time (as in Games.py), so 'at a waypoint' means passing through "
        "it. The depot and Dodge detour points are not sequence waypoints.",
        "    traveling -- neither UAV is at one of its waypoints during the contact.",
        "Colliding Pair columns read 'Ua, Ub ; t ; type', one entry per collision, where t is "
        "the moment contact began. Each collision appears in the rows of BOTH its UAVs. N/A "
        "means that UAV has none. Contact inside the depot zone (40 m, takeoff and landing) is "
        "not counted, and a contact that BEGAN inside the zone is not a collision even if the "
        "UAVs are still overlapping when they leave it.",
        ("All UAVs start at t = 0 (--launch_interval 0, as in Games.py). Only Retime may "
         "delay a departure (ground hold, up to --max_delay); Exchange and Dodge never do. "
         "Times are on the mission clock."
         if meta["launch_interval"] == 0 else
         f"Times are on the MISSION clock, not each UAV's own clock: UAV i departs at i x "
         f"launch interval ({meta['launch_interval']:g} s here). Exchange and Dodge keep "
         f"those takeoff times; Retime may delay one (see its Takeoff Time columns). "
         f"A UAV that uses its full "
         f"{meta['max_flight_time']:g} s of endurance therefore lands at "
         f"{meta['max_flight_time']:g} s plus its departure time, so entries after "
         f"{meta['max_flight_time']:g} s are normal for the later UAVs."),
        "Collision Percentage cleared = 1 - (collisions after / collisions before). Every "
        "accepted move lowers the collision count, so it is never below 0%. Runs with no "
        "collision before are N/A and left out of the 'mean of colliding runs'. Time in "
        "contact = summed duration of the collisions; a move can still lengthen the contact "
        "that remains, so compare it alongside the counts.",
        "reward loss = 1 - (new / original). Negative means reward ROSE. reward is "
        "reward per second of airborne time. A ground hold does not change airborne "
        "time, so Retime's holds show no reward change; see Shifted time instead.",
        "reward rate = (reward of the distinct waypoints in the tour) x mj / airborne "
        "time, as in Games.py. mj is how many times the tour's waypoint block is flown "
        "per sortie: Original mj is the plan as given, New mj is after the algorithm "
        "(Exchange re-fits it to the new tour; Dodge and Retime keep the laps flown). "
        "mj sits next to the sequence it belongs to. Dodge and Retime never change which "
        "waypoints are flown or their order, so their New Sequence equals the original.",
        "Added Distance (Dodge) = change in flown track length. Shifted time (Retime) = "
        "change in arrival time vs. the original plan (ground holds only; Retime never changes speed).",
        "Dodge and Retime carry the two reward columns too (not in the original template) "
        "so all three algorithms can be compared on reward.",
        "Run is the join key between the tabs; Source names where that run came from.",
        f"Scenario source: {meta['source_text']}",
        f"Arguments held fixed for every run: {meta['argv_text']}",
        f"Resolver settings: {meta['knobs_text']}",
        f"{len(results)} run(s) completed. "
        + ("Failed: " + ", ".join(f["label"] for f in failed)
           if failed else "None failed."),
        "Excel recalculates the formulas on opening. All three algorithms start every "
        "run from the identical fleet and reward table (checked per run).",
    ]
    base = len(metrics) + 3
    for i, text in enumerate(notes):
        c = ws.cell(base + i, 1, text)
        c.font = FB if text == "DEFINITIONS AND SETTINGS" else F

    # ---- Scenarios: exactly what each run was built from ------------------
    ws = sheet("Scenarios", ["Run", "Source", "Launch interval (s)",
                             "Where the waypoints came from",
                             "Arguments passed to the three scripts"],
               [7, 30, 18, 46, 90])

    def launch_of(key):                  # last --launch_interval in that run's arguments
        m = re.findall(r"--launch_interval[= ]+(\S+)", meta["job_argv"].get(str(key), ""))
        return float(m[-1]) if m else meta["launch_interval"]
    for r in results:
        ws.append([r["key"], r["label"], launch_of(r["key"]), r.get("note", ""),
                   meta["job_argv"].get(str(r["key"]), "")])
    for f in failed:
        ws.append([f["key"], f["label"], launch_of(f["key"]), "FAILED",
                   f.get("error", "")[:400]])
    finish(ws, {"C": "0.0"})
    wb.save(path)


def next_free(path: Path) -> Path:
    """`path` if nothing is there, else the first unused  name_v2, name_v3, ...
    so a finished workbook is never overwritten and the old ones stay as a
    version history."""
    if not path.exists():
        return path
    n = 2
    while path.with_name(f"{path.stem}_v{n}{path.suffix}").exists():
        n += 1
    return path.with_name(f"{path.stem}_v{n}{path.suffix}")


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def main() -> None:
    here = str(Path(__file__).resolve().parent)
    ap = argparse.ArgumentParser(
        prog="run_simulations.py", allow_abbrev=False,
        description="Run Retime, Dodge and Exchange over a set of scenarios and "
                    "write one Excel workbook. Scenarios come either from "
                    "--sequence_files (waypoints read from Games.py sequence "
                    "workbooks) or from seeds (--seed_start/--seed_end). Any "
                    "other argument is passed straight to the three scripts.")
    b = ap.add_argument_group("scenarios from sequence files")
    b.add_argument("--sequence_files", nargs="+", default=None, metavar="FILE",
                   help="one or more Games.py '*_sequences.xlsx' files, or glob "
                        "patterns. Every SimRun sheet (SimRun1, SimRun2, ...) of "
                        "every file becomes one run, built from the row with the "
                        "highest negotiation_round in that sheet.")
    b.add_argument("--sim_run", default=None, metavar="N|A-B|LIST",
                   help="only run these SimRun sheets from every file: 7, 1-20, "
                        "or 1,5,9-11 (default: all of them)")
    b.add_argument("--grid_size", type=int, default=None, metavar="N",
                   help="square grid size for sequence files, when the filename "
                        "does not say (GRID13 -> 13)")
    b.add_argument("--reward_files", nargs="+", default=None, metavar="FILE",
                   help="Games.py waypoint files (UAVs<n>_GRID<g>_waypoints.xlsx: "
                        "sheets SimRun1.., columns Waypoint, reward, X, Y), or "
                        "glob patterns. Each is paired with the sequence file of "
                        "the same UAVs/GRID, and sheet SimRunK supplies the "
                        "reward of every waypoint for run SimRunK. reward "
                        "rates are then computed from these values.")
    b.add_argument("--pair_by_order", action="store_true",
                   help="pair --reward_files with --sequence_files by position "
                        "instead of by filename")
    b.add_argument("--reward_seed", type=int, default=1, metavar="N",
                   help="seed for a random waypoint reward draw; used only when "
                        "no --reward_files are given (default 1)")
    s_ = ap.add_argument_group("scenarios from seeds")
    s_.add_argument("--seed_start", type=int, default=1, metavar="N",
                    help="first seed (default 1)")
    s_.add_argument("--seed_end", type=int, default=100, metavar="N",
                    help="last seed, inclusive (default 100)")
    o = ap.add_argument_group("batch")
    o.add_argument("--output", default=None, metavar="FILE",
                   help="workbook to write (default names itself after the run)")
    o.add_argument("--overwrite", action="store_true",
                   help="replace an existing workbook of the same name instead of "
                        "saving a new version (name_v2.xlsx, name_v3.xlsx, ...)")
    o.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 1),
                   metavar="N", help="runs in parallel (default: cores - 1)")
    o.add_argument("--launch_interval", type=float, default=10.0, metavar="SECONDS",
                   help="takeoff stagger: UAV i leaves the depot at i x SECONDS "
                        "(default 10; 0 = all UAVs leave at t = 0)")
    o.add_argument("--scripts_dir", default=here, metavar="DIR",
                   help="folder holding the three scenario scripts "
                        "(default: this file's folder)")
    o.add_argument("--fresh", action="store_true",
                   help="discard any checkpoint and start over")
    r = ap.add_argument_group("resolver settings (defaults match the scripts)")
    r.add_argument("--max_rounds", type=int, default=60)
    r.add_argument("--max_reward_loss", type=float, default=0.15)
    r.add_argument("--max_reorder_waypoints", type=int, default=6)
    r.add_argument("--max_reorder_candidates", type=int, default=24)
    r.add_argument("--max_lateral_offset", type=float, default=400.0)
    r.add_argument("--waypoint_guard", type=float, default=25.0)
    r.add_argument("--no_bounds", action="store_true")
    r.add_argument("--max_delay", type=float, default=60.0)
    r.add_argument("--delay_step", type=float, default=5.0)
    ns, argv = ap.parse_known_args()
    if ns.launch_interval < 0:
        raise SystemExit("--launch_interval must be >= 0")

    if any(a == "--seed" or a.startswith("--seed=") for a in argv):
        raise SystemExit("do not pass --seed: this script sets it for every run "
                         "(use --seed_start/--seed_end, or --reward_seed with "
                         "--sequence_files)")
    if any(a == "--sequences" or a.startswith("--sequences=") for a in argv):
        raise SystemExit("do not pass --sequences: use --sequence_files, which "
                         "reads the waypoints out of the workbooks")

    # ---- build the job list ----------------------------------------------
    if ns.sequence_files:
        paths: list[Path] = []
        for pattern in ns.sequence_files:
            hits = sorted(glob.glob(pattern)) or ([pattern]
                                                  if Path(pattern).exists() else [])
            if not hits:
                raise SystemExit(f"no file matches {pattern!r}")
            paths += [Path(h) for h in hits]
        seen, ordered = set(), []
        for p in paths:                               # keep order, drop repeats
            if p.resolve() not in seen:
                seen.add(p.resolve())
                ordered.append(p)
        try:
            wanted = parse_sim_runs(ns.sim_run)
        except ValueError as e:
            raise SystemExit(str(e))
        revpair: dict[Path, Path] = {}
        if ns.reward_files:
            rpaths: list[Path] = []
            for pattern in ns.reward_files:
                hits = sorted(glob.glob(pattern)) or ([pattern]
                                                      if Path(pattern).exists() else [])
                if not hits:
                    raise SystemExit(f"no reward file matches {pattern!r}")
                rpaths += [Path(h) for h in hits]
            rpaths = list({r.resolve(): r for r in rpaths}.values())
            revpair = pair_reward_files(ordered, rpaths, ns.pair_by_order)
        jobs = []
        for p in ordered:
            try:
                infos = read_sequence_sheets(p, wanted)
                revs = (read_reward_sheets(revpair[p], {i["sheet"] for i in infos})
                        if p in revpair else None)
            except ValueError as e:
                raise SystemExit(str(e))
            for info in infos:
                job = {"mode": "file", "key": len(jobs) + 1, "path": str(p),
                       "label": f"{p.name} [{info['sheet']}]",
                       "source": f"{p.resolve()} [{info['sheet']}]",
                       "info": info}
                if revs is not None:
                    if info["sheet"] not in revs:
                        raise SystemExit(f"{revpair[p].name} has no sheet "
                                         f"{info['sheet']!r} for {p.name}")
                    job["values"] = revs[info["sheet"]]["values"]
                    job["spacing"] = revs[info["sheet"]]["spacing"]
                    job["rev_label"] = f"{revpair[p].name} [{info['sheet']}]"
                jobs.append(job)
        source_text = (f"{len(ordered)} sequence file(s), {len(jobs)} SimRun sheet(s)"
                       + (f" (--sim_run {ns.sim_run})" if ns.sim_run else " (all)")
                       + "; highest negotiation_round of each sheet"
                       + ("; reward per waypoint from "
                          + ", ".join(sorted({r.name for r in revpair.values()}))
                          if revpair else
                          f"; reward drawn with --reward_seed {ns.reward_seed}"))
    else:
        if ns.seed_end < ns.seed_start:
            raise SystemExit("--seed_end must be >= --seed_start")
        jobs = [{"mode": "seed", "key": s, "seed": s, "label": f"seed {s}",
                 "source": f"seed {s}"}
                for s in range(ns.seed_start, ns.seed_end + 1)]
        source_text = (f"seeds {ns.seed_start}-{ns.seed_end}; the scripts deal "
                       f"the waypoints")

    # ---- resolve every job up front, so a bad file fails before any run ---
    mods = _load(ns.scripts_dir)
    prepared, job_argv_text, job_sig = [], {}, {}
    for job in jobs:
        try:
            job, jargv = prepare(job, argv, ns)
            probe = _setup(mods["retime"], jargv)      # also validates the grid
        except SystemExit as e:
            raise SystemExit(f"{job['label']}: {e}")
        except Exception as e:
            raise SystemExit(f"{job['label']}: {type(e).__name__}: {e}")
        job["n_uavs"] = len(probe.agents)
        prepared.append((job, jargv))
        job_argv_text[str(job["key"])] = " ".join(jargv)
        job_sig[str(job["key"])] = (" ".join(jargv) + (
            " | reward " + hashlib.sha1(json.dumps(job["values"]).encode())
            .hexdigest()[:12] if job.get("values") is not None else ""))

    counts = sorted({j["n_uavs"] for j, _ in prepared})
    tag = f"{counts[0]}UAVs" if len(counts) == 1 else "mixed"
    out = Path(ns.output or (f"Simulation_Results_{tag}_sequences.xlsx"
                             if ns.sequence_files else
                             f"Simulation_Results_{tag}.xlsx"))
    ckpt = out.with_suffix(".checkpoint.jsonl")
    knobs = {k: getattr(ns, k) for k in (
        "max_rounds", "max_reward_loss", "max_reorder_waypoints",
        "max_reorder_candidates", "max_lateral_offset", "waypoint_guard",
        "no_bounds", "max_delay", "delay_step")}
    config = {"format": 6, "argv": argv, "knobs": knobs, "jobs": job_sig}

    done: dict[str, dict] = {}
    lines = ckpt.read_text().splitlines() if ckpt.exists() and not ns.fresh else []
    if lines:
        if json.loads(lines[0]).get("config") != config:
            raise SystemExit(f"{ckpt} was written with different settings. Use "
                             f"--fresh to discard it, or choose another --output.")
        for ln in lines[1:]:
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:         # a line cut off by Ctrl-C
                continue
            done[str(rec["key"])] = rec          # a later line replaces an earlier
    else:
        ckpt.write_text(json.dumps({"config": config}) + "\n")

    pending = [(j, a) for j, a in prepared
               if str(j["key"]) not in done or "error" in done[str(j["key"])]]
    print(f"{tag} | {len(prepared)} run(s) | {len(prepared) - len(pending)} already "
          f"done, {len(pending)} to run | {ns.workers} worker(s)\n"
          f"source: {source_text}\n"
          f"fixed arguments: {' '.join(argv) or '(script defaults)'}", flush=True)
    for j, _ in prepared[:3]:
        if j.get("note"):
            print(f"  {j['label']}: {j['note']}", flush=True)

    t_start, finished = time.time(), 0

    def record(rec: dict) -> None:
        nonlocal finished
        done[str(rec["key"])] = rec
        with ckpt.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        finished += 1
        left = len(pending) - finished
        eta = (time.time() - t_start) / finished * left
        status = "FAILED" if "error" in rec else (
            f"collisions {rec['before']['count']} -> exchange "
            f"{rec['exchange']['after_count']}, dodge {rec['dodge']['after_count']}, "
            f"retime {rec['retime']['after_count']}")
        print(f"  {rec['label'][-52:]:>52} ({rec['seconds']:>6.1f}s)  {status}  "
              f"[{finished}/{len(pending)}, ~{eta / 60:.1f} min left]", flush=True)

    try:
        if ns.workers <= 1:
            for j, a in pending:
                record(run_one(j, a, knobs, ns.scripts_dir))
        elif pending:
            with cf.ProcessPoolExecutor(max_workers=ns.workers) as pool:
                futs = [pool.submit(run_one, j, a, knobs, ns.scripts_dir)
                        for j, a in pending]
                for fut in cf.as_completed(futs):
                    record(fut.result())
    except KeyboardInterrupt:
        print(f"\ninterrupted -- {finished} run(s) saved to {ckpt}. "
              f"Re-run the same command to resume.", flush=True)
        raise SystemExit(130)

    order = [str(j["key"]) for j, _ in prepared]
    good = [done[k] for k in order if k in done and "error" not in done[k]]
    failed = [done[k] for k in order if k in done and "error" in done[k]]
    first_argv = prepared[0][1] if prepared else []

    def _from(argv_, name, default):           # LAST occurrence wins, as argparse does
        val = default
        for i, a in enumerate(argv_):
            if a == name and i + 1 < len(argv_):
                val = float(argv_[i + 1])
            elif a.startswith(name + "="):
                val = float(a.split("=", 1)[1])
        return val
    meta = {"launch_interval": _from(first_argv, "--launch_interval", 10.0),   # seed mode: scripts' 10 s
            "max_flight_time": _from(first_argv, "--max_flight_time", 1920.0),
            "argv_text": " ".join(argv) or "(script defaults)",
            "knobs_text": ", ".join(f"{k}={v}" for k, v in knobs.items()),
            "source_text": source_text, "job_argv": job_argv_text}
    if not ns.overwrite:
        out = next_free(out)           # never replace an earlier result
    build_workbook(good, failed, meta, out)
    print(f"\nwrote {out}  ({len(good)} run(s)"
          + (f", {len(failed)} FAILED" if failed else "") + ")")
    for f in failed[:3]:
        print(f"--- {f['label']} ---\n{f['error']}")


if __name__ == "__main__":
    main()
