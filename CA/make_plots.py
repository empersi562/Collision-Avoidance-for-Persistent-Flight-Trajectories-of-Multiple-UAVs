r"""
MAKE PLOTS -- box plots and scatter plots from the run_simulations workbooks.

    python make_plots.py
    python make_plots.py --results_dir Results --out_dir Results/Figures --font_size 9
    python make_plots.py --format png

Reads every  Results/launch_<T>s/<N>_UAV_Results_<T>s_interval.xlsx  written by
run_simulations.py and draws, for each algorithm (Retime, Dodge, Exchange) and
each takeoff interval:

  <Algorithm>_Boxplot_<T>s      percentage of collisions cleared per run,
                                 one box per fleet size (3-10 UAVs)
  <Algorithm>_Scatterplot_<T>s  collisions cleared vs. reward rate lost,
                                 one point per run, coloured by fleet size

The numbers are computed from the RAW data in the workbooks, so the figures do
not depend on Excel having recalculated the formula columns:

  Collisions cleared = 1 - (collisions after / collisions before)
                       (runs with no collision before are left out)
  Reward rate lost   = 1 - (sum of new reward rates / sum of original reward rates)

Box plots: the box spans the first to third quartile (inclusive method, as
Excel's QUARTILE.INC), the black line is the median, whiskers reach the furthest
run within 1.5 x IQR of the box, dots beyond them are outliers, and the square
is the mean.

Figures are sized for 0.32\textwidth of an IEEEtran paper (three panels side by
side), so LaTeX does not rescale them and the text stays at --font_size points.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ALGOS = {"Exchange": ("Exchange Reorder", "Exchange", "#1b9e77"),
         "Dodge": ("Dodge", "Dodge", "#d95f02"),
         "Retime": ("Retime", "Retime", "#7570b3")}
FLEET_COLORS = {3: "#1f2f7a", 4: "#7a1d4e", 5: "#8b8a25", 6: "#8c3aa3",
                7: "#2a9db5", 8: "#e8743b", 9: "#9fb6d8", 10: "#f6a93b"}
# y-axis (min, max, step) of the scatter plots, in percent, per algorithm
SCATTER_Y = {"Exchange": (0, 40, 10), "Dodge": (0, 0.7, 0.1), "Retime": (-1, 1, 0.5)}
IEEE_TEXTWIDTH_PT = 516


def pick_font() -> str:
    """Times New Roman if installed, else a Times clone, else any serif."""
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Times New Roman", "TeX Gyre Termes", "Nimbus Roman",
                 "Liberation Serif", "DejaVu Serif"):
        if name in have:
            return name
    return "serif"


def read_workbook(path: Path) -> dict:
    """{algorithm: [(cleared %, loss %), ...]} for one results workbook."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = wb["Runs"].iter_rows(values_only=True)
    head = list(next(rows))
    i_run, i_before = head.index("Run"), head.index("Collisions before (#)")
    runs = [r for r in rows if r[i_run] is not None]

    out = {}
    for algo, (tab, label, _) in ALGOS.items():
        i_after = head.index(f"{label}: collisions after (#)")
        # reward rate per run, summed over that run's UAVs
        ws = wb[tab]
        it = ws.iter_rows(values_only=True)
        h = list(next(it))
        c_run = h.index("Run")
        c_old = h.index("Original reward (reward / s)")
        c_new = h.index("New reward Rate (reward / s)")
        old, new = defaultdict(float), defaultdict(float)
        for r in it:
            if r[c_run] is None:
                continue
            old[r[c_run]] += r[c_old] or 0.0
            new[r[c_run]] += r[c_new] or 0.0
        pts = []
        for r in runs:
            before, after = r[i_before], r[i_after]
            if not before:                          # nothing to clear: N/A
                continue
            k = r[i_run]
            loss = 1 - new[k] / old[k] if old[k] else 0.0
            pts.append((100 * (1 - after / before), 100 * loss))
        out[algo] = pts
    return out


def style(ax) -> None:
    ax.grid(True, color="#c8c8c8", lw=0.5)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color("#808080")
    ax.tick_params(length=2, pad=2)


def boxplot(data: dict, algo: str, color: str, path: Path, width: float) -> None:
    fig, ax = plt.subplots(figsize=(width, 2.45))
    for n in sorted(data):
        v = np.array([c for c, _ in data[n]])
        if not len(v):
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        inside, out = v[(v >= lo) & (v <= hi)], v[(v < lo) | (v > hi)]
        ax.plot([n, n], [inside.min(), q1], color="#555", lw=0.6, zorder=2)
        ax.plot([n, n], [q3, inside.max()], color="#555", lw=0.6, zorder=2)
        ax.add_patch(plt.Rectangle((n - 0.32, q1), 0.64, q3 - q1, fill=False,
                                   ec=color, lw=1.3, zorder=3))
        ax.plot([n - 0.32, n + 0.32], [med, med], color="k", lw=1.5, zorder=4,
                solid_capstyle="butt")
        if len(out):
            ax.scatter([n] * len(out), out, s=6, color="#4a90c2", lw=0, zorder=5)
        ax.scatter([n], [v.mean()], marker="s", s=16, color="#222", ec="#888",
                   lw=0.4, zorder=6)
        ax.scatter([n], [v.mean()], marker="x", s=9, color="#aaa", lw=0.6, zorder=7)
    ax.set_xlim(2.4, 10.6)
    ax.set_ylim(0, 101)
    ax.set_xticks(range(3, 11))
    ax.set_yticks(range(0, 101, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Number of UAVs")
    ax.set_ylabel("Collisions cleared (%)")
    style(ax)
    handles = [Line2D([], [], color=color, lw=1.6, label="Box (Q1 to Q3)"),
               Line2D([], [], color="k", lw=1.8, label="Median"),
               Line2D([], [], marker="s", ls="", color="#222", mec="#888", ms=5,
                      label="Mean"),
               Line2D([], [], color="#555", lw=0.6, label="Whiskers (1.5×IQR)"),
               Line2D([], [], marker="o", ls="", color="#4a90c2", mew=0, ms=3.5,
                      label="Outliers")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               handlelength=0.75, handletextpad=0.25, columnspacing=0.4,
               labelspacing=0.2, borderaxespad=0.1)
    fig.subplots_adjust(left=0.235, right=0.975, top=0.97, bottom=0.37)
    fig.savefig(path)
    plt.close(fig)


def scatter(data: dict, algo: str, path: Path, width: float, fs: float) -> None:
    fig, ax = plt.subplots(figsize=(width, 2.25))
    for n in sorted(data):
        if not data[n]:
            continue
        x, y = zip(*data[n])
        ax.scatter(x, y, s=8, color=FLEET_COLORS.get(n, "#777"), ec="#7f8fa6",
                   lw=0.3, zorder=3, label=f"{n}")
    y0, y1, ys = SCATTER_Y[algo]
    ax.set_ylim(y0, y1)
    ax.set_yticks(np.arange(y0, y1 + 1e-9, ys))
    ax.set_xlim(-2, 102)
    ax.set_xticks(range(0, 101, 25))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0 if algo == "Exchange" else 1))
    ax.set_xlabel("Collisions cleared (%)")
    ax.set_ylabel("Reward rate lost (%)")
    style(ax)
    fig.legend(loc="lower center", ncol=4, frameon=False, handletextpad=0.0,
               columnspacing=1.2, title="Number of UAVs", title_fontsize=fs,
               labelspacing=0.2, borderaxespad=0.1, markerscale=1.3)
    fig.subplots_adjust(left=0.25, right=0.94, top=0.97, bottom=0.41)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results_dir", default=str(here / "Results"),
                    help="folder holding the launch_<T>s/ result folders")
    ap.add_argument("--out_dir", default=str(here / "Results" / "Figures"))
    ap.add_argument("--font_size", type=float, default=9)
    ap.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"])
    args = ap.parse_args()

    plt.rcParams.update({
        "font.family": pick_font(), "font.size": args.font_size,
        "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "axes.labelsize": args.font_size,
        "xtick.labelsize": args.font_size, "ytick.labelsize": args.font_size,
        "legend.fontsize": args.font_size, "savefig.dpi": 300})
    width = 0.32 * IEEE_TEXTWIDTH_PT / 72

    # {interval: {algo: {n_uavs: [(cleared, loss), ...]}}}
    found = defaultdict(lambda: defaultdict(dict))
    for f in sorted(Path(args.results_dir).glob("**/*_UAV_Results_*_interval.xlsx")):
        m = re.match(r"(\d+)_UAV_Results_(\d+s)_interval", f.name)
        if not m:
            continue
        n, t = int(m.group(1)), m.group(2)
        for algo, pts in read_workbook(f).items():
            found[t][algo][n] = pts
    if not found:
        raise SystemExit(f"no *_UAV_Results_*_interval.xlsx under {args.results_dir}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for t, per_algo in sorted(found.items()):
        for algo, data in per_algo.items():
            boxplot(data, algo, ALGOS[algo][2], out / f"{algo}_Boxplot_{t}.{args.format}", width)
            scatter(data, algo, out / f"{algo}_Scatterplot_{t}.{args.format}", width, args.font_size)
            print(f"  {algo:8s} {t:>4}: {sum(len(v) for v in data.values())} colliding runs "
                  f"over {len(data)} fleet sizes")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
