"""Plot each run on its own training clock, without time binning or smoothing."""
import argparse
from collections import defaultdict
from math import ceil, floor, log10
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.patches import Patch

from report import read
from study import profile, verify_results

INK, LIGHT, GRAY = "#17243A", "#E6EBF0", "#566575"
BLUE, TEAL, GOLD, RED = "#1F63AF", "#007967", "#A66304", "#BF4934"
NAMES = {"instanttrack": "InstantTrack 1.4.1", "blinkmimic": "BlinkMimic", "xmimic": "XMimic v1",
         "xmimic2": "XMimic v2", "xsoma": "XSoma v1", "xsoma2": "XSoma v2", "nablamimic": "NablaMimic"}


def plot_group(fig, cell, trials):
    t = trials[0]
    method = t["method"]
    velocity = method.startswith("xsoma")
    nabla = method == "nablamimic"
    n = len(trials)
    minutes = t.get("budget_minutes")
    units = "min" if nabla or (minutes and minutes >= 10) else "s"
    scale = 60 if units == "min" else 1
    gs = cell.subgridspec(2, 1, height_ratios=[3, 1], hspace=.10)
    ax = fig.add_subplot(gs[0])
    strip = fig.add_subplot(gs[1], sharex=ax)
    heading = NAMES[method]
    if method == "xmimic" and t["training_njmax"] != 256:
        heading += f"  •  njmax {t['training_njmax']}"
    if (velocity or method == "xmimic2" or t.get("protocol") == "main") and minutes is not None:
        heading += f"  •  {minutes:g} min"
    if t.get("protocol") in ("strict", "matched", "aot"):
        heading += "  •  " + ("AOT" if t["protocol"] == "aot" else t["protocol"])
    elif velocity and t.get("prime"):
        heading += "  •  primed"
    if velocity:
        series = [("linear", BLUE), ("angular", GOLD)]
        lines, ylabel = [(.95, BLUE), (.80, GOLD)], "Tracking reward"
    else:
        series = [("score", BLUE)]
        lines = [(v, GRAY) for v in ([.721, .866, .89, .938] if nabla else [.82])]
        ylabel = "Full-clip return"
    for level, color in lines:
        ax.axhline(level, c=color, ls=(0, (4, 4)), lw=.9, zorder=1, alpha=.9)
    seed_colors = (BLUE, "#008476", "#C36D0C", "#80559B", "#BB4050", GRAY)
    label_seeds = t.get("protocol") == "main" and n <= len(seed_colors)
    for i, trial in enumerate(trials):
        curve = trial["curve"]
        x = [row["seconds"] / scale for row in curve]
        if label_seeds:
            ax.plot(x, [row["score"] for row in curve], color=seed_colors[i], lw=1.35,
                    marker=".", ms=4, label=f"Seed {trial['seed']}")
        else:
            for key, color in series:
                ax.plot(x, [row[key] for row in curve], color=color, lw=1.25, alpha=max(.22, .92 / n**.48))
        if velocity:
            passed = [r["linear"] >= .95 and r["angular"] >= .8 for r in curve]
        else:
            passed = [r["failures"] == 0 and (nabla or r["score"] >= .82) for r in curve]
        strip.scatter(x, [i] * len(x), c=[TEAL if ok else "#BBC6D1" for ok in passed],
                      s=20 if n <= 6 else 9, marker="|", linewidth=1.9)
        start = trial["first_zero" if nabla else "sustained_from" if method == "xsoma2" else "held_from"]
        if start:
            strip.scatter(start["seconds"] / scale, i, s=20, facecolor=RED, edgecolor="white", linewidth=.65, zorder=3)
    ax.set_title(heading, loc="left", color=INK, size=13, weight="bold", pad=11)
    ax.set_title(f"n = {n}", loc="right", color=GRAY, size=10, pad=11)
    ax.set_ylabel(ylabel)
    if nabla:
        low = min(r["score"] for trial in trials for r in trial["curve"])
        ax.set_ylim(max(0, min(.65, floor((low - .01) * 20) / 20)), 1)
    elif t.get("protocol") == "main":
        scores = [r["score"] for trial in trials for r in trial["curve"]]
        ax.set_ylim(max(0, min(.80, min(scores) - .02)), max(.92, max(scores) + .035))
        if label_seeds:
            ax.legend(loc="upper center", ncol=n, fontsize=9, labelcolor=INK, frameon=False)
    else:
        ax.set_ylim(0, 1.8 if velocity else 1)
    ax.grid(axis="y", color=LIGHT, lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelbottom=False)
    strip.set_xlabel(f"Training time ({units})")
    strip.set_xlim(left=0)
    strip.set_ylim(n - .45, -.55)
    ticks = range(n) if label_seeds else range(0, n, max(1, (n + 3) // 4))
    strip.set_yticks(list(ticks), [str(trials[i]["seed"]) for i in ticks])
    strip.set_ylabel("Seed")
    strip.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
    for axes in (ax, strip):
        axes.spines[["top", "right", "left"]].set_visible(False)
        axes.spines["bottom"].set_color(LIGHT)
        axes.tick_params(length=0, pad=5, labelsize=9, colors=GRAY)


def render(path, kind, groups):
    nb = kind == "nabla"
    cols = 1 if len(groups) == 1 else 2
    rows = (len(groups) + cols - 1) // cols
    fig = plt.figure(figsize=(6.5 * cols if cols == 2 else 9, 1.75 + 4.15 * rows))
    header, detail = {
        "tracking": ("LAFAN1   /   40 motions, four replicas", "Return ≥ 0.82 and zero failures. Dots mark the first of three consecutive passes."),
        "tracking-aot": ("AOT comparison   /   40 motions, four replicas", "Learner compilation excluded. Dots mark three consecutive passes at ≥ 0.82 with zero failures."),
        "instant-main": ("InstantTrack   /   40 motions, one replica", "Checkpoints every 3 min, every 2,000 updates and at the end. Red dots mark the first of three passes."),
        "velocity": ("Holosoma   /   2,048 episodes per policy", "Linear ≥ 0.95 and angular ≥ 0.80 for three checkpoints. V2 also requires no later dip."),
        "nabla": ("LAFAN1   /   nominal origin, one replica", "Dots mark the first zero-failure checkpoint. Lines mark 0.721, 0.866, 0.890 and 0.938.")
    }[kind]
    fig.text(.062, 1 - .36 / fig.get_figheight(), header, color=INK, size=17, weight="bold")
    fig.text(.062, 1 - .64 / fig.get_figheight(), detail, color=GRAY, size=10.5)
    grid = fig.add_gridspec(rows, cols, hspace=.48, wspace=.27, left=.085, right=.97,
                            top=1 - 1.15 / fig.get_figheight(), bottom=.97 / fig.get_figheight())
    for i, trials in enumerate(groups):
        cell = grid[-1, :] if i == len(groups) - 1 and len(groups) % cols else grid[i]
        plot_group(fig, cell, sorted(trials, key=lambda t: t["seed"]))
    handles = [Line2D([], [], color=BLUE, lw=2, label="Linear" if kind == "velocity" else "Return")]
    if kind == "instant-main" and all(len(group) <= 6 for group in groups):
        handles = []
    if kind == "velocity":
        handles.append(Line2D([], [], color=GOLD, lw=2, label="Angular"))
    handles.extend([Patch(color=TEAL, label="Zero failures" if nb else "Pass"),
                    Patch(color="#BBC6D1", label="Failure" if nb else "Below target"),
                    Line2D([], [], color=RED, marker="o", ls="", label="First zero" if nb else "Target held")])
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, labelcolor=INK)
    fig.savefig(path / (kind + ".png"), dpi=155, facecolor="white")
    plt.close(fig)


def inference_plot(path, trials):
    """Compare device-resident Julia calls. Each policy contributes one median per batch size."""
    if not all("single" in t and "inference" in t for t in trials):
        return
    devices = {t[k].get("device") for t in trials for k in ("single", "inference")}
    if len(devices) != 1 or None in devices:
        return
    verify_results(path, inference=True)
    groups = {m: [t for t in trials if t["method"] == m] for m in NAMES}
    methods = [m for m, rows in groups.items() if rows]
    n = len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.3 + n * .58))
    fig.subplots_adjust(left=.181, right=.929, top=.73, bottom=.21, wspace=.32)
    fig.text(.045, .92, "Julia policy inference   /   Lux and Reactant", color=INK, size=17, weight="bold")
    fig.text(.045, .857, f"{len(trials)} final policies on {devices.pop()}. Paired CPU and GPU times in milliseconds.",
             color=GRAY, size=11)
    labels = [f"{NAMES[m]}   ({len(groups[m])})" for m in methods]
    for index, (ax, key, heading) in enumerate(zip(axes, ("single", "inference"),
                                                 ("One input", "Batch of 512"), strict=True)):
        ax.set_title(heading, loc="left", color=INK, size=13, weight="bold", pad=12)
        ax.set_xscale("log")
        ax.set_yticks(range(n), labels if not index else [""] * n)
        ax.set_ylim(n - .5, -.5)
        all_times = []
        for i, method in enumerate(methods):
            rows = [t[key] for t in groups[method]]
            cpu, gpu = [median(r[k] for r in rows) for k in ("cpu_median_ms", "median_ms")]
            ratio = median(r["cpu_to_gpu_ratio"] for r in rows)
            all_times.extend([cpu, gpu])
            ax.plot([cpu, gpu], [i, i], c="#CBD5DE", lw=2, zorder=1)
            ax.scatter([cpu, gpu], [i, i], c=[GOLD, BLUE], s=64, edgecolors="white", linewidth=.8, zorder=2)
            ax.text(1.035, i, f"{ratio:.3g}×", transform=ax.get_yaxis_transform(), ha="left",
                    va="center", size=10, color=INK)
        ax.set_xlim(10**floor(log10(min(all_times))), 10**ceil(log10(max(all_times))))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.grid(axis="x", which="major", color=LIGHT, lw=.9)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, pad=7, colors=GRAY)
        ax.text(1.035, 1.05, "CPU / GPU", color=GRAY, size=9, transform=ax.transAxes)
    handles = [Line2D([], [], color=color, marker="o", ls="", label=label)
               for color, label in [(GOLD, "CPU, one thread"), (BLUE, "GPU, synchronized")]]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.034, .075), ncol=2,
               frameon=False, labelcolor=INK)
    fig.text(.045, .045, "Dots and ratios are medians across policies. Log time axes. Excludes compilation, data transfer and simulation.",
             color=GRAY, size=10)
    fig.savefig(path / "inference.png", dpi=155, facecolor="white")
    plt.close(fig)


def replica_plot(out, trials, records):
    """Show where a four-replica result would be ambiguous in a single rollout."""
    from matplotlib.patches import Rectangle

    pairs = [(t, records[name]["points"]) for name, t in trials.items()
             if t["method"] == "instanttrack" and t["protocol"] == "fine"]
    if len({profile(t) for t, _ in pairs}) != 1:
        raise ValueError("Plot requires exactly one InstantTrack fine-grid study")
    pairs.sort(key=lambda pair: pair[0]["seed"])
    start = min((p["iteration"] // 100 for t, _ in pairs for p in t["curve"] if p["score"] >= .82), default=1)
    end = max(t["iterations"] // 100 for t, _ in pairs)
    width = end - start + 1
    height = 2.55 + .33 * len(pairs)
    fig = plt.figure(figsize=(max(11, .49 * width + 4.1), height))
    ax = fig.add_axes([.056, 1.45 / height, .90, 1 - 2.5 / height])
    fig.text(.056, 1 - .36 / height, "InstantTrack   /   Failures across four replicas",
             size=17, weight="bold", color=INK)
    fig.text(.056, 1 - .66 / height,
             "Each cell is one checkpoint. Numbers count replicas with a failed motion once mean return reaches 0.82.",
             color=GRAY, size=10.5)
    colors = [TEAL, "#FFE5B5", "#F9BE74", "#DE7D42", "#AF412B"]
    for y, (trial, rows) in enumerate(pairs):
        hold = trial["held_from"]
        for point, row in zip(trial["curve"], rows, strict=True):
            it = point["iteration"]
            x = it // 100 - start if it % 100 == 0 else width + .45
            if x < 0:
                continue
            n = sum(bool(ids) for ids in row["failed"])
            below = point["score"] < .82
            color = LIGHT if below else colors[n]
            ax.add_patch(Rectangle((x - .47, y - .44), .94, .88, color=color, lw=0))
            if not below and n:
                ax.text(x, y, str(n), ha="center", va="center", size=9,
                        color="white" if n == 4 else INK, weight="bold")
            if hold and it == hold["iteration"]:
                ax.scatter(x, y, s=24, color="white", zorder=3)
        ax.text(width + 2.3, y, f"{hold['seconds']:.1f} s" if hold else "Miss",
                color=INK if hold else RED, size=10, ha="center", va="center")
    ax.set_xlim(-.55, width + 3.2)
    ax.set_ylim(len(pairs) - .5, -.5)
    ax.set_xticks([*range(width), width + .45, width + 2.3],
                  [*(str(i * 100) for i in range(start, end + 1)), "Extra", "Held ×3"])
    ax.set_yticks(range(len(pairs)), [str(t["seed"]) for t, _ in pairs])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=6, labelsize=9, colors=GRAY)
    ax.set_ylabel("Training seed", color=GRAY)
    ax.spines[:].set_visible(False)
    legend = [Patch(color=LIGHT, label="Below 0.82"), Patch(color=TEAL, label="Zero failures"),
              Patch(color=colors[2], label="1–4 replicas with failures"),
              Line2D([], [], ls="", marker="o", markeredgecolor=TEAL, markerfacecolor="white",
                     markeredgewidth=2, label="Start of three passes")]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.048, .72 / height), ncol=4,
               frameon=False, labelcolor=INK, fontsize=10)
    fig.text(.056, .53 / height, "Columns show updates on the 100-step grid, starting at the first score ≥ 0.82 in the study.",
             size=9.5, color=GRAY)
    fig.text(.056, .28 / height, "Extra shows the last checkpoint only when off-grid. It cannot complete a three-pass hold. Blank cells have no checkpoint.",
             size=9.5, color=GRAY)
    fig.savefig(out, dpi=155, facecolor="white")
    plt.close(fig)


def main(path):
    verify_results(path)
    groups = defaultdict(lambda: defaultdict(list))
    trials = []
    for filename in read(path / "index.json"):
        t = read(path / filename)
        trials.append(t)
        method = t["method"]
        kind = "velocity" if method.startswith("xsoma") else "nabla" if method == "nablamimic" else "tracking"
        if t.get("protocol") == "main":
            kind = "instant-main"
        elif t.get("protocol") == "aot":
            kind = "tracking-aot"
        groups[kind][profile(t)].append(t)
    for kind, rows in groups.items():
        panels = list(rows.values())
        if kind == "velocity":
            # Pair the long-budget runs, then the two strict-clock fine grids.
            panels.sort(key=lambda runs: (0 if runs[0]["budget_minutes"] >= 15 else
                                           1 if runs[0].get("protocol") in ("strict", "matched") else 2,
                                           runs[0]["method"]))
        elif kind == "tracking":
            panels.sort(key=lambda runs: (runs[0]["method"].startswith("xmimic"), runs[0]["method"] == "blinkmimic",
                                           runs[0]["training_njmax"] == 500, runs[0]["budget_minutes"] or 0))
        render(path, kind, panels)
    inference_plot(path, trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    main(parser.parse_args().results)
