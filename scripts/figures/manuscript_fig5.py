"""Export the eight Fig5 panels with editable type and tight artwork bounds."""

from matplotlib.lines import Line2D

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from style import color_for, manuscript_source, figures_root

source = manuscript_source() / "Fig5"
out = figures_root() / "manuscript" / "Fig5"
(out / "SVG").mkdir(parents=True, exist_ok=True)
mm = 1 / 25.4
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "axes.titleweight": "normal",
        "axes.titlepad": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.linewidth": 0.65,
        "axes.labelpad": 2.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.frameon": False,
        "legend.fontsize": 7.2,
        "legend.handlelength": 0.95,
        "legend.handletextpad": 0.38,
        "legend.columnspacing": 0.9,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)
error = dict(lw=0.75, capsize=1.5, capthick=0.75, ecolor="#414141")
methods = ["Observed", "Cell mean", "KNN", "omicsGMF", "PIMMS-DAE", "SABER"]
observed_color = "#565D64"


def color(name):
    if name.startswith("SABER"):
        return color_for("SABER")
    return observed_color if name == "Observed" else color_for(name)


def plot_area(width, height):
    fig = plt.figure(figsize=((width + 33) * mm, (height + 33) * mm))
    ax = fig.add_axes(
        [24 / (width + 33), 16 / (height + 33), width / (width + 33), height / (height + 33)]
    )
    return fig, ax


def save(fig, stem):
    # Tight bounds include legends, annotation rows, tick labels and all subaxes.
    for path in [out / f"{stem}.pdf", out / "SVG" / f"{stem}.svg"]:
        fig.savefig(path, bbox_inches="tight", pad_inches=1.05 * mm, facecolor="white")
    plt.close(fig)


def key(ax, **kwargs):
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.50, 1.03), borderpad=0, borderaxespad=0, **kwargs
    )


def horizontal(ax, labels):
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.48, -0.48)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e8e8e8", lw=0.45)


liver = pd.read_csv(source / "liver_gradient.csv", index_col="method")
fig, ax = plot_area(42, 35.5)
horizontal(ax, methods)
for y, name in enumerate(methods):
    row = liver.loc[name]
    sd = row["std"] if row["count"] > 1 else 0
    ax.barh(y, row["mean"], height=0.48, color=color(name), xerr=sd if sd else None, error_kw=error)
    ax.annotate(
        f"{row['mean']:.3f}",
        (row["mean"] + sd, y),
        xytext=(3.2, 0),
        textcoords="offset points",
        va="center",
        fontsize=7.3,
    )
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.50, 0.75, 1])
ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
ax.set_xlabel("Signed zonation gradient")
save(fig, "Fig5a_liver_gradient")

bar_methods = ["SABER", "raw ESM-2", "omicsGMF"]
for letter, metric, label, lim, stem in [
    ("b", "auc", "CV/PV AUROC", (0, 1.06), "Fig5b_liver_AUROC"),
    ("c", "gap", "Within − between cosine", (0, 0.88), "Fig5c_liver_coherence"),
]:
    df = pd.read_csv(next(source.glob(f"fig5{letter}*source.csv")))
    fig, ax = plot_area(45, 33.5)
    x = np.arange(3)
    for j, method in enumerate(bar_methods):
        rows = (
            df[df.method == method].set_index("tier").loc[["canonical", "hss_markers", "zonated"]]
        )
        ax.bar(
            x + (j - 1) * 0.255,
            rows[f"{metric}_mean"],
            width=0.22,
            color=color(method),
            label=method,
            yerr=rows[f"{metric}_sd"] if method == "SABER" else None,
            error_kw=error,
        )
    ax.set_xticks(x, ["Canonical\n(n=18)", "HSS\n(n=215)", "Zonated\n(n=1,123)"])
    ax.set_ylabel(label)
    ax.set_ylim(lim)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.0] if letter == "b" else [0, 0.2, 0.4, 0.6, 0.8])
    ax.grid(axis="y", color="#e8e8e8", lw=0.45)
    key(ax, ncol=3, fontsize=7.1, handlelength=0.78, columnspacing=0.65)
    save(fig, stem)

points = pd.read_csv(source / "liver_umap.csv")
palette = {"PV": "#2471A3", "CV": "#C0392B"}
handles = [
    Line2D([], [], ls="none", marker="o", markersize=3.8, color=c, label=z)
    for z, c in palette.items()
]
with plt.rc_context(
    {
        "axes.titlesize": 8.5,
        "axes.titlepad": 6.0,
        "legend.fontsize": 7.5,
        "legend.handletextpad": 0.8,
        "legend.columnspacing": 2.0,
    }
):
    fig, axes = plt.subplots(1, 3, figsize=(4.30, 1.48))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.76, bottom=0.03, wspace=0.11)
    for ax, name in zip(axes, ("SABER", "omicsGMF", "raw ESM-2")):
        for zone, hue in palette.items():
            group = points[(points.method == name) & (points.zone == zone)]
            ax.scatter(group.x, group.y, s=6, color=hue, alpha=0.82, edgecolors="none")
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")
        ax.set_title(name, pad=2, fontweight="normal")
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=2, handlelength=0.8
    )
    for folder, extension in [(out, "pdf"), (out / "SVG", "svg")]:
        fig.savefig(folder / f"Fig5d_liver_UMAP.{extension}", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

rows = pd.read_csv(source / "brunner_substrates.csv")
by_seed = rows.groupby(["method", "seed"], dropna=False).delta.mean()
class_delta = by_seed.groupby(level="method").agg(["mean", "std", "count"])
fig, ax = plot_area(42, 34)
horizontal(ax, methods)
ax.axvline(0, color="#535353", lw=0.7)
for y, name in enumerate(methods):
    row = class_delta.loc[name]
    ax.barh(
        y,
        row["mean"],
        height=0.55,
        color=color(name),
        xerr=row["std"] if row["count"] > 1 else None,
        error_kw=error,
    )
ax.set_xlim(-0.156, 0.067)
ax.set_xticks([-0.15, -0.10, -0.05, 0, 0.05])
ax.set_xlabel("Mitotic − ribosomal |r|")
save(fig, "Fig5e_cell_cycle_ordering")

profiles = pd.read_csv(source / "brunner_profiles.csv")
genes = ["NCAPH", "NCAPD2", "RPS14"]
gc = "#62666a"
blue = "#317da8"
handles = [
    Patch(facecolor="#d6d7d8", edgecolor=gc, label="Measured"),
    Patch(facecolor="#a0c8df", edgecolor=blue, label="Completed"),
]
rng = np.random.default_rng(42)
# All three panels share a scale that includes every displayed measurement and whisker.
lower, upper = profiles.observed.min(), profiles.observed.max()
for _, group in profiles.groupby(["gene", "decile"]):
    values = group.filled.values
    q1, q3 = np.percentile(values, [25, 75])
    lower = min(lower, max(values.min(), q1 - 1.5 * (q3 - q1)))
    upper = max(upper, min(values.max(), q3 + 1.5 * (q3 - q1)))
for letter, gene in zip("fgh", genes):
    fig, ax = plot_area(46, 33)
    segment = profiles[profiles.gene == gene]
    medians = []
    ax.grid(axis="y", color="#e8e8e8", lw=0.45)
    for decile, group in segment.groupby("decile"):
        measured = group.observed.dropna().to_numpy()
        complete = group.filled.to_numpy()
        for values, x, face, edge in [
            (measured, decile - 0.19, "#d6d7d8", gc),
            (complete, decile + 0.19, "#a0c8df", blue),
        ]:
            if len(values):
                ax.boxplot(
                    values,
                    positions=[x],
                    widths=0.31,
                    patch_artist=True,
                    showfliers=False,
                    manage_ticks=False,
                    boxprops=dict(facecolor=face, edgecolor=edge, lw=0.7),
                    medianprops=dict(color=edge, lw=0.85),
                    whiskerprops=dict(color=edge, lw=0.6),
                    capprops=dict(color=edge, lw=0.6),
                )
        ax.scatter(
            decile - 0.19 + rng.uniform(-0.075, 0.075, len(measured)),
            measured,
            s=1.05,
            color="#33383c",
            alpha=0.46,
            linewidths=0,
            zorder=3,
        )
        medians.append(np.median(complete))
    ax.plot(np.arange(1, 11) + 0.19, medians, ls=(0, (2, 1.6)), lw=1, color=blue)
    key(ax, handles=handles, ncol=2, fontsize=7.1)
    ax.set_xlim(0.40, 10.6)
    ax.set_xticks(range(1, 11))
    ax.tick_params(axis="both", labelsize=7.2)
    ax.set_xlabel("Cell-cycle score decile", fontsize=8.2)
    ax.set_ylabel("Abundance (z)", fontsize=8.2)
    ax.set_ylim(lower - 0.16, upper + 0.16)
    fig.canvas.draw()
    # Align the gene to the left of the complete panel, including the y-axis label.
    outer_left = ax.get_tightbbox(fig.canvas.get_renderer()).x0
    left = ax.transAxes.inverted().transform((outer_left, 0))[0]
    ax.annotate(
        gene,
        (left, 1),
        xycoords=ax.transAxes,
        xytext=(0, 13),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.5,
        annotation_clip=False,
    )
    save(fig, f"Fig5{letter}_{gene}")
