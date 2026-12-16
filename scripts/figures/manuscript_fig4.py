"""Render the editable LFQ panels at manuscript scale from per-seed MAE."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import method_label, color_for, manuscript_source, figures_root

source = manuscript_source() / "Fig4"
out = figures_root() / "manuscript" / "Fig4"
(out / "SVG").mkdir(exist_ok=True, parents=True)
data = pd.read_csv(source / "lfq_per_seed.csv")
assert not data.duplicated(["method", "seed"]).any()
assert data.groupby("method").size().eq(10).all()
grouped = data.groupby("method")
means = grouped.mean(numeric_only=True)
sds = grouped.std(numeric_only=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.labelsize": 8.5,
        "axes.labelpad": 2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
)
mm = 1 / 25.4
error_kw = dict(lw=0.65, capsize=1.45, capthick=0.65, ecolor="#333333")
species = ["HUMAN", "YEAST", "ECOLI"]
species_labels = ["Human", "Yeast", "E. coli"]
mae_label = "Fold-change MAE (log₂)"


def name(method):
    return "no-PLM" if method == "noplm" else method_label(method)


def color(method):
    return color_for("SABER no PLM" if method == "noplm" else name(method))


def axes(width, height, grid):
    # Specify the plotting area in mm. Export crops to labels plus the same small pad.
    fig = plt.figure(figsize=((width + 40) * mm, (height + 35) * mm))
    ax = fig.add_axes(
        [27 / (width + 40), 13 / (height + 35), width / (width + 40), height / (height + 35)]
    )
    ax.grid(axis=grid, color="#e6e6e6", lw=0.45)
    return fig, ax


def legend(ax, columns):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=columns,
        handlelength=1.25,
        handletextpad=0.4,
        columnspacing=1.15,
        labelspacing=0.4,
        borderpad=0,
        borderaxespad=0.2,
    )


def export(fig, ax, files):
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    for path in files:
        fig.savefig(
            path, bbox_inches=box.padded(1.1 * mm), pad_inches=0, facecolor="white", dpi=300
        )
    plt.close(fig)


def panel(fig, ax, stem):
    export(fig, ax, [out / f"{stem}.pdf", out / "SVG" / f"{stem}.svg"])


def grouped_bars(ax, methods, columns, labels):
    x = np.arange(len(labels))
    width = 0.78 / len(methods)
    for index, method in enumerate(methods):
        pos = x + (index - (len(methods) - 1) / 2) * width
        ax.bar(
            pos,
            means.loc[method, columns],
            width=width * 0.94,
            yerr=sds.loc[method, columns],
            color=color(method),
            label=name(method),
            error_kw=error_kw,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel(mae_label)


methods = [
    "saber",
    "pimms_dae",
    "omicsgmf",
    "knn",
    "pimms_vae",
    "cell_mean",
    "protein_mean",
    "species_mean",
]
fig, ax = axes(64, 43, "x")
y = np.arange(len(methods))[::-1]
ax.barh(
    y,
    means.loc[methods, "has_missing"],
    xerr=sds.loc[methods, "has_missing"],
    height=0.64,
    color=[color(m) for m in methods],
    error_kw=error_kw,
)
raw = means.at["raw_true", "has_missing"]
ax.axvline(raw, ls=":", lw=1.0, color="#444444", zorder=3)
ax.set_yticks(y, [name(m) for m in methods])
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 1.17)
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.set_ylim(-0.59, len(methods) - 0.41)
ax.set_xlabel(mae_label)
panel(fig, ax, "Fig4a_overall_MAE")

fig, ax = axes(75, 40, "y")
grouped_bars(ax, methods[:5], species, species_labels)
ax.set_ylim(0, 1.98)
ax.set_yticks([0, 0.5, 1, 1.5])
legend(ax, 3)
panel(fig, ax, "Fig4b_species")

fig, ax = axes(66, 40, "y")
paired = data.set_index(["method", "seed"])[species]
delta = paired.loc["noplm"].sort_index() - paired.loc["saber"].sort_index()
assert delta.shape == (10, 3) and delta.notna().all().all()
values = delta.mean()
ax.bar(range(3), values, width=0.34, color="#869AA5")
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(0, 0.20)
ax.set_xticks(range(3), species_labels)
ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
ax.set_ylabel("Δ MAE")
for i, value in enumerate(values):
    ax.annotate(
        f"+{value:.3f}",
        (i, value),
        xytext=(0, 2.2),
        textcoords="offset points",
        ha="center",
        va="bottom",
    )
panel(fig, ax, "Fig4c_PLM_ablation")

pairs = ["A_vs_B", "A_vs_C", "B_vs_C"]
fig, ax = axes(78, 33.5, "y")
for method, marker in zip(methods[:4], ["o", "s", "^", "D"]):
    ax.errorbar(
        range(3),
        means.loc[method, pairs],
        yerr=sds.loc[method, pairs],
        label=name(method),
        color=color(method),
        marker=marker,
        ms=3.1,
        lw=1.1,
        elinewidth=0.65,
        capsize=1.5,
        capthick=0.65,
    )
ax.set_xticks(range(3), ["A vs B", "A vs C", "B vs C"])
ax.set_xlabel("Condition pair")
ax.set_ylabel(mae_label)
ax.set_ylim(0.20, 1.1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
legend(ax, 4)
panel(fig, ax, "Fig4d_condition_pairs")
