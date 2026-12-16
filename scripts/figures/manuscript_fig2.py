"""Render the liver hold-out and external-validation panels of Fig. 2."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fig2_external_expansion import render as render_external
from style import get_plt, color_for, manuscript_source, figures_root

source = manuscript_source() / "Fig2"
out = figures_root() / "manuscript" / "Fig2"

svg = out / "SVG"
svg.mkdir(parents=True, exist_ok=True)
methods = ["SABER", "SABER no PLM", "PLM-kNN", "PLM-ridge"]
labels = ["SABER", "no-PLM", "PLM-kNN", "PLM-ridge"]
colors = [color_for(m) for m in methods]
get_plt()
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "semibold",
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.grid": False,
        "savefig.bbox": None,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig, name):
    fig.savefig(out / (name + ".pdf"))
    fig.savefig(svg / (name + ".svg"))
    plt.close(fig)


def axes(width, height, left=14, bottom=13, top=11):
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    ax = fig.add_axes(
        [
            left / width,
            bottom / height,
            (width - left - 3) / width,
            (height - bottom - top) / height,
        ]
    )
    ax.tick_params(length=2.5, width=0.6, pad=2)
    ax.grid(axis="y", color="#e6e6e6", lw=0.45)
    ax.set_axisbelow(True)
    return fig, ax


scores = pd.read_csv(source / "b_per_seed.csv")
per_protein = pd.read_csv(source / "per_protein.csv.gz")
seed42 = per_protein.query("tier == 'zonated' and seed == 42 and n_eval >= 10")
violin = seed42.pivot(index="protein", columns="method", values="r")[methods].dropna()
assert len(violin) == 1123


def bars(ax, means, errors, groups):
    pos = np.arange(len(groups))
    for i, label in enumerate(labels):
        ax.bar(
            pos + (i - 1.5) * 0.195,
            means[i],
            width=0.174,
            color=colors[i],
            label=label,
            yerr=errors[i],
            error_kw=dict(lw=0.75, capsize=1.6, capthick=0.7),
        )
    ax.axhline(0, color="#555555", lw=0.65)
    ax.set_xticks(pos, groups)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=4,
        frameon=False,
        handlelength=0.85,
        handletextpad=0.3,
        columnspacing=0.68,
        borderaxespad=0,
    )


fig, ax = axes(88, 59)
group = scores.groupby(["method", "tier"]).r
means = group.mean().unstack().loc[methods, ["canonical", "hss_markers", "zonated"]]
errors = group.std().unstack().loc[methods, ["canonical", "hss_markers", "zonated"]]
bars(
    ax,
    means.to_numpy(),
    errors.to_numpy(),
    ["Canonical\n(n = 18)", "HSS-defined\n(n = 215)", "Zonated\n(n = 1,123)"],
)
ax.set_ylabel("Per-protein Pearson r")
save(fig, "Fig2b_expansion")

gate_data = pd.read_csv(source / "marker_gates.csv")
gate_data = gate_data[gate_data.seed == 42]
limit = np.ceil((gate_data["mean"].abs() + gate_data.se).max() * 4) / 4
for letter, gene, zone in [("c", "CYP1A2", "CV"), ("d", "PCK1", "PV")]:
    fig, ax = axes(88, 59, bottom=15, top=15)
    handles = []
    for i, m in enumerate(["observed"] + methods):
        v = gate_data[(gate_data.gene == gene) & (gate_data.method == m)].sort_values("gate")
        x = np.arange(8)
        err = v.se if i < 3 else None
        h = ax.errorbar(
            x,
            v["mean"],
            yerr=err,
            color=(["#373737"] + colors)[i],
            lw=1.35 if i < 2 else 1.0,
            marker=["o", "o", "D", "^", "s"][i],
            ms=2.8,
            capsize=1.4,
            elinewidth=0.65,
        )
        handles.append(h)
        if i == 0:
            counts = v.n.tolist()
    ax.set_ylim(-limit, limit)
    ax.set_xticks(x, list("ABCDEFGH"))
    for j, count in enumerate(counts):
        ax.annotate(
            f"({count})",
            (j, 0),
            xycoords=ax.get_xaxis_transform(),
            xytext=(0, -12),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7,
        )
    ax.set_xlabel("FACS gate, central → portal", labelpad=11)
    ax.set_ylabel("Abundance (z-score)")
    fig.text(
        ax.get_position().x0 + ax.get_position().width / 2,
        0.98,
        f"{gene} ({zone} marker)",
        ha="center",
        va="top",
        fontsize=9,
        fontweight="normal",
    )
    fig.legend(
        handles,
        ["Observed"] + labels,
        loc="center",
        bbox_to_anchor=(0.5, 0.856),
        ncol=5,
        frameon=False,
        handlelength=1.05,
        handletextpad=0.35,
        columnspacing=0.7,
    )
    save(fig, f"Fig2{letter}_{gene}")
fig, ax = axes(88, 59, bottom=11, top=9)
values = violin[methods].to_numpy().T
parts = ax.violinplot(values.T, positions=range(4), widths=0.87, showextrema=False)
for i, (body, vals) in enumerate(zip(parts["bodies"], values)):
    body.set_facecolor(colors[i])
    body.set_edgecolor("none")
    body.set_alpha(0.52)
    med = np.median(vals)
    ax.plot(i, med, marker="o", markersize=2.6, color="#484848")
    ax.annotate(
        f"{med:.2f}", (i, med), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7
    )
ax.axhline(0, color="#aaaaaa", lw=0.5, ls="--")
ax.set_xticks(range(4), labels)
ax.set_ylabel("Per-protein Pearson r")
save(fig, "Fig2e_zonated_distribution")


render_external(source.parents[1] / "case_study" / "liver_external", out)
