"""Export the trainable Fig. 3 panels at their final placement widths."""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from style import color_for, dataset_label, manuscript_source, figures_root

source = manuscript_source() / "Fig3"
out = figures_root() / "manuscript" / "Fig3"
(out / "SVG").mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "axes.titleweight": "normal",
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
datasets = ["Derks_2022", "Specht_2019", "Huffman_2023_melanoma_HEK", "Woo_2021"]
methods = ["SABER", "SABER no PLM", "PIMMS-DAE", "omicsGMF", "KNN", "Cell mean"]


def label(m):
    return "no-PLM" if m == "SABER no PLM" else m


def axes(w, h, l, b, r, t):
    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    return fig, fig.add_axes([l / w, b / h, 1 - (l + r) / w, 1 - (b + t) / h])


def save(fig, name, crop_mm=None):
    fig.canvas.draw()
    canvas = fig.bbox
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            box = t.get_window_extent(fig.canvas.get_renderer())
            assert (
                box.x0 >= canvas.x0 - 0.5
                and box.y0 >= canvas.y0 - 0.5
                and box.x1 <= canvas.x1 + 0.5
                and box.y1 <= canvas.y1 + 0.5
            ), (name, t.get_text(), box)
    crop = None
    if crop_mm:
        left, bottom, right, top = crop_mm
        width, height = fig.get_size_inches()
        crop = matplotlib.transforms.Bbox.from_extents(
            left / 25.4, bottom / 25.4, width - right / 25.4, height - top / 25.4
        )
    for folder, ext in [(out, "pdf"), (out / "SVG", "svg")]:
        fig.savefig(folder / f"{name}.{ext}", facecolor="white", bbox_inches=crop)
    plt.close(fig)


def hgrid(ax):
    ax.grid(axis="y", lw=0.45, color="#e6e6e6")
    ax.set_axisbelow(True)


def legend(fig, ax, cols):
    handles, names = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.999),
        ncol=cols,
        frameon=False,
        handlelength=1.25,
        handletextpad=0.38,
        columnspacing=0.9,
        labelspacing=0.36,
        borderaxespad=0.35,
    )


a = pd.read_csv(source / "fig3a_bar_miss80_source.csv").set_index(["dataset", "method_label"])
paired = pd.read_csv(source / "imputation_80_per_seed.csv")
sub = paired.query("condition == 'saber' and metric == 'pearson_missing_mean'")
cells = sub[sub.method == "cell_mean"].groupby("dataset").value.agg(["std", "count"])
assert (cells["count"] == 10).all()
fig, ax = axes(109, 57, 13, 11, 2, 13)
for i, m in enumerate(methods):
    data = a.xs(m, level=1).loc[datasets]
    sd = cells.loc[datasets, "std"] if m == "Cell mean" else data.sd
    xp = np.arange(4) + (i - 2.5) * 0.14
    ax.bar(
        xp,
        data["mean"],
        width=0.132,
        yerr=sd,
        color=color_for(m),
        label=label(m),
        error_kw=dict(lw=0.65, capsize=1.3, capthick=0.65),
    )
    if m == "SABER":
        for x, ds, bar, err in zip(xp, datasets, data["mean"], sd):
            pair = sub[sub.dataset == ds].pivot(index="seed", columns="method", values="value")
            comp = pair[["pimms_dae", "omicsgmf", "knn", "cell_mean"]].mean().idxmax()
            if wilcoxon(pair.saber, pair[comp], alternative="greater").pvalue < 0.05:
                ax.text(x, bar + err + 0.005, "*", ha="center", va="bottom", fontsize=8)
ax.set_xticks(range(4), [dataset_label(d).replace(" ", "\n") for d in datasets])
ax.set_ylabel("Per-protein Pearson r")
ax.set_ylim(-0.055, 0.72)
ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.axhline(0, color="#aaa", lw=0.6)
hgrid(ax)
legend(fig, ax, 3)
save(fig, "Fig3a_imputation_80pct")
b = pd.read_csv(source / "fig3b_byfraction_source.csv")
fig, ax = axes(68, 57, 12, 12, 3, 13)
for m in ["SABER", "SABER no PLM", "PIMMS-DAE", "omicsGMF"]:
    rows = b[b.method_label == m].sort_values("missing_fraction")
    ax.plot(
        rows.missing_fraction * 100,
        rows["mean"],
        marker="o",
        ms=2.7,
        lw=1.15,
        color=color_for(m),
        label=label(m),
    )
ax.set_xticks([10, 30, 50, 70, 90])
ax.set_xlabel("Injected missingness (%)")
ax.set_ylabel("Per-protein Pearson r")
hgrid(ax)
legend(fig, ax, 2)
save(fig, "Fig3b_missingness")
scatters = {k: pd.read_csv(next(source.glob(f"fig3{k}_*csv"))) for k in "cde"}
values = np.concatenate([d[["PIMMS-DAE", "SABER"]].to_numpy().ravel() for d in scatters.values()])
lims = (values.min() - 0.02, values.max() + 0.02)
for k, d in scatters.items():
    fig, ax = axes(54, 56, 10.8, 9.1, 0.9, 4.5)
    ax.set_aspect("equal", adjustable="box")
    ax.scatter(d["PIMMS-DAE"], d.SABER, s=5, alpha=0.32, c=color_for("SABER"), edgecolors="none")
    ax.plot(lims, lims, "--", color="#888", lw=1.05)
    ax.set(
        xlim=lims,
        ylim=lims,
        xticks=[0, 0.4, 0.8],
        yticks=[0, 0.4, 0.8],
        xlabel="PIMMS-DAE Pearson r",
        ylabel="SABER Pearson r",
    )
    ds = d.dataset.iloc[0]
    ax.set_title(dataset_label(ds), pad=3)
    ax.text(
        0.035,
        0.97,
        f'{(d.SABER>d["PIMMS-DAE"]).mean():.0%} above',
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
    )
    save(fig, f'Fig3{k}_{ds.split("_")[0]}')
with np.load(source / "expression_maps_80.npz") as maps:
    ids = maps["protein_ids"].tolist()
    coords, X = maps["coords"], maps["truth"]
    observed, pred = maps["observed"], maps["prediction"]
for letter, pid, gene, ct in [
    ("f", "P05783", "KRT18", "PDAC"),
    ("g", "P05787", "KRT8", "PDAC"),
    ("h", "P23297", "S100A1", "Melanoma"),
    ("i", "Q04760", "GLO1", "U-937"),
]:
    j = ids.index(pid)
    y = X[:, j]
    yp = pred[:, j]
    vmax = np.nanmax(np.abs([y, yp]))
    fig, axs = plt.subplots(1, 3, figsize=(88.5 / 25.4, 32 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.014, right=0.986, top=0.81, bottom=0.195, wspace=0.05)
    for ax, title, val in zip(
        axs, ["True", "Observed", "Predicted"], [y, np.where(observed[:, j], y, np.nan), yp]
    ):
        valid = np.isfinite(val)
        ax.scatter(*coords[~valid].T, color="#dcdcdc", s=3.5, edgecolors="none")
        ax.scatter(
            *coords[valid].T,
            c=val[valid],
            cmap="viridis",
            vmin=-vmax,
            vmax=vmax,
            s=3.5,
            edgecolors="none",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(title, fontsize=7.5, labelpad=1)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.035, 0.965, f"{gene} ({pid}) · {ct}", ha="left", va="top", fontsize=8.5)
    save(fig, f"Fig3{letter}_{gene}", crop_mm=(1.2, 2.9, 1.2, 0.3) if letter == "f" else None)
